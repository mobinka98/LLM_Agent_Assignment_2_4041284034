import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from autogen_core.models import AssistantMessage, SystemMessage, UserMessage
from autogen_ext.models.ollama import OllamaChatCompletionClient
from ollama import ResponseError

from contracts import Request, parse_story
from run_ollama import create_ollama_client
from workflow import story_feedback


class LocalStoryClientTests(unittest.IsolatedAsyncioTestCase):
    def test_reviewed_examples_match_their_public_requests(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        inputs = sorted(examples.glob("public_*.input.json"))
        self.assertEqual(len(inputs), 10)
        for input_file in inputs:
            case = input_file.name.removesuffix(".input.json")
            with self.subTest(case=case):
                request = Request.parse(json.loads(input_file.read_text(encoding="utf-8")))
                path = examples / f"{case}.ollama_reviewed.output.json"
                output = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(output.pop("story_id"), request.story_id)
                self.assertEqual(output.pop("age_range"), request.age_range)
                story = parse_story(json.dumps(output, ensure_ascii=False))
                self.assertEqual(story["moral"], request.story_request["moral"])
                self.assertEqual(story_feedback(story, request), [])

    async def test_author_sends_only_current_handoff_and_joins_story_paragraphs(self):
        task = {"stage": "draft", "brief": {"story_request": {"target_word_count": 100}}}
        messages = [
            SystemMessage(content="اصل"),
            AssistantMessage(content="پاسخ قبلی", source="Author"),
            UserMessage(content=json.dumps(task), source="user"),
        ]
        reply = SimpleNamespace(content=json.dumps({
            "key_event": "رویداد", "ending": "پایان", "title": "داستان", "moral": "پیام",
            "paragraphs": ["بند اول", "بند دوم"],
        }))
        client = create_ollama_client()
        try:
            with patch.object(OllamaChatCompletionClient, "create", AsyncMock(return_value=reply)) as send:
                result = await client.create(messages)
        finally:
            await client.close()
        self.assertEqual(len(send.await_args.args[0]), 2)
        self.assertEqual(send.await_args.kwargs["extra_create_args"]["format"]["properties"]["paragraphs"]["minItems"], 2)
        self.assertEqual(json.loads(result.content), {"title": "داستان", "moral": "پیام", "story": "بند اول\n\nبند دوم"})

    async def test_narrator_replaces_only_selected_passages(self):
        task = {"stage": "narration", "source_draft": {
            "title": "داستان", "moral": "پیام", "story": "یک\n\nدو\n\nسه\n\nچهار",
        }}
        message = UserMessage(content=json.dumps(task), source="user")
        reply = SimpleNamespace(content=json.dumps({"paragraphs": ["بند یک", "بند سه"]}))
        client = create_ollama_client()
        try:
            with patch.object(OllamaChatCompletionClient, "create", AsyncMock(return_value=reply)):
                result = await client.create([message])
        finally:
            await client.close()
        self.assertEqual(json.loads(result.content), {
            "title": "داستان", "moral": "پیام", "story": "بند یک\n\nدو\n\nبند سه\n\nچهار",
        })

    def test_near_duplicate_paragraph_requests_revision(self):
        paragraph = ("تارا چراغ کوچک را روشن کرد تا ربات قطعه گمشده را پیدا کند. "
                     "هر دو کنار میز نشستند و منتظر روشن شدن صفحه ماندند.")
        request = SimpleNamespace(child={"first_name": "تارا"}, word_range=(1, 100))
        story = {"story": paragraph + "\n\n" + paragraph.replace("کوچک", "زرد")}
        self.assertTrue(story_feedback(story, request))

    async def test_native_server_error_is_retried_with_a_fresh_seed(self):
        message = UserMessage(content='{"stage":"draft_review"}', source="user")
        reply = SimpleNamespace(content='{"decision":"approve"}')
        with patch.dict("os.environ", {"HW2_OLLAMA_SEED": "42"}):
            client = create_ollama_client()
        try:
            fail_once = AsyncMock(side_effect=[ResponseError("temporary error", status_code=500), reply])
            with patch.object(OllamaChatCompletionClient, "create", fail_once):
                result = await client.create([message])
        finally:
            await client.close()
        self.assertIs(result, reply)
        self.assertEqual(fail_once.await_count, 2)
        retry_options = fail_once.await_args.kwargs["extra_create_args"]["options"]
        self.assertEqual(retry_options["seed"], 43)
        self.assertEqual(retry_options["num_ctx"], 8192)
