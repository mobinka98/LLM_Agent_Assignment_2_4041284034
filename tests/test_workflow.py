import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx2
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.replay import ReplayChatCompletionClient
from openai import APIConnectionError, APIStatusError, RateLimitError

from avalai_client import AvalAIClient
from contracts import ContractError, Request, count_words, parse_review
from main import create_client, main, read_request


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MORAL = "همکاری راه پیدا کردن راه‌حل را آسان می‌کند."
DRAFT = {
    "title": "جعبهٔ آبی",
    "story": "آراد کنار پنجره نشست. ربات جعبهٔ آبی را آورد. آن‌ها با هم درش را باز کردند.",
    "moral": MORAL,
}
NARRATED = {
    **DRAFT,
    "story": "آراد کنار پنجره نشست. ربات گفت: «جعبه آماده است!» با هم در جعبهٔ آبی را باز کردند.",
}


def review(decision="approve", safe=True, score=91, feedback="پایان و شخصیت‌ها حفظ شده‌اند."):
    return {"decision": decision, "safe": safe, "score": score, "feedback": [feedback]}


def public_request():
    return json.loads((EXAMPLES / "public_01.input.json").read_text(encoding="utf-8"))


class RecordingReplay(ReplayChatCompletionClient):
    def __init__(self, replies):
        super().__init__([item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in replies])
        self.tasks = []
        self.system_messages = []
        self.closed = False

    async def create(self, messages, **kwargs):
        self.system_messages.append(messages[0].content)
        self.tasks.append(json.loads(messages[-1].content))
        return await super().create(messages, **kwargs)

    async def close(self):
        self.closed = True
        await super().close()


class WorkflowTests(unittest.TestCase):
    def execute(self, responses, *, request=None, expected=0):
        data = public_request() if request is None else request
        data["story_request"]["target_word_count"] = 16
        client = RecordingReplay(responses)
        with tempfile.TemporaryDirectory() as sandbox:
            root = Path(sandbox)
            source, output, log = (root / name for name in ("input.json", "output.json", "trace.jsonl"))
            source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                code = main(
                    ["--input", str(source), "--output", str(output), "--debug", str(log)],
                    client_factory=lambda: client,
                )
            self.assertEqual(code, expected)
            result = json.loads(output.read_text(encoding="utf-8")) if output.exists() else None
            events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        return result, client, events

    def test_immediate_approval_and_real_handoffs(self):
        result, client, _ = self.execute([DRAFT, review(), NARRATED, review()])
        self.assertEqual(set(result), {"story_id", "title", "story", "moral", "age_range"})
        self.assertEqual((result["story_id"], result["age_range"], result["story"]), ("public_01", "6-8", NARRATED["story"]))
        self.assertEqual(len(set(client.system_messages)), 3)
        self.assertEqual(client.tasks[1]["draft"], DRAFT)
        self.assertEqual(client.tasks[2]["source_draft"], DRAFT)
        self.assertEqual(client.tasks[2]["editor_feedback"], review()["feedback"])
        self.assertEqual(client.tasks[3]["draft"], NARRATED)
        self.assertTrue(client.closed)

    def test_feedback_reaches_author_and_revision_reaches_storyteller(self):
        revised = {**DRAFT, "title": "رازی در جعبهٔ آبی"}
        feedback = "در عنوان به راز جعبه اشاره کن."
        result, client, events = self.execute([
            DRAFT, review("revise", score=70, feedback=feedback), revised, review(),
            {**NARRATED, "title": revised["title"]}, review(),
        ])
        self.assertEqual(result["title"], revised["title"])
        self.assertEqual(client.tasks[2]["previous_draft"], DRAFT)
        self.assertIn(feedback, client.tasks[2]["feedback"])
        self.assertEqual(client.tasks[4]["source_draft"], revised)
        self.assertTrue(any(row["event"] == "revision_requested" for row in events))

    def test_limit_selects_best_safe_version(self):
        best = {**DRAFT, "title": "نسخهٔ برگزیده"}
        unsafe = {**DRAFT, "title": "نسخهٔ سوم"}
        result, client, _ = self.execute([
            DRAFT, review("revise", score=60), best, review("revise", score=88),
            unsafe, review("revise", safe=False, score=100), NARRATED, review("revise"),
        ])
        self.assertEqual(len(client.tasks), 8)
        self.assertEqual(client.tasks[6]["source_draft"], best)
        self.assertEqual(result["title"], best["title"])

    def test_no_output_if_no_draft_is_safe(self):
        result, client, _ = self.execute([DRAFT, review("revise", safe=False)] * 3, expected=2)
        self.assertIsNone(result)
        self.assertEqual(len(client.tasks), 6)
        self.assertTrue(client.closed)

    def test_rejected_request_stops(self):
        result, client, _ = self.execute([DRAFT, review("reject_request", safe=False, score=0)], expected=2)
        self.assertIsNone(result)
        self.assertEqual(len(client.tasks), 2)

    def test_invalid_final_and_changed_moral_fall_back(self):
        for responses in (
            ["not JSON"],
            [{**NARRATED, "moral": "پیام عوض شد."}, review()],
            [NARRATED, review("reject_request", safe=False, score=0)],
        ):
            with self.subTest(responses=responses):
                result, _, events = self.execute([DRAFT, review(), *responses])
                self.assertEqual(result["story"], DRAFT["story"])
                self.assertTrue(any(row["event"] == "narration_discarded" for row in events))

    def test_word_count_override_and_recover_from_malformed_draft(self):
        short = {**DRAFT, "story": "خیلی کوتاه."}
        result, client, _ = self.execute(["not JSON", short, review(), DRAFT, review(), NARRATED, review()])
        self.assertEqual(result["story"], NARRATED["story"])
        self.assertTrue(any("واژه" in item for item in client.tasks[3]["feedback"]))

    def test_approved_draft_without_the_childs_name_is_revised(self):
        missing_name = {**DRAFT, "story": DRAFT["story"].replace("آراد", "سامان")}
        result, client, _ = self.execute([missing_name, review(), DRAFT, review(), NARRATED, review()])
        self.assertTrue(any("آراد" in item for item in client.tasks[2]["feedback"]))
        self.assertEqual(result["story"], NARRATED["story"])

    def test_rejects_contact_before_model_or_log(self):
        request = public_request()
        request["story_request"]["theme"] = "شماره تماس: ۰۹۱۲۳۴۵۶۷۸۹"
        result, client, events = self.execute([], request=request, expected=2)
        self.assertIsNone(result)
        self.assertFalse(client.tasks)
        self.assertFalse(events)

    def test_all_ten_public_inputs_are_valid(self):
        inputs = sorted(EXAMPLES.glob("public_*.input.json"))
        expected_ranges = [
            [400, 500], [200, 250], [500, 600], [300, 350], [400, 500],
            [350, 450], [500, 600], [200, 250], [400, 500], [450, 550],
        ]
        self.assertEqual(len(inputs), 10)
        for path, expected_range in zip(inputs, expected_ranges):
            with self.subTest(path=path):
                request = read_request(path)
                self.assertEqual(request.story_id, path.name.split(".")[0])
                self.assertEqual(request.word_range, expected_range)

    def test_contract_rejects_extra_child_fields_and_boolean_age(self):
        raw = public_request()
        raw["child"]["school"] = "مدرسهٔ ساختگی"
        with self.assertRaises(ContractError):
            Request.parse(raw)
        del raw["child"]["school"]
        raw["child"]["age"] = True
        with self.assertRaises(ContractError):
            Request.parse(raw)

    def test_persian_word_count_and_review_contract(self):
        self.assertEqual(count_words("لاک‌پشت گفت: «می‌روم!»"), 3)
        with self.assertRaises(ContractError):
            parse_review(json.dumps(review("approve", safe=False)))

    def test_missing_api_key_and_provider_status_dont_leak(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ContractError, "AVALAI_API_KEY"):
                create_client()

        class Unavailable(RecordingReplay):
            async def create(self, messages, **kwargs):
                response = httpx2.Response(
                    401, request=httpx2.Request("POST", "https://api.avalai.ir/v1/chat/completions")
                )
                raise APIStatusError("example private provider body", response=response, body=None)

        client = Unavailable([])
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as error:
            output = Path(folder) / "output.json"
            code = main(
                ["--input", str(EXAMPLES / "public_01.input.json"), "--output", str(output)],
                client_factory=lambda: client,
            )
            self.assertEqual(code, 1)
            self.assertIn("HTTP 401", error.getvalue())
            self.assertNotIn("private", error.getvalue())
            self.assertFalse(output.exists())
            self.assertTrue(client.closed)

    def test_openai_compatible_transport_and_cli(self):
        seen = []
        responses = iter([DRAFT, review(), NARRATED, review()])

        def chat(request):
            seen.append(request.url.path)
            self.assertEqual(request.headers["Authorization"], "Bearer test-only")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "gpt-4o-mini")
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            return httpx2.Response(200, json={
                "id": "example", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini-2024-07-18",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(next(responses), ensure_ascii=False)},
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            })

        def mocked_client(**kwargs):
            transport = httpx2.MockTransport(chat)
            return OpenAIChatCompletionClient(http_client=httpx2.AsyncClient(transport=transport), **kwargs)

        raw = public_request()
        raw["story_request"]["target_word_count"] = 16
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"AVALAI_API_KEY": "test-only"}, clear=True),
            patch("main.AvalAIClient", side_effect=mocked_client),
        ):
            source, output = (Path(folder) / name for name in ("input.json", "output.json"))
            source.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(main(["--input", str(source), "--output", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["story"], NARRATED["story"])
        self.assertEqual(seen, ["/v1/chat/completions"] * 4)


class AvalAIRateTests(unittest.IsolatedAsyncioTestCase):
    def new_client(self):
        with patch.dict(os.environ, {"AVALAI_REQUESTS_PER_MINUTE": "3"}):
            return AvalAIClient(model="gpt-4o-mini", api_key="test-only", max_retries=0)

    async def test_spaces_requests_on_one_client(self):
        client = self.new_client()
        self.addAsyncCleanup(client.close)
        with (
            patch("avalai_client.monotonic", side_effect=[100.0, 100.0, 101.0, 121.0]),
            patch("avalai_client.asyncio.sleep", new=AsyncMock()) as sleep,
            patch.object(OpenAIChatCompletionClient, "create", new=AsyncMock(return_value="mock")),
        ):
            self.assertEqual(await client.create([]), "mock")
            self.assertEqual(await client.create([]), "mock")
        sleep.assert_awaited_once()
        self.assertAlmostEqual(sleep.await_args.args[0], 61 / 3 - 1)

    async def test_waits_for_retry_after_and_retries_one_model_call(self):
        client = self.new_client()
        self.addAsyncCleanup(client.close)
        response = httpx2.Response(
            429, headers={"retry-after": "35"},
            request=httpx2.Request("POST", "https://api.avalai.ir/v1/chat/completions"),
        )
        exc = RateLimitError("test rate limit", response=response, body={"code": "rate_limit_exceeded"})
        with (
            patch("avalai_client.monotonic", return_value=100.0),
            patch("avalai_client.asyncio.sleep", new=AsyncMock()) as sleep,
            patch.object(OpenAIChatCompletionClient, "create", new=AsyncMock(side_effect=[exc, "mock"])) as create,
        ):
            self.assertEqual(await client.create([]), "mock")
        self.assertEqual(create.await_count, 2)
        sleep.assert_awaited_once_with(35.0)

    async def test_retries_a_connection_failure_without_bypassing_pacing(self):
        client = self.new_client()
        self.addAsyncCleanup(client.close)
        failure = APIConnectionError(
            request=httpx2.Request("POST", "https://api.avalai.ir/v1/chat/completions")
        )
        with (
            patch("avalai_client.monotonic", return_value=100.0),
            patch("avalai_client.asyncio.sleep", new=AsyncMock()) as sleep,
            patch.object(OpenAIChatCompletionClient, "create", new=AsyncMock(side_effect=[failure, "mock"])),
        ):
            self.assertEqual(await client.create([]), "mock")
        sleep.assert_awaited_once()
        self.assertAlmostEqual(sleep.await_args.args[0], 61 / 3)
