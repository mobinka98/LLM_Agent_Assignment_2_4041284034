"""Explicit coordination of three independent AutoGen AssistantAgents."""

import json
import re

from contracts import ContractError, count_words, parse_review, parse_story
from story_agents.author import create_author
from story_agents.editor import create_editor
from story_agents.storyteller import create_storyteller


MAX_REVISIONS = 2
PERSIAN_LETTERS = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی"})


class StoryRejected(RuntimeError):
    """No publishable story could be produced for the request."""


async def ask(agent, parser, trace, stage, **task):
    trace.write("handoff", agent=agent.name, stage=stage)
    message = json.dumps({"stage": stage, **task}, ensure_ascii=False)
    result = await agent.run(task=message)
    try:
        parsed = parser(result.messages[-1].content)
    except ContractError:
        trace.write("invalid_response", agent=agent.name, stage=stage)
        raise
    trace.write("response", agent=agent.name, stage=stage, content=parsed)
    return parsed


def length_feedback(story, request):
    count = count_words(story["story"])
    low, high = request.word_range
    if low <= count <= high:
        return []
    target = request.story_request["target_word_count"]
    difference = abs(target - count)
    operation = (
        f"حدود {difference} واژه به بخش‌هایی اضافه کن که به گفت‌وگو یا توضیح بیشتری نیاز دارند"
        if count < low
        else f"حدود {difference} واژه از توصیف‌های تکراری و جمله‌های قابل ادغام حذف کن"
    )
    return [
        f"متن فعلی {count} واژه است. {operation}. "
        f"شخصیت‌ها و رویدادهای اصلی را نگه دار و به حدود {target} واژه در بازهٔ {low} تا {high} برس."
    ]


def story_feedback(story, request):
    feedback = length_feedback(story, request)
    name = request.child["first_name"].translate(PERSIAN_LETTERS)
    letters = [re.escape(part) for part in name if part not in " \u200c’-"]
    spelling = r"[\s\u200c’\-]*".join(letters)
    if not re.search(rf"(?<!\w){spelling}(?!\w)", story["story"].translate(PERSIAN_LETTERS), re.I):
        feedback.append(f"نام «{request.child['first_name']}» باید در خود داستان و در دل ماجرا آمده باشد.")
    previous_phrases = []
    for paragraph in story["story"].split("\n\n"):
        words = re.findall(r"\w+", paragraph.translate(PERSIAN_LETTERS).casefold())
        if len(words) < 18:
            continue
        phrases = set(zip(words, words[1:], words[2:], words[3:]))
        if any(len(phrases & earlier) >= 0.7 * min(len(phrases), len(earlier))
               for earlier in previous_phrases):
            feedback.append("دو بند متن به‌شدت شبیه هم هستند. بند تکراری را با رویداد یا جزئیات تازه جایگزین کن.")
            break
        previous_phrases.append(phrases)
    return feedback


async def generate_story(request, client, trace):
    author = create_author(client)
    editor = create_editor(client)
    storyteller = create_storyteller(client)
    brief = request.to_prompt()
    best = None
    best_rank = None
    selected = None
    feedback = []
    previous_draft = None

    for revision in range(MAX_REVISIONS + 1):
        try:
            draft = await ask(
                author, parse_story, trace, "draft" if revision == 0 else "revision",
                brief=brief, revision=revision, previous_draft=previous_draft, feedback=feedback,
            )
        except ContractError:
            feedback = ["پاسخ باید یک شیء JSON معتبر با عنوان، داستان و پیام فارسی و بدون دادهٔ شخصی باشد."]
            continue
        previous_draft = draft
        try:
            review = await ask(
                editor, parse_review, trace, "draft_review",
                brief=brief, revision=revision, draft=draft, word_count=count_words(draft["story"]),
            )
        except ContractError:
            feedback = ["ارزیابی پیش‌نویس معتبر نبود. متن کامل را دوباره با رعایت همهٔ قیود آماده کن."]
            continue
        if review["decision"] == "reject_request":
            trace.write("request_rejected", revision=revision)
            raise StoryRejected("The request cannot be adapted safely for a child.")
        checks = story_feedback(draft, request)
        feedback = review["feedback"] + checks
        if review["safe"]:
            rank = (not checks, review["score"], revision)
            if best_rank is None or rank > best_rank:
                best, best_rank = (draft, review["feedback"]), rank
        if review["decision"] == "approve" and not checks:
            selected = (draft, review["feedback"])
            trace.write("draft_selected", revision=revision, reason="approved")
            break
        if revision < MAX_REVISIONS:
            trace.write("revision_requested", revision=revision + 1, feedback=feedback)

    if selected is None:
        if best is None:
            trace.write("no_safe_draft")
            raise StoryRejected("No draft passed the safety review.")
        selected = best
        trace.write("draft_selected", revision=best_rank[2], reason="best_safe_at_revision_limit")

    selected_draft, editor_feedback = selected
    final = selected_draft
    try:
        narrated = await ask(
            storyteller, parse_story, trace, "narration",
            brief=brief, source_draft=selected_draft, source_word_count=count_words(selected_draft["story"]),
            editor_feedback=editor_feedback,
        )
        review = await ask(
            editor, parse_review, trace, "final_review", brief=brief, source_draft=selected_draft,
            draft=narrated, word_count=count_words(narrated["story"]),
        )
        if (
            review["decision"] == "approve"
            and narrated["moral"] == selected_draft["moral"]
            and not story_feedback(narrated, request)
        ):
            final = narrated
        else:
            trace.write("narration_discarded", reason="final_review_or_contract")
    except ContractError:
        trace.write("narration_discarded", reason="invalid_model_response")

    trace.write("completed", from_agent="Storyteller" if final is not selected_draft else "Author")
    return {"story_id": request.story_id, **final, "age_range": request.age_range}
