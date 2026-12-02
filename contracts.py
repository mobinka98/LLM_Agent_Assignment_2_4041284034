"""JSON validation, Persian word counting, and the public story contract."""

import json
import re
from dataclasses import dataclass


class ContractError(ValueError):
    """A story request or model message did not meet the expected contract."""


# Catch common contact identifiers before sending input to AvalAI or logging it.
# Names and other details embedded in free text still require user discretion.
CONTACT = re.compile(
    r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|https?://|www\."
    r"|(?<!\d)\+?\d(?:[\s().-]*\d){8,}(?!\d)"
    r"|(?:نام\s*خانوادگی|شماره\s*(?:تماس|تلفن|موبایل|ملی)|"
    r"کد\s*(?:ملی|پستی)|نام\s*مدرسه|(?:نشانی|آدرس)\s*(?:خانه|منزل|مدرسه))\s*[:：=]"
)
WORD = re.compile(r"[^\W_]+(?:[\u200c'’-][^\W_]+)*")
LANGUAGE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]")
STORY_FIELDS = {"title", "story", "moral"}


def contains_contact(value):
    return bool(CONTACT.search(value))


def fields(value, required):
    if not isinstance(value, dict) or not required <= value.keys():
        raise ContractError("JSON object is missing required fields.")
    if value.keys() - required:
        raise ContractError("JSON object has unexpected fields.")
    return value


def text(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ContractError("Expected nonempty text within the field length limit.")
    if contains_contact(value):
        raise ContractError("Contact information and personal identifiers are not allowed.")
    return value.strip()


def text_list(value):
    if not isinstance(value, list) or len(value) > 30:
        raise ContractError("Expected a list of at most 30 text items.")
    return [text(item, 500) for item in value]


def integer(value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ContractError(f"Expected an integer between {minimum} and {maximum}.")
    return value


@dataclass(frozen=True)
class Request:
    story_id: str
    child: dict
    story_request: dict

    @classmethod
    def parse(cls, value):
        value = fields(value, {"story_id", "child", "story_request"})
        story_id = text(value["story_id"], 80)
        child = fields(value["child"], {"first_name", "age", "interests", "favorite_character", "reading_level"})
        name = text(child["first_name"], 45)
        if not re.fullmatch(r"[^\W\d_]+(?:[ \u200c’-][^\W\d_]+)*", name):
            raise ContractError("Use a first name without digits or other identifying details.")
        settings = fields(
            value["story_request"],
            {"theme", "moral", "setting", "target_word_count", "must_include", "avoid"},
        )
        return cls(
            story_id,
            {
                "first_name": name,
                "age": integer(child["age"], 1, 17),
                "interests": text_list(child["interests"]),
                "favorite_character": text(child["favorite_character"], 250),
                "reading_level": text(child["reading_level"], 150),
            },
            {
                "theme": text(settings["theme"], 800),
                "moral": text(settings["moral"], 800),
                "setting": text(settings["setting"], 800),
                "target_word_count": integer(settings["target_word_count"], 1, 5000),
                "must_include": text_list(settings["must_include"]),
                "avoid": text_list(settings["avoid"]),
            },
        )

    @property
    def word_range(self):
        target = self.story_request["target_word_count"]
        # A ten-percent margin rounded to the nearest 25 for normal story lengths.
        tolerance = 25 * round(target / 250) if target >= 200 else max(1, round(target / 10))
        return [max(1, target - tolerance), target + tolerance]

    @property
    def age_range(self):
        age = self.child["age"]
        return f"{max(1, age - 1)}-{min(17, age + 1)}"

    def to_prompt(self):
        target = self.story_request["target_word_count"]
        paragraph_size = 30 if self.child["age"] <= 6 else 45
        return {
            "child": self.child,
            "story_request": self.story_request,
            "accepted_word_range": self.word_range,
            "suggested_paragraphs": max(1, round(target / paragraph_size)),
            "suggested_words_per_paragraph": min(target, paragraph_size),
        }


def model_json(message):
    if not isinstance(message, str):
        raise ContractError("The model response is not text.")
    message = message.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?\s*```", message, flags=re.I | re.S)
    if fence:
        message = fence.group(1)
    try:
        return json.loads(message)
    except (ValueError, RecursionError) as exc:
        raise ContractError("The model response is not a JSON object.") from exc


def parse_story(message):
    value = fields(model_json(message), STORY_FIELDS)
    limits = {"title": 250, "story": 100_000, "moral": 1500}
    story = {key: text(value[key], limit) for key, limit in limits.items()}
    if not all(LANGUAGE.search(part) for part in story.values()):
        raise ContractError("Expected Persian text in the title, story, and moral.")
    return story


def parse_review(message):
    value = fields(model_json(message), {"decision", "safe", "score", "feedback"})
    decision = value["decision"]
    safe = value["safe"]
    if decision not in ("approve", "revise", "reject_request") or type(safe) is not bool:
        raise ContractError("Expected a valid editor decision and boolean safety flag.")
    if (decision == "approve" and not safe) or (decision == "reject_request" and safe):
        raise ContractError("The editor decision contradicts its safety flag.")
    feedback = text_list(value["feedback"])
    if not feedback:
        raise ContractError("The editor must provide specific feedback.")
    return {"decision": decision, "safe": safe, "score": integer(value["score"], 0, 100), "feedback": feedback}


def count_words(story):
    return len(WORD.findall(story))
