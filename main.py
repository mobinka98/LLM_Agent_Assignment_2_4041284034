"""Generate a Persian children's story with AutoGen AgentChat and AvalAI."""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from openai import APIConnectionError, APIStatusError

from avalai_client import AvalAIClient
from contracts import ContractError, Request
from story_trace import Trace
from workflow import StoryRejected, generate_story


DEFAULT_BASE_URL = "https://api.avalai.ir/v1"
DEFAULT_MODEL = "gpt-4o-mini"


def create_client():
    key = os.getenv("AVALAI_API_KEY", "").strip()
    if not key:
        raise ContractError("Set the AVALAI_API_KEY environment variable before running.")
    base_url = os.getenv("AVALAI_BASE_URL", DEFAULT_BASE_URL).strip()
    model = os.getenv("AVALAI_MODEL", DEFAULT_MODEL).strip()
    parts = urlsplit(base_url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
        raise ContractError("AVALAI_BASE_URL must be an HTTPS API base URL without embedded credentials.")
    if not model:
        raise ContractError("AVALAI_MODEL must be a nonempty model name.")
    json_mode = model == DEFAULT_MODEL
    return AvalAIClient(
        model=model,
        api_key=key,
        base_url=base_url.rstrip("/"),
        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": json_mode,
            "structured_output": False,
            "family": "unknown",
        },
        timeout=90.0,
        max_retries=0,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
    )


def read_request(path):
    if path.stat().st_size > 128_000:
        raise ContractError("The input JSON exceeds 128 KB.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ContractError("Provide a valid UTF-8 JSON input object.") from exc
    return Request.parse(raw)


def write_result(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def run(args, client_factory):
    if args.input.resolve() == args.output.resolve():
        raise ContractError("The input and output paths must differ.")
    if args.debug and args.debug.resolve() in {args.input.resolve(), args.output.resolve()}:
        raise ContractError("The debug log must have its own path.")
    request = read_request(args.input)
    trace = Trace(args.debug)
    client = client_factory()
    try:
        trace.write("started", story_id=request.story_id)
        result = await generate_story(request, client, trace)
        write_result(args.output, result)
    finally:
        await client.close()


def main(argv=None, *, client_factory=create_client, service_name="AvalAI"):
    parser = argparse.ArgumentParser(
        description=f"Generate a Persian children's story with AutoGen AgentChat and {service_name}."
    )
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 request JSON")
    parser.add_argument("--output", type=Path, required=True, help="destination for the story JSON")
    parser.add_argument("--debug", type=Path, metavar="JSONL", help="write explicit agent interactions to this log")
    args = parser.parse_args(argv)
    try:
        asyncio.run(run(args, client_factory))
    except (ContractError, StoryRejected) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except APIStatusError as exc:
        print(f"{service_name} returned HTTP {exc.status_code}. Check the service and model settings.", file=sys.stderr)
        return 1
    except APIConnectionError:
        print(f"Could not reach {service_name}. Check the service connection.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"File operation failed: {exc.strerror or type(exc).__name__}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
