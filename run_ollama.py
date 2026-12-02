"""Run the same three-agent workflow through the local Ollama API."""

import os

from autogen_ext.models.openai import OpenAIChatCompletionClient

from main import main


def create_ollama_client():
    return OpenAIChatCompletionClient(
        model=os.environ.get("HW2_OLLAMA_MODEL", "qwen3:8b"),
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": True,
            "structured_output": False,
            "family": "unknown",
        },
        response_format={"type": "json_object"},
        reasoning_effort="none",
        max_tokens=2600,
        temperature=0.45,
        timeout=420.0,
        max_retries=0,
    )


if __name__ == "__main__":
    raise SystemExit(main(client_factory=create_ollama_client, service_name="Ollama"))
