from pathlib import Path

from autogen_agentchat.agents import AssistantAgent


def create_author(client):
    prompt = Path(__file__).resolve().parents[1] / "prompts" / "author.txt"
    return AssistantAgent(
        name="Author", model_client=client, system_message=prompt.read_text(encoding="utf-8")
    )
