from pathlib import Path

from autogen_agentchat.agents import AssistantAgent


def create_editor(client):
    prompt = Path(__file__).resolve().parents[1] / "prompts" / "editor.txt"
    return AssistantAgent(
        name="Editor", model_client=client, system_message=prompt.read_text(encoding="utf-8")
    )
