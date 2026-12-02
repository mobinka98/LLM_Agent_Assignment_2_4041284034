from pathlib import Path

from autogen_agentchat.agents import AssistantAgent


def create_storyteller(client):
    prompt = Path(__file__).resolve().parents[1] / "prompts" / "storyteller.txt"
    return AssistantAgent(
        name="Storyteller", model_client=client, system_message=prompt.read_text(encoding="utf-8")
    )
