"""Lab 1: NormalObjects Creative Complaint Handler.

Run this file after installing requirements and adding OPENAI_API_KEY to .env:

    python normalobjects_langchain.py
"""

from __future__ import annotations

import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from langchain.agents import AgentExecutor, create_openai_tools_agent
except ImportError:
    from langchain_classic.agents import AgentExecutor, create_openai_tools_agent


@tool
def consult_demogorgon(complaint: str) -> str:
    """Ask a demogorgon for a chaotic, humorous opinion about a complaint."""
    responses = [
        (
            "The demogorgon squints at the complaint, taps one claw on a clipboard, "
            "and growls: 'People are only snacks on alternate Tuesdays or when they "
            "smell like panic and cafeteria pizza.'"
        ),
        (
            "The demogorgon says the policy is simple: 'If the lights flicker three "
            "times, chase dramatically. If they flicker once, pose in the hallway.'"
        ),
        (
            "After a long hiss, the demogorgon admits there is no plan. It follows "
            "vibes, humidity, and whatever Becma wrote on the fridge in red marker."
        ),
    ]
    return random.choice(responses)


@tool
def check_hawkins_records(query: str) -> str:
    """Search hardcoded Hawkins records for portal, monster, psychic, or electricity clues."""
    records = {
        "portal": {
            "keywords": ["portal", "gate", "opens", "schedule", "rift", "door"],
            "entry": (
                "Hawkins Records: Portals open irregularly near emotional spikes, "
                "bad weather, suspicious laboratories, and poorly labeled wall maps."
            ),
        },
        "monsters": {
            "keywords": ["demogorgon", "monster", "creature", "beast", "eat", "bite"],
            "entry": (
                "Hawkins Records: Monster behavior varies by hunger, hive mood, "
                "and whether anyone made direct eye contact with the wrong shadow."
            ),
        },
        "psychics": {
            "keywords": ["psychic", "psychics", "vision", "see", "mind", "powers"],
            "entry": (
                "Hawkins Records: Psychic sensitivity depends on training, stress, "
                "signal noise, and how loudly the universe is whispering that day."
            ),
        },
        "electricity": {
            "keywords": ["electricity", "power", "lights", "wires", "power lines", "react"],
            "entry": (
                "Hawkins Records: Electrical systems react to interdimensional pressure "
                "like a soda can in a backpack: unpredictably and with consequences."
            ),
        },
    }

    lowered_query = query.lower()
    for category, record in records.items():
        keywords = [category, *record["keywords"]]
        if any(keyword.lower() in lowered_query for keyword in keywords):
            return record["entry"]

    return (
        "Hawkins Records: No matching file found. The clerk recommends checking "
        "behind the vending machine, where half the weird paperwork ends up."
    )


@tool
def cast_interdimensional_spell(problem: str, creativity_level: str = "medium") -> str:
    """Create one or more playful spells for a fictional interdimensional problem."""
    level_map = {"low": 1, "medium": 2, "high": 3}
    normalized_level = creativity_level.lower().strip()
    spell_count = level_map.get(normalized_level, level_map["medium"])
    spells = [
        "Sock Compass Charm: points every missing sock toward the nearest portal leak.",
        "Static Banishment Jingle: hum twice to calm jumpy lights and dramatic wiring.",
        "Eggo Ward of Reasonable Boundaries: keeps monsters outside the breakfast zone.",
        "Mirror Fog Translation: reveals whether a shadow is a threat or just bad decor.",
        "Becma's Receipt of Cosmic Complaint: forces the Upside Down to issue a case number.",
        "Lantern Loop Hex: makes spooky hallways repeat until everyone finds the exit.",
    ]
    selected_spells = random.sample(spells, k=spell_count)
    return f"Creativity level: {normalized_level or 'medium'}. Selected spells: " + " ".join(
        selected_spells
    )


@tool
def gather_party_wisdom(question: str) -> str:
    """Gather advice from Mike, Dustin, Lucas, and Will about a strange question."""
    party_wisdom = {
        "Mike": {
            "keywords": ["plan", "friend", "party", "why"],
            "response": "Mike says: 'Start with loyalty, then draw a map, then argue about the map.'",
        },
        "Dustin": {
            "keywords": ["monster", "creature", "demogorgon", "electricity", "science"],
            "response": "Dustin says: 'This is obviously a pattern. Weird, dangerous, but a pattern.'",
        },
        "Lucas": {
            "keywords": ["schedule", "portal", "risk", "safe", "power lines"],
            "response": "Lucas says: 'Assume it is a trap until proven otherwise. Bring backups.'",
        },
        "Will": {
            "keywords": ["upside down", "downside up", "psychic", "see", "vision"],
            "response": "Will says: 'Sometimes the place notices you before you notice it.'",
        },
    }

    lowered_question = question.lower()
    matches = [
        wisdom["response"]
        for wisdom in party_wisdom.values()
        if any(keyword in lowered_question for keyword in wisdom["keywords"])
    ]

    if matches:
        return " ".join(matches)

    return (
        "The party huddles, exchanges deeply concerned looks, and decides the safest "
        "answer is: snacks first, theory second, running shoes always."
    )


tools = [
    consult_demogorgon,
    check_hawkins_records,
    cast_interdimensional_spell,
    gather_party_wisdom,
]


PROJECT_DIR = Path(__file__).resolve().parent
ENV_PATH = PROJECT_DIR / ".env"
PLACEHOLDER_API_KEY = "your_api_key_here"


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def load_project_env() -> None:
    """Load this lab's .env file even when VS Code runs from the parent folder."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)


def has_valid_api_key() -> bool:
    """Return True only when OPENAI_API_KEY is present and not the example placeholder."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return bool(api_key and api_key != PLACEHOLDER_API_KEY)


class ToolUsageTracker(BaseCallbackHandler):
    """Track tool calls made during an AgentExecutor run."""

    def __init__(self) -> None:
        self.total_tool_calls = 0
        self.tool_counts: Counter[str] = Counter()
        self.tool_sequence: list[str] = []

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        tool_name = (serialized or {}).get("name") or kwargs.get("name") or "unknown_tool"
        self.total_tool_calls += 1
        self.tool_counts[tool_name] += 1
        self.tool_sequence.append(tool_name)

    @property
    def most_frequently_used_tool(self) -> str:
        if not self.tool_counts:
            return "No tools were used."
        tool_name, count = self.tool_counts.most_common(1)[0]
        return f"{tool_name} ({count} call{'s' if count != 1 else ''})"

    def summary(self) -> dict[str, Any]:
        return {
            "total_tool_calls": self.total_tool_calls,
            "calls_per_tool": dict(self.tool_counts),
            "most_frequently_used_tool": self.most_frequently_used_tool,
            "tool_execution_sequence": list(self.tool_sequence)
            if self.tool_sequence
            else ["No tools were used."],
        }


def build_agent() -> AgentExecutor:
    """Build Becma's Chaos Mode using the classic AgentExecutor architecture."""
    load_project_env()
    if not has_valid_api_key():
        raise ValueError(
            f"OPENAI_API_KEY is missing or still set to {PLACEHOLDER_API_KEY!r}. "
            f"Edit {ENV_PATH} and replace it with your real API key."
        )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are Becma's Chaos Mode, a creative complaint handler for the "
                    "Normal Objects / Upside Down universe. Treat every complaint as "
                    "fictional, strange, and worthy of theatrical customer service. "
                    "Use the available tools autonomously when they help. Combine "
                    "records, monster commentary, spells, and party wisdom into a "
                    "clear, entertaining final response. Do not claim real-world facts "
                    "about actual emergencies."
                ),
            ),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=6)


def handle_complaint(
    complaint: str,
    agent_executor: AgentExecutor | None = None,
) -> dict[str, Any]:
    """Send one complaint through the agent and return the response plus tool stats."""
    executor = agent_executor or build_agent()
    tracker = ToolUsageTracker()
    result = executor.invoke({"input": complaint}, config={"callbacks": [tracker]})

    return {
        "complaint": complaint,
        "response": result.get("output", result),
        "tool_usage": tracker.summary(),
    }


SAMPLE_COMPLAINTS = [
    "Why do demogorgons sometimes eat people and sometimes don't?",
    "The portal opens on different days. Is there a schedule?",
    "Why can some psychics see the Downside Up and others can't?",
    "Why do creatures and power lines react so strangely together?",
]


def main() -> None:
    """Run the first two sample complaints by default."""
    load_project_env()

    if not has_valid_api_key():
        print(
            f"OPENAI_API_KEY is missing or still set to {PLACEHOLDER_API_KEY!r}.\n"
            f"Edit this file and add your real key: {ENV_PATH}"
        )
        return

    agent_executor = build_agent()
    for index, complaint in enumerate(SAMPLE_COMPLAINTS[:2], start=1):
        print(f"\n=== Complaint {index} ===")
        print(complaint)
        handled = handle_complaint(complaint, agent_executor=agent_executor)
        print("\nBecma's Chaos Mode Response:")
        print(handled["response"])
        print("\nTool Usage:")
        for key, value in handled["tool_usage"].items():
            print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
