"""
agent/memory.py — Session memory for conversation history and action log.

Maintains:
- Conversation history (for LLM multi-turn context)
- Action history (for UI sidebar — what the agent has done this session)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config import MAX_HISTORY


@dataclass
class ActionRecord:
    """A single entry in the session action log."""
    timestamp: str
    transcription: str
    intent: str
    action: str
    success: bool
    output_preview: Optional[str] = None   # first 100 chars of output


class SessionMemory:
    """
    Manages two things:
    1. LLM conversation history  (list of {role, content} dicts)
    2. Action log                (list of ActionRecord for UI display)
    """

    def __init__(self):
        self._history: list[dict] = []      # LLM chat turns
        self._actions: list[ActionRecord] = []  # UI action log

    # ── LLM History ───────────────────────────────────────────────────────────

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        """Append a user/assistant turn to conversation history."""
        self._history.append({"role": "user",      "content": user_text})
        self._history.append({"role": "assistant",  "content": assistant_text})

        # Keep only the last MAX_HISTORY turns (trim oldest)
        max_messages = MAX_HISTORY * 2  # each turn = 2 messages
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

    def get_history(self) -> list[dict]:
        """Return current LLM conversation history."""
        return list(self._history)

    def clear_history(self) -> None:
        self._history = []

    # ── Action Log ────────────────────────────────────────────────────────────

    def log_action(
        self,
        transcription: str,
        intent: str,
        action: str,
        success: bool,
        output: Optional[str] = None,
    ) -> None:
        """Record an agent action for display in the UI sidebar."""
        preview = None
        if output:
            preview = output[:100] + ("..." if len(output) > 100 else "")

        self._actions.append(ActionRecord(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            transcription=transcription[:80],
            intent=intent,
            action=action,
            success=success,
            output_preview=preview,
        ))

    def get_actions(self) -> list[ActionRecord]:
        """Return all recorded actions (newest last)."""
        return list(self._actions)

    def clear_actions(self) -> None:
        self._actions = []

    def clear_all(self) -> None:
        self.clear_history()
        self.clear_actions()

    @property
    def turn_count(self) -> int:
        return len(self._history) // 2

    @property
    def action_count(self) -> int:
        return len(self._actions)
