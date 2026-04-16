"""
agent/intent/classifier.py — Intent classification using a local Ollama LLM.

Takes transcribed text and returns a structured IntentResult containing:
- Primary intent (and optional secondary for compound commands)
- Extracted entities (filename, language, content, etc.)
- Raw LLM response for debugging

Supported intents:
    create_file   → "Create a file called notes.txt"
    write_code    → "Write a Python retry function"
    summarize     → "Summarize this text: ..."
    general_chat  → "What's the weather like?" / anything else

Bonus — compound commands:
    "Summarize this text and save it to summary.txt"
    → intents: ["summarize", "create_file"]
"""

import logging
import json
from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from config import INTENTS, FALLBACK_INTENT, MAX_HISTORY
from agent.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class IntentResult:
    """Structured output of intent classification."""
    intents: list[str]                    # e.g. ["write_code"] or ["summarize", "create_file"]
    entities: dict         = field(default_factory=dict)  # extracted params
    raw_response: str      = ""           # full LLM output (for debugging)
    success: bool          = True
    warning: Optional[str] = None

    @property
    def primary_intent(self) -> str:
        """First (most important) detected intent."""
        return self.intents[0] if self.intents else FALLBACK_INTENT

    @property
    def is_compound(self) -> bool:
        """True if more than one intent was detected."""
        return len(self.intents) > 1


# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = f"""You are an intent classification engine for a voice-controlled AI agent.

Your job: analyze the user's transcribed speech and return a JSON object — nothing else.

SUPPORTED INTENTS:
- create_file   : user wants to create a file or folder
- move_file     : user wants to move or rename a file or folder
- write_code    : user wants code generated and saved to a file
- summarize     : user wants text summarized
- general_chat  : anything else (greetings, questions, conversation)

ENTITIES to extract (include only what's mentioned):
- filename      : the target file name (e.g. "retry.py", "notes.txt")
- language      : programming language (e.g. "python", "javascript")
- description   : what the code/file should contain
- content       : text to summarize (if provided inline)
- folder        : folder name (if user says "create a folder")
- source        : source file/folder path for move/rename operations
- destination   : destination file/folder path for move/rename operations

COMPOUND COMMANDS: If the user wants multiple actions (e.g. "summarize and save"),
list ALL intents in order.

RESPONSE FORMAT — return ONLY this JSON, no explanation, no markdown:
{{
  "intents": ["<intent1>", "<intent2_if_compound>"],
  "entities": {{
    "filename": "<name or null>",
    "language": "<lang or null>",
    "description": "<description or null>",
    "content": "<content or null>",
    "folder": "<folder or null>",
    "source": "<source or null>",
    "destination": "<destination or null>"
  }}
}}

EXAMPLES:

Input: "Create a Python file with a retry function"
Output: {{"intents": ["write_code"], "entities": {{"filename": "retry.py", "language": "python", "description": "a retry function"}}}}

Input: "Make a new file called notes.txt"
Output: {{"intents": ["create_file"], "entities": {{"filename": "notes.txt"}}}}

Input: "Summarize this and save it to summary.txt: Python is a high-level language..."
Output: {{"intents": ["summarize", "create_file"], "entities": {{"filename": "summary.txt", "content": "Python is a high-level language..."}}}}

Input: "Hey, how are you?"
Output: {{"intents": ["general_chat"], "entities": {{}}}}

Input: "Create a folder called projects"
Output: {{"intents": ["create_file"], "entities": {{"folder": "projects"}}}}

Input: "Move the quicksort.py file into the python folder"
Output: {{"intents": ["move_file"], "entities": {{"source": "quicksort.py", "destination": "python/quicksort.py"}}}}

Input: "Rename notes.txt to meeting_notes.txt"
Output: {{"intents": ["move_file"], "entities": {{"source": "notes.txt", "destination": "meeting_notes.txt"}}}}
"""


# ── Classifier ─────────────────────────────────────────────────────────────────

class IntentClassifier:
    """
    Classifies user intent from transcribed speech using a local Ollama LLM.

    Supports:
    - Single intent detection
    - Compound command detection (bonus)
    - Session memory / conversation history (bonus)
    - Graceful fallback on parse errors
    """

    def __init__(self, client: Optional[OllamaClient] = None):
        self.client = client or OllamaClient()

    def classify(
        self,
        text: str,
        history: Optional[list[dict]] = None,
    ) -> IntentResult:
        """
        Classify the intent of transcribed speech.

        Args:
            text:    Transcribed text from STT.
            history: Optional conversation history for context (session memory).

        Returns:
            IntentResult with .primary_intent, .entities, .is_compound
        """
        if not text or not text.strip():
            return IntentResult(
                intents=[FALLBACK_INTENT],
                success=False,
                warning="Empty transcription — cannot classify intent.",
            )

        # Check Ollama is running
        if not self.client.is_available():
            return IntentResult(
                intents=[FALLBACK_INTENT],
                success=False,
                warning=(
                    "Ollama server not reachable. "
                    "Run `ollama serve` and make sure the model is pulled."
                ),
            )

        try:
            raw, parsed = self._run_classification(text, history or [])
            return self._build_result(parsed, raw)
        except Exception as e:
            logger.error(f"Intent classification failed: {e}", exc_info=True)
            return IntentResult(
                intents=[FALLBACK_INTENT],
                raw_response=str(e),
                success=False,
                warning=f"Classification error: {str(e)}",
            )

    # ── Internal ───────────────────────────────────────────────────────────────

    def _run_classification(
        self, text: str, history: list[dict]
    ) -> tuple[str, Optional[dict]]:
        """Build prompt with optional history and call Ollama."""

        # Build context string from recent history (session memory bonus)
        context = ""
        if history:
            recent = history[-MAX_HISTORY:]
            context_lines = []
            for turn in recent:
                role = "User" if turn["role"] == "user" else "Agent"
                context_lines.append(f"{role}: {turn['content']}")
            context = (
                "\n\nRECENT CONVERSATION CONTEXT (for reference only):\n"
                + "\n".join(context_lines)
            )

        prompt = f"Transcribed speech to classify:{context}\n\nUser said: \"{text}\""

        raw = self.client.complete(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            temperature=0.1,   # low temp = deterministic JSON
        )
        parsed = self.client._parse_json(raw)
        return raw, parsed

    def _build_result(self, parsed: Optional[dict], raw: str) -> IntentResult:
        """Validate parsed JSON and build an IntentResult."""

        # ── Parse failure → fallback ──────────────────────────────────────────
        if parsed is None:
            logger.warning("LLM returned non-JSON response, falling back to general_chat")
            return IntentResult(
                intents=[FALLBACK_INTENT],
                raw_response=raw,
                success=False,
                warning="LLM did not return valid JSON. Falling back to general_chat.",
            )

        # ── Extract and validate intents ──────────────────────────────────────
        raw_intents = parsed.get("intents", [])

        # Normalize to list
        if isinstance(raw_intents, str):
            raw_intents = [raw_intents]

        # Filter to only known intents
        valid_intents = [i for i in raw_intents if i in INTENTS]

        if not valid_intents:
            logger.warning(f"Unknown intents returned: {raw_intents}, falling back")
            valid_intents = [FALLBACK_INTENT]

        # ── Extract entities ──────────────────────────────────────────────────
        entities: dict = parsed.get("entities", {})

        # Clean None values and empty strings
        entities = {
            k: v for k, v in entities.items()
            if v is not None and v != "" and v != "null"
        }

        return IntentResult(
            intents=valid_intents,
            entities=entities,
            raw_response=raw,
            success=True,
        )

    def __repr__(self) -> str:
        return f"IntentClassifier(model={self.client.model!r})"
