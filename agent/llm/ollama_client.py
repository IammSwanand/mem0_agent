"""
agent/llm/ollama_client.py — Thin wrapper around the Ollama REST API.

Handles:
- Single-turn completion (for intent classification)
- Multi-turn chat with history (for general chat + memory)
- JSON-mode responses (structured intent output)
- Error handling and timeout

Setup:
    1. Install Ollama: https://ollama.com/download
    2. Pull model:    ollama pull llama3
    3. Start server:  ollama serve   (auto-starts on most installs)
"""

import json
import logging
import re
from typing import Optional

import requests

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Wrapper around Ollama's /api/chat endpoint.

    Usage:
        client = OllamaClient()

        # Single prompt
        response = client.complete("Say hello in one word.")

        # JSON-mode (returns parsed dict)
        data = client.complete_json("Return {\"key\": \"value\"}")

        # Multi-turn chat
        history = []
        reply, history = client.chat("Hello!", history)
        reply, history = client.chat("How are you?", history)
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: int = OLLAMA_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._chat_url = f"{self.base_url}/api/chat"

    # ── Public API ─────────────────────────────────────────────────────────────

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """
        Single-turn text completion.

        Args:
            prompt:      User message.
            system:      Optional system prompt.
            temperature: Lower = more deterministic (good for intent parsing).

        Returns:
            Model response as a plain string.
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        return self._call(messages, temperature)

    def complete_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Optional[dict]:
        """
        Single-turn completion that parses and returns a JSON dict.

        Returns None if the model response cannot be parsed as JSON.
        """
        raw = self.complete(prompt, system=system, temperature=temperature)
        return self._parse_json(raw)

    def chat(
        self,
        user_message: str,
        history: list[dict],
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> tuple[str, list[dict]]:
        """
        Multi-turn chat with conversation history.

        Args:
            user_message: Latest user input.
            history:      List of {"role": "user"/"assistant", "content": "..."} dicts.
            system:       Optional system prompt (injected once at the start).
            temperature:  Higher = more creative for general chat.

        Returns:
            (assistant_reply, updated_history)
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        reply = self._call(messages, temperature)

        # Update history
        updated_history = history + [
            {"role": "user",      "content": user_message},
            {"role": "assistant", "content": reply},
        ]

        return reply, updated_history

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except requests.exceptions.ConnectionError:
            return False

    # ── Internal ───────────────────────────────────────────────────────────────

    def _call(self, messages: list[dict], temperature: float) -> str:
        """POST to Ollama /api/chat and return the assistant content string."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        try:
            resp = requests.post(
                self._chat_url,
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Make sure it's running: `ollama serve`"
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Ollama request timed out after {self.timeout}s. "
                "Try a smaller model or increase OLLAMA_TIMEOUT in config.py."
            )
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Ollama API error: {e}")

    def _parse_json(self, raw: str) -> Optional[dict]:
        """
        Extract and parse the first JSON object from a model response.

        Handles cases where the model wraps JSON in markdown code fences.
        """
        # Strip markdown code fences if present
        clean = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()

        # Try direct parse first
        try:
            return json.loads(clean)
        except json.JSONDecodeError:
            pass

        # Try to find first {...} block in the response
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        logger.warning(f"Could not parse JSON from model response:\n{raw}")
        return None

    def __repr__(self) -> str:
        return f"OllamaClient(model={self.model!r}, url={self.base_url!r})"
