"""
agent/executor.py — Routes detected intents to the correct tool functions.

This is the brain that connects:
    IntentResult  →  Tool  →  ToolResult

Supports:
- Single intent execution
- Compound commands (multiple intents in one request) [bonus]
- Human-in-the-loop confirmation for file operations [bonus]
- General chat via Ollama
"""

import logging
from typing import Optional, Callable

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from agent.llm.ollama_client import OllamaClient
from agent.intent.classifier import IntentResult
from agent.tools.file_ops import ToolResult, create_file, create_folder, move_file
from agent.tools.code_gen import generate_and_save
from agent.tools.summarizer import summarize
from agent.memory import SessionMemory

logger = logging.getLogger(__name__)

# Intents that write to disk — require human-in-the-loop confirmation
FILE_WRITING_INTENTS = {"create_file", "write_code", "move_file"}

CHAT_SYSTEM_PROMPT = """You are a helpful, concise voice-controlled AI assistant.
Answer the user's question clearly and briefly. Avoid unnecessary preamble."""


class Executor:
    """
    Dispatches IntentResults to the appropriate tool and returns a ToolResult.

    Usage:
        executor = Executor()
        tool_result = executor.run(intent_result, transcription)
    """

    def __init__(
        self,
        client: Optional[OllamaClient] = None,
        memory: Optional[SessionMemory] = None,
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ):
        """
        Args:
            client:           Shared OllamaClient instance.
            memory:           SessionMemory for history tracking.
            confirm_callback: Optional function(message) -> bool for human-in-the-loop.
                              If None, file operations proceed without confirmation.
                              In Streamlit, this triggers a UI confirmation dialog.
        """
        self.client = client or OllamaClient()
        self.memory = memory or SessionMemory()
        self.confirm_callback = confirm_callback

    def run(
        self,
        intent_result: IntentResult,
        transcription: str,
    ) -> list[ToolResult]:
        """
        Execute all intents in an IntentResult (supports compound commands).

        Args:
            intent_result:  Classified intent with entities.
            transcription:  Original transcribed text (for memory + chat context).

        Returns:
            List of ToolResults (one per intent).
        """
        results: list[ToolResult] = []

        for intent in intent_result.intents:
            
            if intent == "create_file" and "summarize" in intent_result.intents:
                continue

            result = self._execute_single(intent, intent_result.entities, transcription)
            results.append(result)

            # Log to session memory
            self.memory.log_action(
                transcription=transcription,
                intent=intent,
                action=result.message,
                success=result.success,
                output=result.output,
            )

        # Update LLM conversation history (for general_chat continuity)
        if intent_result.primary_intent == "general_chat" and results:
            self.memory.add_turn(transcription, results[0].output or "")

        return results

    # ── Single intent dispatch ─────────────────────────────────────────────────

    def _execute_single(
        self,
        intent: str,
        entities: dict,
        transcription: str,
    ) -> ToolResult:
        """Route a single intent to its tool."""

        # ── Human-in-the-loop for file operations ─────────────────────────────
        if intent in FILE_WRITING_INTENTS and self.confirm_callback:
            filename = entities.get("filename", "a new file")
            confirmed = self.confirm_callback(
                f"This will create/write to output/{filename}. Proceed?"
            )
            if not confirmed:
                return ToolResult(
                    success=False,
                    message=f"Action cancelled by user.",
                )

        # ── Route to tool ──────────────────────────────────────────────────────
        if intent == "create_file":
            return self._handle_create_file(entities)

        elif intent == "move_file":
            return self._handle_move_file(entities)

        elif intent == "write_code":
            return self._handle_write_code(entities, transcription)

        elif intent == "summarize":
            return self._handle_summarize(entities, transcription)

        elif intent == "general_chat":
            return self._handle_chat(transcription)

        else:
            logger.warning(f"Unknown intent: {intent}")
            return ToolResult(
                success=False,
                message=f"Unknown intent '{intent}'. Falling back to chat.",
            )

    # ── Tool handlers ──────────────────────────────────────────────────────────

    def _handle_create_file(self, entities: dict) -> ToolResult:
        folder = entities.get("folder")
        filename = entities.get("filename")

        if folder:
            return create_folder(folder)
        elif filename:
            return create_file(filename)
        else:
            return ToolResult(
                success=False,
                message=(
                    "I couldn't determine a filename or folder name. "
                    "Please say something like: 'Create a file called notes.txt'"
                ),
            )

    def _handle_move_file(self, entities: dict) -> ToolResult:
        source = entities.get("source")
        destination = entities.get("destination")

        if not source or not destination:
            return ToolResult(
                success=False,
                message=(
                    "I couldn't determine the source or destination. "
                    "Please say something like: 'Move notes.txt into the docs folder'"
                ),
            )
        return move_file(source, destination)

    def _handle_write_code(self, entities: dict, transcription: str) -> ToolResult:
        description = (
            entities.get("description")
            or transcription  # fall back to full transcription
        )
        return generate_and_save(
            description=description,
            filename=entities.get("filename"),
            language=entities.get("language"),
            client=self.client,
        )

    def _handle_summarize(self, entities: dict, transcription: str) -> ToolResult:
        content = (
            entities.get("content")
            or transcription  # fall back to full transcription
        )
        save_to = entities.get("filename")  # compound: "summarize and save to X"
        return summarize(content=content, save_to=save_to, client=self.client)

    def _handle_chat(self, transcription: str) -> ToolResult:
        history = self.memory.get_history()
        try:
            reply, updated_history = self.client.chat(
                user_message=transcription,
                history=history,
                system=CHAT_SYSTEM_PROMPT,
                temperature=0.7,
            )
            # Sync updated history back to memory
            self.memory._history = updated_history[-12:]  # keep last 6 turns
            return ToolResult(
                success=True,
                message="General chat response generated.",
                output=reply,
            )
        except RuntimeError as e:
            return ToolResult(success=False, message=str(e))
