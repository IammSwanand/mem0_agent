"""
agent/tools/summarizer.py — Summarize text using the local Ollama LLM.

Supports:
- Summarizing text provided inline in the voice command
- Optionally saving the summary to a file in output/
"""

import logging
from pathlib import Path
from typing import Optional

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from agent.llm.ollama_client import OllamaClient
from agent.tools.file_ops import ToolResult, create_file

logger = logging.getLogger(__name__)

SUMMARIZE_SYSTEM_PROMPT = """You are a concise summarization assistant.

Rules:
- Summarize the provided text clearly and concisely.
- Preserve all key points and important details.
- Use plain language. Avoid jargon unless it was in the original text.
- Format as short paragraphs — no bullet points unless the original used them.
- Do not add opinions or information not present in the original text.
"""


# Keywords that indicate the "content" is just the raw voice command, not text to summarize
_COMMAND_KEYWORDS = [
    "summarize this", "summarize and save", "summarize it",
    "save it to", "save to", "create a file",
]


def _is_likely_command(text: str) -> bool:
    """
    Detect if the given text is just a voice command rather than actual
    content to summarize. Returns True if the text is too short or matches
    common command patterns.
    """
    stripped = text.strip().lower()

    # Too short to be meaningful content (likely just the command itself)
    if len(stripped.split()) < 8:
        return True

    # Check if the text is dominated by command keywords
    for keyword in _COMMAND_KEYWORDS:
        if stripped.startswith(keyword):
            return True

    return False


def summarize(
    content: str,
    save_to: Optional[str] = None,
    client: Optional[OllamaClient] = None,
) -> ToolResult:
    """
    Summarize the given text using the local LLM.

    Args:
        content:  Text to summarize.
        save_to:  Optional filename to save the summary inside output/.
        client:   OllamaClient instance (creates one if not provided).

    Returns:
        ToolResult with .output = summary text, and optionally .filepath if saved.
    """
    client = client or OllamaClient()

    if not content or not content.strip():
        return ToolResult(
            success=False,
            message=(
                "No content provided to summarize. "
                "Please say something like: 'Summarize this: [your text here]'"
            ),
        )

    # ── Detect if the user forgot to provide actual text ──────────────────────
    if _is_likely_command(content):
        return ToolResult(
            success=False,
            message=(
                "It looks like you asked to summarize, but didn't include the text. "
                "Please try again with the text to summarize, for example:\n"
                "'Summarize this and save to summary.txt: Python is a high-level "
                "programming language used for web development, data science, and AI.'"
            ),
        )

    prompt = f"Summarize the following text:\n\n{content.strip()}"

    try:
        summary = client.complete(prompt, system=SUMMARIZE_SYSTEM_PROMPT, temperature=0.3)
    except RuntimeError as e:
        return ToolResult(success=False, message=str(e))

    if not summary.strip():
        return ToolResult(
            success=False,
            message="LLM returned an empty summary. Try again.",
        )

    # ── Optionally save to file (compound command support) ────────────────────
    if save_to:
        file_result = create_file(save_to, summary)
        if file_result.success:
            return ToolResult(
                success=True,
                message=f"Text summarized and saved to output/{save_to}.",
                output=summary,
                filepath=file_result.filepath,
            )
        else:
            # Summary succeeded but save failed — still return summary
            return ToolResult(
                success=True,
                message=f"Text summarized. Note: could not save file — {file_result.message}",
                output=summary,
            )

    return ToolResult(
        success=True,
        message="Text summarized successfully.",
        output=summary,
    )
