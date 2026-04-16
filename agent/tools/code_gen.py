"""
agent/tools/code_gen.py — Generate code with Ollama and save to output/.

Uses a focused system prompt to get clean, runnable code only —
no markdown explanations, no preamble, just the code itself.
"""

import logging
from pathlib import Path
from typing import Optional

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from agent.llm.ollama_client import OllamaClient
from agent.tools.file_ops import ToolResult, create_file

logger = logging.getLogger(__name__)

# Language → default file extension mapping
LANG_EXTENSIONS: dict[str, str] = {
    "python":     ".py",
    "javascript": ".js",
    "typescript": ".ts",
    "java":       ".java",
    "c":          ".c",
    "cpp":        ".cpp",
    "c++":        ".cpp",
    "go":         ".go",
    "rust":       ".rs",
    "bash":       ".sh",
    "shell":      ".sh",
    "html":       ".html",
    "css":        ".css",
    "sql":        ".sql",
    "markdown":   ".md",
}

CODE_SYSTEM_PROMPT = """You are an expert code generator.

Rules:
- Return ONLY the raw code — no markdown fences, no explanations, no comments unless asked.
- The code must be complete, correct, and immediately runnable.
- Use best practices for the requested language.
- If a filename is not provided, choose a sensible one based on the task.
"""


def generate_and_save(
    description: str,
    filename: Optional[str] = None,
    language: Optional[str] = None,
    client: Optional[OllamaClient] = None,
) -> ToolResult:
    """
    Generate code for the given description and save it to output/.

    Args:
        description: What the code should do (from intent entities).
        filename:    Target filename. Auto-generated if not provided.
        language:    Programming language. Inferred from filename or defaults to Python.
        client:      OllamaClient instance (creates one if not provided).

    Returns:
        ToolResult with generated code as .output and saved .filepath.
    """
    client = client or OllamaClient()

    # ── Infer language and extension ──────────────────────────────────────────
    language, extension = _resolve_language_and_ext(filename, language)

    # ── Auto-generate filename if not provided ────────────────────────────────
    if not filename:
        slug = _description_to_slug(description)
        filename = f"{slug}{extension}"

    # Ensure correct extension
    if not filename.endswith(extension):
        filename = Path(filename).stem + extension

    # ── Build prompt ──────────────────────────────────────────────────────────
    prompt = (
        f"Write {language} code for the following task:\n\n"
        f"{description}\n\n"
        f"Return only the code. No explanation."
    )

    # ── Call LLM ──────────────────────────────────────────────────────────────
    try:
        code = client.complete(prompt, system=CODE_SYSTEM_PROMPT, temperature=0.2)
    except RuntimeError as e:
        return ToolResult(success=False, message=str(e))

    if not code.strip():
        return ToolResult(
            success=False,
            message="LLM returned empty code. Try rephrasing your request.",
        )

    # Strip accidental markdown fences (model sometimes ignores instructions)
    code = _strip_fences(code)

    # ── Save to output/ ───────────────────────────────────────────────────────
    result = create_file(filename, code)
    if result.success:
        result.message = (
            f"Code generated and saved to output/{filename}."
        )
        result.output = code

    return result


# ── Helpers ────────────────────────────────────────────────────────────────────

def _resolve_language_and_ext(
    filename: Optional[str], language: Optional[str]
) -> tuple[str, str]:
    """Figure out language and file extension from available hints."""

    # Try to get extension from filename
    if filename:
        ext = Path(filename).suffix.lower()
        for lang, lang_ext in LANG_EXTENSIONS.items():
            if lang_ext == ext:
                return lang, ext

    # Try from explicit language
    if language:
        lang_lower = language.lower()
        ext = LANG_EXTENSIONS.get(lang_lower, ".py")
        return lang_lower, ext

    # Default to Python
    return "python", ".py"


def _description_to_slug(description: str) -> str:
    """Turn a description into a snake_case filename slug (max 30 chars)."""
    import re
    words = re.sub(r"[^a-z0-9\s]", "", description.lower()).split()
    slug = "_".join(words[:4])  # take first 4 words
    return slug[:30] or "generated_code"


def _strip_fences(code: str) -> str:
    """Remove markdown code fences if the model included them anyway."""
    import re
    code = re.sub(r"^```[a-zA-Z]*\n?", "", code.strip())
    code = re.sub(r"\n?```$", "", code)
    return code.strip()
