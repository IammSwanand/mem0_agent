"""
agent/tools/file_ops.py — Safe file and folder creation.

ALL operations are restricted to the output/ directory.
Path traversal attacks (e.g. "../../system.py") are blocked.
"""

import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import OUTPUT_DIR

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Universal result object returned by all tools."""
    success: bool
    message: str                   # human-readable summary for UI
    output: Optional[str] = None   # file content, summary text, chat reply, etc.
    filepath: Optional[str] = None # path to created file (if any)


def _safe_path(filename: str) -> Path:
    """
    Resolve filename to an absolute path inside OUTPUT_DIR.
    Raises ValueError if the resolved path escapes OUTPUT_DIR.
    """
    output_root = Path(OUTPUT_DIR).resolve()
    target = (output_root / filename).resolve()

    if not str(target).startswith(str(output_root)):
        raise ValueError(
            f"Path '{filename}' is outside the allowed output directory. "
            "File operations are restricted to the output/ folder."
        )
    return target


def create_file(
    filename: str,
    content: str = "",
) -> ToolResult:
    """
    Create a file inside output/ with optional initial content.

    Args:
        filename: Target filename (e.g. "notes.txt", "subdir/hello.py").
        content:  Initial file content (empty by default).

    Returns:
        ToolResult with success status and filepath.
    """
    try:
        target = _safe_path(filename)

        # Create parent dirs if needed
        target.parent.mkdir(parents=True, exist_ok=True)

        # Write file (overwrite if exists)
        target.write_text(content, encoding="utf-8")

        logger.info(f"Created file: {target}")
        return ToolResult(
            success=True,
            message=f"File '{filename}' created successfully in output/.",
            filepath=str(target),
            output=content or "(empty file)",
        )

    except ValueError as e:
        return ToolResult(success=False, message=str(e))
    except OSError as e:
        return ToolResult(success=False, message=f"Could not create file: {e}")


def create_folder(folder_name: str) -> ToolResult:
    """
    Create a folder inside output/.

    Args:
        folder_name: Folder name (e.g. "projects" or "projects/subdir").

    Returns:
        ToolResult with success status.
    """
    try:
        target = _safe_path(folder_name)
        target.mkdir(parents=True, exist_ok=True)

        logger.info(f"Created folder: {target}")
        return ToolResult(
            success=True,
            message=f"Folder '{folder_name}' created successfully in output/.",
            filepath=str(target),
        )

    except ValueError as e:
        return ToolResult(success=False, message=str(e))
    except OSError as e:
        return ToolResult(success=False, message=f"Could not create folder: {e}")


def move_file(source: str, destination: str) -> ToolResult:
    """
    Move or rename a file/folder within output/.

    Args:
        source:      Source path relative to output/ (e.g. "quicksort.py").
        destination:  Destination path relative to output/ (e.g. "python/quicksort.py").

    Returns:
        ToolResult with success status.
    """
    try:
        src = _safe_path(source)
        dst = _safe_path(destination)

        if not src.exists():
            return ToolResult(
                success=False,
                message=f"Source '{source}' does not exist in output/.",
            )

        # Create destination parent dirs if needed
        dst.parent.mkdir(parents=True, exist_ok=True)

        import shutil
        shutil.move(str(src), str(dst))

        logger.info(f"Moved: {src} -> {dst}")
        return ToolResult(
            success=True,
            message=f"Moved '{source}' to '{destination}' in output/.",
            filepath=str(dst),
        )

    except ValueError as e:
        return ToolResult(success=False, message=str(e))
    except OSError as e:
        return ToolResult(success=False, message=f"Could not move file: {e}")


def list_output_files() -> list[str]:
    """Return a list of all files currently in output/ (relative paths)."""
    root = Path(OUTPUT_DIR)
    return [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    ]
