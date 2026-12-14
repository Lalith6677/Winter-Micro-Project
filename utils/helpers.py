"""Helper utilities for environment configuration, file validation, and session management."""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MAX_FILE_SIZE_MB: int = 50
DEFAULT_GEMINI_MODEL: str = "gemini-4-hydrogen"
SUPPORTED_GEMINI_MODELS: List[str] = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.5-flash-lite",
]
PLACEHOLDER_API_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_api_key_here",
    "replace_me",
}


class FileValidationError(ValueError):
    """Raised when an uploaded file fails type, size, or structural validation."""


def load_environment(env_path: Optional[str | Path] = None) -> None:
    """Load environment variables from project .env and cwd .env without overriding shell env."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
        return

    project_env = PROJECT_ROOT / ".env"
    if project_env.exists():
        load_dotenv(dotenv_path=project_env, override=False)

    cwd_env = Path.cwd() / ".env"
    if cwd_env.exists() and cwd_env.resolve() != project_env.resolve():
        load_dotenv(dotenv_path=cwd_env, override=False)


def get_gemini_api_key() -> Optional[str]:
    """Return the configured Gemini API key from environment variables, or None if missing."""
    load_environment()
    raw_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if raw_key is None:
        return None
    cleaned = raw_key.strip()
    if cleaned.lower() in PLACEHOLDER_API_KEYS:
        return None
    return cleaned


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder Gemini API key is present in the environment."""
    return get_gemini_api_key() is not None


def get_gemini_model() -> str:
    """Return the configured Gemini model name, defaulting to gemini-4-hydrogen."""
    load_environment()
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute a deterministic SHA-256 hex digest for uploaded file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def validate_uploaded_file(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> None:
    """Validate an uploaded PDF's filename, extension, size, and PDF magic header.

    Args:
        filename: Original uploaded filename.
        file_bytes: Raw binary content of the uploaded file.
        max_size_mb: Maximum allowed file size in megabytes.

    Raises:
        FileValidationError: If any validation check fails.
    """
    if not filename or not filename.strip():
        raise FileValidationError("Uploaded file is missing a valid filename.")

    if Path(filename).suffix.lower() != ".pdf":
        raise FileValidationError(
            f"Unsupported file type for '{filename}'. Only PDF (.pdf) files are allowed."
        )

    if not file_bytes:
        raise FileValidationError(f"Uploaded file '{filename}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise FileValidationError(
            f"File '{filename}' ({size_mb:.1f} MB) exceeds the {max_size_mb} MB limit."
        )

    header_window = file_bytes[:1024]
    if b"%PDF-" not in header_window:
        raise FileValidationError(
            f"File '{filename}' does not appear to be a valid PDF document."
        )


def generate_session_id() -> str:
    """Generate a unique identifier for isolating user session state."""
    return uuid.uuid4().hex


@contextmanager
def safe_temp_pdf(file_bytes: bytes, suffix: str = ".pdf") -> Iterator[Path]:
    """Write bytes to a temporary file and guarantee removal when exiting the context."""
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(file_bytes)
            temp_path = Path(tmp_file.name)
        yield temp_path
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)


def format_file_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable string (KB or MB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"
