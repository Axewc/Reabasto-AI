"""Versioned prompts. A released prompt file is never edited: add explain_vN+1.md instead."""

import hashlib
import json
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent
DEFAULT_PROMPT = "explain_v3"


def load_prompt(name: str = DEFAULT_PROMPT) -> tuple[str, str]:
    """Return (text, version); version is the file name plus a short content hash."""
    text = (PROMPTS_DIR / f"{name}.md").read_text()
    return text, f"{name}@{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def available_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("explain_v*.md"))


def build_user_message(propuesta: dict, feedback: str | None = None) -> str:
    """Same user turn for every provider, so model comparisons only vary the model."""
    user = json.dumps(propuesta, ensure_ascii=False, sort_keys=True)
    if feedback:
        user += f"\n\nTu respuesta anterior fue rechazada: {feedback}\nCorrígela."
    return user
