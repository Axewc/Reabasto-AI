import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


def load_prompt(name: str = "explain_v1") -> tuple[str, str]:
    """Return (text, version); version is the file name plus a short content hash."""
    text = (PROMPTS_DIR / f"{name}.md").read_text()
    return text, f"{name}@{hashlib.sha256(text.encode()).hexdigest()[:8]}"
