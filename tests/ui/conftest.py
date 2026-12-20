"""The Streamlit app lives in app/ (flat modules, as `streamlit run` imports them)."""

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
