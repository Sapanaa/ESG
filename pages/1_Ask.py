"""Page: ask a question. Runs the existing question-answering interface (src/esg_gpt/app.py) unchanged."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
runpy.run_path(str(ROOT / "src" / "esg_gpt" / "app.py"), run_name="__main__")
