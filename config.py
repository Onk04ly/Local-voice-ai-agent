import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
STT_MODEL = "whisper-large-v3"
LLM_MODEL = "llama-3.1-8b-instant"
_BASE = Path(__file__).parent
OUTPUT_DIR = _BASE / "output"
PROBLEMS_FILE = _BASE / "problems.txt"

OUTPUT_DIR.mkdir(exist_ok=True)
