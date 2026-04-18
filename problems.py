import re
from datetime import datetime
from groq import Groq
import config

PROBLEMS_FILE = config.PROBLEMS_FILE


def _get_problem_number() -> int:
    try:
        if not PROBLEMS_FILE.exists():
            return 1
        content = PROBLEMS_FILE.read_text(encoding="utf-8")
        matches = re.findall(r"PROBLEM #(\d+)", content)
        return max(int(m) for m in matches) + 1 if matches else 1
    except OSError:
        return 1


def _generate_explanation(stage: str, error: Exception) -> str:
    try:
        client = Groq(api_key=config.GROQ_API_KEY)
        prompt = (
            f"A {type(error).__name__} occurred in the {stage} stage of a voice AI pipeline.\n"
            f"Error message: {str(error)}\n\n"
            "Provide exactly these four sections (no markdown, no extra text):\n"
            "DESCRIPTION:\n[1-2 sentences plain English — what went wrong and why]\n"
            "ROOT CAUSE:\n[specific technical cause — file, function, or API call responsible]\n"
            "REAL-WORLD SOLUTION:\n"
            "Step 1: [immediate action]\n"
            "Step 2: [secondary fix]\n"
            "Step 3: [verification]\n"
            "CODE FIX (if applicable):\n[corrected snippet or 'None']"
        )
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content
    except Exception as groq_exc:
        return (
            f"DESCRIPTION:\nCould not generate explanation — Groq error: {type(groq_exc).__name__}: {groq_exc}\n"
            "ROOT CAUSE:\nSee ERROR MESSAGE above.\n"
            "REAL-WORLD SOLUTION:\nStep 1: Check the error message.\nStep 2: Fix the root cause.\nStep 3: Re-run.\n"
            "CODE FIX (if applicable):\nNone."
        )


def log_problem(stage: str, error: Exception) -> None:
    n = _get_problem_number()
    explanation = _generate_explanation(stage, error)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"PROBLEM #{n}\n"
        f"DATE & TIME   : {timestamp}\n"
        f"STAGE         : {stage}\n"
        f"ERROR TYPE    : {type(error).__name__}\n"
        f"ERROR MESSAGE : {str(error)}\n"
        f"{explanation}\n"
        f"{'=' * 60}\n\n"
    )
    with open(PROBLEMS_FILE, "a", encoding="utf-8") as f:
        f.write(entry)
