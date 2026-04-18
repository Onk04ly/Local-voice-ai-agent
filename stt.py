from pathlib import Path
from groq import Groq
import config


def transcribe(audio_path: str) -> str:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    client = Groq(api_key=config.GROQ_API_KEY)
    with open(path, "rb") as f:
        transcription = client.audio.transcriptions.create(
            file=(path.name, f.read()),
            model=config.STT_MODEL,
        )
    return transcription.text
