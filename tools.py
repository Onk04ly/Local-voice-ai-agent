from pathlib import Path
from groq import Groq
import config

OUTPUT_DIR = config.OUTPUT_DIR


def _safe_path(filename: str) -> Path:
    target = (OUTPUT_DIR / filename).resolve()
    if not target.is_relative_to(OUTPUT_DIR.resolve()):
        raise PermissionError(f"Path traversal attempt blocked: {filename}")
    return target


def create_file(filename: str) -> str:
    path = _safe_path(filename)
    path.touch()
    return f"Created file: {path}"


def write_code(filename: str, language: str, description: str) -> str:
    path = _safe_path(filename)
    if not description.strip():
        return "Please provide a description of what code to write."
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": f"You are a {language} code generator. Return only raw code with no markdown fences."},
            {"role": "user", "content": f"Write {language} code for: {description}"},
        ],
    )
    code = response.choices[0].message.content.strip()
    path.write_text(code, encoding="utf-8")
    return f"Written to {path}:\n\n{code}"


def summarize_text(content: str) -> str:
    if not content.strip():
        return "Please provide some text to summarize."
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": "Summarize the following text concisely."},
            {"role": "user", "content": content},
        ],
    )
    return response.choices[0].message.content.strip()


def general_chat(message: str) -> str:
    if not message.strip():
        return "Please provide a message to chat about."
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": message},
        ],
    )
    return response.choices[0].message.content.strip()


def execute_intent(intent_obj: dict) -> str:
    intent = intent_obj.get("intent", "")
    params = intent_obj.get("parameters", {})

    if intent == "create_file":
        return create_file(params.get("filename", "untitled.txt"))
    elif intent == "write_code":
        return write_code(
            params.get("filename", "output.py"),
            params.get("language", "python"),
            params.get("description", ""),
        )
    elif intent == "summarize":
        return summarize_text(params.get("content", ""))
    elif intent == "general_chat":
        return general_chat(params.get("message", ""))
    else:
        return f"Unknown intent: {intent}"
