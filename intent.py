import json
import re
from groq import Groq
import config

SYSTEM_PROMPT = """You are an intent classifier for a voice AI agent.
Given a transcription, return ONLY a valid JSON array of intent objects. No explanation, no markdown, no extra text — just the raw JSON array.

Each object must have:
- "intent": exactly one of ["create_file", "write_code", "summarize", "general_chat"]
- "parameters": object with relevant fields

Parameter schemas per intent:
- create_file:   {"filename": "<name>", "folder": "output/"}
- write_code:    {"filename": "<name.ext>", "language": "<lang>", "description": "<what to build>"}
- summarize:     {"content": "<text to summarize>"}
- general_chat:  {"message": "<full utterance>"}

CRITICAL ROUTING RULES:
- Use "write_code" whenever the user wants to CREATE or GENERATE a file that contains code/logic (Python, JS, etc.), even if they say "create a file". Any mention of a function, class, feature, or algorithm means write_code.
- Use "create_file" ONLY for creating a blank/empty file with no code content (e.g. "create an empty text file", "make a new file called notes.txt").
- NEVER use "general_chat" to return code. If the user asks for code or a script, always use "write_code" and write it to a file.

Examples:
- "create a python file with a retry function" → write_code, filename="retry.py", language="python", description="retry function"
- "write a JavaScript file that fetches data from an API" → write_code, filename="fetch_data.js", language="javascript", description="fetch data from an API"
- "make a python script with a fibonacci sequence" → write_code, filename="fibonacci.py", language="python", description="fibonacci sequence function"
- "create an empty file called notes.txt" → create_file, filename="notes.txt"
- "create a text file" → create_file, filename="output.txt"

For compound commands (multiple actions in one utterance), return multiple objects in the array.
Always return a list, even for a single intent."""


def classify(transcription: str) -> list[dict]:
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcription},
        ],
    )
    raw = response.choices[0].message.content.strip()
    # Strip markdown code fences if the model wraps its response
    raw = re.sub(r"^```[a-zA-Z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    raw = raw.strip()
    try:
        result = json.loads(raw)
        if not isinstance(result, list):
            raise ValueError("Expected a JSON array")
        if not all(isinstance(item, dict) for item in result):
            raise ValueError("Expected a list of dicts")
        return result
    except (json.JSONDecodeError, ValueError):
        return [{"intent": "general_chat", "parameters": {"message": transcription}}]
