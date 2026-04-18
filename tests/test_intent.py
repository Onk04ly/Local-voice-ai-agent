import json
import pytest
from unittest.mock import patch, MagicMock
import intent


def _mock_groq_llm(response_text: str):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = response_text
    return mock_client


def test_classify_single_intent():
    response = json.dumps([
        {"intent": "write_code", "parameters": {"filename": "retry.py", "language": "python", "description": "a retry function"}}
    ])
    with patch("intent.Groq", return_value=_mock_groq_llm(response)):
        result = intent.classify("Create a Python file with a retry function")
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["intent"] == "write_code"
    assert result[0]["parameters"]["filename"] == "retry.py"


def test_classify_compound_command():
    response = json.dumps([
        {"intent": "summarize", "parameters": {"content": "the quick brown fox"}},
        {"intent": "create_file", "parameters": {"filename": "summary.txt", "folder": "output/"}}
    ])
    with patch("intent.Groq", return_value=_mock_groq_llm(response)):
        result = intent.classify("Summarize the quick brown fox and save to summary.txt")
    assert len(result) == 2
    assert result[0]["intent"] == "summarize"
    assert result[1]["intent"] == "create_file"


def test_classify_fallback_on_malformed_json():
    with patch("intent.Groq", return_value=_mock_groq_llm("not valid json at all")):
        result = intent.classify("something unclear")
    assert len(result) == 1
    assert result[0]["intent"] == "general_chat"
    assert "message" in result[0]["parameters"]


def test_classify_general_chat():
    response = json.dumps([
        {"intent": "general_chat", "parameters": {"message": "what is the weather"}}
    ])
    with patch("intent.Groq", return_value=_mock_groq_llm(response)):
        result = intent.classify("what is the weather")
    assert result[0]["intent"] == "general_chat"
