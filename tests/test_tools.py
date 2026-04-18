import pytest
from unittest.mock import patch, MagicMock
import tools


@pytest.fixture(autouse=True)
def clean_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "OUTPUT_DIR", tmp_path)
    yield tmp_path


def _mock_groq_llm(text: str):
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = text
    return mock_client


def test_create_file_creates_file(clean_output_dir):
    result = tools.create_file("hello.txt")
    assert (clean_output_dir / "hello.txt").exists()
    assert "hello.txt" in result


def test_create_file_blocks_path_traversal(clean_output_dir):
    with pytest.raises(PermissionError, match="Path traversal"):
        tools.create_file("../../etc/passwd")


def test_write_code_creates_file_with_content(clean_output_dir):
    code = "def retry(): pass"
    with patch("tools.Groq", return_value=_mock_groq_llm(code)):
        result = tools.write_code("retry.py", "python", "a retry function")
    saved = (clean_output_dir / "retry.py").read_text()
    assert "def retry" in saved
    assert "retry.py" in result


def test_write_code_blocks_path_traversal(clean_output_dir):
    with patch("tools.Groq", return_value=_mock_groq_llm("code")):
        with pytest.raises(PermissionError, match="Path traversal"):
            tools.write_code("../../evil.py", "python", "malicious")


def test_summarize_text_returns_string():
    with patch("tools.Groq", return_value=_mock_groq_llm("This is a summary.")):
        result = tools.summarize_text("the quick brown fox jumps over the lazy dog")
    assert result == "This is a summary."


def test_summarize_text_no_content_returns_prompt():
    result = tools.summarize_text("")
    assert "provide" in result.lower() or "text" in result.lower()


def test_general_chat_returns_string():
    with patch("tools.Groq", return_value=_mock_groq_llm("It is sunny today.")):
        result = tools.general_chat("what is the weather")
    assert result == "It is sunny today."


def test_execute_intent_routes_correctly(clean_output_dir):
    result = tools.execute_intent({"intent": "create_file", "parameters": {"filename": "test.txt"}})
    assert (clean_output_dir / "test.txt").exists()


def test_execute_intent_unknown_returns_message():
    result = tools.execute_intent({"intent": "unknown_intent", "parameters": {}})
    assert "unknown" in result.lower()
