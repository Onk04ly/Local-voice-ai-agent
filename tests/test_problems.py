import pytest
from unittest.mock import patch, MagicMock
import problems


@pytest.fixture(autouse=True)
def clean_problems_file(tmp_path, monkeypatch):
    problems_file = tmp_path / "problems.txt"
    monkeypatch.setattr(problems, "PROBLEMS_FILE", problems_file)
    yield problems_file


def _mock_groq_explanation():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices[0].message.content = (
        "DESCRIPTION:\nTest description.\n"
        "ROOT CAUSE:\nTest root cause.\n"
        "REAL-WORLD SOLUTION:\nStep 1: Fix it.\nStep 2: Verify.\nStep 3: Done.\n"
        "CODE FIX (if applicable):\nNone."
    )
    return mock_client


def test_log_problem_creates_file(clean_problems_file):
    with patch("problems.Groq", return_value=_mock_groq_explanation()):
        problems.log_problem("STT", ValueError("audio failed"))
    assert clean_problems_file.exists()


def test_log_problem_contains_required_fields(clean_problems_file):
    with patch("problems.Groq", return_value=_mock_groq_explanation()):
        problems.log_problem("STT", ValueError("audio failed"))
    content = clean_problems_file.read_text()
    assert "PROBLEM #1" in content
    assert "DATE & TIME" in content
    assert "STAGE         : STT" in content
    assert "ERROR TYPE    : ValueError" in content
    assert "ERROR MESSAGE : audio failed" in content


def test_log_problem_increments_counter(clean_problems_file):
    with patch("problems.Groq", return_value=_mock_groq_explanation()):
        problems.log_problem("STT", ValueError("first"))
        problems.log_problem("Intent Classification", RuntimeError("second"))
    content = clean_problems_file.read_text()
    assert "PROBLEM #1" in content
    assert "PROBLEM #2" in content


def test_log_problem_fallback_when_groq_fails(clean_problems_file):
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = Exception("Groq down")
    with patch("problems.Groq", return_value=mock_client):
        problems.log_problem("Tools", FileNotFoundError("no file"))
    content = clean_problems_file.read_text()
    assert "PROBLEM #1" in content
    assert "FileNotFoundError" in content
