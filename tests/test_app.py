import pytest
from unittest.mock import patch
import app


def _make_mocks(transcription, intents, tool_results):
    def mock_transcribe(path):
        return transcription

    def mock_classify(text):
        return intents

    def mock_execute(intent_obj):
        return tool_results[intents.index(intent_obj)]

    return mock_transcribe, mock_classify, mock_execute


def test_run_pipeline_returns_four_values():
    mock_tx, mock_cl, mock_ex = _make_mocks(
        "create a file called notes.txt",
        [{"intent": "create_file", "parameters": {"filename": "notes.txt"}}],
        ["Created file: output/notes.txt"],
    )
    with patch("app.transcribe", mock_tx), \
         patch("app.classify", mock_cl), \
         patch("app.execute_intent", mock_ex):
        result = app.run_pipeline("fake.wav")
    assert len(result) == 4


def test_run_pipeline_handles_none_audio():
    result = app.run_pipeline(None)
    assert len(result) == 4
    assert "No audio" in result[0]


def test_run_pipeline_compound_command():
    intents = [
        {"intent": "summarize", "parameters": {"content": "fox"}},
        {"intent": "create_file", "parameters": {"filename": "out.txt"}},
    ]
    mock_tx, mock_cl, mock_ex = _make_mocks(
        "summarize fox and save to out.txt",
        intents,
        ["Summary: fox", "Created file: output/out.txt"],
    )
    with patch("app.transcribe", mock_tx), \
         patch("app.classify", mock_cl), \
         patch("app.execute_intent", mock_ex):
        transcription, intents_str, actions_str, output_str = app.run_pipeline("fake.wav")
    assert "summarize" in intents_str.lower()
    assert "create_file" in intents_str.lower()
    assert "Summary" in output_str
