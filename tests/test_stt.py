import pytest
from unittest.mock import patch, MagicMock
import stt


def _mock_groq_stt(text: str):
    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value.text = text
    return mock_client


def test_transcribe_returns_string(tmp_path):
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"fake audio data")
    with patch("stt.Groq", return_value=_mock_groq_stt("hello world")):
        result = stt.transcribe(str(audio_file))
    assert result == "hello world"


def test_transcribe_raises_on_api_error(tmp_path):
    audio_file = tmp_path / "test.wav"
    audio_file.write_bytes(b"fake audio data")
    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.side_effect = Exception("API error")
    with patch("stt.Groq", return_value=mock_client):
        with pytest.raises(Exception, match="API error"):
            stt.transcribe(str(audio_file))


def test_transcribe_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        stt.transcribe("nonexistent_file.wav")
