import json
import uuid
from unittest.mock import MagicMock

import pytest

from src.extraction.extractor import extract_from_chunk, extract_from_chunks
from src.ingestion.loader import Document

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_VALID_PAYLOAD = {
    "entities": [
        {"name": "OpenAI", "type": "ORG", "description": "AI research company"}
    ],
    "relationships": [
        {"subject": "Sam Altman", "predicate": "leads", "object": "OpenAI", "confidence": 0.95}
    ],
    "timestamps": [
        {"entity": "OpenAI", "valid_from": "2015", "valid_until": None, "fact": "OpenAI was founded in 2015"}
    ],
}


def _make_chunk(chunk_id: str = None, content: str = "OpenAI was founded in 2015.") -> Document:
    return Document(
        page_content=content,
        metadata={
            "chunk_id":       chunk_id or str(uuid.uuid4()),
            "chunk_index":    0,
            "source":         "article.txt",
            "page_number":    1,
            "file_type":      "txt",
            "date_extracted": "2026-01-01",
        },
    )


def _build_response(text: str, prompt_tokens: int = 120, completion_tokens: int = 60) -> MagicMock:
    usage = MagicMock(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    choice = MagicMock()
    choice.message.content = text
    response = MagicMock(choices=[choice], usage=usage)
    return response


def _mock_client(*response_texts: str) -> MagicMock:
    """Return a client whose API calls yield each text in sequence."""
    client = MagicMock()
    client.chat.completions.create.side_effect = [
        _build_response(t) for t in response_texts
    ]
    return client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_extract_from_chunk_returns_clean_structured_dict():
    client = _mock_client(json.dumps(_VALID_PAYLOAD))
    chunk  = _make_chunk(chunk_id="chunk-001")

    result = extract_from_chunk(chunk, client=client)

    assert result is not None
    assert result["entities"]      == _VALID_PAYLOAD["entities"]
    assert result["relationships"] == _VALID_PAYLOAD["relationships"]
    assert result["timestamps"]    == _VALID_PAYLOAD["timestamps"]
    assert result["chunk_id"]      == "chunk-001"
    assert result["source"]        == "article.txt"
    # GPT was cooperative — exactly one API call needed
    assert client.chat.completions.create.call_count == 1


def test_extract_from_chunk_retries_once_on_malformed_json_then_succeeds():
    # First response is prose, second is valid JSON
    client = _mock_client(
        "Sorry, here is my analysis in prose form…",  # malformed
        json.dumps(_VALID_PAYLOAD),                    # valid retry
    )

    result = extract_from_chunk(_make_chunk(), client=client)

    assert result is not None
    assert result["entities"] == _VALID_PAYLOAD["entities"]
    # Must have called the API exactly twice (original + one retry)
    assert client.chat.completions.create.call_count == 2


def test_extract_from_chunks_skips_bad_chunks_strips_usage_and_prints_cost(capsys):
    # chunk 1 → valid on first try
    # chunk 2 → malformed twice → skipped
    client = _mock_client(
        json.dumps(_VALID_PAYLOAD),  # chunk 1: success
        "not json",                  # chunk 2: first attempt fails
        "still not json",            # chunk 2: retry also fails → skip
    )

    chunks  = [_make_chunk(), _make_chunk()]
    results = extract_from_chunks(chunks, client=client)

    assert len(results) == 1
    # _usage must be stripped from the returned result
    assert "_usage" not in results[0]

    captured = capsys.readouterr()
    assert "1/2 chunk(s) succeeded" in captured.out
    assert "Estimated cost" in captured.out
