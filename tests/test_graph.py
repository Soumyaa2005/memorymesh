import uuid
from unittest.mock import MagicMock, call, patch

import pytest

from src.graph.insert import BATCH_SIZE, insert_documents
from src.graph.schema import (
    create_constraints,
    create_document_node,
    derive_doc_id,
    link_chunk_to_document,
)
from src.ingestion.loader import Document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_driver():
    """Return (driver_mock, session_mock) where session is the context value."""
    session = MagicMock()
    session.__enter__ = MagicMock(return_value=session)
    session.__exit__ = MagicMock(return_value=False)
    driver = MagicMock()
    driver.session.return_value = session
    return driver, session


def _make_chunk(source: str = "doc.txt", chunk_index: int = 0) -> Document:
    return Document(
        page_content="some content about knowledge graphs",
        metadata={
            "source": source,
            "page_number": 1,
            "file_type": "txt",
            "date_extracted": "2026-01-01",
            "chunk_id": str(uuid.uuid4()),
            "chunk_index": chunk_index,
        },
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_create_constraints_runs_exactly_two_queries():
    driver, session = _mock_driver()

    create_constraints(driver)

    assert session.run.call_count == 2
    cypher_calls = " ".join(str(c) for c in session.run.call_args_list)
    assert "Document" in cypher_calls
    assert "Chunk" in cypher_calls


def test_create_document_node_returns_stable_doc_id_and_calls_merge():
    driver, session = _mock_driver()
    metadata = {
        "source": "/data/article.txt",
        "file_type": "txt",
        "date_extracted": "2026-01-01",
    }

    doc_id = create_document_node(driver, metadata)

    # ID must be deterministic: same source always yields same ID.
    assert doc_id == derive_doc_id("/data/article.txt")
    assert doc_id == create_document_node(driver, metadata)

    # MERGE must have been called with the correct doc_id kwarg.
    first_call_kwargs = session.run.call_args_list[0].kwargs
    assert first_call_kwargs["doc_id"] == doc_id
    assert first_call_kwargs["source"] == "/data/article.txt"


def test_insert_documents_batches_chunk_inserts_correctly(capsys):
    # 110 chunks from two different source files → should require 3 batch calls
    # (50 + 50 + 10) for chunks, plus 1 batch call for the 2 doc nodes.
    chunks = (
        [_make_chunk(source="a.txt", chunk_index=i) for i in range(60)]
        + [_make_chunk(source="b.txt", chunk_index=i) for i in range(50)]
    )

    mock_driver, session = _mock_driver()

    with patch("src.graph.insert.connect", return_value=mock_driver), \
         patch("src.graph.insert.create_constraints"):
        insert_documents(chunks)

    # Collect all `rows` arguments passed to session.run to count batch sizes.
    rows_args = [
        kw["rows"]
        for c in session.run.call_args_list
        if "rows" in (kw := c.kwargs)
    ]

    # 1 doc batch (2 docs, fits in one call) + 3 chunk batches (50+50+10).
    assert len(rows_args) == 4
    chunk_batch_sizes = sorted([len(r) for r in rows_args], reverse=True)
    assert chunk_batch_sizes == [50, 50, 10, 2]

    captured = capsys.readouterr()
    assert "2 document(s)" in captured.out
    assert "110 chunk(s)" in captured.out
