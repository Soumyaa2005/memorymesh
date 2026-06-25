import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.ingestion.loader import Document, load_document, load_directory
from src.ingestion.chunker import chunk_documents


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_txt(tmp_path: Path, name: str = "sample.txt", content: str = "Hello world") -> Path:
    f = tmp_path / name
    f.write_text(content, encoding="utf-8")
    return f


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_load_txt_returns_single_document_with_correct_metadata(tmp_path):
    txt_file = _make_txt(tmp_path, content="Temporal knowledge graphs are cool.")

    docs = load_document(txt_file)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.page_content == "Temporal knowledge graphs are cool."
    assert doc.metadata["file_type"] == "txt"
    assert doc.metadata["page_number"] == 1
    assert doc.metadata["source"] == str(txt_file)
    assert "date_extracted" in doc.metadata


def test_load_document_raises_for_unsupported_extension(tmp_path):
    bad_file = tmp_path / "notes.csv"
    bad_file.write_text("col1,col2")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(bad_file)


def test_load_directory_aggregates_multiple_files_and_prints_summary(tmp_path, capsys):
    _make_txt(tmp_path, "a.txt", "First document.")
    _make_txt(tmp_path, "b.txt", "Second document.")
    # A file with an unsupported extension that should be silently skipped.
    (tmp_path / "ignore.csv").write_text("should,be,ignored")

    docs = load_directory(tmp_path)

    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)

    captured = capsys.readouterr()
    assert "2 file(s)" in captured.out
    assert "2 page(s)" in captured.out


# ---------------------------------------------------------------------------
# Chunker tests
# ---------------------------------------------------------------------------

def _make_doc(content: str, source: str = "test.txt") -> Document:
    return Document(
        page_content=content,
        metadata={"source": source, "page_number": 1, "file_type": "txt", "date_extracted": "2026-01-01"},
    )


def test_chunk_documents_adds_chunk_id_and_chunk_index():
    long_text = "word " * 200  # ~1000 chars, forces multiple chunks
    docs = chunk_documents([_make_doc(long_text)])

    assert len(docs) > 1
    for i, chunk in enumerate(docs):
        assert "chunk_id" in chunk.metadata
        assert len(chunk.metadata["chunk_id"]) == 36  # uuid4 canonical form
        assert chunk.metadata["chunk_index"] == i


def test_chunk_documents_preserves_original_metadata():
    doc = _make_doc("Some content about temporal graphs.", source="article.txt")
    chunks = chunk_documents([doc])

    for chunk in chunks:
        assert chunk.metadata["source"] == "article.txt"
        assert chunk.metadata["page_number"] == 1
        assert chunk.metadata["file_type"] == "txt"
        assert chunk.metadata["date_extracted"] == "2026-01-01"


def test_chunk_documents_prints_summary(capsys):
    docs = [_make_doc("word " * 200), _make_doc("word " * 200)]
    chunks = chunk_documents(docs)

    captured = capsys.readouterr()
    assert str(len(chunks)) + " chunk(s)" in captured.out
    assert "average chunk size" in captured.out
