from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import fitz  # PyMuPDF


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def _load_pdf(file_path: Path) -> List[Document]:
    docs = []
    with fitz.open(file_path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text()
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "page_number": i,
                    "file_type": "pdf",
                    "date_extracted": datetime.now(timezone.utc).isoformat(),
                },
            ))
    return docs


def _load_txt(file_path: Path) -> List[Document]:
    text = file_path.read_text(encoding="utf-8")
    return [Document(
        page_content=text,
        metadata={
            "source": str(file_path),
            "page_number": 1,
            "file_type": "txt",
            "date_extracted": datetime.now(timezone.utc).isoformat(),
        },
    )]


def load_document(file_path: str | Path) -> List[Document]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".txt":
        return _load_txt(path)
    raise ValueError(f"Unsupported file type '{suffix}'. Expected .pdf or .txt.")


def load_directory(dir_path: str | Path) -> List[Document]:
    directory = Path(dir_path)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    all_docs: List[Document] = []
    files_loaded = 0

    for file in sorted(directory.iterdir()):
        if file.suffix.lower() not in {".pdf", ".txt"}:
            continue
        docs = load_document(file)
        all_docs.extend(docs)
        files_loaded += 1

    print(
        f"[MemoryMesh] Loaded {files_loaded} file(s), "
        f"{len(all_docs)} page(s) total from '{directory}'."
    )
    return all_docs
