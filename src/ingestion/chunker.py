from __future__ import annotations

import uuid
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loader import Document

_CHUNK_SIZE = 400
_CHUNK_OVERLAP = 50


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
    )

    chunks: List[Document] = []

    for doc in documents:
        texts = splitter.split_text(doc.page_content)
        for index, text in enumerate(texts):
            chunks.append(Document(
                page_content=text,
                metadata={
                    **doc.metadata,
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": index,
                },
            ))

    total = len(chunks)
    avg_size = round(sum(len(c.page_content) for c in chunks) / total) if total else 0
    print(
        f"[MemoryMesh] Created {total} chunk(s), "
        f"average chunk size {avg_size} character(s)."
    )
    return chunks
