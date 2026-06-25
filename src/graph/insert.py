from __future__ import annotations

from itertools import islice
from typing import Iterator, List

from src.graph.schema import connect, create_constraints, derive_doc_id
from src.ingestion.loader import Document

BATCH_SIZE = 50


def _batched(items: list, size: int) -> Iterator[list]:
    it = iter(items)
    while batch := list(islice(it, size)):
        yield batch


def insert_documents(chunks: List[Document]) -> None:
    driver = connect()
    create_constraints(driver)

    # Build one Document node row per unique source file.
    seen: dict[str, str] = {}  # source → doc_id
    doc_rows = []
    for chunk in chunks:
        source = chunk.metadata["source"]
        if source not in seen:
            doc_id = derive_doc_id(source)
            seen[source] = doc_id
            doc_rows.append({
                "doc_id": doc_id,
                "source": source,
                "file_type": chunk.metadata.get("file_type", ""),
                "date_extracted": chunk.metadata.get("date_extracted", ""),
            })

    with driver.session() as session:
        for batch in _batched(doc_rows, BATCH_SIZE):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (d:Document {doc_id: row.doc_id})
                SET d.source         = row.source,
                    d.file_type      = row.file_type,
                    d.date_extracted = row.date_extracted
                """,
                rows=batch,
            )

    # Build Chunk rows; each row carries its parent doc_id for the relationship.
    chunk_rows = [
        {
            "chunk_id":    c.metadata["chunk_id"],
            "chunk_index": c.metadata["chunk_index"],
            "content":     c.page_content,
            "source":      c.metadata["source"],
            "page_number": c.metadata.get("page_number", 1),
            "doc_id":      seen[c.metadata["source"]],
        }
        for c in chunks
    ]

    with driver.session() as session:
        for batch in _batched(chunk_rows, BATCH_SIZE):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:Chunk {chunk_id: row.chunk_id})
                SET c.chunk_index = row.chunk_index,
                    c.content     = row.content,
                    c.source      = row.source,
                    c.page_number = row.page_number
                WITH c, row
                MATCH (d:Document {doc_id: row.doc_id})
                MERGE (d)-[:CONTAINS]->(c)
                """,
                rows=batch,
            )

    print(
        f"[MemoryMesh] Inserted {len(doc_rows)} document(s) and "
        f"{len(chunks)} chunk(s) into Neo4j."
    )
    driver.close()
