from __future__ import annotations

import hashlib
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

from src.ingestion.loader import Document

load_dotenv()


def connect():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    username = os.getenv("NEO4J_USERNAME", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    return GraphDatabase.driver(uri, auth=(username, password))


def derive_doc_id(source: str) -> str:
    """Stable, deterministic ID derived from the source file path."""
    return hashlib.md5(source.encode()).hexdigest()


def create_constraints(driver) -> None:
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS "
            "FOR (d:Document) REQUIRE d.doc_id IS UNIQUE"
        )
        session.run(
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE"
        )


def create_document_node(driver, metadata: dict) -> str:
    doc_id = derive_doc_id(metadata["source"])
    with driver.session() as session:
        session.run(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d.source         = $source,
                d.file_type      = $file_type,
                d.date_extracted = $date_extracted
            """,
            doc_id=doc_id,
            source=metadata["source"],
            file_type=metadata.get("file_type", ""),
            date_extracted=metadata.get("date_extracted", ""),
        )
    return doc_id


def create_chunk_node(driver, chunk: Document) -> None:
    with driver.session() as session:
        session.run(
            """
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.chunk_index = $chunk_index,
                c.content     = $content,
                c.source      = $source,
                c.page_number = $page_number
            """,
            chunk_id=chunk.metadata["chunk_id"],
            chunk_index=chunk.metadata["chunk_index"],
            content=chunk.page_content,
            source=chunk.metadata["source"],
            page_number=chunk.metadata.get("page_number", 1),
        )


def link_chunk_to_document(driver, doc_id: str, chunk_id: str) -> None:
    with driver.session() as session:
        session.run(
            """
            MATCH (d:Document {doc_id: $doc_id})
            MATCH (c:Chunk    {chunk_id: $chunk_id})
            MERGE (d)-[:CONTAINS]->(c)
            """,
            doc_id=doc_id,
            chunk_id=chunk_id,
        )
