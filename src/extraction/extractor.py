from __future__ import annotations

import json
import logging
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from src.extraction.prompts import EXTRACTION_PROMPT, STRICT_RETRY_PROMPT
from src.ingestion.loader import Document

load_dotenv()

logger = logging.getLogger(__name__)

_MODEL = "gpt-4o"
_INPUT_COST_PER_TOKEN = 2.50 / 1_000_000   # USD, gpt-4o as of 2025
_OUTPUT_COST_PER_TOKEN = 10.00 / 1_000_000


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _chat(client: OpenAI, system: str, user: str):
    return client.chat.completions.create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0,
    )


def _parse_json(text: str) -> Optional[dict]:
    """Accept raw JSON or a markdown code-fenced block."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _print_cost_estimate(
    prompt_tokens: int,
    completion_tokens: int,
    total_chunks: int,
    succeeded: int,
) -> None:
    cost = (
        prompt_tokens * _INPUT_COST_PER_TOKEN
        + completion_tokens * _OUTPUT_COST_PER_TOKEN
    )
    print(
        f"[MemoryMesh] Extraction complete — {succeeded}/{total_chunks} chunk(s) succeeded. "
        f"Tokens used: {prompt_tokens} in / {completion_tokens} out. "
        f"Estimated cost: ${cost:.4f}."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_from_chunk(
    chunk: Document,
    client: Optional[OpenAI] = None,
) -> Optional[dict]:
    """
    Call GPT-4o on a single chunk and return the structured extraction dict.

    The returned dict includes 'chunk_id', 'source', and '_usage' (token counts).
    Returns None if JSON is still malformed after one retry.
    """
    if client is None:
        client = OpenAI()

    chunk_id = chunk.metadata.get("chunk_id", "unknown")

    response = _chat(client, EXTRACTION_PROMPT, chunk.page_content)
    prompt_tokens     = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens
    result = _parse_json(response.choices[0].message.content)

    if result is None:
        logger.warning("Chunk %s: malformed JSON on first attempt — retrying.", chunk_id)
        response = _chat(client, STRICT_RETRY_PROMPT, chunk.page_content)
        prompt_tokens     += response.usage.prompt_tokens
        completion_tokens += response.usage.completion_tokens
        result = _parse_json(response.choices[0].message.content)

    if result is None:
        logger.error("Chunk %s: still malformed after retry — skipping.", chunk_id)
        return None

    result["chunk_id"] = chunk_id
    result["source"]   = chunk.metadata.get("source", "")
    result["_usage"]   = {
        "prompt_tokens":     prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    return result


def extract_from_chunks(
    chunks: List[Document],
    client: Optional[OpenAI] = None,
) -> List[dict]:
    """
    Extract from every chunk, skip failures gracefully, print cost at the end.

    Each result dict contains 'entities', 'relationships', 'timestamps',
    'chunk_id', and 'source'. The internal '_usage' key is stripped before
    returning.
    """
    if client is None:
        client = OpenAI()

    results: List[dict] = []
    total_prompt_tokens     = 0
    total_completion_tokens = 0

    for chunk in chunks:
        try:
            result = extract_from_chunk(chunk, client=client)
            if result is not None:
                usage = result.pop("_usage", {})
                total_prompt_tokens     += usage.get("prompt_tokens", 0)
                total_completion_tokens += usage.get("completion_tokens", 0)
                results.append(result)
        except Exception as exc:
            logger.error(
                "Chunk %s: unexpected error — %s",
                chunk.metadata.get("chunk_id", "unknown"),
                exc,
            )

    _print_cost_estimate(
        total_prompt_tokens,
        total_completion_tokens,
        total_chunks=len(chunks),
        succeeded=len(results),
    )
    return results
