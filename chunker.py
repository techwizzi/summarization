"""
chunker.py – Token-aware, sentence-boundary-respecting transcript chunker.
"""
from __future__ import annotations

import re
from typing import List

from config import CHUNK_TOKEN_TARGET, CHUNK_OVERLAP_TOKENS, AVG_CHARS_PER_TOKEN
from logger_setup import get_logger

log = get_logger(__name__)

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(text: str) -> int:
        return len(_enc.encode(text))

    log.info("Chunker | tiktoken available – using exact token counts.")
except Exception:
    log.warning("Chunker | tiktoken unavailable – falling back to char estimate.")

    def _count_tokens(text: str) -> int:  # type: ignore[misc]
        return max(1, len(text) // AVG_CHARS_PER_TOKEN)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences on '.', '!', '?', or newlines."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


class TokenAwareChunker:
    """
    Splits a (sanitized) transcript into overlapping chunks that
    respect sentence boundaries and stay within token limits.
    """

    def __init__(
        self,
        chunk_token_target: int = CHUNK_TOKEN_TARGET,
        overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    ) -> None:
        self.chunk_token_target = chunk_token_target
        self.overlap_tokens = overlap_tokens

    def estimate_tokens(self, text: str) -> int:
        return _count_tokens(text)

    def chunk(self, text: str) -> List[str]:
        """
        Return a list of text chunks.  Each chunk:
          - is ≤ chunk_token_target tokens (best-effort; a single very long
            sentence may exceed the limit).
          - starts with the last *overlap_tokens* worth of the previous chunk.
        """
        sentences = _split_sentences(text)
        if not sentences:
            return []

        chunks: list[str] = []
        current_sentences: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            s_tokens = self.estimate_tokens(sentence)

            if current_tokens + s_tokens > self.chunk_token_target and current_sentences:
                chunk_text = " ".join(current_sentences)
                chunks.append(chunk_text)
                log.info(
                    "Chunker | Chunk %d created — approx %d tokens.",
                    len(chunks),
                    self.estimate_tokens(chunk_text),
                )
                # Build overlap: walk back from end of current_sentences
                overlap_sents: list[str] = []
                overlap_tok = 0
                for sent in reversed(current_sentences):
                    t = self.estimate_tokens(sent)
                    if overlap_tok + t > self.overlap_tokens:
                        break
                    overlap_sents.insert(0, sent)
                    overlap_tok += t
                current_sentences = overlap_sents + [sentence]
                current_tokens = overlap_tok + s_tokens
            else:
                current_sentences.append(sentence)
                current_tokens += s_tokens

        # Flush remaining sentences
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(chunk_text)
            log.info(
                "Chunker | Chunk %d (final) created — approx %d tokens.",
                len(chunks),
                self.estimate_tokens(chunk_text),
            )

        log.info("Chunker | Total chunks produced: %d.", len(chunks))
        return chunks
