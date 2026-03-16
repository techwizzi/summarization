"""
pipeline.py – Orchestrates the end-to-end transcript summarization pipeline.

Steps
-----
1. Read transcript (file or raw string)
2. Mask PII
3. Chunk sanitized transcript
4. Summarize each chunk independently
5. Merge chunk summaries
6. Write outputs (idempotent)
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from chunker import TokenAwareChunker
from logger_setup import get_logger
from merger import merge_summaries
from pii_masker import mask_pii
from summarizer import summarize_chunk

log = get_logger(__name__)


class MeetingTranscriptPipeline:
    """End-to-end pipeline for meeting transcript summarization."""

    def __init__(self) -> None:
        self.chunker = TokenAwareChunker()

    # ── I/O helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _read_input(input_path_or_text: str) -> str:
        if os.path.isfile(input_path_or_text):
            with open(input_path_or_text, "r", encoding="utf-8") as fh:
                content = fh.read()
            log.info("Pipeline | Read transcript from file: %s", input_path_or_text)
            return content
        # Treat as raw string
        log.info("Pipeline | Using raw transcript string (%d chars).", len(input_path_or_text))
        return input_path_or_text

    @staticmethod
    def _ensure_output_dir(output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)

    @staticmethod
    def _write(path: str, content: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        log.info("Pipeline | Written: %s", path)

    # ── Main entry point ──────────────────────────────────────────────────────
    def run(
        self,
        input_path_or_text: str,
        output_dir: str,
    ) -> Dict[str, str]:
        """
        Execute the full pipeline.

        Returns a dict with keys:
          sanitized_transcript, chunk_summaries_json, final_summary
        mapped to their absolute file paths.
        """
        self._ensure_output_dir(output_dir)

        # ── Step 1: Read ──────────────────────────────────────────────────────
        raw_transcript = self._read_input(input_path_or_text)
        log.info(
            "Pipeline | Transcript length: %d characters.",
            len(raw_transcript),
        )

        # ── Step 2: Mask PII ──────────────────────────────────────────────────
        log.info("Pipeline | Starting PII masking …")
        sanitized, pii_mapping = mask_pii(raw_transcript)
        log.info(
            "Pipeline | PII masking done. %d entities redacted.",
            len(pii_mapping),
        )

        sanitized_path = os.path.join(output_dir, "sanitized_transcript.txt")
        self._write(sanitized_path, sanitized)

        # ── Step 3: Chunk ─────────────────────────────────────────────────────
        log.info("Pipeline | Chunking sanitized transcript …")
        chunks: List[str] = self.chunker.chunk(sanitized)
        log.info("Pipeline | %d chunk(s) produced.", len(chunks))

        if not chunks:
            log.error("Pipeline | No chunks produced — aborting.")
            raise ValueError("Transcript produced zero chunks; check input.")

        # ── Step 4: Summarize each chunk ──────────────────────────────────────
        log.info("Pipeline | Summarizing %d chunk(s) …", len(chunks))
        chunk_summaries = []
        for idx, chunk in enumerate(chunks):
            log.info(
                "Pipeline | Summarizing chunk %d/%d (~%d chars) …",
                idx + 1,
                len(chunks),
                len(chunk),
            )
            summary = summarize_chunk(chunk, idx)
            chunk_summaries.append(summary)

        summaries_path = os.path.join(output_dir, "chunk_summaries.json")
        self._write(summaries_path, json.dumps(chunk_summaries, indent=2))

        # ── Step 5: Merge ─────────────────────────────────────────────────────
        log.info("Pipeline | Merging chunk summaries into final summary …")
        final_summary = merge_summaries(chunk_summaries)

        final_path = os.path.join(output_dir, "final_summary.txt")
        self._write(final_path, final_summary)

        log.info("Pipeline | ✅ Pipeline complete. Outputs written to: %s", output_dir)
        return {
            "sanitized_transcript": os.path.abspath(sanitized_path),
            "chunk_summaries_json": os.path.abspath(summaries_path),
            "final_summary": os.path.abspath(final_path),
        }
