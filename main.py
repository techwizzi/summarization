"""
main.py – CLI entry point for the meeting transcript summarization pipeline.

Usage
-----
    python main.py --input transcript.txt --out ./out
    python main.py --input transcript.txt          # uses default output dir
"""
from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # Load .env before anything else

from config import DEFAULT_OUTPUT_DIR
from logger_setup import get_logger
from pipeline import MeetingTranscriptPipeline

log = get_logger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enterprise meeting transcript summarizer with PII masking."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a .txt transcript file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # ── Resolve input ─────────────────────────────────────────────────────────
    if args.input == "-":
        log.info("main | Reading transcript from stdin …")
        transcript_input = sys.stdin.read()
    else:
        if not os.path.isfile(args.input):
            log.error("main | Input file not found: %s", args.input)
            sys.exit(1)
        transcript_input = args.input  # pipeline will read the file

    # ── Run pipeline ──────────────────────────────────────────────────────────
    log.info("main | Output directory: %s", args.out)
    pipeline = MeetingTranscriptPipeline()

    try:
        outputs = pipeline.run(transcript_input, args.out)
    except Exception as exc:  # noqa: BLE001
        log.error("main | Pipeline failed: %s", exc)
        sys.exit(2)

    # ── Print output paths ────────────────────────────────────────────────────
    print("\n✅  Pipeline complete. Output files:")
    for label, path in outputs.items():
        print(f"   {label:<30} → {path}")


if __name__ == "__main__":
    main()
