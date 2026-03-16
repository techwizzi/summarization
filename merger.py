"""
merger.py – Merges per-chunk summaries into a final, executive-ready summary.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from logger_setup import get_logger
from config import MAX_RETRIES, RETRY_BASE_DELAY, OPENAI_MODEL_DEFAULT, AZURE_API_VERSION_DEFAULT

log = get_logger(__name__)

_MERGE_SYSTEM_PROMPT = """
You are a senior meeting intelligence analyst.

You will receive a list of structured JSON summaries, each covering a portion of the same
SANITIZED meeting transcript (all PII replaced with PERSON 1, PERSON 2, [EMAIL_REDACTED], etc.).

Your task: produce ONE final, coherent, executive-ready summary following this EXACT structure:

---
## 1. Meeting Overview
- **Date & Time:** (extract if mentioned, else "Not specified")
- **Duration:** (extract if mentioned, else "Not specified")
- **Participants & Roles:**
  - PERSON 1 – <inferred role: Requestor / Reviewer / Decision Owner / Contributor>
  - PERSON 2 – ...

## 2. Executive Recap
(5–7 bullet points covering objectives, key permissions/requests, outcomes, decisions, and approval status)

## 3. Key Discussion Points
| Topic | Summary | Raised By | Reviewed By |
|-------|---------|-----------|-------------|
| ...   | ...     | PERSON X (Role) | PERSON Y (Role) |

## 4. Review Feedback & Decisions
- <Reviewer feedback, approvals, rejections, conditions, decision owners>

## 5. Action Items
| Action Item | Owner | Role | Due Date |
|-------------|-------|------|----------|
| ...         | PERSON X | Role | TBD |

## 6. Risks & Open Questions
- <Pending reviews, dependencies, missing inputs>

## 7. Mentions & Key References
- <Tools, systems, deadlines, policies — keep anonymized>

## 8. Next Best Actions
- <Immediate next steps, review checkpoints, follow-ups>
---

Rules:
- Deduplicate repeated points across chunks.
- If two chunks contradict each other, note: "(needs clarification)".
- DO NOT reproduce raw transcript text.
- DO NOT include PII.
- Be concise, neutral, and professional.
""".strip()


def _get_client():
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    if azure_endpoint:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", AZURE_API_VERSION_DEFAULT),
        )
        model = os.getenv("AZURE_OPENAI_DEPLOYMENT", OPENAI_MODEL_DEFAULT)
    else:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        model = os.getenv("OPENAI_MODEL", OPENAI_MODEL_DEFAULT)
    return client, model


def merge_summaries(chunk_summaries: List[Dict[str, Any]]) -> str:
    """
    Merge a list of per-chunk summary dicts into one final markdown summary string.
    Retries with exponential back-off on API errors.
    """
    # Filter out failed chunks and warn
    failed = [c for c in chunk_summaries if c.get("status") == "error"]
    good = [c for c in chunk_summaries if c.get("status") != "error"]
    if failed:
        log.warning(
            "Merger | %d chunk(s) failed and will be excluded from final merge: %s",
            len(failed),
            [c["chunk_index"] for c in failed],
        )

    log.info("Merger | Merging %d successful chunk summaries.", len(good))

    user_content = json.dumps(good, indent=2)
    messages = [
        {"role": "system", "content": _MERGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Here are the chunk summaries to merge:\n\n{user_content}",
        },
    ]

    client, model = _get_client()
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.info("Merger | Merge attempt %d/%d.", attempt, MAX_RETRIES)
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
            )
            result = response.choices[0].message.content or ""
            log.info("Merger | Final summary generated successfully.")
            return result
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            log.warning(
                "Merger | Attempt %d failed (%s). Retrying in %.1fs.",
                attempt,
                type(exc).__name__,
                delay,
            )
            time.sleep(delay)

    error_msg = f"[MERGE FAILED after {MAX_RETRIES} retries: {last_error}]"
    log.error("Merger | %s", error_msg)
    return error_msg
