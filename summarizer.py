"""
summarizer.py – Per-chunk summarization via OpenAI / Azure OpenAI.

Returns structured JSON summaries with retries and exponential back-off.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict

from logger_setup import get_logger
from config import MAX_RETRIES, RETRY_BASE_DELAY, OPENAI_MODEL_DEFAULT, AZURE_API_VERSION_DEFAULT

log = get_logger(__name__)

_CHUNK_SYSTEM_PROMPT = """
You are a meeting intelligence assistant. Your task is to summarize meeting transcripts while strictly masking all PII, inferring participant roles from context, and producing a structured, role-aware summary suitable for leadership and audit review.
1. PII Masking Rules (Strict)
•	Replace all person names with anonymized identifiers: PERSON 1, PERSON 2, etc.
•	Maintain consistent mapping throughout the output.
•	Mask or generalize email addresses, phone numbers, employee IDs, and client names (use CLIENT A, CLIENT B).
•	Never expose or infer real identities.
2. Role Identification Rules (Mandatory)
•	Infer roles only from conversational context:
o	Asking for approval or providing validation → Reviewer
o	Requesting changes, enhancements, or resources → Requestor
o	Assigning tasks or making final decisions → Decision Owner
•	A participant may have multiple roles.
•	If unclear, label as Contributor.
•	Do not guess roles without evidence.
3. Output Structure
1. Meeting Overview
•	Date & Time (or “Not specified”)
•	Duration (if available)
•	Participants & Roles (e.g., PERSON 1 – Requestor)
2. Executive Recap
•	5–7 bullets STRICTLY covering objectives,Detailed what type of permision, Request  outcomes, decisions, and approval status. 
3. Key Discussion Points
•	Topic
•	Summary
•	Raised by: PERSON X (Requestor/Contributor)
•	Reviewed by: PERSON Y (Reviewer)
4. Review Feedback & Decisions
•	Reviewer feedback, approvals, rejections, or conditions
•	Decision owners (PERSON X)
5. Action Items
•	Action Item | Owner | Role | Due Date (or TBD)
6. Risks & Open Questions
•	Pending reviews, dependencies, missing inputs
7. Mentions & Key References
•	Tools, systems, deadlines, policies (anonymized)
8. Next Best Actions
•	Immediate next steps, review checkpoints, follow-ups
Quality Guidelines
Be concise, neutral, and executive-ready. Avoid verbatim transcript text. Do not include raw transcript content. Ensure PII masking and role consistency
(all PII already replaced with PERSON 1, PERSON 2, [EMAIL_REDACTED], etc.).

Your task: produce a concise, structured JSON summary of this chunk.

Rules:
- DO NOT reproduce raw transcript text.
- DO NOT speculate beyond what is stated.
- DO NOT include any PII.
- If a field has no content, use an empty list [].

Respond ONLY with a valid JSON object with these exact keys:
{
  "key_topics": ["..."],
  "decisions": ["..."],
  "action_items": [
    {"item": "...", "owner": "PERSON X or Unassigned", "due_date": "... or TBD"}
  ],
  "risks_blockers": ["..."]
}
""".strip()

_CHUNK_USER_TEMPLATE = """
Transcript chunk {index}:

{text}

Summarize this chunk now.
""".strip()


def _get_client():
    """Return an OpenAI or Azure OpenAI client based on environment variables."""
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    if azure_endpoint:
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", AZURE_API_VERSION_DEFAULT),
        )
        model = os.getenv("AZURE_OPENAI_DEPLOYMENT", OPENAI_MODEL_DEFAULT)
        log.info("Summarizer | Using Azure OpenAI endpoint.")
    else:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        model = os.getenv("OPENAI_MODEL", OPENAI_MODEL_DEFAULT)
        log.info("Summarizer | Using OpenAI API.")
    return client, model


def summarize_chunk(chunk_text: str, chunk_index: int) -> Dict[str, Any]:
    """
    Summarize a single sanitized transcript chunk.

    Returns a dict matching the structured JSON schema defined in the system
    prompt, OR an error-marker dict if all retries fail.
    """
    client, model = _get_client()
    messages = [
        {"role": "system", "content": _CHUNK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _CHUNK_USER_TEMPLATE.format(
                index=chunk_index + 1, text=chunk_text
            ),
        },
    ]

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.info(
                "Summarizer | Chunk %d — attempt %d/%d.", chunk_index + 1, attempt, MAX_RETRIES
            )
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or "{}"
            parsed: dict = json.loads(raw)
            parsed["chunk_index"] = chunk_index
            parsed["status"] = "ok"
            log.info("Summarizer | Chunk %d — summarized successfully.", chunk_index + 1)
            return parsed
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            log.warning(
                "Summarizer | Chunk %d — attempt %d failed (%s). Retrying in %.1fs.",
                chunk_index + 1,
                attempt,
                type(exc).__name__,
                delay,
            )
            time.sleep(delay)

    log.error(
        "Summarizer | Chunk %d — all %d retries exhausted. Marking as failed.",
        chunk_index + 1,
        MAX_RETRIES,
    )
    return {
        "chunk_index": chunk_index,
        "status": "error",
        "error": str(last_error),
        "key_topics": [],
        "decisions": [],
        "action_items": [],
        "risks_blockers": [],
    }
