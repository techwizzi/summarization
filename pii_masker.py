"""
pii_masker.py – PII masking for meeting transcripts.
You are a meeting intelligence assistant. Your task is to strictly masking all PII, inferring participant roles from context.
Masks:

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
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

from logger_setup import get_logger

log = get_logger(__name__)

# ── Regex patterns ─────────────────────────────────────────────────────────────
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?:\+?\d[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}"
)
_EMP_ID_RE = re.compile(r"\bEMP[-]?\d{4,6}\b", re.IGNORECASE)
# Speaker label: "Name:" or "Name (Title):" at line start or after newline
_SPEAKER_RE = re.compile(
    r"(?:^|\n)([A-Z][a-zA-Z\-\']+(?:\s[A-Z][a-zA-Z\-\']+)*)(?:\s*\([^)]*\))?\s*:",
)
# Generic "Client X" or proper-noun clusters that look like org names
_CLIENT_RE = re.compile(
    r"\b(?:Client|client)\s+([A-Z][A-Za-z0-9\s&]+?)(?=\s*[,\.;:\n]|$)"
)


def _build_person_map(text: str) -> Dict[str, str]:
    """Extract unique speaker names and map them to PERSON 1, PERSON 2 …"""
    seen: dict[str, str] = {}
    counter = 1
    for m in _SPEAKER_RE.finditer(text):
        raw_name = m.group(1).strip()
        if raw_name not in seen:
            seen[raw_name] = f"PERSON {counter}"
            counter += 1
    log.info("PII | Detected %d unique speaker name(s).", len(seen))
    return seen


def _build_client_map(text: str) -> Dict[str, str]:
    """Map client names to CLIENT A, CLIENT B …"""
    seen: dict[str, str] = {}
    labels = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for m in _CLIENT_RE.finditer(text):
        name = m.group(1).strip()
        if name and name not in seen:
            seen[name] = f"CLIENT {next(labels)}"
    log.info("PII | Detected %d unique client name(s).", len(seen))
    return seen


def mask_pii(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Mask all PII in *text* and return:
      (sanitized_text, mapping_dict)

    mapping_dict keys: original value → replacement label
    """
    mapping: dict[str, str] = {}

    # 1. Emails
    for m in _EMAIL_RE.finditer(text):
        mapping[m.group()] = "[EMAIL_REDACTED]"

    # 2. Phone numbers
    for m in _PHONE_RE.finditer(text):
        mapping[m.group().strip()] = "[PHONE_REDACTED]"

    # 3. Employee IDs
    for m in _EMP_ID_RE.finditer(text):
        mapping[m.group()] = "[EMP_ID_REDACTED]"

    # 4. Person names
    person_map = _build_person_map(text)
    mapping.update(person_map)

    # 5. Client names
    client_map = _build_client_map(text)
    mapping.update(client_map)

    sanitized = text

    # Apply client map first (longer tokens before shorter ones)
    for original, replacement in sorted(client_map.items(), key=lambda x: -len(x[0])):
        sanitized = sanitized.replace(original, replacement)

    # Apply person map: replace speaker labels AND inline occurrences
    for original, replacement in sorted(person_map.items(), key=lambda x: -len(x[0])):
        # Replace "Name (Title):" patterns
        sanitized = re.sub(
            rf"(?<![\w])({re.escape(original)})(\s*\([^)]*\))?\s*:",
            lambda mo, r=replacement: f"{r}:",
            sanitized,
        )
        # Replace remaining inline occurrences (word-boundary safe)
        sanitized = re.sub(
            rf"\b{re.escape(original)}\b",
            replacement,
            sanitized,
        )

    # Apply email / phone / emp-id replacements
    for original, replacement in mapping.items():
        if replacement not in ("[EMAIL_REDACTED]", "[PHONE_REDACTED]", "[EMP_ID_REDACTED]"):
            continue
        sanitized = sanitized.replace(original, replacement)

    log.info("PII | Masking complete. Total substitutions: %d.", len(mapping))
    return sanitized, mapping
