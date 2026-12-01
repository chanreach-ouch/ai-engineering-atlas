"""Khmer & bilingual document preprocessing, CER/WER metrics, and structured extraction."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

KHMER_DIGIT_TRANS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


class ExtractedInvoice(BaseModel):
    doc_id: str = Field(pattern=r"^INV-\d{4}$")
    amount_usd: float = Field(ge=0.0)
    currency: str = "USD"


def normalize_khmer_text(text: str) -> str:
    """Apply Unicode NFC normalization, ZWSP cleanup, and Khmer-to-ASCII numerals."""
    norm = unicodedata.normalize("NFC", text)
    norm = norm.replace("\u200b", " ")
    norm = norm.translate(KHMER_DIGIT_TRANS)
    return re.sub(r"\s+", " ", norm).strip()


def edit_distance(seq_a, seq_b) -> int:
    """Compute Levenshtein edit distance over character or word sequences."""
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_cer_wer(pred: str, ref: str) -> dict[str, float]:
    """Return normalized Character Error Rate (CER) and Word Error Rate (WER)."""
    p_norm, r_norm = normalize_khmer_text(pred), normalize_khmer_text(ref)
    cer = edit_distance(p_norm, r_norm) / max(len(r_norm), 1)
    pw, rw = p_norm.split(), r_norm.split()
    wer = edit_distance(pw, rw) / max(len(rw), 1)
    return {"cer": float(cer), "wer": float(wer)}


def extract_invoice_fields(ocr_text: str) -> ExtractedInvoice:
    """Parse structured invoice JSON fields deterministically after Khmer normalization."""
    clean = normalize_khmer_text(ocr_text)
    m_id = re.search(r"(INV-\d{4})", clean)
    m_amt = re.search(r"TOTAL[:\s]+(\d+(?:\.\d+)?)\s*USD", clean, re.IGNORECASE)
    if not m_id or not m_amt:
        raise ValueError(f"Could not extract required fields from: {clean!r}")
    return ExtractedInvoice(doc_id=m_id.group(1), amount_usd=float(m_amt.group(1)), currency="USD")
