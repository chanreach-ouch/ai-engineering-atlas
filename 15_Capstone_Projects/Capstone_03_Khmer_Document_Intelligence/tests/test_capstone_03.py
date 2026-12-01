"""Unit tests for Capstone 03 Khmer Document Intelligence."""

import sys
from pathlib import Path

CAP_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(CAP_SRC))

from doc_ocr_pipeline import compute_cer_wer, extract_invoice_fields, normalize_khmer_text


def test_khmer_normalization_and_digits():
    raw = "វិក្កយបត្រ\u200b INV-២០២៦  TOTAL: ១២៥.50 USD"
    clean = normalize_khmer_text(raw)
    assert "INV-2026" in clean and "125.50 USD" in clean


def test_cer_wer_zero_on_exact():
    res = compute_cer_wer("INV-2026 ១០០ USD", "INV-2026 100 USD")
    assert res["cer"] == 0.0 and res["wer"] == 0.0


def test_structured_extraction():
    inv = extract_invoice_fields("វិក្កយបត្រ INV-១០៤២ TOTAL: ២៥០.00 USD")
    assert inv.doc_id == "INV-1042" and inv.amount_usd == 250.0
