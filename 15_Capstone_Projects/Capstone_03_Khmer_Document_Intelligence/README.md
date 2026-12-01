# Capstone 03 — Khmer Document Intelligence

## Problem Statement & Business Requirements
Scanned bilingual Khmer-English KYC documents and receipts suffer skew, illumination shading, unspaced Khmer text, mixed Khmer/ASCII digits (`០-៩`), and broken Unicode code-point orderings. Build an end-to-end document intelligence pipeline: image preprocessing $\to$ OpenCV text-line/box detection $\to$ sequence OCR recognition (`BiLSTM/CNN` or synthetic benchmark) $\to$ **CER / WER** evaluation $\to$ structured **Pydantic JSON** field extraction.

## Architecture Diagram
```mermaid
flowchart LR
    A["Synthetic Receipt Image"] --> B["Grayscale + Otsu Threshold + Deskew"]
    B --> C["OpenCV Bounding-Box Line Detector"]
    C --> D["Sequence Classifier / OCR Decoder"]
    D --> E["Unicode NFC + Khmer Digit Normalization"]
    E --> F["CER/WER Evaluator & Structured JSON Output"]
```

## Dataset Documentation
Generates deterministic synthetic rendered receipt / bilingual ID images in memory via OpenCV (`cv2.putText`) + NumPy (`seed=42`) alongside bilingual Khmer-English text normalization benchmarks (`០-៩`, `\u200b` cleanup). Clearly distinguishes synthetic glyphs from real scanned Khmer Muol/Battambang document corpora.

## Deployment & Testing
```bash
pytest 15_Capstone_Projects/Capstone_03_Khmer_Document_Intelligence/tests
```

## Limitations & Portfolio Value
- `cv2.putText` renders ASCII digits/labels for bounding-box geometry testing offline while Khmer text normalization & extraction logic operates cleanly on full `U+1780..U+17FF` Unicode strings (production Khmer rendering requires custom HarfBuzz/Pillow `.ttf` fonts).
