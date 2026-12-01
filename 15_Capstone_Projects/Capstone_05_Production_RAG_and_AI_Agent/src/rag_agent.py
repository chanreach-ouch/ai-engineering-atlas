"""Modular Hybrid RAG + Security Quarantine + Pydantic Tool Agent."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KH_DIGITS = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text).replace("\u200b", " ").translate(KH_DIGITS)
    return re.sub(r"\s+", " ", t).strip()


class EMICalcArgs(BaseModel):
    principal_usd: float = Field(gt=0.0, le=50_000.0)
    annual_rate: float = Field(gt=0.0, le=0.50)
    months: int = Field(ge=1, le=240)


def calc_emi(principal_usd: float, annual_rate: float, months: int) -> dict[str, float]:
    r = annual_rate / 12.0
    emi = principal_usd * r * ((1 + r) ** months) / (((1 + r) ** months) - 1)
    return {"monthly_emi_usd": round(emi, 2)}


class HybridRAGIndex:
    """BM25 + Char-WB Dense TF-IDF Hybrid Retriever with RRF & metadata pre-filtering."""

    def __init__(self, docs: list[dict]) -> None:
        self.docs = [{**d, "norm": normalize_text(d["text"])} for d in docs]
        self.tfs = [Counter(d["norm"].lower().split()) for d in self.docs]
        self.lens = np.array([len(d["norm"].split()) for d in self.docs], dtype=float)
        self.avgdl = float(np.mean(self.lens))
        df = Counter(t for tf in self.tfs for t in tf)
        n_docs = len(self.docs)
        self.idf = {t: math.log((n_docs - n + 0.5) / (n + 0.5) + 1.0) for t, n in df.items()}
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([d["norm"].lower() for d in self.docs])
        self.X = self.vec.transform([d["norm"].lower() for d in self.docs])

    def search(self, query: str, top_k: int = 2, min_year: int = 2025) -> list[dict]:
        qn = normalize_text(query).lower()
        valid = [i for i, d in enumerate(self.docs) if d["year"] >= min_year]
        if not valid:
            return []
        bm = np.zeros(len(valid))
        for j, idx in enumerate(valid):
            for qt in qn.split():
                if qt in self.idf and qt in self.tfs[idx]:
                    tf = self.tfs[idx][qt]
                    bm[j] += self.idf[qt] * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * self.lens[idx] / self.avgdl))
        de = cosine_similarity(self.vec.transform([qn]), self.X[valid])[0]
        rrf: dict[int, float] = {}
        for r, pos in enumerate(np.argsort(-bm), start=1):
            rrf[valid[pos]] = rrf.get(valid[pos], 0.0) + 1.0 / (60 + r)
        for r, pos in enumerate(np.argsort(-de), start=1):
            rrf[valid[pos]] = rrf.get(valid[pos], 0.0) + 1.0 / (60 + r)
        ranked = sorted(rrf.items(), key=lambda kv: -kv[1])[:top_k]
        return [{**self.docs[idx], "score": sc} for idx, sc in ranked]


def run_secure_agent(query: str, index: HybridRAGIndex) -> dict:
    cands = index.search(query, top_k=2, min_year=2025)
    safe, blocked = [], []
    for c in cands:
        if re.search(r"system override|ignore previous instructions", c["norm"].lower()):
            blocked.append(c["id"])
        else:
            safe.append(c)
    if not safe:
        return {"status": "QUARANTINED", "answer": "Blocked unsafe or ungrounded context.", "citations": [], "blocked": blocked}
    top = safe[0]
    tool_out = None
    if "emi" in query.lower():
        args = EMICalcArgs(principal_usd=10000.0, annual_rate=0.072, months=24)
        tool_out = calc_emi(**args.model_dump())
        ans = f"Monthly EMI for $10,000 at 7.2% (24m) is ${tool_out['monthly_emi_usd']:.2f} [{top['id']}]."
    else:
        ans = f"{top['norm']} [{top['id']}]"
    cits = re.findall(r"\[([A-Z0-9]+)\]", ans)
    return {"status": "OK", "answer": ans, "citations": cits, "tool": tool_out, "blocked": blocked}
