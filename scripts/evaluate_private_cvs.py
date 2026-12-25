#!/usr/bin/env python3
"""Offline, GDPR-safe evaluator for anonymized real Italian PDF/TXT résumés.

Scans `data/private_eval/` (strictly gitignored), extracts text via PyMuPDF, flags any
residual PII patterns (email, phone, Italian fiscal code), checks real layout health,
and runs zero-GPU local lexical ESCO evidence scoring without sending data anywhere.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import pymupdf

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.models.lexical import ExactKeywordMatcher, TfidfCosineMatcher
from semantic_skill_explorer.schemas import PassageRecord

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+39\s?)?(?:3\d{2}[\s.-]?\d{6,7}|0\d{1,3}[\s.-]?\d{5,8})")
CF_RE = re.compile(r"\b[A-Z]{6}\d{2}[A-Z]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE)


def scan_pii_warnings(text: str) -> list[str]:
    warnings: list[str] = []
    if EMAIL_RE.search(text):
        warnings.append("possible_email_detected")
    if PHONE_RE.search(text):
        warnings.append("possible_phone_detected")
    if CF_RE.search(text):
        warnings.append("possible_codice_fiscale_detected")
    return warnings


def segment_simple(cv_id: str, text: str) -> list[PassageRecord]:
    chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if len(c.strip()) >= 20]
    passages: list[PassageRecord] = []
    cursor = 0
    for idx, chunk in enumerate(chunks, start=1):
        start = max(cursor, text.find(chunk, cursor))
        end = start + len(chunk)
        cursor = end
        passages.append(
            PassageRecord(
                passage_id=f"{cv_id}_p{idx:03d}",
                resume_id=cv_id,
                group_id=cv_id,
                passage_index=idx - 1,
                section="ESTRATTO",
                text=chunk,
                normalized_text=chunk.lower(),
                char_start=start,
                char_end=end,
                word_count=len(chunk.split()),
            )
        )
    return passages


def main() -> None:
    cfg = load_config("configs/default.yaml")
    skills = load_taxonomy(resolve_path(cfg["taxonomy"]["path"]))
    private_dir = resolve_path("data/private_eval")
    files = sorted(p for p in private_dir.glob("*") if p.suffix.lower() in (".pdf", ".txt") and p.name != "README.md")

    if not files:
        print("No local PDF/TXT files found in data/private_eval/. Drop anonymized CVs there and re-run.")
        return

    reports = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            with pymupdf.open(path) as doc:
                text = "\n\n".join(page.get_text("text") for page in doc)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        pii = scan_pii_warnings(text)
        passages = segment_simple(path.stem, text)
        kw = ExactKeywordMatcher()
        kw.fit(passages)
        tf = TfidfCosineMatcher()
        tf.fit(passages)
        skill_hits = {}
        for sk in skills:
            q = sk.query_text("full_indicators")
            tf_top = tf.retrieve(q, top_k=2)
            kw_top = kw.retrieve(sk.query_text("labels_synonyms"), top_k=2)
            skill_hits[sk.skill_id] = {
                "tfidf_top_score": round(tf_top[0].score, 4) if tf_top else 0.0,
                "tfidf_top_snippet": tf_top[0].text[:160] if tf_top else "",
                "keyword_matched": bool(kw_top and kw_top[0].score > 0),
            }
        reports.append({
            "file": path.name,
            "chars_extracted": len(text),
            "n_passages": len(passages),
            "layout_ok": len(passages) >= 3 and len(text) >= 200,
            "pii_warnings": pii,
            "skills": skill_hits,
        })

    out_path = private_dir / "private_eval_report.json"
    out_path.write_text(
        json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "n_files": len(reports), "reports": reports}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Evaluated {len(reports)} private CVs locally (zero data sent externally). Saved: {out_path}")


if __name__ == "__main__":
    main()
