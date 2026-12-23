"""Dataset downloading, strict schema validation, résumé deduplication, and corpus statistics."""

from __future__ import annotations

import collections
import csv
import hashlib
import statistics
from pathlib import Path
from typing import Any

import httpx

from semantic_skill_explorer.data.preprocessing import PLACEHOLDER_PATTERN
from semantic_skill_explorer.schemas import PassageRecord, QAExample, ResumeRecord

REQUIRED_COLUMNS: list[str] = [
    "example_id",
    "resume_id",
    "resume",
    "jd_id",
    "jd",
    "question",
    "short_answer",
    "explanation",
    "notes",
    "complexity_level",
    "language",
]

VALID_COMPLEXITY_LEVELS: frozenset[str] = frozenset({"Basic", "Intermediate", "Complex"})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def download_dataset(url: str, dest: Path, force: bool = False) -> Path:
    """Download Italian JobResQA TSV to `dest` if absent or when `force=True`."""
    target = Path(dest)
    if target.exists() and target.stat().st_size > 0 and not force:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    response = httpx.get(url, follow_redirects=True, timeout=60.0)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Downloaded empty response from {url}")

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_bytes(response.content)
    tmp_path.replace(target)
    return target


def load_raw_qa_examples(tsv_path: Path) -> list[QAExample]:
    """Load and strictly validate Italian JobResQA TSV rows into `QAExample` models."""
    path = Path(tsv_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset TSV not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"TSV file has no header row: {path}")

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required TSV columns: {missing_cols}")

        examples: list[QAExample] = []
        seen_example_ids: set[str] = set()

        for row_idx, row in enumerate(reader, start=2):
            for required_id_field in ("example_id", "resume_id", "jd_id"):
                val = (row.get(required_id_field) or "").strip()
                if not val:
                    raise ValueError(f"Row {row_idx}: empty required ID field '{required_id_field}'")

            example_id = row["example_id"].strip()
            if example_id in seen_example_ids:
                raise ValueError(f"Row {row_idx}: duplicate example_id '{example_id}'")
            seen_example_ids.add(example_id)

            for required_text_field in ("resume", "jd", "question", "short_answer", "explanation"):
                if not (row.get(required_text_field) or "").strip():
                    raise ValueError(
                        f"Row {row_idx} (example_id={example_id}): empty '{required_text_field}'"
                    )

            language = (row.get("language") or "").strip().lower()
            if language != "it":
                raise ValueError(
                    f"Row {row_idx} (example_id={example_id}): expected language=='it', got {language!r}"
                )

            complexity = (row.get("complexity_level") or "").strip()
            if complexity not in VALID_COMPLEXITY_LEVELS:
                raise ValueError(
                    f"Row {row_idx} (example_id={example_id}): invalid complexity_level {complexity!r}; "
                    f"expected one of {sorted(VALID_COMPLEXITY_LEVELS)}"
                )

            examples.append(
                QAExample(
                    example_id=example_id,
                    resume_id=row["resume_id"].strip(),
                    jd_id=row["jd_id"].strip(),
                    resume=row["resume"],
                    jd=row["jd"],
                    question=row["question"].strip(),
                    short_answer=row["short_answer"].strip(),
                    explanation=row["explanation"].strip(),
                    notes=(row.get("notes") or "").strip(),
                    complexity_level=complexity,  # type: ignore[arg-type]
                    language="it",
                )
            )

    if not examples:
        raise ValueError(f"Dataset TSV contains zero valid rows: {path}")
    return examples


def deduplicate_resumes(examples: list[QAExample]) -> list[ResumeRecord]:
    """Deduplicate résumés by `resume_id` and assign connected-component `group_id`s.

    Connected components link:
      - `resume_id <-> jd_id` (ensuring résumés sharing a Job Description stay in the same group)
      - `resume_id <-> resume_text_sha256` (ensuring identical résumé texts under distinct IDs stay grouped)
    """
    if not examples:
        return []

    resume_texts: dict[str, str] = {}
    resume_hashes: dict[str, str] = {}
    resume_jd_ids: dict[str, list[str]] = collections.defaultdict(list)
    resume_example_ids: dict[str, list[str]] = collections.defaultdict(list)
    resume_complexity: dict[str, collections.Counter[str]] = collections.defaultdict(
        collections.Counter
    )

    adj: dict[tuple[str, str], set[tuple[str, str]]] = collections.defaultdict(set)

    for ex in examples:
        rid = ex.resume_id
        r_hash = _sha256_text(ex.resume)
        if rid not in resume_texts:
            resume_texts[rid] = ex.resume
            resume_hashes[rid] = r_hash
        elif resume_hashes[rid] != r_hash:
            raise ValueError(
                f"Inconsistent résumé text detected for resume_id={rid!r} (example_id={ex.example_id})"
            )

        if ex.jd_id not in resume_jd_ids[rid]:
            resume_jd_ids[rid].append(ex.jd_id)
        resume_example_ids[rid].append(ex.example_id)
        resume_complexity[rid][ex.complexity_level] += 1

        r_node = ("R", rid)
        j_node = ("J", ex.jd_id)
        h_node = ("H", r_hash)
        adj[r_node].add(j_node)
        adj[j_node].add(r_node)
        adj[r_node].add(h_node)
        adj[h_node].add(r_node)

    # Extract connected components deterministically.
    visited: set[tuple[str, str]] = set()
    raw_components: list[list[str]] = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        stack = [node]
        comp_resumes: list[str] = []
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            if curr[0] == "R":
                comp_resumes.append(curr[1])
            stack.extend(adj[curr] - visited)
        if comp_resumes:
            raw_components.append(sorted(comp_resumes))

    raw_components.sort(key=lambda rids: rids[0])
    resume_to_group: dict[str, str] = {}
    for comp_idx, comp_rids in enumerate(raw_components):
        gid = f"grp_{comp_idx:03d}"
        for rid in comp_rids:
            resume_to_group[rid] = gid

    records: list[ResumeRecord] = []
    for rid in sorted(resume_texts.keys()):
        text = resume_texts[rid]
        records.append(
            ResumeRecord(
                resume_id=rid,
                text=text,
                text_sha256=resume_hashes[rid],
                char_count=len(text),
                word_count=len(text.split()),
                jd_ids=sorted(resume_jd_ids[rid]),
                example_ids=resume_example_ids[rid],
                complexity_counts=dict(sorted(resume_complexity[rid].items())),
                group_id=resume_to_group[rid],
            )
        )
    return records


def _summary_stats(values: list[int | float]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(float(statistics.mean(values)), 2),
        "median": round(float(statistics.median(values)), 2),
    }


def compute_dataset_statistics(
    examples: list[QAExample],
    resumes: list[ResumeRecord],
    passages: list[PassageRecord] | None = None,
) -> dict[str, Any]:
    """Compute transparent corpus statistics, duplicate checks, and data-integrity anomalies."""
    resume_hash_to_ids: dict[str, list[str]] = collections.defaultdict(list)
    for res in resumes:
        resume_hash_to_ids[res.text_sha256].append(res.resume_id)
    duplicate_resume_hash_groups = {
        h: sorted(rids) for h, rids in resume_hash_to_ids.items() if len(rids) > 1
    }

    jd_id_to_hashes: dict[str, set[str]] = collections.defaultdict(set)
    jd_hash_to_ids: dict[str, set[str]] = collections.defaultdict(set)
    jd_to_resumes: dict[str, set[str]] = collections.defaultdict(set)
    complexity_counts: collections.Counter[str] = collections.Counter()
    language_counts: collections.Counter[str] = collections.Counter()

    for ex in examples:
        jh = _sha256_text(ex.jd)
        jd_id_to_hashes[ex.jd_id].add(jh)
        jd_hash_to_ids[jh].add(ex.jd_id)
        jd_to_resumes[ex.jd_id].add(ex.resume_id)
        complexity_counts[ex.complexity_level] += 1
        language_counts[ex.language] += 1

    jd_id_hash_anomalies = {
        jid: len(hashes)
        for jid, hashes in sorted(jd_id_to_hashes.items())
        if len(hashes) > 1
    }
    shared_jd_ids = {
        jid: sorted(rids)
        for jid, rids in sorted(jd_to_resumes.items())
        if len(rids) > 1
    }

    group_to_resumes: dict[str, list[str]] = collections.defaultdict(list)
    for res in resumes:
        group_to_resumes[res.group_id].append(res.resume_id)
    multi_resume_groups = {
        gid: sorted(rids) for gid, rids in sorted(group_to_resumes.items()) if len(rids) > 1
    }

    placeholder_counts: collections.Counter[str] = collections.Counter()
    for res in resumes:
        for match in PLACEHOLDER_PATTERN.findall(res.text):
            placeholder_counts[match] += 1

    anomalies_summary: list[str] = []
    if len(jd_id_to_hashes) != len(jd_hash_to_ids):
        anomalies_summary.append(
            f"JD ID vs text hash mismatch: {len(jd_id_to_hashes)} unique jd_ids map to "
            f"{len(jd_hash_to_ids)} unique JD text SHA-256 hashes "
            f"(jd_ids with multiple distinct texts: {jd_id_hash_anomalies})."
        )
    if shared_jd_ids:
        anomalies_summary.append(
            f"Shared Job Descriptions across résumés: {len(shared_jd_ids)} jd_ids are linked to "
            f"multiple résumés ({shared_jd_ids}), grouped into connected components to prevent leakage."
        )
    if duplicate_resume_hash_groups:
        anomalies_summary.append(
            f"Identical résumé text across distinct IDs: {duplicate_resume_hash_groups}."
        )

    stats: dict[str, Any] = {
        "total_qa_examples": len(examples),
        "unique_resume_ids": len(resumes),
        "unique_resume_text_hashes": len(resume_hash_to_ids),
        "duplicate_resume_hash_groups": duplicate_resume_hash_groups,
        "unique_jd_ids": len(jd_id_to_hashes),
        "unique_jd_text_hashes": len(jd_hash_to_ids),
        "jd_id_hash_anomalies": jd_id_hash_anomalies,
        "shared_jd_ids": shared_jd_ids,
        "connected_components_count": len(group_to_resumes),
        "multi_resume_groups_count": len(multi_resume_groups),
        "multi_resume_groups": multi_resume_groups,
        "complexity_counts": dict(sorted(complexity_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "examples_per_resume": _summary_stats([len(r.example_ids) for r in resumes]),
        "resume_char_length": _summary_stats([r.char_count for r in resumes]),
        "resume_word_count": _summary_stats([r.word_count for r in resumes]),
        "placeholder_total_occurrences": int(sum(placeholder_counts.values())),
        "placeholder_unique_types": len(placeholder_counts),
        "placeholder_top_frequencies": dict(placeholder_counts.most_common(25)),
        "anomalies_summary": anomalies_summary,
    }

    if passages is not None:
        passages_per_resume: collections.Counter[str] = collections.Counter(
            p.resume_id for p in passages
        )
        section_dist: collections.Counter[str] = collections.Counter(p.section for p in passages)
        stats["passage_stats"] = {
            "total_passages": len(passages),
            "passages_per_resume": _summary_stats(
                [passages_per_resume.get(r.resume_id, 0) for r in resumes]
            ),
            "passage_word_count": _summary_stats([p.word_count for p in passages]),
            "section_distribution": dict(section_dist.most_common()),
        }

    return stats
