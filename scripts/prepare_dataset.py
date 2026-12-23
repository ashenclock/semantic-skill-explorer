"""CLI to validate raw JobResQA Italian data, segment résumés, build zero-leakage splits, and export templates."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.data.annotations import (
    export_annotation_template_csv,
    generate_silver_annotations,
    save_annotations_csv,
)
from semantic_skill_explorer.data.loader import (
    compute_dataset_statistics,
    deduplicate_resumes,
    download_dataset,
    load_raw_qa_examples,
)
from semantic_skill_explorer.data.preprocessing import segment_resume
from semantic_skill_explorer.data.splits import (
    create_leakage_free_splits,
    save_split_manifest,
    verify_zero_leakage,
)
from semantic_skill_explorer.data.taxonomy import load_taxonomy
from semantic_skill_explorer.schemas import PassageRecord


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_dataset(
    config_path: str | None = None,
    force_download: bool = False,
    template_max_passages: int = 180,
) -> dict[str, object]:
    """Run the full end-to-end Italian JobResQA data preparation pipeline."""
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]

    raw_path = resolve_path(ds_cfg["raw_path"])
    processed_dir = resolve_path(ds_cfg["processed_dir"])
    annotations_dir = resolve_path(ds_cfg["annotations_dir"])
    taxonomy_path = resolve_path(cfg["taxonomy"]["path"])

    download_dataset(ds_cfg["source_url"], raw_path, force=force_download)
    examples = load_raw_qa_examples(raw_path)
    resumes = deduplicate_resumes(examples)

    passages: list[PassageRecord] = []
    for res in resumes:
        res_passages = segment_resume(
            resume_id=res.resume_id,
            text=res.text,
            group_id=res.group_id,
            source="jobresqa",
        )
        for p in res_passages:
            if res.text[p.char_start : p.char_end] != p.text:
                raise AssertionError(
                    f"Span mismatch for passage {p.passage_id}: offsets do not match source résumé text"
                )
        passages.extend(res_passages)

    manifest = create_leakage_free_splits(
        resumes=resumes,
        test_resume_count=int(ds_cfg.get("test_resume_count", 25)),
        n_folds=int(ds_cfg.get("dev_folds", 5)),
        seed=int(ds_cfg.get("split_seed", 42)),
    )
    leakage_report = verify_zero_leakage(manifest, examples, passages=passages)

    stats = compute_dataset_statistics(examples, resumes, passages=passages)
    stats["split_verification"] = leakage_report

    # Save processed JSON artifacts.
    processed_dir.mkdir(parents=True, exist_ok=True)
    _write_json(processed_dir / "qa_examples.json", [e.model_dump(mode="json") for e in examples])
    _write_json(processed_dir / "resumes.json", [r.model_dump(mode="json") for r in resumes])
    _write_json(processed_dir / "passages.json", [p.model_dump(mode="json") for p in passages])
    save_split_manifest(manifest, processed_dir / "splits.json")
    _write_json(processed_dir / "dataset_stats.json", stats)

    # Load validated ESCO taxonomy & export annotation templates + silver labels.
    skills = load_taxonomy(taxonomy_path)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    dev_set = set(manifest.dev_resume_ids)
    test_set = set(manifest.test_resume_ids)
    dev_passages = [p for p in passages if p.resume_id in dev_set]
    test_passages = [p for p in passages if p.resume_id in test_set]

    export_annotation_template_csv(
        passages=passages,
        skills=skills,
        dest=annotations_dir / "human_annotation_template.csv",
        max_passages=template_max_passages,
    )
    export_annotation_template_csv(
        passages=dev_passages,
        skills=skills,
        dest=annotations_dir / "human_annotation_template_dev.csv",
        max_passages=None,
    )
    export_annotation_template_csv(
        passages=test_passages,
        skills=skills,
        dest=annotations_dir / "human_annotation_template_test.csv",
        max_passages=None,
    )

    silver_records = generate_silver_annotations(passages=passages, skills=skills)
    save_annotations_csv(silver_records, annotations_dir / "silver_labels.csv")

    # Never overwrite an existing human_gold_annotations.csv with real researcher annotations.
    gold_path = annotations_dir / "human_gold_annotations.csv"
    if not gold_path.exists():
        save_annotations_csv([], gold_path)

    silver_summary: dict[str, dict[str, int]] = {}
    for s in skills:
        s_recs = [r for r in silver_records if r.skill_id == s.skill_id]
        exp_counts = collections.Counter(r.evidence_explicitness for r in s_recs)
        silver_summary[s.skill_id] = {
            "total": len(s_recs),
            "positive": sum(r.label for r in s_recs),
            "explicit": exp_counts["explicit"],
            "implicit": exp_counts["implicit"],
            "none": exp_counts["none"],
        }
    stats["silver_annotation_summary"] = silver_summary
    _write_json(processed_dir / "dataset_stats.json", stats)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Italian JobResQA dataset, zero-leakage splits, and annotation files."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw jobresqa.it.tsv even if already present.",
    )
    parser.add_argument(
        "--template-max-passages",
        type=int,
        default=180,
        help="Max stratified passages in the main human_annotation_template.csv.",
    )
    args = parser.parse_args()
    stats = prepare_dataset(
        config_path=args.config,
        force_download=args.force_download,
        template_max_passages=args.template_max_passages,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
