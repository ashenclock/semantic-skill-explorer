"""Shared Pydantic v2 data contracts across data, models, evaluation, ATS, and app layers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class QAExample(BaseModel):
    """Single validated row from Italian JobResQA (`jobresqa.it.tsv`)."""

    example_id: str
    resume_id: str
    jd_id: str
    resume: str
    jd: str
    question: str
    short_answer: str
    explanation: str
    notes: str = ""
    complexity_level: Literal["Basic", "Intermediate", "Complex"]
    language: str = "it"


class ResumeRecord(BaseModel):
    """Deduplicated Italian résumé record linked to its Job Description(s)."""

    resume_id: str
    text: str
    text_sha256: str
    char_count: int
    word_count: int
    jd_ids: list[str] = Field(default_factory=list)
    example_ids: list[str] = Field(default_factory=list)
    complexity_counts: dict[str, int] = Field(default_factory=dict)
    group_id: str = ""


class PassageRecord(BaseModel):
    """Segmented textual unit (section-aware passage) from an Italian résumé."""

    passage_id: str
    resume_id: str
    group_id: str
    section: str = "GENERALE"
    passage_index: int
    text: str
    normalized_text: str
    contextual_text: str = ""
    char_start: int
    char_end: int
    word_count: int
    source: Literal["jobresqa", "uploaded", "synthetic"] = "jobresqa"


class SplitManifest(BaseModel):
    """Zero-leakage partition manifest grouping linked resumes & job descriptions."""

    split_seed: int
    test_resume_ids: list[str]
    dev_resume_ids: list[str]
    test_jd_ids: list[str]
    dev_jd_ids: list[str]
    test_group_ids: list[str]
    dev_group_ids: list[str]
    resume_to_group: dict[str, str]
    dev_folds: dict[str, int]  # resume_id -> fold index [0..4]
    total_resumes: int
    total_groups: int
    zero_leakage_verified: bool = True


class BehavioralIndicator(BaseModel):
    """Observable textual indicator of a psychological/occupational construct."""

    indicator_id: str
    label: str
    description: str
    cue_phrases_it: list[str] = Field(default_factory=list)
    evidence_type: Literal["explicit", "implicit", "both"] = "both"


class SkillDefinition(BaseModel):
    """Italian ESCO-aligned skill with custom psychological construct & behavioral indicators."""

    skill_id: str
    esco_uri: str
    esco_version: str = "v1.2.0"
    preferred_label_it: str
    preferred_label_en: str
    esco_description_it: str
    alternative_labels_it: list[str] = Field(default_factory=list)
    synonyms_it: list[str] = Field(default_factory=list)
    psychological_construct: str
    custom_psychological_definition_it: str
    behavioral_indicators: list[BehavioralIndicator] = Field(default_factory=list)
    positive_examples_it: list[str] = Field(default_factory=list)
    negative_examples_it: list[str] = Field(default_factory=list)
    validated_by_researcher: bool = False
    researcher_notes: str = ""
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def query_text(self, mode: Literal["labels", "labels_synonyms", "full_indicators"] = "full_indicators") -> str:
        """Build textual query representation for controlled ablation studies."""
        base = f"{self.preferred_label_it}. {self.esco_description_it}".strip()
        if mode == "labels":
            return base
        syns = ", ".join(dict.fromkeys([*self.alternative_labels_it, *self.synonyms_it]))
        with_syns = f"{base} Sinonimi: {syns}." if syns else base
        if mode == "labels_synonyms":
            return with_syns
        ind_text = " ".join(
            f"{ind.label}: {ind.description} ({', '.join(ind.cue_phrases_it)})"
            for ind in self.behavioral_indicators
        )
        pos_text = " ".join(self.positive_examples_it)
        return f"{with_syns} Definizione psicologica: {self.custom_psychological_definition_it} Indicatori: {ind_text} Esempi: {pos_text}".strip()


class AnnotationRecord(BaseModel):
    """Passage-level behavioral evidence or relevance annotation with explicit provenance."""

    annotation_id: str
    passage_id: str
    resume_id: str
    skill_id: str
    label: Literal[0, 1]
    evidence_explicitness: Literal["explicit", "implicit", "none"] = "none"
    relevance_grade: Literal[0, 1, 2] = 0  # 0=irrelevant, 1=partial/weak, 2=strong evidence
    label_source: Literal["human_gold", "silver_weak"] = "human_gold"
    annotator_id: str
    rationale: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EvidenceScore(BaseModel):
    """Single passage-skill or query-passage evidence prediction."""

    passage_id: str
    resume_id: str
    skill_id: str | None = None
    query: str | None = None
    score: float
    rank: int = 1
    predicted_label: int | None = None
    matched_terms: list[str] = Field(default_factory=list)
    model_name: str
    track: Literal["university", "research"] = "research"
    text_snippet: str = ""


class QAResult(BaseModel):
    """Grounded Task C Question Answering output."""

    example_id: str
    resume_id: str
    question: str
    mode: Literal["full_context", "bm25_rag", "dense_rag", "hybrid_rag"]
    short_answer: str
    explanation: str
    retrieved_passage_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    backend: str = "extractive_baseline"
    geval_score: float | None = None
    geval_reason: str | None = None


class HardwareSnapshot(BaseModel):
    """Measured runtime hardware and memory telemetry."""

    platform: str
    architecture: str
    pytorch_version: str
    selected_torch_device: Literal["cuda", "mps", "cpu"]
    cuda_available: bool
    cuda_device_name: str | None = None
    cuda_total_vram_mb: float | None = None
    mps_available: bool
    mlx_available: bool
    mlx_version: str | None = None
    system_ram_gb: float | None = None


class TrainingRunSummary(BaseModel):
    """Measured summary of a contrastive fine-tuning run or smoke test."""

    run_id: str
    status: Literal["completed", "smoke_test", "pending", "skipped"]
    model_name: str
    device: str
    mixed_precision: str
    seed: int
    train_pairs_count: int
    val_pairs_count: int
    batch_size: int
    gradient_accumulation_steps: int
    max_seq_length: int
    gradient_checkpointing: bool
    epochs_completed: int
    steps_completed: int
    elapsed_seconds: float
    peak_vram_mb: float | None = None
    peak_rss_mb: float | None = None
    loss_history: list[float] = Field(default_factory=list)
    val_metric_history: list[float] = Field(default_factory=list)
    checkpoint_path: str | None = None
    notes: str = ""


class ExperimentRecord(BaseModel):
    """Standardized experiment output distinguishing real, smoke, and pending results."""

    experiment_id: str
    task: Literal["task_a_classification", "task_b_retrieval", "task_c_qa", "ablation", "training"]
    track: Literal["university", "research"]
    model_name: str
    split: Literal["dev_cv", "test_heldout", "smoke"]
    label_source: Literal["human_gold", "silver_weak", "jobresqa_qa_gold"]
    execution_status: Literal["real_executed", "smoke_test", "pending"]
    metrics: dict[str, Any]
    confidence_intervals: dict[str, dict[str, float]] = Field(default_factory=dict)
    latency_ms_per_query: float = 0.0
    hardware: str = ""
    seed: int = 42
    notes: str = ""


class ATSCapabilityReport(BaseModel):
    """Verified capability matrix for an external ATS system."""

    ats_name: str
    documentation_url: str
    api_available: bool
    resume_storage_via_api: bool
    lexical_search_via_api: bool
    genuine_semantic_matching_via_api: bool
    same_task_benchmark_supported: bool
    test_mode: Literal["mocked_contract", "live_api", "unsupported"]
    auth_mechanism: str
    verified_endpoints: list[str] = Field(default_factory=list)
    contract_test_passed: bool | None = None
    notes: str = ""
