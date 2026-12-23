"""Annotation CSV workflows, transparent silver weak-labeling, provenance separation, and IAA."""

from __future__ import annotations

import collections
import csv
import re
from pathlib import Path
from typing import Any

from semantic_skill_explorer.data.preprocessing import normalize_italian_text
from semantic_skill_explorer.schemas import AnnotationRecord, PassageRecord, SkillDefinition

TEMPLATE_COLUMNS: list[str] = [
    "annotation_id",
    "passage_id",
    "resume_id",
    "section",
    "passage_text",
    "skill_id",
    "skill_label_it",
    "label",
    "evidence_explicitness",
    "relevance_grade",
    "label_source",
    "annotator_id",
    "rationale",
]

ANNOTATION_CSV_COLUMNS: list[str] = [
    "annotation_id",
    "passage_id",
    "resume_id",
    "skill_id",
    "label",
    "evidence_explicitness",
    "relevance_grade",
    "label_source",
    "annotator_id",
    "rationale",
    "created_at",
]

# Sections unlikely to contain behavioral work evidence (unless explicit strong evidence appears).
_NON_EVIDENCE_SECTIONS: frozenset[str] = frozenset(
    {"CONTATTI", "REFERENZE", "LINGUE", "INTERESSI"}
)

# Aspirational objective phrasing weakens/excludes standalone claims from strong behavioral evidence.
_ASPIRATIONAL_RE = re.compile(
    r"\b(?:cerco\s+un\s+ruolo|desidero\s+contribuire|obiettivo\s+di\s+crescere|aspiro\s+a)\b",
    re.IGNORECASE,
)

# Carefully curated explicit, implicit, and hard-negative exclusion regexes for Italian CVs.
_SKILL_RULE_BANK: dict[str, dict[str, list[re.Pattern[str]]]] = {
    "leadership": {
        "exclude": [
            re.compile(r"\bazienda\s+leader\b", re.IGNORECASE),
            re.compile(r"\bborsa\s+di\s+studio\s+leadership\b", re.IGNORECASE),
            re.compile(
                r"\b(?:seguendo\s+le\s+(?:direttive|indicazioni)|su\s+indicazione|"
                r"sotto\s+la\s+(?:supervisione|guida|direzione))\s+"
                r"(?:del(?:la)?|di\s+un[a']?)\s+"
                r"(?:team\s+leader|responsabile(?:\s+di\s+\w+)?|capo(?:\s+\w+)?|supervisore|dirigente)\b",
                re.IGNORECASE,
            ),
        ],
        "explicit": [
            re.compile(r"\bdirigere\s+gli\s+altri\b", re.IGNORECASE),
            re.compile(r"\bleadership\b", re.IGNORECASE),
            re.compile(r"\bteam\s+leader\b", re.IGNORECASE),
            re.compile(r"\bcapo\s+(?:squadra|team|reparto|progetto|turno)\b", re.IGNORECASE),
            re.compile(r"\bdirezione\s+(?:del\s+personale|operativa|del\s+team)\b", re.IGNORECASE),
        ],
        "implicit": [
            re.compile(
                r"\b(?:guida|guidat[oaie]|guidare)\s+(?:di\s+)?(?:un\s+|il\s+|del\s+|dei\s+)?(?:team|grupp[oi]|squadr[ae]|personale|progett[oi]|repart[oi]|collaborator[ei]|volontar[ei])\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:gestione|gestit[oaie])\s+(?:di\s+)?(?:un\s+|il\s+|del\s+|dei\s+)?(?:team|grupp[oi]\s+di\s+lavoro|personale|squadr[ae]|collaborator[ei]|repart[oi])\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:coordinamento|coordinat[oaie]|coordinare)\s+(?:di\s+|del\s+|dei\s+|delle\s+|dello\s+|un\s+)?(?:team|grupp[oi]|personale|orari\s+del\s+personale|volontar[ei]|squadr[ae]|collaborator[ei]|student[ei]|dipendent[ei]|attivit[àa]\s+del\s+team|progett[oi])\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:supervisione|supervisionat[oaie]|supervisionare)\s+(?:di\s+|del\s+|dei\s+|di\s+un\s+)?(?:personale|team|grupp[oi]|dipendent[ei]|staff|tirocinant[ei]|student[ei]|collaborator[ei]|operator[ei]|squadr[ae]|repart[oi])\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:mentoring|mentorato|affiancamento|affiancat[oaie]|coaching)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:formazione|addestramento|onboarding|orientamento)\s+(?:di\s+|dei\s+|del\s+|agli\s+|ai\s+)?(?:nuovi|personale|dipendent[ei]|membri|collegh[ei]|student[ei]|volontar[ei]|risorse\s+junior|tirocinant[ei])\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:responsabile|direttore|direttrice|supervisore|supervisora)\s+(?:di\s+|del\s+|della\s+|dei\s+)?(?:team|reparto|programma|progetto|squadra|personale|turno|punto\s+vendita|area|gruppo)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:delegat[oaie]|delega\s+di\s+(?:compiti|attivit[àa]|responsabilit[àa])|conduzione\s+e\s+coordinamento|direzione\s+di\s+un\s+progetto)\b",
                re.IGNORECASE,
            ),
        ],
    },
    "teamwork": {
        "exclude": [
            re.compile(r"\bmicrosoft\s+teams\b", re.IGNORECASE),
            re.compile(r"\bgestione\s+(?:completamente\s+)?autonoma\s+e\s+indipendente\b", re.IGNORECASE),
            re.compile(r"\bcollaboratore(?:/trice)?\s*,", re.IGNORECASE),
        ],
        "explicit": [
            re.compile(r"\blavorare\s+in\s+gruppo\b", re.IGNORECASE),
            re.compile(r"\blavoro\s+di\s+squadra\b", re.IGNORECASE),
            re.compile(r"\blavoro\s+in\s+(?:team|gruppo)\b", re.IGNORECASE),
            re.compile(r"\bteamwork\b", re.IGNORECASE),
            re.compile(r"\bspirito\s+di\s+squadra\b", re.IGNORECASE),
            re.compile(r"\bcapacit[àa]\s+di\s+collaborazione\b", re.IGNORECASE),
        ],
        "implicit": [
            re.compile(
                r"\b(?:collaborazione|collaborat[oaie]|collaborare)\s+(?:con|tra|in\s+team|in\s+gruppo|interfunzional\w*|multidisciplinar\w*)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:in\s+collaborazione\s+con|in\s+sinergia\s+con|a\s+stretto\s+contatto\s+con|insieme\s+(?:al|ai|con\s+il|con\s+i)\s+(?:team|collegh[ei]|grupp[oi]|repart[oi]))\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bteam\s+(?:interfunzional\w*|multidisciplinar\w*|di\s+progetto)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:cooperat[oaie]|cooperazione|cooperare)\s+(?:con|tra|in|quotidiana)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:facilitare\s+la\s+comunicazione\s+tra\s+stakeholder|allineamento\s+con\s+(?:il\s+team|i\s+colleghi|gli\s+stakeholder)|condivisione\s+di\s+obiettivi|supporto\s+ai\s+colleghi|efficienza\s+del\s+team)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:lavorat[oaie]\s+in\s+squadra|operat[oaie]\s+in\s+team|membro\s+(?:attivo\s+)?(?:del|di\s+un)\s+team|comunicazione\s+e\s+collaborazione)\b",
                re.IGNORECASE,
            ),
        ],
    },
    "problem_solving": {
        "exclude": [
            re.compile(r"\besecuzione\s+(?:fedele|rigorosa)\s+di\s+procedure\s+standardizzate\b", re.IGNORECASE),
            re.compile(r"\bsegnalazione\s+(?:telefonica\s+)?dei\s+guasti\b", re.IGNORECASE),
        ],
        "explicit": [
            re.compile(r"\brisolvere\s+(?:i\s+)?problemi\b", re.IGNORECASE),
            re.compile(r"\brisoluzione\s+(?:(?:dei|di)\s+)?problemi\b", re.IGNORECASE),
            re.compile(r"\bproblem[\s-]solving\b", re.IGNORECASE),
            re.compile(r"\bgestione\s+dei\s+problemi\b", re.IGNORECASE),
            re.compile(r"\bstrategi[ae]\s+per\s+risolvere\s+(?:i\s+)?problemi\b", re.IGNORECASE),
        ],
        "implicit": [
            re.compile(
                r"\b(?:debugging|debug|troubleshooting)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:diagnosi|diagnostic[oaie]|metodi\s+diagnostici|analisi\s+delle\s+cause|root\s+cause)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:identificazione|identificat[oaie]|individuazione|individuat[oaie]|correzione|corrett[oaie])\s+(?:di\s+|degli\s+|delle\s+|dei\s+)?(?:errori|anomalie|guasti|difetti|criticit[àa]|problemi|discrepanze|bug)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:risoluzione|risolt[oaie]|risolvere)\s+(?:di\s+|dei\s+|delle\s+|degli\s+)?(?:guasti|bug|anomalie|reclami|criticit[àa]|conflitti|errori|emergenze|discrepanze|ostacoli|problemi\s+tecnici)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:ottimizzazione|ottimizzat[oaie]|ottimizzare)\s+(?:di\s+|dei\s+|delle\s+|degli\s+|dell['’])?(?:processi|query|efficienz[ae]|flussi|operazioni|prestazioni|risorse|assegnazioni|tempi|costi|sistemi)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:ridotto|riduzione|eliminazione|eliminat[oaie])\s+(?:di\s+|degli\s+|delle\s+|dei\s+)?(?:sprechi|errori|tempi\s+di\s+(?:attesa|risposta|fermo)|colli\s+di\s+bottiglia|inefficienze|discrepanze|costi)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:soluzioni\s+(?:innovative|efficaci|tecniche|pratiche|personalizzate|su\s+misura|operative)|miglioramento\s+dell['’]efficienza|gestione\s+delle\s+criticit[àa]|strategie\s+correttive)\b",
                re.IGNORECASE,
            ),
        ],
    },
}

_QUANTITATIVE_OUTCOME_RE = re.compile(r"\b\d+\s*%|\bdel\s+\d+%|\b\d+\s+(?:ore|giorni|minuti|clienti|membri|persone|studenti)\b", re.IGNORECASE)


def _select_stratified_passages(
    passages: list[PassageRecord],
    max_passages: int,
) -> list[PassageRecord]:
    """Deterministically sample up to `max_passages` covering résumés and substantive sections."""
    if max_passages >= len(passages):
        return list(passages)

    substantive_sections = {"ESPERIENZA", "PROGETTI", "SINTESI", "VOLONTARIATO", "COMPETENZE"}
    preferred = [
        p for p in passages if p.section in substantive_sections and p.word_count >= 10
    ]
    secondary = [
        p
        for p in passages
        if p.section not in substantive_sections
        and p.section not in _NON_EVIDENCE_SECTIONS
        and p.word_count >= 10
    ]
    preferred_ids = {p.passage_id for p in preferred}
    secondary_ids = {p.passage_id for p in secondary}
    fallback = [
        p for p in passages if p.passage_id not in preferred_ids and p.passage_id not in secondary_ids
    ]

    # Round-robin across résumés so every résumé is represented before taking additional passages.
    by_resume: dict[str, list[PassageRecord]] = collections.defaultdict(list)
    for p in preferred:
        by_resume[p.resume_id].append(p)
    for p in secondary:
        by_resume[p.resume_id].append(p)

    selected: list[PassageRecord] = []
    resume_ids = sorted(by_resume.keys())
    depth = 0
    while len(selected) < max_passages:
        added_this_round = False
        for rid in resume_ids:
            plist = by_resume[rid]
            if depth < len(plist):
                selected.append(plist[depth])
                added_this_round = True
                if len(selected) >= max_passages:
                    break
        if not added_this_round:
            break
        depth += 1

    if len(selected) < max_passages:
        for p in fallback:
            selected.append(p)
            if len(selected) >= max_passages:
                break
    return selected


def export_annotation_template_csv(
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    dest: Path,
    max_passages: int | None = None,
) -> Path:
    """Export a psychologist-ready blank CSV template with one row per (passage, skill)."""
    chosen = (
        _select_stratified_passages(passages, max_passages)
        if max_passages is not None
        else list(passages)
    )
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        for p in chosen:
            for s in skills:
                writer.writerow(
                    {
                        "annotation_id": f"gold_{p.passage_id}_{s.skill_id}",
                        "passage_id": p.passage_id,
                        "resume_id": p.resume_id,
                        "section": p.section,
                        "passage_text": p.text,
                        "skill_id": s.skill_id,
                        "skill_label_it": s.preferred_label_it,
                        "label": "",
                        "evidence_explicitness": "",
                        "relevance_grade": "",
                        "label_source": "human_gold",
                        "annotator_id": "",
                        "rationale": "",
                    }
                )
    return target


def save_annotations_csv(records: list[AnnotationRecord], path: Path) -> Path:
    """Write `AnnotationRecord` list to CSV (writes header even when `records` is empty)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=ANNOTATION_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            validated = AnnotationRecord.model_validate(rec)
            writer.writerow(validated.model_dump(mode="json"))
    return target


def load_annotations_csv(path: Path) -> list[AnnotationRecord]:
    """Load `AnnotationRecord` rows from CSV (supports both standard and filled template CSVs)."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")

    required = {"annotation_id", "passage_id", "resume_id", "skill_id", "label", "label_source", "annotator_id"}
    records: list[AnnotationRecord] = []

    with source.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Annotation CSV has no header row: {source}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Annotation CSV missing required columns: {sorted(missing)}")

        for row_idx, row in enumerate(reader, start=2):
            raw_label = (row.get("label") or "").strip()
            # Unfilled template rows have empty label; skip cleanly.
            if raw_label == "":
                continue
            try:
                label_int = int(raw_label)
            except ValueError as exc:
                raise ValueError(f"Row {row_idx}: invalid integer label {raw_label!r}") from exc
            if label_int not in (0, 1):
                raise ValueError(f"Row {row_idx}: label must be 0 or 1, got {label_int}")

            raw_grade = (row.get("relevance_grade") or "").strip()
            if raw_grade == "":
                grade_int = 1 if label_int == 1 else 0
            else:
                try:
                    grade_int = int(raw_grade)
                except ValueError as exc:
                    raise ValueError(
                        f"Row {row_idx}: invalid relevance_grade {raw_grade!r}"
                    ) from exc

            explicitness = (row.get("evidence_explicitness") or "").strip().lower()
            if not explicitness:
                explicitness = "none" if label_int == 0 else "explicit"

            payload: dict[str, Any] = {
                "annotation_id": (row.get("annotation_id") or "").strip(),
                "passage_id": (row.get("passage_id") or "").strip(),
                "resume_id": (row.get("resume_id") or "").strip(),
                "skill_id": (row.get("skill_id") or "").strip(),
                "label": label_int,
                "evidence_explicitness": explicitness,
                "relevance_grade": grade_int,
                "label_source": (row.get("label_source") or "").strip(),
                "annotator_id": (row.get("annotator_id") or "").strip(),
                "rationale": (row.get("rationale") or "").strip(),
            }
            if not payload["annotator_id"]:
                raise ValueError(f"Row {row_idx}: annotated row missing annotator_id")
            created_at = (row.get("created_at") or "").strip()
            if created_at:
                payload["created_at"] = created_at

            records.append(AnnotationRecord.model_validate(payload))
    return records


def _compile_dynamic_skill_patterns(
    skill: SkillDefinition,
) -> tuple[list[re.Pattern[str]], list[re.Pattern[str]]]:
    """Compile explicit & implicit patterns from a `SkillDefinition` for general/custom skills."""
    explicit_phrases = [
        skill.preferred_label_it,
        *skill.alternative_labels_it,
        *skill.synonyms_it,
    ]
    explicit_patterns: list[re.Pattern[str]] = []
    for phrase in explicit_phrases:
        norm = normalize_italian_text(phrase, lowercase=True, strip_placeholders=True)
        if len(norm) >= 4:
            explicit_patterns.append(re.compile(rf"\b{re.escape(norm)}\b", re.IGNORECASE))

    implicit_patterns: list[re.Pattern[str]] = []
    for ind in skill.behavioral_indicators:
        target_list = explicit_patterns if ind.evidence_type == "explicit" else implicit_patterns
        for phrase in ind.cue_phrases_it:
            norm = normalize_italian_text(phrase, lowercase=True, strip_placeholders=True)
            if len(norm) >= 4:
                target_list.append(re.compile(rf"\b{re.escape(norm)}\b", re.IGNORECASE))
    return explicit_patterns, implicit_patterns


def _classify_passage_silver(
    passage: PassageRecord,
    skill: SkillDefinition,
    dynamic_explicit: list[re.Pattern[str]],
    dynamic_implicit: list[re.Pattern[str]],
) -> tuple[int, str, int, str]:
    """Return `(label, evidence_explicitness, relevance_grade, rationale)` for silver weak labeling."""
    if passage.section in _NON_EVIDENCE_SECTIONS:
        return 0, "none", 0, ""

    text = normalize_italian_text(passage.text, lowercase=True, strip_placeholders=True)
    if not text:
        return 0, "none", 0, ""

    rules = _SKILL_RULE_BANK.get(skill.skill_id)
    if rules is not None:
        # Remove excluded distractor spans before checking positive evidence so a distractor
        # cannot produce a false positive while real separate evidence in the same passage still counts.
        scrubbed = text
        for excl in rules["exclude"]:
            scrubbed = excl.sub(" ", scrubbed)
        explicit_pats = rules["explicit"]
        implicit_pats = rules["implicit"]
    else:
        scrubbed = text
        explicit_pats = dynamic_explicit
        implicit_pats = dynamic_implicit

    explicit_hits = [m.group(0) for pat in explicit_pats for m in [pat.search(scrubbed)] if m]
    implicit_hits = [m.group(0) for pat in implicit_pats for m in [pat.search(scrubbed)] if m]
    is_aspirational = bool(_ASPIRATIONAL_RE.search(scrubbed))
    has_quant = bool(_QUANTITATIVE_OUTCOME_RE.search(scrubbed))

    if explicit_hits:
        unique_hits = list(dict.fromkeys(explicit_hits))[:3]
        # Pure aspirational objective mention without behavioral cues is partial/weak evidence (grade 1).
        if is_aspirational and not implicit_hits:
            grade = 1
        elif implicit_hits or has_quant or passage.section in {"ESPERIENZA", "PROGETTI", "VOLONTARIATO"}:
            grade = 2
        else:
            grade = 1
        rationale = f"[silver_weak] explicit match: {', '.join(unique_hits)}"
        return 1, "explicit", grade, rationale

    if implicit_hits:
        unique_hits = list(dict.fromkeys(implicit_hits))[:3]
        if is_aspirational and len(unique_hits) == 1 and not has_quant:
            return 0, "none", 0, ""
        grade = 2 if (len(unique_hits) >= 2 or has_quant or passage.section in {"ESPERIENZA", "PROGETTI"}) else 1
        rationale = f"[silver_weak] implicit behavioral cue: {', '.join(unique_hits)}"
        return 1, "implicit", grade, rationale

    return 0, "none", 0, ""


def generate_silver_annotations(
    passages: list[PassageRecord],
    skills: list[SkillDefinition],
    annotator_id: str = "silver_rule_v1",
) -> list[AnnotationRecord]:
    """Generate explicitly-tagged `silver_weak` passage-level behavioral annotations.

    Distinguishes `explicit` skill mentions vs `implicit` behavioral indicator cues vs `none`.
    Silver annotations are NEVER tagged as `human_gold`.
    """
    compiled_dynamic = {
        s.skill_id: _compile_dynamic_skill_patterns(s) for s in skills
    }
    records: list[AnnotationRecord] = []
    for p in passages:
        for s in skills:
            dyn_exp, dyn_imp = compiled_dynamic[s.skill_id]
            label, explicitness, grade, rationale = _classify_passage_silver(
                p, s, dyn_exp, dyn_imp
            )
            records.append(
                AnnotationRecord(
                    annotation_id=f"silver_{p.passage_id}_{s.skill_id}",
                    passage_id=p.passage_id,
                    resume_id=p.resume_id,
                    skill_id=s.skill_id,
                    label=label,  # type: ignore[arg-type]
                    evidence_explicitness=explicitness,  # type: ignore[arg-type]
                    relevance_grade=grade,  # type: ignore[arg-type]
                    label_source="silver_weak",
                    annotator_id=annotator_id,
                    rationale=rationale,
                )
            )
    return records


def split_gold_and_silver(
    records: list[AnnotationRecord],
) -> tuple[list[AnnotationRecord], list[AnnotationRecord]]:
    """Strictly partition `human_gold` and `silver_weak` annotation records."""
    gold = [r for r in records if r.label_source == "human_gold"]
    silver = [r for r in records if r.label_source == "silver_weak"]
    return gold, silver


def _cohens_kappa_binary(y1: list[int], y2: list[int]) -> float:
    n = len(y1)
    if n == 0:
        raise ValueError("Empty rating pair list")
    agree = sum(1 for a, b in zip(y1, y2) if a == b)
    p_o = agree / n
    categories = sorted(set(y1) | set(y2))
    p_e = sum((y1.count(c) / n) * (y2.count(c) / n) for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _fleiss_kappa(units: list[list[int]]) -> float | None:
    """Compute Fleiss' kappa on units sharing the same rater count `k >= 2`."""
    if not units:
        return None
    k_counts = {len(u) for u in units}
    if len(k_counts) != 1:
        # Filter to modal rater count >= 2 if mixed missingness exists.
        counter = collections.Counter(len(u) for u in units if len(u) >= 2)
        if not counter:
            return None
        target_k = counter.most_common(1)[0][0]
        units = [u for u in units if len(u) == target_k]
    k = len(units[0])
    if k < 2:
        return None

    m = len(units)
    categories = sorted({v for u in units for v in u})
    cat_totals: collections.Counter[int] = collections.Counter()
    p_i_sum = 0.0
    for u in units:
        c_counts = collections.Counter(u)
        cat_totals.update(c_counts)
        p_i = sum(cnt * (cnt - 1) for cnt in c_counts.values()) / (k * (k - 1))
        p_i_sum += p_i

    p_bar = p_i_sum / m
    total_ratings = m * k
    p_e = sum((cat_totals[c] / total_ratings) ** 2 for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def _krippendorff_alpha(units: list[list[int]], level: str = "nominal") -> float | None:
    """Exact Krippendorff's alpha (nominal or ordinal) supporting >=2 raters and missing data."""
    valid_units = [u for u in units if len(u) >= 2]
    if not valid_units:
        return None

    value_counts: collections.Counter[int] = collections.Counter()
    for u in valid_units:
        value_counts.update(u)
    n_total = sum(value_counts.values())
    if n_total < 2:
        return None

    categories = sorted(value_counts.keys())
    if len(categories) == 1:
        return 1.0

    # Precompute metric delta^2(c, k).
    delta_sq: dict[tuple[int, int], float] = {}
    if level == "nominal":
        for c in categories:
            for k in categories:
                delta_sq[(c, k)] = 0.0 if c == k else 1.0
    elif level == "ordinal":
        cat_idx = {c: i for i, c in enumerate(categories)}
        for c in categories:
            for k in categories:
                if c == k:
                    delta_sq[(c, k)] = 0.0
                else:
                    lo, hi = sorted((cat_idx[c], cat_idx[k]))
                    mid_sum = sum(value_counts[categories[g]] for g in range(lo, hi + 1))
                    d = mid_sum - (value_counts[c] + value_counts[k]) / 2.0
                    delta_sq[(c, k)] = d * d
    else:
        raise ValueError(f"Unsupported Krippendorff level: {level!r}")

    # Observed disagreement D_o
    d_o_num = 0.0
    for u in valid_units:
        m_u = len(u)
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    pair_sum += delta_sq[(u[i], u[j])]
        d_o_num += pair_sum / (m_u - 1)
    d_o = d_o_num / n_total

    # Expected disagreement D_e
    d_e_num = 0.0
    for c in categories:
        for k in categories:
            if c != k:
                d_e_num += value_counts[c] * value_counts[k] * delta_sq[(c, k)]
    d_e = d_e_num / (n_total * (n_total - 1))

    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return 1.0 - (d_o / d_e)


def compute_inter_rater_agreement(
    records: list[AnnotationRecord],
    skill_id: str | None = None,
) -> dict[str, Any]:
    """Compute inter-rater agreement (Cohen's kappa, Fleiss' kappa, Krippendorff's alpha)."""
    filtered = [r for r in records if skill_id is None or r.skill_id == skill_id]

    # Map (passage_id, skill_id) -> {annotator_id: AnnotationRecord}
    item_map: dict[tuple[str, str], dict[str, AnnotationRecord]] = collections.defaultdict(dict)
    annotators: set[str] = set()
    for rec in filtered:
        item_map[(rec.passage_id, rec.skill_id)][rec.annotator_id] = rec
        annotators.add(rec.annotator_id)

    multi_items = {
        key: ann_dict for key, ann_dict in item_map.items() if len(ann_dict) >= 2
    }

    base_report: dict[str, Any] = {
        "skill_id": skill_id,
        "n_annotators": len(annotators),
        "annotators": sorted(annotators),
        "n_items_total": len(item_map),
        "n_doubly_annotated_items": len(multi_items),
        "percent_agreement": None,
        "cohens_kappa": None,
        "fleiss_kappa": None,
        "krippendorff_alpha_nominal": None,
        "krippendorff_alpha_ordinal": None,
        "reason": None,
    }

    if len(annotators) < 2:
        base_report["reason"] = "Fewer than 2 distinct annotators present."
        return base_report
    if not multi_items:
        base_report["reason"] = "No overlapping items annotated by >= 2 annotators."
        return base_report

    nominal_units = [[rec.label for rec in ann.values()] for ann in multi_items.values()]
    ordinal_units = [[rec.relevance_grade for rec in ann.values()] for ann in multi_items.values()]

    # Exact pairwise percent agreement across all within-item rater pairs.
    total_pairs = 0
    agree_pairs = 0
    for u in nominal_units:
        m = len(u)
        for i in range(m):
            for j in range(i + 1, m):
                total_pairs += 1
                if u[i] == u[j]:
                    agree_pairs += 1
    percent_agreement = agree_pairs / total_pairs if total_pairs > 0 else None

    sorted_annotators = sorted(annotators)
    cohens_kappa: float | None = None
    if len(sorted_annotators) == 2:
        a1, a2 = sorted_annotators
        y1 = [ann[a1].label for ann in multi_items.values() if a1 in ann and a2 in ann]
        y2 = [ann[a2].label for ann in multi_items.values() if a1 in ann and a2 in ann]
        if y1:
            cohens_kappa = round(_cohens_kappa_binary(y1, y2), 6)

    fleiss = _fleiss_kappa(nominal_units)
    alpha_nom = _krippendorff_alpha(nominal_units, level="nominal")
    alpha_ord = _krippendorff_alpha(ordinal_units, level="ordinal")

    base_report.update(
        {
            "percent_agreement": round(percent_agreement, 6) if percent_agreement is not None else None,
            "cohens_kappa": cohens_kappa,
            "fleiss_kappa": round(fleiss, 6) if fleiss is not None else None,
            "krippendorff_alpha_nominal": round(alpha_nom, 6) if alpha_nom is not None else None,
            "krippendorff_alpha_ordinal": round(alpha_ord, 6) if alpha_ord is not None else None,
            "reason": None,
        }
    )
    return base_report
