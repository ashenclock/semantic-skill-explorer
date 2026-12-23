"""Italian text normalization, tokenization, placeholder handling, and section-aware CV segmentation."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from semantic_skill_explorer.schemas import PassageRecord

# Curated Italian stopwords (self-contained; requires no external NLTK download).
ITALIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "ad",
        "ai",
        "al",
        "all",
        "alla",
        "alle",
        "allo",
        "agli",
        "anche",
        "avere",
        "abbiamo",
        "avete",
        "aveva",
        "avevano",
        "avevo",
        "avuto",
        "c",
        "che",
        "chi",
        "ci",
        "cio",
        "ciò",
        "coi",
        "col",
        "come",
        "con",
        "contro",
        "cui",
        "d",
        "da",
        "dagli",
        "dai",
        "dal",
        "dall",
        "dalla",
        "dalle",
        "dallo",
        "degli",
        "dei",
        "del",
        "dell",
        "della",
        "delle",
        "dello",
        "di",
        "dopo",
        "dove",
        "due",
        "e",
        "è",
        "ed",
        "era",
        "erano",
        "ero",
        "essere",
        "fa",
        "fare",
        "fatto",
        "fra",
        "fu",
        "furono",
        "gli",
        "ha",
        "hai",
        "hanno",
        "ho",
        "i",
        "il",
        "in",
        "io",
        "l",
        "la",
        "le",
        "lei",
        "li",
        "lo",
        "loro",
        "lui",
        "ma",
        "me",
        "mi",
        "mia",
        "mie",
        "miei",
        "mio",
        "molto",
        "n",
        "ne",
        "né",
        "negli",
        "nei",
        "nel",
        "nell",
        "nella",
        "nelle",
        "nello",
        "no",
        "noi",
        "non",
        "nostra",
        "nostre",
        "nostri",
        "nostro",
        "o",
        "ogni",
        "oltre",
        "oppure",
        "per",
        "perché",
        "perche",
        "però",
        "più",
        "piu",
        "po",
        "poi",
        "può",
        "puo",
        "quale",
        "quali",
        "quando",
        "quanto",
        "quasi",
        "quella",
        "quelle",
        "quelli",
        "quello",
        "questa",
        "queste",
        "questi",
        "questo",
        "qui",
        "quindi",
        "se",
        "sé",
        "sei",
        "senza",
        "si",
        "sì",
        "sia",
        "siamo",
        "siano",
        "siete",
        "solo",
        "sono",
        "sopra",
        "sotto",
        "sta",
        "stai",
        "stanno",
        "stato",
        "stata",
        "state",
        "stati",
        "sto",
        "su",
        "sua",
        "sue",
        "sugli",
        "sui",
        "sul",
        "sull",
        "sulla",
        "sulle",
        "sullo",
        "suo",
        "suoi",
        "ti",
        "tra",
        "tu",
        "tua",
        "tue",
        "tuo",
        "tuoi",
        "tutti",
        "tutto",
        "tutte",
        "tutta",
        "un",
        "una",
        "uno",
        "v",
        "va",
        "vai",
        "vanno",
        "verso",
        "vi",
        "via",
        "voi",
        "vostra",
        "vostre",
        "vostri",
        "vostro",
    }
)

# Preserves JobResQA Italian anonymization placeholders such as [NOME], [AZIENDA], [CITTÀ], [EMAIL].
PLACEHOLDER_PATTERN: re.Pattern[str] = re.compile(r"\[[A-ZÀÈÉÌÒÙ0-9_/\-\s]{2,40}\]")

_TOKEN_RE = re.compile(r"[a-zàèéìòù]+", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-•*–—▪◦‣]+|\d+[.)])\s+")
_HEADER_DECORATION_RE = re.compile(r"^\s*(?:\d+[.)]\s*)?[*#_`~-]*\s*(.*?)\s*[*#_`~:-]*\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

# Ordered (canonical_section, regex) rules matched against cleaned short header lines.
_SECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "CONTATTI",
        re.compile(
            r"^(?:informazioni\s+di\s+contatto|dettagli\s+di\s+contatto|contatti)$",
            re.IGNORECASE,
        ),
    ),
    (
        "SINTESI",
        re.compile(
            r"^(?:sintesi(?:\s+o\s+obiettivo|\s+professionale)?|riassunto(?:\s+o\s+obiettivo|\s+professionale)?|"
            r"sommario(?:\s+professionale)?|riepilogo(?:\s+professionale)?|"
            r"profilo(?:\s+professionale)?(?:\s+o\s+obiettivo)?|obiettivo(?:\s+professionale)?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "VOLONTARIATO",
        re.compile(
            r"^(?:esperienza\s+di\s+volontariato|volontariato|coinvolgimento\s+(?:nel\s+campus|della\s+comunità).*|"
            r"servizio\s+alla\s+comunità|incarichi\s+pro\s+bono|attività\s+extracurriculari)$",
            re.IGNORECASE,
        ),
    ),
    (
        "ESPERIENZA",
        re.compile(
            r"^(?:esperienz[ae](?:\s+professional[ei]|\s+lavorativ[ae]|\s+nel\s+servizio\s+clienti|\s+aggiuntiv[ae]|\s+precedent[ei])?|"
            r"esperienz[ae]\s+professional[ei]\s+(?:aggiuntiv[ae]|precedent[ei])|"
            r"percorso\s+di\s+carriera(?:\s+iniziale)?|inizi\s+professionali|"
            r"ruoli\s+a\s+contratto(?:\s+a\s+breve\s+termine)?|storia\s+lavorativa)$",
            re.IGNORECASE,
        ),
    ),
    (
        "ISTRUZIONE",
        re.compile(
            r"^(?:istruzione(?:\s+e\s+(?:formazione(?:\s+professionale)?|certificazioni))?|"
            r"formazione(?:\s+accademica|\s+professionale)?|titoli\s+di\s+studio|corsi\s+correlati)$",
            re.IGNORECASE,
        ),
    ),
    (
        "COMPETENZE",
        re.compile(
            r"^(?:competenze(?:\s+tecniche|\s+chiave|\s+principali|\s+speciali|\s+trasversali|\s+professionali)?|"
            r"abilità(?:\s+tecniche|\s+principali)?|qualifiche(?:\s+principali)?|portfolio\s+tecnologico)$",
            re.IGNORECASE,
        ),
    ),
    (
        "PROGETTI",
        re.compile(
            r"^(?:progetti(?:\s+accademici(?:\s+e\s+seminario)?|\s+chiave|\s+principali)?|"
            r"esperienze\s+progettuali(?:\s+chiave)?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "CERTIFICAZIONI",
        re.compile(
            r"^(?:certificazioni(?:\s+e\s+licenze|\s+professionali(?:\s+e\s+corsi)?|\s+di\s+vendita)?|licenze)$",
            re.IGNORECASE,
        ),
    ),
    (
        "RICONOSCIMENTI",
        re.compile(
            r"^(?:premi(?:\s+e\s+riconoscimenti)?|riconoscimenti(?:\s+e\s+onorificenze)?|onorificenze)$",
            re.IGNORECASE,
        ),
    ),
    (
        "LINGUE",
        re.compile(r"^(?:lingue(?:\s+straniere)?|competenze\s+linguistiche)$", re.IGNORECASE),
    ),
    (
        "PUBBLICAZIONI",
        re.compile(r"^(?:pubblicazioni(?:\s+scientifiche)?|ricerca\s+e\s+pubblicazioni)$", re.IGNORECASE),
    ),
    (
        "AFFILIAZIONI",
        re.compile(r"^(?:affiliazioni(?:\s+professionali)?|associazioni(?:\s+professionali)?)$", re.IGNORECASE),
    ),
    (
        "INTERESSI",
        re.compile(r"^(?:interessi(?:\s+o\s+hobby|\s+personali)?|hobby(?:\s+e\s+interessi)?)$", re.IGNORECASE),
    ),
    (
        "REFERENZE",
        re.compile(r"^(?:referenze|referenti|riferimenti)$", re.IGNORECASE),
    ),
]


def _normalize_punctuation(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u0060", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    return text


def normalize_italian_text(
    text: str,
    lowercase: bool = True,
    strip_placeholders: bool = False,
) -> str:
    """Normalize Italian résumé text while optionally preserving JobResQA placeholders verbatim."""
    if not text:
        return ""
    cleaned = _normalize_punctuation(text)
    if strip_placeholders:
        cleaned = PLACEHOLDER_PATTERN.sub(" ", cleaned)
        if lowercase:
            cleaned = cleaned.lower()
        return re.sub(r"\s+", " ", cleaned).strip()

    if lowercase:
        placeholders: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(placeholders)
            placeholders.append(match.group(0))
            return f"__ph_{idx}__"

        stashed = PLACEHOLDER_PATTERN.sub(_stash, cleaned).lower()
        for idx, token in enumerate(placeholders):
            stashed = stashed.replace(f"__ph_{idx}__", token)
        cleaned = stashed

    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize_italian(
    text: str,
    remove_stopwords: bool = True,
    min_len: int = 2,
) -> list[str]:
    """Tokenize Italian text into lowercase word tokens, excluding anonymization placeholders."""
    if not text:
        return []
    cleaned = normalize_italian_text(text, lowercase=True, strip_placeholders=True)
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(cleaned):
        if len(tok) < min_len:
            continue
        if remove_stopwords and tok in ITALIAN_STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def detect_section_header(line: str) -> str | None:
    """Return canonical Italian résumé section name if `line` is a standalone section header."""
    stripped = line.strip()
    if not stripped or len(stripped) > 70 or stripped.endswith("."):
        return None
    if PLACEHOLDER_PATTERN.search(stripped):
        return None
    match = _HEADER_DECORATION_RE.match(stripped)
    if not match:
        return None
    candidate = re.sub(r"\s+", " ", match.group(1)).strip()
    if not candidate or len(candidate.split()) > 7:
        return None
    for canonical, pattern in _SECTION_RULES:
        if pattern.match(candidate):
            return canonical
    return None


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _word_count(text: str) -> int:
    return len(text.split())


def _split_long_span(text: str, start: int, end: int, max_words: int) -> list[tuple[int, int]]:
    """Split a long character span into <= max_words sub-spans keeping exact offsets in `text`."""
    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    s, e = trimmed
    chunk = text[s:e]
    if _word_count(chunk) <= max_words:
        return [(s, e)]

    # First collect sentence-level spans inside [s, e)
    sent_spans: list[tuple[int, int]] = []
    cursor = 0
    for sep in _SENTENCE_SPLIT_RE.finditer(chunk):
        sub = _trim_span(text, s + cursor, s + sep.start())
        if sub is not None:
            sent_spans.append(sub)
        cursor = sep.end()
    tail = _trim_span(text, s + cursor, e)
    if tail is not None:
        sent_spans.append(tail)

    # Break any individual sentence that still exceeds max_words at word boundaries.
    atomic_spans: list[tuple[int, int]] = []
    for ss, se in sent_spans:
        sub_text = text[ss:se]
        if _word_count(sub_text) <= max_words:
            atomic_spans.append((ss, se))
        else:
            word_matches = list(re.finditer(r"\S+", sub_text))
            for i in range(0, len(word_matches), max_words):
                w_start = ss + word_matches[i].start()
                w_end = ss + word_matches[min(i + max_words, len(word_matches)) - 1].end()
                atomic_spans.append((w_start, w_end))

    # Greedily pack contiguous atomic spans up to max_words while maintaining exact slices.
    packed: list[tuple[int, int]] = []
    cur_start, cur_end = atomic_spans[0]
    for nxt_start, nxt_end in atomic_spans[1:]:
        candidate = text[cur_start:nxt_end]
        if _word_count(candidate) <= max_words:
            cur_end = nxt_end
        else:
            packed.append((cur_start, cur_end))
            cur_start, cur_end = nxt_start, nxt_end
    packed.append((cur_start, cur_end))
    return packed


def segment_resume(
    resume_id: str,
    text: str,
    group_id: str = "",
    source: Literal["jobresqa", "uploaded", "synthetic"] = "jobresqa",
    min_words: int = 8,
    max_words: int = 120,
) -> list[PassageRecord]:
    """Segment an Italian résumé into section-aware passages with exact char_start/char_end offsets."""
    if not text or not text.strip():
        return []
    if min_words < 1:
        raise ValueError("min_words must be >= 1")
    if max_words < min_words:
        raise ValueError("max_words must be >= min_words")

    # 1. Scan lines keeping exact character spans in `text`.
    section_blocks: list[tuple[str, list[tuple[int, int]]]] = []
    current_section = "GENERALE"
    current_units: list[tuple[int, int]] = []
    para_start: int | None = None
    para_end: int | None = None

    def _flush_para() -> None:
        nonlocal para_start, para_end
        if para_start is not None and para_end is not None:
            trimmed = _trim_span(text, para_start, para_end)
            if trimmed is not None:
                current_units.append(trimmed)
        para_start = None
        para_end = None

    def _flush_section() -> None:
        nonlocal current_units
        _flush_para()
        if current_units:
            section_blocks.append((current_section, current_units))
            current_units = []

    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line_start = offset
        line_no_nl = raw_line.rstrip("\r\n")
        line_end = line_start + len(line_no_nl)
        offset += len(raw_line)

        if not line_no_nl.strip():
            _flush_para()
            continue

        detected = detect_section_header(line_no_nl)
        if detected is not None:
            _flush_section()
            current_section = detected
            continue

        if _BULLET_PREFIX_RE.match(line_no_nl):
            _flush_para()
            para_start = line_start
            para_end = line_end
            continue

        if para_start is None:
            para_start = line_start
            para_end = line_end
        else:
            para_end = line_end

    _flush_section()

    # 2. Merge tiny fragments within each section and split overly long units.
    final_items: list[tuple[str, int, int]] = []
    for section, raw_spans in section_blocks:
        # First split any overly long raw span before merging tiny siblings.
        sized_spans: list[tuple[int, int]] = []
        for rs, re_ in raw_spans:
            sized_spans.extend(_split_long_span(text, rs, re_, max_words=max_words))

        merged: list[tuple[int, int]] = []
        idx = 0
        while idx < len(sized_spans):
            cs, ce = sized_spans[idx]
            wc = _word_count(text[cs:ce])
            if wc < min_words:
                # Prefer merging forward with next span inside same section if it fits max_words.
                if idx + 1 < len(sized_spans):
                    ns, ne = sized_spans[idx + 1]
                    if _word_count(text[cs:ne]) <= max_words:
                        sized_spans[idx + 1] = (cs, ne)
                        idx += 1
                        continue
                # Otherwise merge backward with previous span if it fits max_words.
                if merged:
                    ps, pe = merged[-1]
                    if _word_count(text[ps:ce]) <= max_words:
                        merged[-1] = (ps, ce)
                        idx += 1
                        continue
            merged.append((cs, ce))
            idx += 1

        for ms, me in merged:
            snippet = text[ms:me]
            # Skip meaningless boilerplate like "N/A" when other passages exist.
            if re.fullmatch(r"(?i)n/?a|[-•*.\s]+", snippet):
                continue
            final_items.append((section, ms, me))

    # Fallback: guarantee at least one passage for any non-empty résumé.
    if not final_items:
        trimmed = _trim_span(text, 0, len(text))
        if trimmed is not None:
            final_items.append(("GENERALE", trimmed[0], trimmed[1]))

    passages: list[PassageRecord] = []
    for p_idx, (section, start, end) in enumerate(final_items):
        p_text = text[start:end]
        passages.append(
            PassageRecord(
                passage_id=f"{resume_id}_p{p_idx:03d}",
                resume_id=resume_id,
                group_id=group_id,
                section=section,
                passage_index=p_idx,
                text=p_text,
                normalized_text=normalize_italian_text(p_text, lowercase=True, strip_placeholders=False),
                char_start=start,
                char_end=end,
                word_count=_word_count(p_text),
                source=source,
            )
        )
    return enrich_passages_with_context(passages)


_CONTEXTUAL_SECTIONS: frozenset[str] = frozenset(
    {"ESPERIENZA", "PROGETTI", "ISTRUZIONE", "VOLONTARIATO", "CERTIFICAZIONI"}
)
_DATE_OR_ROLE_HINT_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b|\b(?:manager|responsabile|coordinatore|director|lead|specialist|"
    r"analyst|analista|consulente|sviluppatore|ingegnere|tecnico|addetto|tirocinante|stage|"
    r"laurea|master|diploma|progetto)\b|\[AZIENDA\]|\[SCUOLA\]|\[UNIVERSITÀ\])",
    re.IGNORECASE,
)


def _extract_role_context_hint(text: str) -> str | None:
    """Extract a concise role/organization header hint from a passage when present."""
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not first_line:
        return None
    cleaned = _BULLET_PREFIX_RE.sub("", first_line).strip(" -–—•*:")
    words = cleaned.split()
    if 2 <= len(words) <= 18 and _DATE_OR_ROLE_HINT_RE.search(cleaned):
        return cleaned[:120]
    return None


def build_contextual_text(section: str, text: str, context_hint: str = "") -> str:
    """Prepend structural section + role context header without altering original span text."""
    sec = (section or "GENERALE").strip().upper()
    hint = context_hint.strip()
    if hint and hint.lower() not in text[: len(hint) + 12].lower():
        return f"[SEZIONE: {sec} | CONTESTO: {hint}] {text}"
    return f"[SEZIONE: {sec}] {text}"


def enrich_passages_with_context(passages: list[PassageRecord]) -> list[PassageRecord]:
    """Attach contextual retrieval headers to passages while preserving verbatim `text` and offsets."""
    if not passages:
        return []

    enriched: list[PassageRecord] = []
    last_hint_by_resume_sec: dict[tuple[str, str], str] = {}
    for p in passages:
        sec = (p.section or "GENERALE").strip().upper()
        key = (p.resume_id, sec)
        if sec in _CONTEXTUAL_SECTIONS:
            candidate_hint = _extract_role_context_hint(p.text)
            if candidate_hint:
                last_hint_by_resume_sec[key] = candidate_hint
        active_hint = last_hint_by_resume_sec.get(key, "") if sec in _CONTEXTUAL_SECTIONS else ""
        ctx_text = build_contextual_text(sec, p.text, context_hint=active_hint)
        enriched.append(p.model_copy(update={"contextual_text": ctx_text}))
    return enriched
