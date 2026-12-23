"""Italian ESCO taxonomy loading, editing, persistence, and optional live ESCO REST sync."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from semantic_skill_explorer.config import load_config, resolve_path
from semantic_skill_explorer.schemas import SkillDefinition

ESCO_SKILL_ENDPOINT = "https://ec.europa.eu/esco/api/resource/skill"


def _default_taxonomy_path() -> Path:
    cfg = load_config()
    rel = cfg.get("taxonomy", {}).get("path", "configs/esco_taxonomy_it.json")
    return resolve_path(rel)


def load_taxonomy(path: Path | None = None) -> list[SkillDefinition]:
    """Load and validate Italian ESCO skill definitions from JSON."""
    target = Path(path) if path is not None else _default_taxonomy_path()
    if not target.exists():
        raise FileNotFoundError(f"Taxonomy file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Taxonomy JSON must be a non-empty list of skills: {target}")

    skills: list[SkillDefinition] = []
    seen_ids: set[str] = set()
    for entry in raw:
        skill = SkillDefinition.model_validate(entry)
        if skill.skill_id in seen_ids:
            raise ValueError(f"Duplicate skill_id in taxonomy: {skill.skill_id}")
        seen_ids.add(skill.skill_id)
        skills.append(skill)
    return skills


def save_taxonomy(skills: list[SkillDefinition], path: Path | None = None) -> None:
    """Validate uniqueness and persist Italian ESCO skill definitions to UTF-8 JSON."""
    if not skills:
        raise ValueError("Cannot save an empty skill taxonomy.")
    seen_ids: set[str] = set()
    payload: list[dict[str, Any]] = []
    for skill in skills:
        validated = SkillDefinition.model_validate(skill)
        if validated.skill_id in seen_ids:
            raise ValueError(f"Duplicate skill_id in taxonomy: {validated.skill_id}")
        seen_ids.add(validated.skill_id)
        payload.append(validated.model_dump(mode="json"))

    target = Path(path) if path is not None else _default_taxonomy_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_skill_by_id(skills: list[SkillDefinition], skill_id: str) -> SkillDefinition:
    """Retrieve a skill definition by `skill_id` or raise KeyError."""
    for skill in skills:
        if skill.skill_id == skill_id:
            return skill
    raise KeyError(f"Unknown skill_id: {skill_id}")


def upsert_skill(skills: list[SkillDefinition], updated: SkillDefinition) -> list[SkillDefinition]:
    """Return an updated skill list replacing matching `skill_id` or appending if new."""
    validated = SkillDefinition.model_validate(updated)
    stamped = validated.model_copy(
        update={"updated_at": datetime.now(timezone.utc).isoformat()}
    )
    result: list[SkillDefinition] = []
    replaced = False
    for skill in skills:
        if skill.skill_id == stamped.skill_id:
            result.append(stamped)
            replaced = True
        else:
            result.append(skill)
    if not replaced:
        result.append(stamped)
    return result


def fetch_esco_skill_it(
    uri: str,
    version: str = "v1.2.0",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Fetch Italian/English labels and Italian description from the live EU ESCO REST API."""
    if not uri or not uri.startswith("http"):
        raise ValueError(f"Invalid ESCO URI: {uri!r}")
    response = httpx.get(
        ESCO_SKILL_ENDPOINT,
        params={"uri": uri, "language": "it", "selectedVersion": version},
        timeout=timeout,
        follow_redirects=True,
    )
    response.raise_for_status()
    data = response.json()

    pref_labels = data.get("preferredLabel") or {}
    alt_labels_raw = (data.get("alternativeLabel") or {}).get("it") or []
    desc_it_obj = (data.get("description") or {}).get("it") or {}
    desc_it = (desc_it_obj.get("literal") or "").strip()

    return {
        "esco_uri": data.get("uri", uri),
        "esco_version": version,
        "preferred_label_it": (pref_labels.get("it") or "").strip(),
        "preferred_label_en": (pref_labels.get("en") or "").strip(),
        "esco_description_it": desc_it,
        "alternative_labels_it": [lbl.strip() for lbl in alt_labels_raw if lbl and lbl.strip()],
    }
