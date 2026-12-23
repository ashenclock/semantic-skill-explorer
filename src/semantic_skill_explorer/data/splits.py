"""Leakage-free connected-component splitting and strict zero-leakage verification."""

from __future__ import annotations

import collections
import hashlib
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from semantic_skill_explorer.schemas import PassageRecord, QAExample, ResumeRecord, SplitManifest


def _ensure_group_ids(resumes: list[ResumeRecord]) -> dict[str, str]:
    """Return `resume_id -> group_id`, computing connected components if any group_id is missing."""
    if all(r.group_id for r in resumes):
        return {r.resume_id: r.group_id for r in resumes}

    adj: dict[tuple[str, str], set[tuple[str, str]]] = collections.defaultdict(set)
    for r in resumes:
        rn = ("R", r.resume_id)
        adj[rn].add(rn)
        for jid in r.jd_ids:
            jn = ("J", jid)
            adj[rn].add(jn)
            adj[jn].add(rn)
        if r.text_sha256:
            hn = ("H", r.text_sha256)
            adj[rn].add(hn)
            adj[hn].add(rn)

    visited: set[tuple[str, str]] = set()
    comps: list[list[str]] = []
    for node in sorted(adj.keys()):
        if node in visited:
            continue
        stack = [node]
        rids: list[str] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if cur[0] == "R":
                rids.append(cur[1])
            stack.extend(adj[cur] - visited)
        if rids:
            comps.append(sorted(rids))

    comps.sort(key=lambda x: x[0])
    mapping: dict[str, str] = {}
    for idx, rids in enumerate(comps):
        gid = f"grp_{idx:03d}"
        for rid in rids:
            mapping[rid] = gid
    return mapping


def _dominant_complexity(resumes: list[ResumeRecord]) -> str:
    totals: collections.Counter[str] = collections.Counter()
    for r in resumes:
        totals.update(r.complexity_counts)
    if not totals:
        return "Unknown"
    # Deterministic tie-break: Complex > Intermediate > Basic
    order = {"Complex": 0, "Intermediate": 1, "Basic": 2}
    return min(totals.keys(), key=lambda k: (-totals[k], order.get(k, 99), k))


def _group_stratum(group_resumes: list[ResumeRecord], median_words: float) -> str:
    comp = _dominant_complexity(group_resumes)
    avg_words = statistics.mean(r.word_count for r in group_resumes)
    length_bucket = "long" if avg_words >= median_words else "short"
    return f"{comp}_{length_bucket}"


def _exact_subset_sum_groups(
    group_ids: list[str],
    sizes: dict[str, int],
    target: int,
) -> list[str] | None:
    """Deterministic DP subset sum over whole groups to hit exact `target` résumé count."""
    dp: dict[int, list[str]] = {0: []}
    for gid in group_ids:
        sz = sizes[gid]
        if sz > target:
            continue
        new_entries: dict[int, list[str]] = {}
        for cur_sum, chosen in dp.items():
            nxt = cur_sum + sz
            if nxt <= target and nxt not in dp and nxt not in new_entries:
                new_entries[nxt] = [*chosen, gid]
        dp.update(new_entries)
        if target in dp:
            return dp[target]
    return dp.get(target)


def _select_stratified_test_groups(
    groups: dict[str, list[ResumeRecord]],
    group_strata: dict[str, str],
    test_resume_count: int,
    seed: int,
) -> set[str]:
    """Select whole connected-component groups summing to EXACTLY `test_resume_count` résumés."""
    rng = np.random.default_rng(seed)
    sizes = {gid: len(rlist) for gid, rlist in groups.items()}
    total_resumes = sum(sizes.values())
    if test_resume_count >= total_resumes:
        raise ValueError(
            f"test_resume_count ({test_resume_count}) must be strictly less than total résumés ({total_resumes})"
        )

    strata_to_gids: dict[str, list[str]] = collections.defaultdict(list)
    for gid in sorted(groups.keys()):
        strata_to_gids[group_strata[gid]].append(gid)

    # Deterministically permute groups inside each stratum.
    shuffled_strata: dict[str, list[str]] = {}
    for stratum in sorted(strata_to_gids.keys()):
        gids = list(strata_to_gids[stratum])
        perm = rng.permutation(len(gids))
        shuffled_strata[stratum] = [gids[i] for i in perm]

    # Proportional target résumé quota per stratum (largest-remainder rounding).
    exact_quotas: dict[str, float] = {
        s: test_resume_count * sum(sizes[g] for g in gids) / total_resumes
        for s, gids in shuffled_strata.items()
    }
    stratum_targets: dict[str, int] = {s: int(q) for s, q in exact_quotas.items()}
    remainder = test_resume_count - sum(stratum_targets.values())
    for s in sorted(
        exact_quotas.keys(),
        key=lambda k: (-(exact_quotas[k] - stratum_targets[k]), k),
    )[:remainder]:
        stratum_targets[s] += 1

    selected: list[str] = []
    selected_set: set[str] = set()
    stratum_counts: dict[str, int] = collections.Counter()
    current_total = 0

    # Pass 1: greedily satisfy each stratum target without exceeding global budget.
    for stratum in sorted(shuffled_strata.keys()):
        target_s = stratum_targets[stratum]
        for gid in shuffled_strata[stratum]:
            sz = sizes[gid]
            if stratum_counts[stratum] + sz <= target_s and current_total + sz <= test_resume_count:
                selected.append(gid)
                selected_set.add(gid)
                stratum_counts[stratum] += sz
                current_total += sz

    # Pass 2: fill any remaining budget from most under-represented strata.
    if current_total < test_resume_count:
        remaining_gids = [
            gid
            for stratum in sorted(
                shuffled_strata.keys(),
                key=lambda s: (stratum_counts[s] - exact_quotas[s], s),
            )
            for gid in shuffled_strata[stratum]
            if gid not in selected_set
        ]
        for gid in remaining_gids:
            sz = sizes[gid]
            if current_total + sz <= test_resume_count:
                selected.append(gid)
                selected_set.add(gid)
                stratum_counts[group_strata[gid]] += sz
                current_total += sz
            if current_total == test_resume_count:
                break

    # Pass 3: exact swap or subset-sum fallback if whole-group sizes caused an off-by-k gap.
    if current_total != test_resume_count:
        deficit = test_resume_count - current_total
        unselected = [g for g in sorted(groups.keys()) if g not in selected_set]
        swapped = False
        for out_g in list(selected):
            for in_g in unselected:
                if sizes[in_g] - sizes[out_g] == deficit:
                    selected_set.remove(out_g)
                    selected_set.add(in_g)
                    current_total += deficit
                    swapped = True
                    break
            if swapped:
                break

    if current_total != test_resume_count:
        ordered_all = [
            gid for s in sorted(shuffled_strata.keys()) for gid in shuffled_strata[s]
        ]
        dp_sol = _exact_subset_sum_groups(ordered_all, sizes, test_resume_count)
        if dp_sol is None:
            raise ValueError(
                f"Cannot select whole connected-component groups summing to exact test_resume_count={test_resume_count}"
            )
        selected_set = set(dp_sol)

    return selected_set


def create_leakage_free_splits(
    resumes: list[ResumeRecord],
    test_resume_count: int = 25,
    n_folds: int = 5,
    seed: int = 42,
) -> SplitManifest:
    """Create a zero-leakage dev/test split and StratifiedGroupKFold dev CV assignment."""
    if not resumes:
        raise ValueError("Cannot split an empty résumé list.")
    if test_resume_count < 1 or test_resume_count >= len(resumes):
        raise ValueError(
            f"test_resume_count must be between 1 and {len(resumes) - 1}, got {test_resume_count}"
        )
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    resume_to_group = _ensure_group_ids(resumes)
    groups: dict[str, list[ResumeRecord]] = collections.defaultdict(list)
    for r in resumes:
        groups[resume_to_group[r.resume_id]].append(r)

    median_words = float(statistics.median(r.word_count for r in resumes))
    group_strata = {gid: _group_stratum(rlist, median_words) for gid, rlist in groups.items()}

    test_group_set = _select_stratified_test_groups(
        groups=groups,
        group_strata=group_strata,
        test_resume_count=test_resume_count,
        seed=seed,
    )
    dev_group_set = set(groups.keys()) - test_group_set
    if len(dev_group_set) < n_folds:
        raise ValueError(
            f"Not enough dev groups ({len(dev_group_set)}) to build {n_folds} leakage-free folds."
        )

    test_resumes = sorted(
        [r for r in resumes if resume_to_group[r.resume_id] in test_group_set],
        key=lambda r: r.resume_id,
    )
    dev_resumes = sorted(
        [r for r in resumes if resume_to_group[r.resume_id] in dev_group_set],
        key=lambda r: r.resume_id,
    )
    if len(test_resumes) != test_resume_count:
        raise RuntimeError(
            f"Internal split error: expected {test_resume_count} test résumés, got {len(test_resumes)}"
        )

    # Stratification labels for dev StratifiedGroupKFold (fall back gracefully if strata are small).
    dev_y = [group_strata[resume_to_group[r.resume_id]] for r in dev_resumes]
    dev_groups_arr = [resume_to_group[r.resume_id] for r in dev_resumes]
    stratum_group_counts = collections.Counter(
        group_strata[gid] for gid in dev_group_set
    )
    if min(stratum_group_counts.values()) < n_folds:
        dev_y = [_dominant_complexity(groups[resume_to_group[r.resume_id]]) for r in dev_resumes]
        comp_group_counts = collections.Counter(
            _dominant_complexity(groups[gid]) for gid in dev_group_set
        )
        if min(comp_group_counts.values()) < n_folds:
            dev_y = [
                "long" if r.word_count >= median_words else "short" for r in dev_resumes
            ]
            len_group_counts = collections.Counter(
                "long"
                if statistics.mean(x.word_count for x in groups[gid]) >= median_words
                else "short"
                for gid in dev_group_set
            )
            if min(len_group_counts.values()) < n_folds:
                dev_y = ["all"] * len(dev_resumes)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dev_folds: dict[str, int] = {}
    indices = np.arange(len(dev_resumes))
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(indices, dev_y, dev_groups_arr)):
        for i in val_idx:
            dev_folds[dev_resumes[int(i)].resume_id] = int(fold_idx)

    test_jd_ids = sorted({jid for r in test_resumes for jid in r.jd_ids})
    dev_jd_ids = sorted({jid for r in dev_resumes for jid in r.jd_ids})

    if set(test_jd_ids) & set(dev_jd_ids):
        raise AssertionError(
            f"JD leakage detected across dev/test split: {sorted(set(test_jd_ids) & set(dev_jd_ids))}"
        )

    return SplitManifest(
        split_seed=seed,
        test_resume_ids=[r.resume_id for r in test_resumes],
        dev_resume_ids=[r.resume_id for r in dev_resumes],
        test_jd_ids=test_jd_ids,
        dev_jd_ids=dev_jd_ids,
        test_group_ids=sorted(test_group_set),
        dev_group_ids=sorted(dev_group_set),
        resume_to_group=dict(sorted(resume_to_group.items())),
        dev_folds=dict(sorted(dev_folds.items())),
        total_resumes=len(resumes),
        total_groups=len(groups),
        zero_leakage_verified=True,
    )


def verify_zero_leakage(
    manifest: SplitManifest,
    examples: list[QAExample],
    passages: list[PassageRecord] | None = None,
) -> dict[str, Any]:
    """Assert zero leakage across dev/test and across all dev CV folds.

    Raises `AssertionError` if any overlap exists on resume_id, jd_id, group_id,
    résumé text SHA-256 hash, or passage_id.
    """
    dev_resumes = set(manifest.dev_resume_ids)
    test_resumes = set(manifest.test_resume_ids)
    dev_groups = set(manifest.dev_group_ids)
    test_groups = set(manifest.test_group_ids)
    dev_jds_manifest = set(manifest.dev_jd_ids)
    test_jds_manifest = set(manifest.test_jd_ids)

    resume_overlap = dev_resumes & test_resumes
    if resume_overlap:
        raise AssertionError(f"Resume ID leakage between dev and test: {sorted(resume_overlap)}")

    group_overlap = dev_groups & test_groups
    if group_overlap:
        raise AssertionError(f"Group ID leakage between dev and test: {sorted(group_overlap)}")

    jd_manifest_overlap = dev_jds_manifest & test_jds_manifest
    if jd_manifest_overlap:
        raise AssertionError(
            f"Manifest JD ID leakage between dev and test: {sorted(jd_manifest_overlap)}"
        )

    all_manifest_resumes = dev_resumes | test_resumes
    if len(all_manifest_resumes) != manifest.total_resumes:
        raise AssertionError(
            f"total_resumes mismatch: manifest says {manifest.total_resumes}, "
            f"dev+test has {len(all_manifest_resumes)}"
        )

    # Recompute JD sets and résumé text hashes directly from raw QA examples.
    dev_jds_actual: set[str] = set()
    test_jds_actual: set[str] = set()
    dev_hashes: set[str] = set()
    test_hashes: set[str] = set()
    resume_to_jds: dict[str, set[str]] = collections.defaultdict(set)
    unassigned_resumes: set[str] = set()

    for ex in examples:
        r_hash = hashlib.sha256(ex.resume.encode("utf-8")).hexdigest()
        resume_to_jds[ex.resume_id].add(ex.jd_id)
        if ex.resume_id in dev_resumes:
            dev_jds_actual.add(ex.jd_id)
            dev_hashes.add(r_hash)
        elif ex.resume_id in test_resumes:
            test_jds_actual.add(ex.jd_id)
            test_hashes.add(r_hash)
        else:
            unassigned_resumes.add(ex.resume_id)

    if unassigned_resumes:
        raise AssertionError(
            f"Examples contain resume_ids missing from split manifest: {sorted(unassigned_resumes)}"
        )

    jd_actual_overlap = dev_jds_actual & test_jds_actual
    if jd_actual_overlap:
        raise AssertionError(
            f"Actual JD ID leakage between dev and test examples: {sorted(jd_actual_overlap)}"
        )

    hash_overlap = dev_hashes & test_hashes
    if hash_overlap:
        raise AssertionError(
            f"Identical résumé text SHA-256 leaked between dev and test: {sorted(hash_overlap)}"
        )

    # Verify dev CV folds: exact coverage and zero group/JD overlap across folds.
    fold_keys = set(manifest.dev_folds.keys())
    if fold_keys != dev_resumes:
        missing = sorted(dev_resumes - fold_keys)
        extra = sorted(fold_keys - dev_resumes)
        raise AssertionError(
            f"dev_folds keys do not match dev_resume_ids (missing={missing}, extra={extra})"
        )

    fold_to_groups: dict[int, set[str]] = collections.defaultdict(set)
    fold_to_jds: dict[int, set[str]] = collections.defaultdict(set)
    fold_resume_counts: collections.Counter[int] = collections.Counter()

    for rid, fold_idx in manifest.dev_folds.items():
        if rid not in manifest.resume_to_group:
            raise AssertionError(f"Resume {rid!r} missing from manifest.resume_to_group")
        gid = manifest.resume_to_group[rid]
        if gid not in dev_groups:
            raise AssertionError(f"Dev resume {rid!r} belongs to non-dev group {gid!r}")
        fold_to_groups[fold_idx].add(gid)
        fold_to_jds[fold_idx].update(resume_to_jds.get(rid, set()))
        fold_resume_counts[fold_idx] += 1

    fold_ids = sorted(fold_to_groups.keys())
    for i, f1 in enumerate(fold_ids):
        for f2 in fold_ids[i + 1 :]:
            g_ov = fold_to_groups[f1] & fold_to_groups[f2]
            if g_ov:
                raise AssertionError(
                    f"Group leakage between dev folds {f1} and {f2}: {sorted(g_ov)}"
                )
            j_ov = fold_to_jds[f1] & fold_to_jds[f2]
            if j_ov:
                raise AssertionError(
                    f"JD leakage between dev folds {f1} and {f2}: {sorted(j_ov)}"
                )

    dev_passage_ids: set[str] = set()
    test_passage_ids: set[str] = set()
    if passages is not None:
        dev_p_groups: set[str] = set()
        test_p_groups: set[str] = set()
        for p in passages:
            if p.resume_id in dev_resumes:
                if p.passage_id in dev_passage_ids:
                    raise AssertionError(f"Duplicate passage_id in dev: {p.passage_id}")
                dev_passage_ids.add(p.passage_id)
                if p.group_id:
                    dev_p_groups.add(p.group_id)
            elif p.resume_id in test_resumes:
                if p.passage_id in test_passage_ids:
                    raise AssertionError(f"Duplicate passage_id in test: {p.passage_id}")
                test_passage_ids.add(p.passage_id)
                if p.group_id:
                    test_p_groups.add(p.group_id)
            else:
                raise AssertionError(
                    f"Passage {p.passage_id!r} references unknown resume_id {p.resume_id!r}"
                )

        p_overlap = dev_passage_ids & test_passage_ids
        if p_overlap:
            raise AssertionError(f"Passage ID leakage between dev and test: {sorted(p_overlap)}")
        pg_overlap = dev_p_groups & test_p_groups
        if pg_overlap:
            raise AssertionError(
                f"Passage group_id leakage between dev and test: {sorted(pg_overlap)}"
            )

    return {
        "passed": True,
        "dev_resumes": len(dev_resumes),
        "test_resumes": len(test_resumes),
        "dev_groups": len(dev_groups),
        "test_groups": len(test_groups),
        "dev_jds": len(dev_jds_actual),
        "test_jds": len(test_jds_actual),
        "dev_passages": len(dev_passage_ids),
        "test_passages": len(test_passage_ids),
        "n_folds": len(fold_ids),
        "fold_resume_counts": {str(k): int(fold_resume_counts[k]) for k in fold_ids},
        "overlaps": {
            "dev_test_resumes": 0,
            "dev_test_groups": 0,
            "dev_test_jds": 0,
            "dev_test_resume_hashes": 0,
            "dev_test_passages": 0,
            "cross_fold_groups": 0,
            "cross_fold_jds": 0,
        },
    }


def save_split_manifest(manifest: SplitManifest, path: Path) -> None:
    """Persist `SplitManifest` to formatted UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_split_manifest(path: Path) -> SplitManifest:
    """Load and validate a `SplitManifest` from JSON."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Split manifest not found: {target}")
    return SplitManifest.model_validate_json(target.read_text(encoding="utf-8"))
