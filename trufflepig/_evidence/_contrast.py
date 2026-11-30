"""Pairwise contrast discriminator scoring for ambiguous cancer-type pairs."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from ._facade import evidence_attr
from ._constants import (
    _CONTRAST_DISCRIMINATOR_LOW_TPM,
    _CONTRAST_DISCRIMINATOR_MIN_CONTEXT_SUPPORT,
    _CONTRAST_DISCRIMINATOR_MIN_MARGIN,
    _CONTRAST_DISCRIMINATOR_MIN_PRIMARY_HITS,
    _CONTRAST_DISCRIMINATOR_MIN_SCORE,
    _CONTRAST_DISCRIMINATOR_MIN_TOTAL_HITS,
    _CONTRAST_DISCRIMINATOR_PRIMARY_HIGH_TPM,
    _CONTRAST_DISCRIMINATOR_STRONG_MARGIN,
    _CONTRAST_DISCRIMINATOR_STRONG_SCORE,
    _CONTRAST_DISCRIMINATOR_STRONG_TOTAL_HITS,
    _CONTRAST_DISCRIMINATOR_SUPPORTING_HIGH_TPM,
    _ENTITY_CONSENSUS_MARKER_AXIS,
    _LOGGER,
)
from ._ontology import (
    _clean,
    _code_has_registry_ancestor,
    _registry_by_code,
    _registry_parent_chain,
    _safe_bool,
    _safe_float,
    _safe_int,
)
from ._models import (
    CancerTypeEvidence,
    _hypothesis,
)
from ._context_conflicts import (
    _context_support_by_code,
    _marker_coherence,
    _marker_coherence_selection_grade,
    _primary_context_codes,
    _top_coarse_reference_code,
    _top_code,
)


@lru_cache(maxsize=1)
def _contrast_discriminator_rows() -> tuple[dict[str, Any], ...]:
    """Curated two-way expression discriminators shipped by pirlygenes."""
    try:
        from pirlygenes import cancer_type_discriminators_df
    except ImportError:
        return ()
    try:
        # Use the public accessor rather than loading the CSV directly. Since
        # pirlygenes 5.23.45 this validates and exposes the evidence-role and
        # report-promotion safety policy carried by every row.
        df = cancer_type_discriminators_df()
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "pirlygenes cancer-type discriminator table unavailable",
            exc_info=True,
        )
        return ()
    if df is None or getattr(df, "empty", True):
        return ()
    rows: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        contrast = _clean(row.get("contrast"))
        type_a = _clean(row.get("type_a")).upper()
        type_b = _clean(row.get("type_b")).upper()
        favors = _clean(row.get("favors")).upper()
        symbol = _clean(row.get("Symbol") or row.get("symbol"))
        if not contrast or not type_a or not type_b or favors not in {type_a, type_b}:
            continue
        if not symbol:
            continue
        rows.append(
            {
                "contrast": contrast,
                "type_a": type_a,
                "type_b": type_b,
                "favors": favors,
                "symbol": symbol,
                "direction": _clean(row.get("direction")).lower() or "high",
                "tier": _clean(row.get("tier")).lower() or "supporting",
                "separability": _clean(row.get("separability")).lower(),
                "source": _clean(row.get("source")),
                "support_type": _clean(row.get("support_type")),
                "source_anchor": _clean(row.get("source_anchor")),
                "evidence_role": _clean(row.get("evidence_role")),
                "promote_report_scope": _safe_bool(
                    row.get("promote_report_scope"),
                    default=False,
                ),
                "validation_scope": _clean(row.get("validation_scope")),
                "conflict_policy": _clean(row.get("conflict_policy")),
            }
        )
    return tuple(rows)


def _contrast_marker_weight(row: Mapping[str, Any]) -> float:
    return 2.0 if _clean(row.get("tier")).lower() == "primary" else 1.0


def _contrast_marker_passes(row: Mapping[str, Any], observed_tpm: float) -> bool:
    direction = _clean(row.get("direction")).lower()
    tier = _clean(row.get("tier")).lower()
    if direction == "low":
        return observed_tpm <= _CONTRAST_DISCRIMINATOR_LOW_TPM
    threshold = (
        _CONTRAST_DISCRIMINATOR_PRIMARY_HIGH_TPM
        if tier == "primary"
        else _CONTRAST_DISCRIMINATOR_SUPPORTING_HIGH_TPM
    )
    return observed_tpm >= threshold


def _contrast_side_signal(
    rows: list[Mapping[str, Any]],
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    total_weight = 0.0
    hit_weight = 0.0
    primary_hits = 0
    total_hits = 0
    marker_details: list[dict[str, Any]] = []
    high_burden = 0.0
    sources: set[str] = set()
    support_types: set[str] = set()
    separability: set[str] = set()
    for row in rows:
        symbol = _clean(row.get("symbol"))
        if not symbol:
            continue
        observed = _safe_float(sample_tpm_by_symbol.get(symbol))
        weight = _contrast_marker_weight(row)
        passes = _contrast_marker_passes(row, observed)
        total_weight += weight
        if passes:
            hit_weight += weight
            total_hits += 1
            if _clean(row.get("tier")).lower() == "primary":
                primary_hits += 1
        if _clean(row.get("direction")).lower() != "low":
            high_burden += observed
        source = _clean(row.get("source"))
        support_type = _clean(row.get("support_type"))
        sep = _clean(row.get("separability")).lower()
        if source:
            sources.add(source)
        if support_type:
            support_types.add(support_type)
        if sep:
            separability.add(sep)
        marker_details.append(
            {
                "gene": symbol,
                "tpm": round(float(observed), 3),
                "direction": _clean(row.get("direction")).lower() or "high",
                "tier": _clean(row.get("tier")).lower() or "supporting",
                "passes": bool(passes),
            }
        )
    marker_details.sort(
        key=lambda item: (
            not bool(item.get("passes")),
            0 if item.get("tier") == "primary" else 1,
            -_safe_float(item.get("tpm")),
            str(item.get("gene") or ""),
        )
    )
    return {
        "score": float(hit_weight / total_weight) if total_weight > 0 else 0.0,
        "primary_hits": primary_hits,
        "total_hits": total_hits,
        "total_markers": len(marker_details),
        "high_burden_tpm": round(float(high_burden), 3),
        "markers": marker_details,
        "sources": sorted(sources),
        "support_types": sorted(support_types),
        "separability": sorted(separability),
    }


def _contrast_minimums_for_signal(signal: Mapping[str, Any]) -> tuple[float, float, int]:
    separability = set(signal.get("separability") or [])
    min_score = _CONTRAST_DISCRIMINATOR_MIN_SCORE
    min_margin = _CONTRAST_DISCRIMINATOR_MIN_MARGIN
    min_total_hits = _CONTRAST_DISCRIMINATOR_MIN_TOTAL_HITS
    if "poor" in separability:
        min_score += 0.10
        min_margin += 0.10
        min_total_hits += 1
    return min_score, min_margin, min_total_hits


def _contrast_signal_is_strong(signal: Mapping[str, Any], margin: float) -> bool:
    return bool(
        _safe_float(signal.get("score")) >= _CONTRAST_DISCRIMINATOR_STRONG_SCORE
        and margin >= _CONTRAST_DISCRIMINATOR_STRONG_MARGIN
        and _safe_int(signal.get("primary_hits"), 0)
        >= _CONTRAST_DISCRIMINATOR_MIN_PRIMARY_HITS
        and _safe_int(signal.get("total_hits"), 0)
        >= _CONTRAST_DISCRIMINATOR_STRONG_TOTAL_HITS
    )


def _contrast_participant_for_code(code: str, type_a: str, type_b: str) -> str:
    """Return the contrast side represented by an exact or descendant code."""
    code = _clean(code)
    participants = (type_a, type_b)
    if code in participants:
        return code
    return next(
        (
            ancestor
            for ancestor in _registry_parent_chain(code)
            if ancestor in participants
        ),
        "",
    )


def _contrast_participant_support(
    participant: str,
    support_by_code: Mapping[str, float],
) -> tuple[float, str]:
    """Return the strongest context support represented by a contrast side."""
    matches = [
        (float(_safe_float(support)), code)
        for code, support in support_by_code.items()
        if _safe_float(support) > 0
        and _code_has_registry_ancestor(code, participant)
    ]
    if not matches:
        return 0.0, ""
    support, matched_code = max(
        matches,
        key=lambda item: (item[0], item[1] == participant, item[1]),
    )
    return support, matched_code


def _contrast_context_code(
    type_a: str,
    type_b: str,
    support_by_code: Mapping[str, float],
    top_code: str,
) -> tuple[str, float, str, str]:
    top_participant = _contrast_participant_for_code(top_code, type_a, type_b)
    candidates: list[tuple[str, float, str]] = []
    for participant in (type_a, type_b):
        support, matched_code = _contrast_participant_support(
            participant,
            support_by_code,
        )
        if participant == top_participant:
            support = max(1.0, support)
            matched_code = top_code
        candidates.append((participant, support, matched_code))
    participant, support, matched_code = max(
        candidates,
        key=lambda item: (item[1], item[0] == top_participant, item[0]),
    )
    if support <= 0:
        return "", 0.0, "", top_participant
    return participant, float(support), matched_code, top_participant


def _contrast_consensus_context(
    analysis: Mapping[str, Any],
    type_a: str,
    type_b: str,
) -> str:
    """Return shared broad/coarse support at the contrast-participant level."""
    broad_participant = _contrast_participant_for_code(
        _top_code(analysis),
        type_a,
        type_b,
    )
    coarse_participant = _contrast_participant_for_code(
        _top_coarse_reference_code(analysis),
        type_a,
        type_b,
    )
    if broad_participant and broad_participant == coarse_participant:
        return broad_participant
    return ""


def _contrast_active_ambiguity(
    *,
    contrast: str,
    type_a: str,
    type_b: str,
    winner_code: str,
    context_code: str,
    context_match_code: str,
    top_code: str,
    top_participant: str,
    context_is_primary: bool,
    broad_uncertain: bool,
    context_marker_incoherent: bool,
    strong_signal: bool,
) -> dict[str, Any]:
    """Describe whether a contrast is local enough to select a label."""
    top_participates = bool(top_participant)
    context_is_top = context_code == top_participant
    same_top = winner_code == top_participant
    same_context = winner_code == context_code
    return {
        "contrast": contrast,
        "participants": [type_a, type_b],
        "winner": winner_code,
        "top_code": top_code,
        "top_participant": top_participant,
        "context_code": context_code,
        "context_match_code": context_match_code,
        "top_participates": bool(top_participates),
        "context_is_top": bool(context_is_top),
        "context_is_primary": bool(context_is_primary),
        "same_top": bool(same_top),
        "same_context": bool(same_context),
        "broad_uncertain": bool(broad_uncertain),
        "context_marker_incoherent": bool(context_marker_incoherent),
        "strong_signal": bool(strong_signal),
        "active_for_report_label": bool(
            top_participates
            and context_is_top
            and not same_top
            and (
                same_context
                or broad_uncertain
                or context_marker_incoherent
            )
        ),
    }


def _add_contrast_discriminator_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
    analysis: Mapping[str, Any],
) -> None:
    """Apply pirlygenes two-way discriminators as interpretable contrast evidence."""
    if not sample_tpm_by_symbol:
        return
    rows = evidence_attr("_contrast_discriminator_rows", _contrast_discriminator_rows)()
    if not rows:
        return
    registry = evidence_attr("_registry_by_code", _registry_by_code)()
    support_by_code = _context_support_by_code(analysis)
    top_code = _top_code(analysis)
    primary_contexts = _primary_context_codes(analysis)
    fit_quality = analysis.get("fit_quality") or {}
    fit_label = (
        _clean(fit_quality.get("label")).lower()
        if isinstance(fit_quality, Mapping)
        else ""
    )
    broad_uncertain = fit_label in {"weak", "ambiguous"}

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_clean(row.get("contrast")), []).append(row)
    activated_nominations: list[tuple[str, str, CancerTypeEvidence]] = []

    for contrast, contrast_rows in grouped.items():
        first = contrast_rows[0]
        type_a = _clean(first.get("type_a")).upper()
        type_b = _clean(first.get("type_b")).upper()
        if type_a not in registry or type_b not in registry:
            continue
        consensus_context = _contrast_consensus_context(
            analysis,
            type_a,
            type_b,
        )
        (
            context_code,
            context_support,
            context_match_code,
            top_participant,
        ) = _contrast_context_code(
            type_a,
            type_b,
            support_by_code,
            top_code,
        )
        if (
            not context_code
            or context_support < _CONTRAST_DISCRIMINATOR_MIN_CONTEXT_SUPPORT
        ):
            continue

        by_side = {
            code: [row for row in contrast_rows if _clean(row.get("favors")).upper() == code]
            for code in (type_a, type_b)
        }
        signal_by_side = {
            code: _contrast_side_signal(side_rows, sample_tpm_by_symbol)
            for code, side_rows in by_side.items()
        }
        winner_code = max(
            (type_a, type_b),
            key=lambda code: (
                _safe_float(signal_by_side[code].get("score")),
                _safe_int(signal_by_side[code].get("primary_hits"), 0),
                _safe_float(signal_by_side[code].get("high_burden_tpm")),
                -1 if code == context_code else 0,
                code,
            ),
        )
        loser_code = type_b if winner_code == type_a else type_a
        winner_signal = signal_by_side[winner_code]
        loser_signal = signal_by_side[loser_code]
        winner_score = _safe_float(winner_signal.get("score"))
        loser_score = _safe_float(loser_signal.get("score"))
        margin = winner_score - loser_score
        min_score, min_margin, min_total_hits = _contrast_minimums_for_signal(
            winner_signal
        )
        if winner_score < min_score or margin < min_margin:
            continue
        if (
            _safe_int(winner_signal.get("primary_hits"), 0)
            < _CONTRAST_DISCRIMINATOR_MIN_PRIMARY_HITS
            or _safe_int(winner_signal.get("total_hits"), 0) < min_total_hits
        ):
            continue
        policy = {
            "evidence_roles": sorted(
                {
                    _clean(row.get("evidence_role"))
                    for row in contrast_rows
                    if _clean(row.get("evidence_role"))
                }
            ),
            "promote_report_scope": bool(
                contrast_rows
                and all(
                    _safe_bool(
                        row.get("promote_report_scope"),
                        default=False,
                    )
                    for row in contrast_rows
                )
            ),
            "validation_scopes": sorted(
                {
                    _clean(row.get("validation_scope"))
                    for row in contrast_rows
                    if _clean(row.get("validation_scope"))
                }
            ),
            "conflict_policies": sorted(
                {
                    _clean(row.get("conflict_policy"))
                    for row in contrast_rows
                    if _clean(row.get("conflict_policy"))
                }
            ),
        }

        same_context = winner_code == context_code
        same_top = winner_code == top_participant
        top_participates = bool(top_participant)
        context_is_top = context_code == top_participant
        context_is_primary = any(
            _contrast_participant_for_code(code, type_a, type_b) == context_code
            for code in primary_contexts
        )
        strong_signal = _contrast_signal_is_strong(winner_signal, margin)
        marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(winner_code, sample_tpm_by_symbol)
        # A parent contrast can be activated by a more specific registry child
        # (for example BRCA_Basal participating in BRCA_vs_SARC_EPITH). Judge
        # whether the active diagnosis is coherent on that matched child, not
        # on the broader participant's potentially different marker program.
        context_marker_coherence_code = context_match_code or context_code
        context_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(
            context_marker_coherence_code,
            sample_tpm_by_symbol,
        )
        context_marker_incoherent = bool(
            context_marker_coherence
            and not _marker_coherence_selection_grade(context_marker_coherence)
        )
        active_ambiguity = _contrast_active_ambiguity(
            contrast=contrast,
            type_a=type_a,
            type_b=type_b,
            winner_code=winner_code,
            context_code=context_code,
            context_match_code=context_match_code,
            top_code=top_code,
            top_participant=top_participant,
            context_is_primary=context_is_primary,
            broad_uncertain=broad_uncertain,
            context_marker_incoherent=context_marker_incoherent,
            strong_signal=strong_signal,
        )
        blockers: list[str] = []
        # If the contrast agrees with the current top broad RNA label, it is
        # explanatory support only. Let the existing primary-expression row
        # carry that label; otherwise a same-top contrast can accidentally
        # outrank exact rare-reference evidence without changing the code.
        can_select = False if same_top else same_context
        if can_select and (not top_participates or not context_is_top):
            blockers.append(
                "contrast marker evidence is outside the active top-code "
                "ambiguity; coarse-only or secondary-context contrasts are "
                "recorded but do not set the report label"
            )
            can_select = False
        if not can_select and not same_top:
            can_select = bool(
                top_participates
                and context_is_top
                and (broad_uncertain or context_marker_incoherent)
            )
            if not top_participates or not context_is_top:
                blockers.append(
                    f"contrast {contrast} does not resolve the active top RNA "
                    f"context {top_code}; cross-code contrast promotion "
                    "requires the top RNA call to be one side of the contrast"
                )
            if not can_select:
                blockers.append(
                    f"contrast favors {winner_code}, but first-pass context "
                    f"{context_code} is not uncertain or marker-incoherent"
                )
        if (
            can_select
            and not same_context
            and consensus_context
            and consensus_context == context_code
            and not strong_signal
        ):
            blockers.append(
                "pan-cancer signature-ranker context and coarse reference matching both support "
                f"{context_code}; contrast marker evidence is recorded but does "
                "not override that consensus"
            )
            can_select = False
        if (
            can_select
            and marker_coherence
            and not _marker_coherence_selection_grade(marker_coherence)
        ):
            blockers.append(
                f"{winner_code} marker program is {marker_coherence.get('status')} "
                f"({marker_coherence.get('detected')}/"
                f"{marker_coherence.get('total')} expected high markers; "
                f"{marker_coherence.get('required_for_consistent')} required)"
            )
            can_select = False
        if not policy["promote_report_scope"]:
            blockers.append(
                "pirlygenes validates this discriminator as pairwise "
                "hypothesis evidence only; it cannot promote report scope or "
                "supply an entity-consensus vote"
            )
            can_select = False

        support = float(
            np.clip(
                0.55 * winner_score
                + 0.25 * max(margin, 0.0)
                + 0.20 * min(context_support, 1.0),
                0.0,
                1.0,
            )
        )
        # A parent-level contrast agreeing with an active child is explanatory
        # evidence for that child, not a competing report-label hypothesis. If
        # it were placed on a new parent row, later hierarchy/centroid fusion
        # could broaden the already-more-specific child call to its parent.
        evidence_code = (
            top_code
            if same_top and _code_has_registry_ancestor(top_code, winner_code)
            else winner_code
        )
        hypothesis = _hypothesis(hypotheses, evidence_code)
        hypothesis.add_source("contrast_discriminator")
        hypothesis.expression_reference_cancer_type = (
            hypothesis.expression_reference_cancer_type or winner_code
        )
        hypothesis.reference_cancer_type = (
            hypothesis.reference_cancer_type or context_code or winner_code
        )
        hypothesis.related_context_code = hypothesis.related_context_code or context_code
        hypothesis.related_context_support = max(
            hypothesis.related_context_support,
            context_support,
        )
        hypothesis.contrast_discriminator_support = max(
            hypothesis.contrast_discriminator_support,
            support,
        )
        hypothesis.basis = hypothesis.basis or (
            f"{contrast} contrast marker program favors {winner_code} over "
            f"{loser_code} in a {context_code} expression context"
        )
        hypothesis.details.update(
            {
                "contrast_discriminator": contrast,
                "contrast_discriminator_context_code": context_code,
                "contrast_discriminator_context_match_code": context_match_code,
                "contrast_discriminator_context_marker_coherence_code": (
                    context_marker_coherence_code
                ),
                "contrast_discriminator_top_participant": top_participant,
                "contrast_discriminator_context_support": round(
                    float(context_support),
                    4,
                ),
                "contrast_discriminator_context_is_primary": bool(context_is_primary),
                "contrast_discriminator_winner": winner_code,
                "contrast_discriminator_loser": loser_code,
                "contrast_discriminator_winner_score": round(float(winner_score), 4),
                "contrast_discriminator_loser_score": round(float(loser_score), 4),
                "contrast_discriminator_margin": round(float(margin), 4),
                "contrast_discriminator_strong_signal": bool(strong_signal),
                "contrast_discriminator_broad_fit_label": fit_label,
                "contrast_discriminator_consensus_context": consensus_context,
                "contrast_discriminator_active_ambiguity": active_ambiguity,
                "contrast_discriminator_sources": winner_signal.get("sources") or [],
                "contrast_discriminator_support_types": (
                    winner_signal.get("support_types") or []
                ),
                "contrast_discriminator_winner_markers": (
                    winner_signal.get("markers") or []
                )[:8],
                "contrast_discriminator_loser_markers": (
                    loser_signal.get("markers") or []
                )[:8],
                "contrast_discriminator_upstream_policy": policy,
            }
        )
        if marker_coherence:
            hypothesis.details["contrast_discriminator_marker_coherence"] = (
                marker_coherence
            )
        if context_marker_coherence:
            hypothesis.details["contrast_discriminator_context_marker_coherence"] = (
                context_marker_coherence
            )
        hypothesis.admit_adjudication_support(
            _ENTITY_CONSENSUS_MARKER_AXIS,
            support,
            selector="contrast_discriminator",
            blocking_reasons=blockers,
        )
        hypothesis.consider_for_report_label(
            selected_by="contrast_discriminator",
            can_select=can_select,
            blocking_reasons=blockers,
            priority=(1, support),
        )
        activated_nominations.append((contrast, winner_code, hypothesis))

    if activated_nominations:
        try:
            from pirlygenes import cancer_type_discriminator_consensus

            upstream_consensus = cancer_type_discriminator_consensus(
                [
                    (contrast, winner_code)
                    for contrast, winner_code, _ in activated_nominations
                ]
            )
        except (ImportError, KeyError, TypeError, ValueError):
            evidence_attr("_LOGGER", _LOGGER).warning(
                "pirlygenes contrast consensus unavailable or rejected the "
                "activated nominations; keeping them hypothesis-only",
                exc_info=True,
            )
            upstream_consensus = {
                "status": "unavailable",
                "hypotheses": sorted(
                    {winner for _, winner, _ in activated_nominations}
                ),
                "promote_report_scope": False,
                "report_code": None,
            }
        if not _safe_bool(
            upstream_consensus.get("promote_report_scope"),
            default=False,
        ):
            reason = (
                "pirlygenes discriminator consensus is "
                f"{_clean(upstream_consensus.get('status')) or 'hypothesis-only'}; "
                "pairwise nominations remain contextual evidence and cannot "
                "set the report label"
            )
            for _, _, hypothesis in activated_nominations:
                hypothesis.details["contrast_discriminator_upstream_consensus"] = (
                    upstream_consensus
                )
                hypothesis.exclude_adjudication_support(
                    _ENTITY_CONSENSUS_MARKER_AXIS,
                    selector="contrast_discriminator",
                    blocking_reasons=(reason,),
                )
                hypothesis.withdraw_report_label_selector(
                    "contrast_discriminator",
                    blocking_reasons=(reason,),
                )
        else:
            report_code = _clean(upstream_consensus.get("report_code"))
            for _, winner_code, hypothesis in activated_nominations:
                hypothesis.details["contrast_discriminator_upstream_consensus"] = (
                    upstream_consensus
                )
                if not report_code or winner_code != report_code:
                    reason = (
                        "pirlygenes discriminator consensus did not select "
                        f"{winner_code} as its report-scope entity"
                    )
                    hypothesis.exclude_adjudication_support(
                        _ENTITY_CONSENSUS_MARKER_AXIS,
                        selector="contrast_discriminator",
                        blocking_reasons=(reason,),
                    )
                    hypothesis.withdraw_report_label_selector(
                        "contrast_discriminator",
                        blocking_reasons=(reason,),
                    )
