"""Learned expression classifier, hierarchy votes, and MMR audit features."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

from ._facade import evidence_attr
from ._constants import (
    _GLOBAL_LEARNED_AUDIT_FIELDS,
    _LEARNED_EXPRESSION_CONTEXT_FREE_MIN_MARGIN,
    _LEARNED_EXPRESSION_CONTEXT_FREE_STRONG_PROBABILITY,
    _LEARNED_EXPRESSION_MIN_CONTEXT_SUPPORT,
    _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT,
    _LEARNED_EXPRESSION_MIN_MARGIN,
    _LEARNED_EXPRESSION_MIN_PROBABILITY,
    _LEARNED_EXPRESSION_STRONG_PROBABILITY,
)
from ._ontology import (
    _clean,
    _code_has_registry_ancestor,
    _code_lineage_token,
    _lineage_token,
    _orthogonal_axes_for_code,
    _registry_by_code,
    _registry_parent_chain,
    _row_bool,
    _safe_bool,
    _safe_float,
)
from ._models import (
    CancerTypeEvidence,
    _hypothesis,
)
from ._context_conflicts import (
    _background_top_compartment_conflict,
    _candidate_rows,
    _close_trace_candidate_for_lineage,
    _context_support_by_code,
    _context_support_for_code_or_parent,
    _marker_coherence,
    _marker_coherence_selection_grade,
    _orthogonal_axes_that_block_report_label,
)
from ._reference_panels import _enrich_mmr_vote_mlh1_cohort_context


def _learned_hierarchical_votes(
    sample_tpm_by_symbol: Mapping[str, float],
) -> list[dict[str, Any]]:
    if not sample_tpm_by_symbol:
        return []
    try:
        from ..expression_classifier import classify_expression_hierarchy
    except ImportError:
        return []
    return [
        vote.public_dict()
        for vote in classify_expression_hierarchy(sample_tpm_by_symbol)
    ]


def _learned_vote_supports_by_stage(
    votes: list[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for vote in votes:
        stage = _clean(vote.get("stage"))
        if not stage:
            continue
        supports = out.setdefault(stage, {})
        for item in vote.get("top_predictions") or []:
            label = _clean(item.get("label") or item.get("code"))
            if label:
                supports[label] = max(supports.get(label, 0.0), _safe_float(item.get("probability")))
    return out


def _learned_entity_context_support(
    code: str,
    supports_by_stage: Mapping[str, Mapping[str, float]],
) -> tuple[float, str]:
    return _context_support_for_code_or_parent(
        code,
        supports_by_stage.get("entity", {}),
    )


def _learned_compartment_context(
    code: str,
    supports_by_stage: Mapping[str, Mapping[str, float]],
) -> tuple[float, str]:
    learned_lineage = _code_lineage_token(code)
    compartment_supports = supports_by_stage.get("compartment", {})
    best_label = ""
    best_support = 0.0
    for label, support in compartment_supports.items():
        if _lineage_token(label) == learned_lineage and support > best_support:
            best_label = label
            best_support = _safe_float(support)
    return best_support, best_label


def _learned_family_context_support(
    code: str,
    supports_by_stage: Mapping[str, Mapping[str, float]],
) -> tuple[float, str]:
    try:
        from ..expression_classifier import _learned_family_for_code
    except ImportError:
        return 0.0, ""
    label = _clean(_learned_family_for_code(code))
    if not label:
        return 0.0, ""
    return _safe_float(supports_by_stage.get("family", {}).get(label)), label


def _top_learned_stage_support(
    supports_by_stage: Mapping[str, Mapping[str, float]],
    stage: str,
) -> tuple[str, float]:
    supports = supports_by_stage.get(stage, {})
    best_label = ""
    best_support = 0.0
    for label, support in supports.items():
        value = _safe_float(support)
        if value > best_support:
            best_label = _clean(label)
            best_support = value
    return best_label, best_support


def _top_learned_stage_margin(
    votes: list[Mapping[str, Any]],
    stage: str,
) -> float:
    for vote in votes:
        if _clean(vote.get("stage")) == stage:
            return _safe_float(vote.get("margin"))
    return 0.0


def _public_learned_vote_dict(vote: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "stage": _clean(vote.get("stage")),
        "label_space": _clean(vote.get("label_space")),
        "label": _clean(vote.get("label")),
        "probability": round(_safe_float(vote.get("probability")), 4),
        "margin": round(_safe_float(vote.get("margin")), 4),
        "top_predictions": vote.get("top_predictions") or [],
        "training_split_policy": vote.get("training_split_policy"),
        "holdout_top1_accuracy": vote.get("holdout_top1_accuracy"),
        "holdout_medoid_top1_accuracy": vote.get(
            "holdout_medoid_top1_accuracy"
        ),
        "oof_precision_at_threshold": vote.get("oof_precision_at_threshold"),
        "oof_top3_recovery": vote.get("oof_top3_recovery"),
        "training_sample_count": vote.get("training_sample_count"),
        "training_cohorts": vote.get("training_cohorts") or [],
        "details": vote.get("details") or {},
    }


def _candidate_mismatch_repair_votes(
    sample_tpm_by_symbol: Mapping[str, float],
    code: str,
    flat_predictions: list[tuple[str, float]],
) -> list[dict[str, Any]]:
    """Build MMR votes in the destination cancer entity's context."""

    try:
        from ..expression_classifier import (
            classify_mismatch_repair_expression,
            mismatch_repair_context_group,
            mismatch_repair_sibling_vote_from_predictions,
        )
    except ImportError:
        return []
    if not mismatch_repair_context_group(code):
        return []

    votes: list[dict[str, Any]] = []
    release_vote = classify_mismatch_repair_expression(
        sample_tpm_by_symbol,
        code,
    )
    if release_vote is not None:
        votes.append(
            _enrich_mmr_vote_mlh1_cohort_context(
                _public_learned_vote_dict(release_vote.public_dict()),
                code,
            )
        )
    if flat_predictions:
        sibling_vote = mismatch_repair_sibling_vote_from_predictions(
            tuple(flat_predictions),
            code,
        )
        if sibling_vote is not None:
            votes.append(
                _public_learned_vote_dict(sibling_vote.public_dict())
            )
    return votes


def _merge_global_learned_audit_details(
    candidate: CancerTypeEvidence,
    hierarchy_details: Mapping[str, Any],
) -> None:
    """Merge sample-global hierarchy stages without transplanting MMR state."""

    source_votes = (
        hierarchy_details.get("learned_expression_hierarchy_votes")
        or hierarchy_details.get("learned_expression_hierarchical_votes")
        or []
    )
    candidate_votes = (
        candidate.details.get("learned_expression_hierarchy_votes") or []
    )
    global_votes = [
        dict(vote)
        for vote in source_votes
        if isinstance(vote, Mapping)
        and _clean(vote.get("stage")) != "mismatch_repair"
    ]
    candidate_mmr_votes = [
        dict(vote)
        for vote in candidate_votes
        if isinstance(vote, Mapping)
        and _clean(vote.get("stage")) == "mismatch_repair"
    ]
    for key in _GLOBAL_LEARNED_AUDIT_FIELDS:
        if key in hierarchy_details:
            candidate.details[key] = hierarchy_details[key]
    if global_votes or candidate_mmr_votes:
        candidate.details["learned_expression_hierarchy_votes"] = [
            *global_votes,
            *candidate_mmr_votes,
        ]


def _refresh_candidate_mismatch_repair_votes(
    candidate: CancerTypeEvidence,
    sample_tpm_by_symbol: Mapping[str, float] | None,
) -> None:
    """Recompute final-row MMR votes after an entity-changing adjudication."""

    if not sample_tpm_by_symbol:
        return
    try:
        from ..expression_classifier import (
            classify_expression,
            mismatch_repair_context_group,
        )
    except ImportError:
        return
    candidate_votes = (
        candidate.details.get("learned_expression_hierarchy_votes") or []
    )
    global_votes = [
        dict(vote)
        for vote in candidate_votes
        if isinstance(vote, Mapping)
        and _clean(vote.get("stage")) != "mismatch_repair"
    ]
    if not mismatch_repair_context_group(candidate.cancer_type):
        candidate.details["learned_expression_hierarchy_votes"] = global_votes
        return
    flat_predictions = classify_expression(sample_tpm_by_symbol, top_k=1000)
    candidate.details["learned_expression_hierarchy_votes"] = [
        *global_votes,
        *evidence_attr("_candidate_mismatch_repair_votes", _candidate_mismatch_repair_votes)(
            sample_tpm_by_symbol,
            candidate.cancer_type,
            flat_predictions,
        ),
    ]


def _add_learned_hierarchy_candidate_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
) -> None:
    """Attach learned compartment/family/entity votes to every candidate row."""

    if not hypotheses or not sample_tpm_by_symbol:
        return
    hierarchical_votes = evidence_attr("_learned_hierarchical_votes", _learned_hierarchical_votes)(sample_tpm_by_symbol)
    if not hierarchical_votes:
        return
    supports_by_stage = _learned_vote_supports_by_stage(hierarchical_votes)
    top_compartment_label, top_compartment_support = _top_learned_stage_support(
        supports_by_stage,
        "compartment",
    )
    top_family_label, top_family_support = _top_learned_stage_support(
        supports_by_stage,
        "family",
    )
    top_family_margin = _top_learned_stage_margin(hierarchical_votes, "family")
    top_entity_label, top_entity_support = _top_learned_stage_support(
        supports_by_stage,
        "entity",
    )
    top_entity_margin = _top_learned_stage_margin(hierarchical_votes, "entity")
    flat_predictions: list[tuple[str, float]] = []
    try:
        from ..expression_classifier import classify_expression
    except ImportError:
        flat_predictions = []
    else:
        flat_predictions = classify_expression(sample_tpm_by_symbol, top_k=1000)
    flat_top_predictions = [
        {"code": _clean(code), "probability": round(_safe_float(prob), 4)}
        for code, prob in flat_predictions[:10]
    ]
    flat_entity_supports = _aggregate_learned_predictions_by_entity(
        [
            {"code": _clean(code), "probability": _safe_float(prob)}
            for code, prob in flat_predictions
        ]
    )
    public_votes = [
        _public_learned_vote_dict(vote)
        for vote in hierarchical_votes
        if _clean(vote.get("stage")) != "mismatch_repair"
    ]

    for hypothesis in hypotheses.values():
        code = hypothesis.cancer_type
        entity_support, entity_label = _learned_entity_context_support(
            code,
            supports_by_stage,
        )
        compartment_support, compartment_label = _learned_compartment_context(
            code,
            supports_by_stage,
        )
        family_support, family_label = _learned_family_context_support(
            code,
            supports_by_stage,
        )
        learned_lineage = _code_lineage_token(code)
        flat_neighborhood_support = sum(
            _safe_float(prob)
            for pred_code, prob in flat_predictions
            if _code_lineage_token(_clean(pred_code)) == learned_lineage
        )
        hierarchy_support = max(entity_support, family_support, compartment_support)
        if hierarchy_support <= 0:
            continue
        hypothesis_public_votes = [
            *public_votes,
            *evidence_attr("_candidate_mismatch_repair_votes", _candidate_mismatch_repair_votes)(
                sample_tpm_by_symbol,
                code,
                flat_predictions,
            ),
        ]
        hypothesis.details.update(
            {
                "learned_expression_hierarchy_votes": hypothesis_public_votes,
                "learned_expression_flat_top_predictions": flat_top_predictions,
                # Decision support is aggregated from the complete classifier
                # vector before the top-ten, rounded audit view is produced.
                # Several subtype/status leaves can represent one report entity;
                # dropping tail leaves can otherwise change the entity leader.
                "learned_expression_flat_entity_supports": dict(
                    sorted(
                        flat_entity_supports.items(),
                        key=lambda item: (-item[1], item[0]),
                    )
                ),
                "learned_expression_flat_feature_space": (
                    "within_sample_percentile"
                ),
                "learned_expression_flat_lineage_support": round(
                    float(flat_neighborhood_support),
                    4,
                ),
                "learned_expression_entity_support": round(
                    float(entity_support),
                    4,
                ),
                "learned_expression_entity_label": entity_label,
                "learned_expression_top_entity_label": top_entity_label,
                "learned_expression_top_entity_support": round(
                    float(top_entity_support),
                    4,
                ),
                "learned_expression_top_entity_margin": round(
                    float(top_entity_margin),
                    4,
                ),
                "learned_expression_family_support": round(
                    float(family_support),
                    4,
                ),
                "learned_expression_family_label": family_label,
                "learned_expression_top_family_label": top_family_label,
                "learned_expression_top_family_support": round(
                    float(top_family_support),
                    4,
                ),
                "learned_expression_top_family_margin": round(
                    float(top_family_margin),
                    4,
                ),
                "learned_expression_compartment_support": round(
                    float(compartment_support),
                    4,
                ),
                "learned_expression_compartment_label": compartment_label,
                "learned_expression_top_compartment_label": top_compartment_label,
                "learned_expression_top_compartment_support": round(
                    float(top_compartment_support),
                    4,
                ),
                "learned_expression_hierarchy_support": round(
                    float(hierarchy_support),
                    4,
                ),
            }
        )


@lru_cache(maxsize=1)
def _learned_hierarchy_entity_contexts() -> frozenset[tuple[str, str, str]]:
    """Return valid ``(entity, family, compartment)`` paths from the registry.

    Hierarchy stages are trained separately, so their top labels must be
    checked for semantic coherence before they can arbitrate a final call.  A
    broad entity such as ``SARC`` can legitimately pair with a child family
    such as ``SARC_OTHER``; deriving paths from every registry leaf handles
    that without diagnosis-specific exceptions.
    """

    try:
        from ..expression_classifier import (
            _learned_compartment_for_code,
            _learned_entity_for_code,
            _learned_family_for_code,
        )
    except ImportError:
        return frozenset()
    contexts: set[tuple[str, str, str]] = set()
    for code in evidence_attr("_registry_by_code", _registry_by_code)():
        entity = _clean(_learned_entity_for_code(code))
        family = _clean(_learned_family_for_code(code))
        compartment = _clean(_learned_compartment_for_code(code))
        if entity:
            contexts.add((entity, family, compartment))
    return frozenset(contexts)


def _learned_hierarchy_path_consistent(
    entity_code: str,
    *,
    family_label: str = "",
    compartment_label: str = "",
) -> bool:
    entity = _clean(entity_code)
    family = _clean(family_label)
    compartment = _clean(compartment_label)
    if not entity:
        return False
    return any(
        path_entity == entity
        and (not family or path_family == family)
        and (not compartment or path_compartment == compartment)
        for path_entity, path_family, path_compartment
        in evidence_attr("_learned_hierarchy_entity_contexts", _learned_hierarchy_entity_contexts)()
    )


def _learned_hierarchy_details(
    hypotheses: Mapping[str, CancerTypeEvidence],
    selected: CancerTypeEvidence | None,
) -> Mapping[str, Any]:
    rows = ([selected] if selected is not None else []) + list(hypotheses.values())
    for row in rows:
        if row is None:
            continue
        if _clean(row.details.get("learned_expression_top_entity_label")):
            return row.details
    return {}


def _learned_entity_support_for_code(
    details: Mapping[str, Any],
    code: str,
) -> float:
    """Return the strongest learned full-profile support assigned to ``code``.

    The calibrated hierarchy and quantifier-robust flat classifier are two
    transformations of the same expression profile, so their maximum support
    is one learned evidence axis rather than two independent votes.
    """

    votes = (
        details.get("learned_expression_hierarchy_votes")
        or details.get("learned_expression_hierarchical_votes")
        or []
    )
    supports: dict[str, float] = {}
    for vote in votes:
        if not isinstance(vote, Mapping) or _clean(vote.get("stage")) != "entity":
            continue
        for label, value in _aggregate_learned_predictions_by_entity(
            vote.get("top_predictions") or []
        ).items():
            # Multiple hierarchy votes are related views of the same profile.
            # Sum mutually exclusive leaves within a view, then retain the
            # strongest view instead of counting related views twice.
            supports[label] = max(supports.get(label, 0.0), value)
    if not supports:
        top_label = _learned_prediction_entity_code(
            details.get("learned_expression_top_entity_label")
        )
        if top_label:
            supports[top_label] = _safe_float(
                details.get("learned_expression_top_entity_support")
            )
    flat_supports = _flat_learned_entity_supports(details)
    for label, value in flat_supports.items():
        supports[label] = max(supports.get(label, 0.0), value)

    support, _label = _context_support_for_code_or_parent(code, supports)
    descendant_support = max(
        (
            _safe_float(value)
            for label, value in supports.items()
            if _code_has_registry_ancestor(label, code)
        ),
        default=0.0,
    )
    return float(max(support, descendant_support))


def _aggregate_learned_predictions_by_entity(
    predictions: Any,
) -> dict[str, float]:
    """Sum one softmax view after rolling its leaves to report entities.

    Predictions within a classifier view are mutually exclusive outcomes. If
    several leaves represent the same report entity (for example ``COAD_MSI``
    and ``COAD_MSS``), their probability mass belongs to that entity before a
    leader is selected. Related hierarchy and flat views remain separate and
    are combined by maximum elsewhere.
    """

    supports: dict[str, float] = {}
    for item in predictions or []:
        if not isinstance(item, Mapping):
            continue
        raw_code = _clean(item.get("code") or item.get("label"))
        entity_code = _learned_prediction_entity_code(raw_code)
        if not entity_code:
            continue
        supports[entity_code] = supports.get(entity_code, 0.0) + _safe_float(
            item.get("probability")
        )
    return supports


def _flat_learned_entity_supports(
    details: Mapping[str, Any],
) -> dict[str, float]:
    """Collapse flat leaf predictions to entity support without double counting."""

    full_supports = details.get("learned_expression_flat_entity_supports")
    if isinstance(full_supports, Mapping):
        supports = {
            _clean(code): _safe_float(value)
            for code, value in full_supports.items()
            if _clean(code) and _safe_float(value) > 0
        }
        if supports:
            return supports
    return _aggregate_learned_predictions_by_entity(
        details.get("learned_expression_flat_top_predictions") or []
    )


def _learned_entity_prediction_codes(
    details: Mapping[str, Any],
) -> list[tuple[str, float]]:
    """Return the entity leader from each related learned view.

    The hierarchy and flat classifiers are alternative transformations of the
    same expression profile, not an open-ended candidate generator.  A tail
    prediction is useful audit context, but treating every nonzero tail as an
    affirmative learned vote lets unrelated reference axes promote an entity
    that neither learned view actually selected.  The adjudication beam is
    therefore the union of the hierarchy leader and the flat-view leader.
    """

    votes = (
        details.get("learned_expression_hierarchy_votes")
        or details.get("learned_expression_hierarchical_votes")
        or []
    )
    order: list[str] = []
    support_by_code: dict[str, float] = {}

    def add_leader(code: str | None, support: float | None) -> None:
        code = _clean(code)
        if not code:
            return
        if code not in support_by_code:
            order.append(code)
        support_by_code[code] = max(
            support_by_code.get(code, 0.0),
            _safe_float(support),
        )

    for vote in votes:
        if not isinstance(vote, Mapping) or _clean(vote.get("stage")) != "entity":
            continue
        predictions = [
            item
            for item in vote.get("top_predictions") or []
            if isinstance(item, Mapping)
            and _clean(item.get("label") or item.get("code"))
        ]
        entity_supports = _aggregate_learned_predictions_by_entity(predictions)
        if entity_supports:
            entity_code, entity_support = max(
                entity_supports.items(),
                key=lambda item: item[1],
            )
            add_leader(entity_code, entity_support)
        break
    if not order:
        add_leader(
            _learned_prediction_entity_code(
                details.get("learned_expression_top_entity_label")
            ),
            details.get("learned_expression_top_entity_support"),
        )

    flat_supports = _flat_learned_entity_supports(details)
    if flat_supports:
        flat_code, flat_support = max(
            flat_supports.items(),
            key=lambda item: item[1],
        )
        add_leader(flat_code, flat_support)
    return [(code, support_by_code[code]) for code in order]


def _learned_prediction_entity_code(code: str | None) -> str:
    """Normalize a learned leaf to the entity adjudicated by consensus.

    Molecular/status and expression-subtype predictions are evidence for their
    registry parent at the entity stage. The original leaf remains in the audit
    fields and can be applied later on its own subtype axis.
    """

    entity_code = _clean(code)
    axes = _orthogonal_axes_for_code(entity_code)
    if axes:
        entity_code = _clean(axes[0].get("base_code")) or entity_code
    while entity_code and _orthogonal_axes_that_block_report_label(entity_code):
        parents = _registry_parent_chain(entity_code)
        entity_code = parents[0] if parents else ""
    return entity_code


def _add_learned_expression_classifier_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
    analysis: Mapping[str, Any],
) -> None:
    """Add the optional discriminative full-profile classifier as a gated co-signal.

    The learned classifier is strong on reference-like whole-transcriptome profiles, but it is
    deliberately not an oracle: it only selects a report label when its probability/margin are
    adequate and the staged ranker, marker ontology, and compartment evidence do not contradict it.
    """
    if not sample_tpm_by_symbol:
        return
    try:
        from ..expression_classifier import classify_expression
    except ImportError:
        return
    predictions = classify_expression(sample_tpm_by_symbol, top_k=5)
    if not predictions:
        return
    hierarchical_votes = evidence_attr("_learned_hierarchical_votes", _learned_hierarchical_votes)(sample_tpm_by_symbol)
    hierarchical_supports = _learned_vote_supports_by_stage(hierarchical_votes)

    code = _clean(predictions[0][0])
    probability = _safe_float(predictions[0][1])
    second_probability = _safe_float(predictions[1][1]) if len(predictions) > 1 else 0.0
    margin = probability - second_probability
    if not code or code not in evidence_attr("_registry_by_code", _registry_by_code)():
        return

    support_by_code = _context_support_by_code(analysis)
    context_support, context_code = _context_support_for_code_or_parent(
        code,
        support_by_code,
    )
    learned_entity_support, learned_entity_context = _learned_entity_context_support(
        code,
        hierarchical_supports,
    )
    learned_compartment_support, learned_compartment_label = _learned_compartment_context(
        code,
        hierarchical_supports,
    )
    candidate_rows = _candidate_rows(analysis)
    top_row = candidate_rows[0] if candidate_rows else {}
    top_code = _clean(top_row.get("code")) or _clean(analysis.get("cancer_type"))
    learned_lineage = _code_lineage_token(code)
    top_lineage = _code_lineage_token(top_code)
    marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)

    blockers: list[str] = []
    if probability < _LEARNED_EXPRESSION_MIN_PROBABILITY:
        blockers.append(
            f"learned classifier probability {probability:.2f} is below "
            f"{_LEARNED_EXPRESSION_MIN_PROBABILITY:.2f}"
        )
    if margin < _LEARNED_EXPRESSION_MIN_MARGIN:
        blockers.append(
            f"learned classifier margin {margin:.2f} is below "
            f"{_LEARNED_EXPRESSION_MIN_MARGIN:.2f}"
        )
    marker_blocks_selection = bool(
        marker_coherence
        and not _marker_coherence_selection_grade(marker_coherence)
    )
    if marker_blocks_selection:
        blockers.append(
            f"{code} marker program is {marker_coherence.get('status')} "
            f"({marker_coherence.get('detected')}/"
            f"{marker_coherence.get('total')} expected high markers; "
            f"{marker_coherence.get('required_for_consistent')} required)"
        )

    orthogonal_blocking_axes = _orthogonal_axes_that_block_report_label(code)
    if orthogonal_blocking_axes:
        axes = ", ".join(
            sorted({_clean(axis.get("axis")) for axis in orthogonal_blocking_axes})
        )
        blockers.append(
            f"{code} encodes orthogonal molecular/status state ({axes}); "
            "the learned classifier may annotate this state but cannot make it "
            "the report-scope cancer label without definitive molecular evidence"
        )

    background_compartment = _background_top_compartment_conflict(top_row)
    close_candidate: dict[str, Any] = {}
    if background_compartment and learned_lineage != _lineage_token(background_compartment):
        close_candidate = _close_trace_candidate_for_lineage(
            candidate_rows[1:],
            background_compartment,
            min_support=0.80,
        )
        if close_candidate:
            blockers.append(
                f"learned {code} call follows a background-like {top_code} "
                "context while the whole-profile compartment and a close broad "
                f"candidate support {background_compartment} "
                f"({_clean(close_candidate.get('code'))})"
            )

    compartment_lineage = _lineage_token(top_row.get("centroid_coarse_lineage"))
    compartment_confident = _safe_bool(
        top_row.get("centroid_lineage_confident"),
        default=False,
    )
    compartment_in_set = _row_bool(top_row, "compartment_in_set", True)
    if (
        compartment_confident
        and compartment_lineage
        and learned_lineage
        and learned_lineage != compartment_lineage
        and not compartment_in_set
    ):
        blockers.append(
            f"learned {code} lineage ({learned_lineage}) conflicts with "
            f"confident whole-profile compartment {compartment_lineage}"
        )

    strong_probability = probability >= _LEARNED_EXPRESSION_STRONG_PROBABILITY
    context_corrob = context_support >= _LEARNED_EXPRESSION_MIN_CONTEXT_SUPPORT
    same_context = bool(
        code == top_code
        or _code_has_registry_ancestor(code, top_code)
        or _code_has_registry_ancestor(top_code, code)
    )
    learned_hierarchical_context = max(
        learned_entity_support,
        learned_compartment_support,
    )
    learned_hierarchical_rescue = bool(
        probability >= _LEARNED_EXPRESSION_CONTEXT_FREE_STRONG_PROBABILITY
        and margin >= _LEARNED_EXPRESSION_CONTEXT_FREE_MIN_MARGIN
        and learned_hierarchical_context >= _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT
        and not marker_blocks_selection
    )
    if not context_corrob and not (strong_probability and same_context) and not learned_hierarchical_rescue:
        blockers.append(
            f"learned {code} call lacks broad-ranker context support "
            f"({context_support:.2f}; need "
            f"{_LEARNED_EXPRESSION_MIN_CONTEXT_SUPPORT:.2f} or same-context "
            f"probability >= {_LEARNED_EXPRESSION_STRONG_PROBABILITY:.2f}; "
            "context-free selection requires strong hierarchical learned "
            f"support >= {_LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT:.2f})"
        )

    cross_lineage = bool(top_lineage and learned_lineage and learned_lineage != top_lineage)
    if cross_lineage and not (
        strong_probability
        and (context_corrob or learned_hierarchical_rescue)
    ):
        blockers.append(
            f"cross-lineage learned call {code} needs probability >= "
            f"{_LEARNED_EXPRESSION_STRONG_PROBABILITY:.2f} and either "
            f"broad-ranker context support >= {_LEARNED_EXPRESSION_MIN_CONTEXT_SUPPORT:.2f} "
            "or calibrated hierarchical learned context support"
        )

    hypothesis = _hypothesis(hypotheses, code)
    hypothesis.add_source("learned_expression_classifier")
    hypothesis.expression_reference_cancer_type = (
        hypothesis.expression_reference_cancer_type or code
    )
    hypothesis.reference_cancer_type = hypothesis.reference_cancer_type or (
        context_code or code
    )
    hypothesis.related_context_code = (
        hypothesis.related_context_code or context_code or top_code
    )
    hypothesis.related_context_support = max(
        hypothesis.related_context_support,
        context_support,
    )
    hypothesis.learned_expression_support = max(
        hypothesis.learned_expression_support,
        probability,
    )
    top_predictions = [
        {"code": _clean(pred_code), "probability": round(_safe_float(prob), 4)}
        for pred_code, prob in predictions
    ]
    hypothesis.details.update(
        {
            "learned_expression_probability": round(float(probability), 4),
            "learned_expression_second_probability": round(
                float(second_probability),
                4,
            ),
            "learned_expression_margin": round(float(margin), 4),
            "learned_expression_context_support": round(float(context_support), 4),
            "learned_expression_context_code": context_code,
            "learned_expression_hierarchical_context_support": round(
                float(learned_hierarchical_context),
                4,
            ),
            "learned_expression_entity_context_support": round(
                float(learned_entity_support),
                4,
            ),
            "learned_expression_entity_context": learned_entity_context,
            "learned_expression_compartment_support": round(
                float(learned_compartment_support),
                4,
            ),
            "learned_expression_compartment_label": learned_compartment_label,
            "learned_expression_hierarchical_rescue": bool(learned_hierarchical_rescue),
            "learned_expression_hierarchical_votes": hierarchical_votes,
            "learned_expression_top_predictions": top_predictions,
            "learned_expression_broad_top_code": top_code,
            "learned_expression_broad_top_lineage": top_lineage,
            "learned_expression_lineage": learned_lineage,
            "learned_expression_marker_coherence": marker_coherence,
        }
    )
    if close_candidate:
        hypothesis.details["learned_expression_background_conflict"] = {
            "centroid_compartment_lineage": background_compartment,
            "close_compartment_candidate": _clean(close_candidate.get("code")),
            "close_compartment_candidate_support": round(
                _safe_float(close_candidate.get("support_fraction_of_top")),
                4,
            ),
        }
    hypothesis.basis = hypothesis.basis or (
        f"full-profile learned expression classifier supports {code} "
        f"(p={probability:.2f}, margin={margin:.2f})"
    )
    priority_strength = (
        1.0
        + 0.5 * probability
        + 0.20 * min(max(context_support, learned_entity_support), 1.0)
        + (0.20 if learned_hierarchical_rescue else 0.0)
    )
    hypothesis.consider_for_report_label(
        selected_by="learned_expression_classifier",
        can_select=not blockers,
        blocking_reasons=blockers,
        priority=(2, priority_strength),
    )
