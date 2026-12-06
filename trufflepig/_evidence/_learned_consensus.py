"""Entity consensus beam and learned-hierarchy adjudication."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..decomposition.cancer_type_decision import CancerTypeDecision

from ._facade import evidence_attr
from ._constants import (
    _DEFINITIVE_SELECTORS,
    _ENTITY_CONSENSUS_COMPOSITION_AXIS,
    _ENTITY_CONSENSUS_DECOMPOSITION_AXIS,
    _ENTITY_CONSENSUS_MARKER_AXIS,
    _ENTITY_CONSENSUS_MIN_NONLEARNED_AXES,
    _ENTITY_CONSENSUS_MIN_SUPPORTING_AXES,
    _ENTITY_CONSENSUS_REFERENCE_AXIS,
    _LEARNED_EXPRESSION_MIN_MARGIN,
    _LEARNED_EXPRESSION_MIN_PROBABILITY,
    _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_COMPARTMENT_SUPPORT,
    _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_FAMILY_SUPPORT,
    _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_MARGIN,
    _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_SUPPORT,
    _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_COMPARTMENT_SUPPORT,
    _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_ENTITY_SUPPORT,
    _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_FAMILY_SUPPORT,
    _LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_MARGIN,
    _LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_SUPPORT,
)
from ._ontology import (
    _clean,
    _code_has_registry_ancestor,
    _code_lineage_token,
    _lowest_common_registry_ancestor,
    _registry_by_code,
    _registry_parent_chain,
    _safe_float,
    _safe_int,
)
from ._models import (
    CancerTypeEvidence,
    _hypothesis,
)
from ._context_conflicts import (
    _centroid_supports_for_hypotheses,
    _marker_coherence,
    _marker_coherence_positive_complete,
    _marker_coherence_selection_grade,
    _marker_coherence_unexpected_low_count,
    _orthogonal_axes_that_block_report_label,
    _persistent_report_label_blockers,
    _raw_signature_support,
)
from ._learned_classifier import (
    _learned_compartment_context,
    _learned_entity_prediction_codes,
    _learned_entity_support_for_code,
    _learned_hierarchy_details,
    _learned_hierarchy_path_consistent,
    _learned_prediction_entity_code,
    _learned_vote_supports_by_stage,
    _merge_global_learned_audit_details,
    _refresh_candidate_mismatch_repair_votes,
)


def _entity_consensus_candidate_beam(
    hypotheses: dict[str, CancerTypeEvidence],
    selected: CancerTypeEvidence,
    hierarchy_details: Mapping[str, Any],
    *,
    sample_tpm_by_symbol: Mapping[str, float] | None = None,
    cen=None,
    centroid_confident: bool = False,
    cancer_type_decision: CancerTypeDecision,
) -> CancerTypeEvidence | None:
    """Adjudicate each learned-view or decomposition-supported leader.

    The hierarchy and quantifier-robust flat views may have different leaders.
    An invariant post-background identity may add one parent-level entity to
    that small union, but is still only one exact-entity consensus axis. A
    stronger background-separated decision can select without asking
    confounded bulk axes to restate the same conclusion. Lower-ranked learned tails remain
    audit-only, and every candidate retains the same hard-blocker requirements.
    """

    learned_predictions = _learned_entity_prediction_codes(hierarchy_details)
    decomposition_code = cancer_type_decision.proposed_code
    if decomposition_code:
        # Give the decomposition result one canonical beam entry even when a
        # learned subtype normalizes to the same report entity.  Putting that
        # entry first preserves its independent origin and prevents an earlier
        # learned alias from consuming the entity before this evidence is
        # evaluated.
        predictions = [
            (
                decomposition_code,
                _learned_entity_support_for_code(
                    hierarchy_details,
                    decomposition_code,
                ),
            )
        ]
        predictions.extend(
            (code, support)
            for code, support in learned_predictions
            if _learned_prediction_entity_code(code) != decomposition_code
        )
    else:
        predictions = learned_predictions
    if not predictions:
        return None
    hierarchy_votes = (
        hierarchy_details.get("learned_expression_hierarchy_votes")
        or hierarchy_details.get("learned_expression_hierarchical_votes")
        or []
    )
    supports_by_stage = _learned_vote_supports_by_stage(hierarchy_votes)
    selected_compartment_support, _ = _learned_compartment_context(
        selected.cancer_type,
        supports_by_stage,
    )
    selected_lineage = _code_lineage_token(selected.cancer_type)
    decisive: list[
        tuple[
            tuple[float, float, float, float, float],
            CancerTypeEvidence,
            dict[str, Any],
        ]
    ] = []
    evaluated_entities: set[str] = set()
    for prediction_rank, (raw_code, predicted_support) in enumerate(
        predictions,
        start=1,
    ):
        entity_code = _learned_prediction_entity_code(raw_code)
        if (
            not entity_code
            or entity_code == selected.cancer_type
            or entity_code not in evidence_attr("_registry_by_code", _registry_by_code)()
        ):
            continue
        if entity_code in evaluated_entities:
            continue
        evaluated_entities.add(entity_code)

        candidate = _hypothesis(hypotheses, entity_code)
        candidate_lineage = _code_lineage_token(entity_code)
        # Only the exact decomposition-supported entity receives this origin
        # label and corresponding cross-lineage admission path, whether it was
        # already in the learned beam or added here. Parent compatibility is
        # hierarchy context, never child-level evidence.
        decomposition_origin = bool(
            decomposition_code and entity_code == decomposition_code
        )
        if (
            not decomposition_origin
            and _fused_parent_abstention_blocks_entity_consensus(candidate)
        ):
            candidate.details["entity_consensus_preserved_fused_abstention"] = (
                dict(
                    candidate.details.get(
                        "fused_evidence_structured_parent_abstention"
                    )
                    or {}
                )
            )
            continue
        if (
            not decomposition_origin
            and candidate_lineage
            and selected_lineage
            and candidate_lineage != selected_lineage
        ):
            candidate_compartment_support, _ = _learned_compartment_context(
                entity_code,
                supports_by_stage,
            )
            if candidate_compartment_support <= selected_compartment_support:
                candidate_composition = candidate.adjudication_axis_support(
                    _ENTITY_CONSENSUS_COMPOSITION_AXIS
                )
                selected_composition = selected.adjudication_axis_support(
                    _ENTITY_CONSENSUS_COMPOSITION_AXIS
                )
                if candidate_composition <= selected_composition:
                    continue

        candidate.add_source(
            "decomposition_cancer_type_decision"
            if decomposition_origin
            else "learned_expression_classifier"
        )
        entity_support = max(
            predicted_support,
            _learned_entity_support_for_code(hierarchy_details, entity_code),
        )
        candidate.learned_expression_support = max(
            candidate.learned_expression_support,
            entity_support,
        )
        candidate.expression_reference_cancer_type = (
            candidate.expression_reference_cancer_type or entity_code
        )
        _merge_global_learned_audit_details(
            candidate,
            hierarchy_details,
        )
        if sample_tpm_by_symbol:
            candidate.details["learned_hierarchy_entity_marker_coherence"] = dict(
                evidence_attr("_marker_coherence", _marker_coherence)(entity_code, sample_tpm_by_symbol)
            )
        _attach_entity_descendant_reference_support(hypotheses, candidate)
        _attach_entity_descendant_reference_support(hypotheses, selected)
        _attach_entity_descendant_ranker_support(hypotheses, candidate)
        _attach_entity_descendant_ranker_support(hypotheses, selected)
        consensus = _entity_evidence_consensus(
            candidate,
            selected,
            hierarchy_details,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
            cen=cen,
            centroid_confident=centroid_confident,
            cancer_type_decision=cancer_type_decision,
        )
        consensus["learned_entity_prediction_rank"] = prediction_rank
        consensus["learned_entity_prediction_support"] = round(
            float(entity_support),
            4,
        )
        consensus["learned_entity_prediction_raw_code"] = raw_code
        consensus["learned_entity_prediction_entity_code"] = entity_code
        consensus["entity_prediction_origin"] = (
            "decomposition_cancer_type_decision"
            if decomposition_origin
            else "learned_expression_view"
        )
        credible_learned_candidate = bool(
            entity_support >= _LEARNED_EXPRESSION_MIN_PROBABILITY
        )
        origin_features = _entity_consensus_origin_features(
            candidate,
            selected,
            consensus,
            credible_learned_candidate=credible_learned_candidate,
            decomposition_origin=decomposition_origin,
        )
        consensus.update(origin_features)
        candidate_origin_credible = origin_features[
            "candidate_origin_credible"
        ]
        hard_blockers = _persistent_report_label_blockers(candidate)
        if hard_blockers:
            consensus["evidence_decisive_candidate"] = bool(
                consensus.get("decisive_candidate")
            )
            consensus["decisive_candidate"] = False
            consensus["selection_blocked"] = True
            consensus["candidate_hard_blockers"] = list(hard_blockers)
        if (
            not consensus.get("decisive_candidate")
            or not candidate_origin_credible
        ):
            continue
        nonlearned_support = sum(
            _safe_float(axis.get("candidate_support"))
            for axis in consensus.get("axes") or []
            if axis.get("axis") != "learned_full_profile"
            and axis.get("preference") == "candidate"
        )
        score = (
            float(
                bool(consensus.get("decomposition_decision_was_decisive"))
            ),
            float(
                _safe_int(consensus.get("candidate_votes"))
                - _safe_int(consensus.get("selected_votes"))
            ),
            float(nonlearned_support),
            _safe_float(consensus.get("candidate_advantage")),
            float(entity_support),
        )
        decisive.append((score, candidate, consensus))

    if not decisive:
        return None
    _score, candidate, consensus = max(decisive, key=lambda item: item[0])
    _refresh_candidate_mismatch_repair_votes(
        candidate,
        sample_tpm_by_symbol,
    )
    selected.details["entity_evidence_consensus"] = dict(consensus)
    candidate.details.update(
        {
            "entity_evidence_consensus": dict(consensus),
            "entity_consensus_adjudicated": True,
            "entity_consensus_adjudication_mode": "candidate_beam_consensus",
            "entity_consensus_previous_code": selected.cancer_type,
        }
    )
    if consensus.get("majority_decisive_candidate"):
        candidate.basis = (
            "the entity consensus beam and a majority of independent evidence "
            f"groups support {candidate.cancer_type} over "
            f"{selected.cancer_type}"
        )
    else:
        candidate.basis = (
            "candidate-independent background decomposition recovered a "
            "complete cancer-type program supporting "
            f"{candidate.cancer_type} over {selected.cancer_type}"
        )
    candidate.consider_for_report_label(
        selected_by="entity_evidence_consensus",
        can_select=True,
        blocking_reasons=(),
        priority=(
            4,
            1.0 + abs(_safe_float(consensus.get("candidate_advantage"))),
        ),
    )
    if candidate.can_select_report_label:
        _withdraw_fused_selection_superseded_by_entity_adjudication(
            selected,
            candidate.cancer_type,
        )
    return candidate if candidate.can_select_report_label else None


def _attach_entity_descendant_reference_support(
    hypotheses: Mapping[str, CancerTypeEvidence],
    entity: CancerTypeEvidence,
) -> None:
    """Roll valid child expression-reference support up to its entity.

    Expression-subtype rows cannot select a diagnosis by themselves, but a
    BRCA_Basal-like reference is still direct evidence for the BRCA entity.
    Preserve the child identity for audit.  The selector-owned admissibility
    ledger is authoritative: any reference rejected for context, marker
    burden, molecular, lineage, or other reasons remains visible but cannot
    become an entity-consensus vote.
    """

    best_support = 0.0
    best_code = ""
    for child in hypotheses.values():
        child_support = _safe_float(
            child.adjudication_axis_support(
                _ENTITY_CONSENSUS_REFERENCE_AXIS
            )
        )
        if (
            child is entity
            or child_support <= 0
            or not _code_has_registry_ancestor(
                child.cancer_type,
                entity.cancer_type,
            )
        ):
            continue
        if child_support > best_support:
            best_support = child_support
            best_code = child.cancer_type
    if best_support <= 0:
        return
    entity.details["entity_descendant_exact_reference_support"] = round(
        best_support,
        4,
    )
    entity.details["entity_descendant_exact_reference_code"] = best_code


def _attach_entity_descendant_ranker_support(
    hypotheses: Mapping[str, CancerTypeEvidence],
    entity: CancerTypeEvidence,
) -> None:
    """Roll observed child ranker evidence up to an aggregate report entity.

    Grouping nodes such as CRC have loadable COAD/READ children rather than a
    separate first-pass row.  Entity adjudication must compare the parent's
    best observed child with the selected leaf, not treat the parent as having
    zero signature evidence merely because its references live below it.
    """

    descendants = [
        child
        for child in hypotheses.values()
        if child is not entity
        and "pan_cancer_signature_ranker" in child.evidence_sources
        and _code_has_registry_ancestor(
            child.cancer_type,
            entity.cancer_type,
        )
    ]
    if not descendants:
        return
    best = max(
        descendants,
        key=lambda row: (
            _raw_signature_support(row),
            row.broad_rna_support,
            -(row.broad_rna_rank if row.broad_rna_rank is not None else 10**9),
        ),
    )
    best_signature = _raw_signature_support(best)
    entity.broad_rna_support = max(
        entity.broad_rna_support,
        max(row.broad_rna_support for row in descendants),
    )
    positive_ranks = [row.broad_rna_rank for row in descendants if row.broad_rna_rank]
    if positive_ranks:
        rank_candidates = list(positive_ranks)
        if entity.broad_rna_rank:
            rank_candidates.append(entity.broad_rna_rank)
        entity.broad_rna_rank = min(rank_candidates)
    if "signature_score" not in entity.details and best_signature > 0:
        entity.details["signature_score"] = best_signature
    entity.details["entity_descendant_pan_cancer_signature_code"] = (
        best.cancer_type
    )
    entity.details["entity_descendant_pan_cancer_signature_score"] = round(
        best_signature,
        4,
    )


def _entity_marker_program_support(
    hypothesis: CancerTypeEvidence,
    sample_tpm_by_symbol: Mapping[str, float] | None,
) -> tuple[float, Mapping[str, Any]]:
    """Collapse curated positive/negative marker evidence into one axis.

    Contrast, rare-marker, lineage-panel, and raw ontology-coherence signals
    are all curated marker programs and therefore are one evidence *group*,
    not four independent votes. ``family_marker_support`` and
    ``pan_cancer_signature_marker_support`` are intentionally excluded here:
    the signature ranker can contribute to both, so counting either beside the
    separate pan-cancer-signature axis would duplicate the same RNA evidence.
    When no selector attached an independent score, the ontology sanity panel
    contributes its detected fraction, discounted by explicit expected-low
    violations.
    """

    details = hypothesis.details
    coherence = (
        details.get("learned_hierarchy_entity_marker_coherence")
        or details.get("entity_evidence_marker_coherence")
        or details.get("learned_expression_marker_coherence")
        or details.get("pan_cancer_signature_marker_coherence")
        or details.get("local_reference_marker_coherence")
        or {}
    )
    if not isinstance(coherence, Mapping):
        coherence = {}
    if not coherence and sample_tpm_by_symbol:
        coherence = evidence_attr("_marker_coherence", _marker_coherence)(
            hypothesis.cancer_type,
            sample_tpm_by_symbol,
        )
    total = _safe_int(coherence.get("total"), 0)
    unexpected = _marker_coherence_unexpected_low_count(coherence)
    coherence_support = 0.0
    if total > 0 and _marker_coherence_positive_complete(coherence):
        coherence_support = _safe_float(coherence.get("detected_fraction")) * (
            1.0 - min(1.0, unexpected / total)
        )
    support = max(
        coherence_support,
        _safe_float(
            hypothesis.adjudication_axis_support(
                _ENTITY_CONSENSUS_MARKER_AXIS
            )
        ),
    )
    return float(np.clip(support, 0.0, 1.0)), coherence


def _fused_parent_abstention_blocks_entity_consensus(
    hypothesis: CancerTypeEvidence,
) -> bool:
    """Keep a structured family abstention authoritative downstream.

    A close, better-supported child of a structured family is an explicit
    instruction not to promote the competing leaf. The later learned/entity
    consensus may audit that leaf, but must not recreate it from raw signature
    and centroid axes after fused evidence rejected it.
    """

    return bool(
        hypothesis.details.get("fused_evidence_can_select") is False
        and hypothesis.details.get(
            "fused_evidence_structured_parent_abstention"
        )
    )


def _entity_evidence_consensus(
    candidate: CancerTypeEvidence,
    selected: CancerTypeEvidence,
    hierarchy_details: Mapping[str, Any],
    *,
    sample_tpm_by_symbol: Mapping[str, float] | None = None,
    cen=None,
    centroid_confident: bool = False,
    cancer_type_decision: CancerTypeDecision | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two entity hypotheses across independent evidence groups.

    Each group gets one vote, regardless of how many correlated subfeatures it
    contains.  The decision is intentionally relative: it asks which entity is
    better supported by the same axis in this sample.  No cancer-code-specific
    constants or sample exceptions are involved.
    """

    if not isinstance(cancer_type_decision, CancerTypeDecision):
        cancer_type_decision = CancerTypeDecision.from_dict(
            cancer_type_decision,
            current_code=selected.cancer_type,
        )

    centroid_supports = evidence_attr("_centroid_supports_for_hypotheses", _centroid_supports_for_hypotheses)(
        {
            candidate.cancer_type: candidate,
            selected.cancer_type: selected,
        },
        cen if centroid_confident else None,
    )
    candidate_marker, candidate_coherence = _entity_marker_program_support(
        candidate,
        sample_tpm_by_symbol,
    )
    selected_marker, selected_coherence = _entity_marker_program_support(
        selected,
        sample_tpm_by_symbol,
    )
    if candidate_coherence:
        candidate.details["entity_evidence_marker_coherence"] = dict(
            candidate_coherence
        )
    if selected_coherence:
        selected.details["entity_evidence_marker_coherence"] = dict(
            selected_coherence
        )

    candidate_residual_support = float(
        cancer_type_decision.supports(candidate.cancer_type)
    )
    selected_residual_support = float(
        cancer_type_decision.supports(selected.cancer_type)
    )
    # The decomposition decision reuses the curated high/low marker
    # vocabulary. When that axis is available, omit the bulk marker axis so the
    # same program is not counted twice.
    if candidate_residual_support > 0 or selected_residual_support > 0:
        candidate_marker = 0.0
        selected_marker = 0.0

    raw_axes = {
        "learned_full_profile": (
            _learned_entity_support_for_code(
                hierarchy_details,
                candidate.cancer_type,
            ),
            _learned_entity_support_for_code(
                hierarchy_details,
                selected.cancer_type,
            ),
        ),
        "pan_cancer_signature": (
            _raw_signature_support(candidate),
            _raw_signature_support(selected),
        ),
        "whole_profile_centroid": (
            _safe_float(centroid_supports.get(candidate.cancer_type)),
            _safe_float(centroid_supports.get(selected.cancer_type)),
        ),
        "curated_marker_program": (candidate_marker, selected_marker),
        _ENTITY_CONSENSUS_REFERENCE_AXIS: (
            max(
                _safe_float(
                    candidate.adjudication_axis_support(
                        _ENTITY_CONSENSUS_REFERENCE_AXIS
                    )
                ),
                _safe_float(
                    candidate.details.get(
                        "entity_descendant_exact_reference_support"
                    )
                ),
            ),
            max(
                _safe_float(
                    selected.adjudication_axis_support(
                        _ENTITY_CONSENSUS_REFERENCE_AXIS
                    )
                ),
                _safe_float(
                    selected.details.get(
                        "entity_descendant_exact_reference_support"
                    )
                ),
            ),
        ),
        _ENTITY_CONSENSUS_COMPOSITION_AXIS: (
            candidate.adjudication_axis_support(
                _ENTITY_CONSENSUS_COMPOSITION_AXIS
            ),
            selected.adjudication_axis_support(
                _ENTITY_CONSENSUS_COMPOSITION_AXIS
            ),
        ),
        _ENTITY_CONSENSUS_DECOMPOSITION_AXIS: (
            candidate_residual_support,
            selected_residual_support,
        ),
    }
    axes: list[dict[str, Any]] = []
    candidate_votes = 0
    selected_votes = 0
    candidate_nonlearned_votes = 0
    candidate_advantage = 0.0
    for axis, (candidate_value, selected_value) in raw_axes.items():
        candidate_support = float(np.clip(_safe_float(candidate_value), 0.0, 1.0))
        selected_support = float(np.clip(_safe_float(selected_value), 0.0, 1.0))
        available = bool(candidate_support > 0 or selected_support > 0)
        preference = "abstain"
        relative_advantage = 0.0
        if available and not np.isclose(
            candidate_support,
            selected_support,
            rtol=1e-6,
            atol=1e-6,
        ):
            scale = max(candidate_support, selected_support)
            relative_advantage = (
                (candidate_support - selected_support) / scale if scale > 0 else 0.0
            )
            if relative_advantage > 0:
                preference = "candidate"
                candidate_votes += 1
                if axis != "learned_full_profile":
                    candidate_nonlearned_votes += 1
            else:
                preference = "selected"
                selected_votes += 1
            candidate_advantage += float(relative_advantage)
        axes.append(
            {
                "axis": axis,
                "candidate_support": round(candidate_support, 4),
                "selected_support": round(selected_support, 4),
                "relative_candidate_advantage": round(
                    float(relative_advantage),
                    4,
                ),
                "preference": preference,
                "available": available,
            }
        )

    candidate_has_learned_vote = any(
        axis["axis"] == "learned_full_profile"
        and axis["preference"] == "candidate"
        for axis in axes
    )
    candidate_has_decomposition_vote = any(
        axis["axis"] == _ENTITY_CONSENSUS_DECOMPOSITION_AXIS
        and axis["preference"] == "candidate"
        for axis in axes
    )
    available_axis_count = sum(axis["available"] for axis in axes)
    candidate_has_originating_axis = (
        candidate_has_learned_vote or candidate_has_decomposition_vote
    )
    required_nonlearned_votes = (
        _ENTITY_CONSENSUS_MIN_NONLEARNED_AXES
        if candidate_has_learned_vote
        else _ENTITY_CONSENSUS_MIN_SUPPORTING_AXES
    )
    majority_decisive_candidate = bool(
        candidate_has_originating_axis
        and candidate_votes >= _ENTITY_CONSENSUS_MIN_SUPPORTING_AXES
        and candidate_nonlearned_votes >= required_nonlearned_votes
        and candidate_votes * 2 > available_axis_count
        and candidate_advantage > 0
    )
    background_separation_confirmed = (
        cancer_type_decision.background_separation_supports(
            candidate.cancer_type
        )
    )
    # This is not a plurality exception. The complete positive/negative marker
    # program and ontology identity agree after candidate-independent
    # background subtraction. Requiring a second bulk vote would reintroduce
    # the host RNA that decomposition separated. Persistent molecular and
    # ontology blockers still apply, and the decision must reproduce after the
    # final-scope refit.
    decomposition_decisive_candidate = bool(
        background_separation_confirmed
        and candidate_has_decomposition_vote
    )
    decisive_candidate = bool(
        majority_decisive_candidate or decomposition_decisive_candidate
    )
    return {
        "schema_version": 1,
        "candidate_code": candidate.cancer_type,
        "selected_code": selected.cancer_type,
        "axes": axes,
        "candidate_votes": candidate_votes,
        "candidate_nonlearned_votes": candidate_nonlearned_votes,
        "selected_votes": selected_votes,
        "available_axis_count": available_axis_count,
        "candidate_advantage": round(float(candidate_advantage), 4),
        "candidate_has_learned_vote": candidate_has_learned_vote,
        "candidate_has_decomposition_vote": candidate_has_decomposition_vote,
        "majority_decisive_candidate": majority_decisive_candidate,
        "background_separation_confirmed": background_separation_confirmed,
        "decomposition_decision_was_decisive": (
            decomposition_decisive_candidate
        ),
        "decisive_candidate": decisive_candidate,
        "conflicted": bool(candidate_votes > 0 and selected_votes > 0),
        "decision_rule": (
            "a learned-view or decomposition-supported entity plus independent "
            "evidence groups must win the available-axis majority; a complete "
            "background-separated tumor program may instead select as one "
            "compound cancer-type result, subject to hard blockers and final-scope "
            "refit confirmation"
        ),
    }


def _entity_consensus_origin_features(
    candidate: CancerTypeEvidence,
    selected: CancerTypeEvidence,
    consensus: Mapping[str, Any],
    *,
    credible_learned_candidate: bool,
    decomposition_origin: bool = False,
) -> dict[str, bool]:
    """Describe whether the candidate has a valid entity origin.

    Family-level context can establish a different lineage, but it cannot
    distinguish siblings inside one lineage. Same-lineage refinement therefore
    needs the broad top, a credible learned entity, or an identity-specific
    marker/reference vote. A decomposition decision can originate and support
    only the exact entity it resolved; parent-level support remains hierarchy
    context rather than evidence for a learned child.
    """

    candidate_lineage = _code_lineage_token(candidate.cancer_type)
    selected_lineage = _code_lineage_token(selected.cancer_type)
    same_lineage_as_selected = bool(
        candidate_lineage
        and selected_lineage
        and candidate_lineage == selected_lineage
    )
    candidate_has_identity_vote = any(
        _clean(axis.get("axis"))
        in {
            _ENTITY_CONSENSUS_MARKER_AXIS,
            _ENTITY_CONSENSUS_REFERENCE_AXIS,
        }
        and _clean(axis.get("preference")) == "candidate"
        for axis in consensus.get("axes") or ()
        if isinstance(axis, Mapping)
    )
    candidate_has_family_origin = _entity_consensus_has_family_anchored_origin(
        candidate
    )
    candidate_has_decomposition_origin = bool(decomposition_origin)
    candidate_is_broad_top = candidate.broad_rna_rank == 1
    candidate_origin_credible = bool(
        credible_learned_candidate
        or candidate_has_decomposition_origin
        or candidate_has_identity_vote
        or candidate_is_broad_top
        or (
            candidate_has_family_origin
            and not same_lineage_as_selected
        )
    )
    return {
        "credible_learned_candidate": bool(credible_learned_candidate),
        "candidate_has_identity_vote": candidate_has_identity_vote,
        "candidate_has_family_anchored_origin": candidate_has_family_origin,
        "candidate_has_decomposition_origin": candidate_has_decomposition_origin,
        "candidate_is_broad_top": candidate_is_broad_top,
        "same_lineage_as_selected": same_lineage_as_selected,
        "candidate_origin_credible": candidate_origin_credible,
    }


def _entity_consensus_has_family_anchored_origin(
    candidate: CancerTypeEvidence,
) -> bool:
    """Whether learned family and broad RNA independently establish origin.

    The fused component is present only when the hierarchy's leading family
    agrees with this candidate's family and the candidate is already a close
    broad-ranker context. Reusing that admitted component avoids treating a
    negligible learned entity tail as credible while still allowing
    entity-level centroid/reference votes to resolve within the established
    family.
    """

    components = candidate.details.get("fused_evidence_components") or {}
    return bool(
        _safe_float(
            components.get(
                "learned_family_anchored_pan_cancer_context"
            )
        )
        > 0
    )


def _withdraw_fused_selection_superseded_by_entity_adjudication(
    selected: CancerTypeEvidence,
    replacement_code: str,
) -> None:
    """Retain the old fused row as audit evidence, not a second selector."""

    if selected.selected_by != "fused_evidence":
        return
    reason = (
        "entity adjudication superseded fused selection with "
        f"{replacement_code}"
    )
    selected.withdraw_report_label_selector(
        "fused_evidence",
        blocking_reasons=(reason,),
    )
    selected.details["entity_consensus_superseded_fused_selection"] = (
        replacement_code
    )


def _adjudicate_selection_with_learned_hierarchy(
    hypotheses: dict[str, CancerTypeEvidence],
    selected: CancerTypeEvidence | None,
    *,
    sample_tpm_by_symbol: Mapping[str, float] | None = None,
    cen=None,
    centroid_confident: bool = False,
    cancer_type_decision: CancerTypeDecision | Mapping[str, Any] | None = None,
) -> CancerTypeEvidence | None:
    """Apply calibrated hierarchy arbitration after ordinary fused selection.

    Three narrow paths are allowed:

    * a high-precision entity refinement with strong, mutually coherent
      entity/family/compartment votes; and
    * a multi-axis entity refinement when the learned vote and at least two
      independent evidence groups converge; and
    * a lineage-only safety path when the selected and learned entities occupy
      different lineages but the entity/family stages form a valid hierarchy.

    When same-lineage evidence is genuinely split between two descendant
    branches, the selector may abstain to their deepest shared registry parent.
    That preserves the defensible entity scope without fabricating a leaf.

    Definitive molecular selectors and molecular/status annotation codes are
    never overridden by this expression-only adjudicator.
    """

    if (
        selected is None
        or selected.selected_by in _DEFINITIVE_SELECTORS
        or (
            selected.selected_by == "lineage_panel"
            and selected.details.get(
                "lineage_panel_identity_program_decisive"
            )
        )
    ):
        return selected
    if not isinstance(cancer_type_decision, CancerTypeDecision):
        cancer_type_decision = CancerTypeDecision.from_dict(
            cancer_type_decision,
            current_code=selected.cancer_type,
        )
    details = _learned_hierarchy_details(hypotheses, selected)

    def consensus_beam() -> CancerTypeEvidence | None:
        return _entity_consensus_candidate_beam(
            hypotheses,
            selected,
            details,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
            cen=cen,
            centroid_confident=centroid_confident,
            cancer_type_decision=cancer_type_decision,
        )

    # A complete tumor program recovered across candidate-independent
    # background models is already separated from the bulk signal that drives
    # the learned hierarchy.  Adjudicate that exact entity before an unrelated
    # learned label can return early.  The beam still applies every persistent
    # blocker and may fall through to learned arbitration when the proposed
    # code is inadmissible.
    decomposition_code = cancer_type_decision.proposed_code
    if cancer_type_decision.background_separation_supports(
        decomposition_code
    ):
        if decomposition_code == selected.cancer_type:
            return selected
        beam_candidate = consensus_beam()
        if beam_candidate is not None:
            return beam_candidate

    learned_entity_code = _clean(
        details.get("learned_expression_top_entity_label")
    )
    if not learned_entity_code or learned_entity_code not in evidence_attr("_registry_by_code", _registry_by_code)():
        beam_candidate = consensus_beam()
        if beam_candidate is not None:
            return beam_candidate
        return selected
    entity_code = learned_entity_code
    while entity_code and _orthogonal_axes_that_block_report_label(entity_code):
        parents = _registry_parent_chain(entity_code)
        entity_code = parents[0] if parents else ""
    if not entity_code:
        beam_candidate = consensus_beam()
        return beam_candidate if beam_candidate is not None else selected
    if entity_code == selected.cancer_type:
        beam_candidate = consensus_beam()
        return beam_candidate if beam_candidate is not None else selected

    entity_support = _safe_float(
        details.get("learned_expression_top_entity_support")
    )
    entity_margin = _safe_float(
        details.get("learned_expression_top_entity_margin")
    )
    family_label = _clean(details.get("learned_expression_top_family_label"))
    family_support = _safe_float(
        details.get("learned_expression_top_family_support")
    )
    compartment_label = _clean(
        details.get("learned_expression_top_compartment_label")
    )
    compartment_support = _safe_float(
        details.get("learned_expression_top_compartment_support")
    )
    family_consistent = _learned_hierarchy_path_consistent(
        entity_code,
        family_label=family_label,
    )
    compartment_consistent = _learned_hierarchy_path_consistent(
        entity_code,
        compartment_label=compartment_label,
    )

    try:
        from ..cancer_ontology import cancer_codes_entity_compatible
    except ImportError:
        entity_incompatible = entity_code != selected.cancer_type
    else:
        entity_incompatible = not cancer_codes_entity_compatible(
            entity_code,
            selected.cancer_type,
        )

    strong_entity_refinement = bool(
        entity_incompatible
        and family_consistent
        and compartment_consistent
        and entity_support
        >= _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_SUPPORT
        and entity_margin >= _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_MARGIN
        and family_support
        >= _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_FAMILY_SUPPORT
        and compartment_support
        >= _LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_COMPARTMENT_SUPPORT
    )
    selected_lineage = _code_lineage_token(selected.cancer_type)
    entity_lineage = _code_lineage_token(entity_code)
    lineage_disagreement = bool(
        selected_lineage
        and entity_lineage
        and selected_lineage != entity_lineage
    )
    candidate = _hypothesis(hypotheses, entity_code)
    if _fused_parent_abstention_blocks_entity_consensus(candidate):
        candidate.details["entity_consensus_preserved_fused_abstention"] = dict(
            candidate.details.get(
                "fused_evidence_structured_parent_abstention"
            )
            or {}
        )
        return selected
    candidate.add_source("learned_expression_classifier")
    candidate.learned_expression_support = max(
        candidate.learned_expression_support,
        entity_support,
    )
    candidate.expression_reference_cancer_type = (
        candidate.expression_reference_cancer_type or entity_code
    )
    # Preserve sample-global hierarchy stages without transplanting
    # destination-specific context or MMR votes from the previously selected
    # row. Marker coherence is likewise recomputed for this entity below.
    _merge_global_learned_audit_details(
        candidate,
        details,
    )
    candidate_marker_coherence: Mapping[str, Any] = {}
    if sample_tpm_by_symbol:
        candidate_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(
            entity_code,
            sample_tpm_by_symbol,
        )
        candidate.details["learned_hierarchy_entity_marker_coherence"] = dict(
            candidate_marker_coherence
        )
    consensus = _entity_evidence_consensus(
        candidate,
        selected,
        details,
        sample_tpm_by_symbol=sample_tpm_by_symbol,
        cen=cen,
        centroid_confident=centroid_confident,
        cancer_type_decision=cancer_type_decision,
    )
    credible_learned_candidate = bool(
        entity_support >= _LEARNED_EXPRESSION_MIN_PROBABILITY
        and entity_margin >= _LEARNED_EXPRESSION_MIN_MARGIN
    )
    origin_features = _entity_consensus_origin_features(
        candidate,
        selected,
        consensus,
        credible_learned_candidate=credible_learned_candidate,
    )
    consensus.update(origin_features)
    candidate_origin_credible = origin_features["candidate_origin_credible"]
    hard_blockers = _persistent_report_label_blockers(candidate)
    if hard_blockers:
        consensus["evidence_decisive_candidate"] = bool(
            consensus.get("decisive_candidate")
        )
        consensus["decisive_candidate"] = False
        consensus["selection_blocked"] = True
        consensus["candidate_hard_blockers"] = list(hard_blockers)
        candidate.details["entity_consensus_hard_blockers"] = list(
            hard_blockers
        )
    selected.details["entity_evidence_consensus"] = dict(consensus)
    candidate.details["entity_evidence_consensus"] = dict(consensus)
    if hard_blockers:
        # A blocked learned leader must not suppress an independently
        # supported alternative elsewhere in the existing candidate beam.
        beam_candidate = consensus_beam()
        return beam_candidate if beam_candidate is not None else selected
    selected_consensus_majority = bool(
        _safe_int(consensus.get("selected_votes")) * 2
        > _safe_int(consensus.get("available_axis_count"))
        and _safe_float(consensus.get("candidate_advantage")) < 0
    )
    if strong_entity_refinement and selected_consensus_majority:
        strong_entity_refinement = False
        candidate.details[
            "learned_hierarchy_withheld_by_independent_majority"
        ] = dict(consensus)
    multi_axis_entity_refinement = bool(
        entity_incompatible
        and family_consistent
        and compartment_consistent
        and candidate_origin_credible
        and consensus.get("decisive_candidate")
        and (
            not lineage_disagreement
            or any(
                axis.get("axis") == _ENTITY_CONSENSUS_DECOMPOSITION_AXIS
                and axis.get("preference") == "candidate"
                for axis in consensus.get("axes") or ()
            )
        )
    )

    marker_coherence = (
        candidate_marker_coherence
        or candidate.details.get("learned_hierarchy_entity_marker_coherence")
        or candidate.details.get("entity_evidence_marker_coherence")
        or candidate.details.get("learned_expression_marker_coherence")
        or {}
    )
    marker_corroborated = bool(
        isinstance(marker_coherence, Mapping)
        and _marker_coherence_selection_grade(marker_coherence)
    )
    strong_lineage_entity = bool(
        entity_support
        >= _LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_SUPPORT
        and entity_margin
        >= _LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_MARGIN
    )
    corroborated_lineage_entity = bool(
        compartment_consistent
        and marker_corroborated
        and entity_support
        >= _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_ENTITY_SUPPORT
        and family_support
        >= _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_FAMILY_SUPPORT
        and compartment_support
        >= _LEARNED_HIERARCHY_LINEAGE_CORROBORATED_COMPARTMENT_SUPPORT
    )
    lineage_safety = bool(
        lineage_disagreement
        and not selected_consensus_majority
        and family_consistent
        and (strong_lineage_entity or corroborated_lineage_entity)
    )
    common_ancestor = ""
    if (
        entity_incompatible
        and not lineage_disagreement
        and family_consistent
        and compartment_consistent
        and consensus.get("conflicted")
        and candidate_origin_credible
        and not strong_entity_refinement
        and not multi_axis_entity_refinement
    ):
        common_ancestor = _lowest_common_registry_ancestor(
            entity_code,
            selected.cancer_type,
        )
    if common_ancestor:
        parent = _hypothesis(hypotheses, common_ancestor)
        parent.add_source("entity_evidence_consensus")
        parent.expression_reference_cancer_type = common_ancestor
        parent.reference_cancer_type = common_ancestor
        _merge_global_learned_audit_details(parent, details)
        _refresh_candidate_mismatch_repair_votes(
            parent,
            sample_tpm_by_symbol,
        )
        parent.details.update(
            {
                "entity_evidence_consensus": dict(consensus),
                "entity_consensus_adjudicated": True,
                "entity_consensus_adjudication_mode": (
                    "common_ancestor_abstention"
                ),
                "entity_consensus_previous_code": selected.cancer_type,
                "entity_consensus_learned_code": entity_code,
                "entity_consensus_learned_raw_code": learned_entity_code,
                "entity_consensus_common_ancestor": common_ancestor,
            }
        )
        parent.basis = (
            f"independent RNA evidence disagreed between {selected.cancer_type} "
            f"and {entity_code}; report scope abstained to their shared "
            f"registry parent {common_ancestor}"
        )
        parent.consider_for_report_label(
            selected_by="entity_evidence_consensus",
            can_select=True,
            blocking_reasons=(),
            priority=(4, 1.0 + abs(_safe_float(consensus.get("candidate_advantage")))),
        )
        if parent.can_select_report_label:
            _withdraw_fused_selection_superseded_by_entity_adjudication(
                selected,
                parent.cancer_type,
            )
        return parent if parent.can_select_report_label else selected

    if (
        not strong_entity_refinement
        and not multi_axis_entity_refinement
        and not lineage_safety
    ):
        beam_candidate = _entity_consensus_candidate_beam(
            hypotheses,
            selected,
            details,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
            cen=cen,
            centroid_confident=centroid_confident,
            cancer_type_decision=cancer_type_decision,
        )
        if beam_candidate is not None:
            return beam_candidate
        return selected

    mode = (
        "high_precision_entity_refinement"
        if strong_entity_refinement
        else (
            "multi_axis_entity_refinement"
            if multi_axis_entity_refinement
            else "cross_lineage_safety"
        )
    )
    candidate.details.update(
        {
            "learned_hierarchy_adjudicated": True,
            "learned_hierarchy_adjudication_mode": mode,
            "learned_hierarchy_previous_code": selected.cancer_type,
            "learned_hierarchy_previous_selector": selected.selected_by,
        }
    )
    candidate.basis = (
        f"learned expression hierarchy adjudicated {selected.cancer_type} to "
        f"{entity_code} ({mode.replace('_', ' ')})"
    )
    candidate.consider_for_report_label(
        selected_by=(
            "entity_evidence_consensus"
            if multi_axis_entity_refinement
            else "learned_expression_classifier"
        ),
        can_select=True,
        blocking_reasons=(),
        priority=(4, 1.0 + entity_support + 0.25 * family_support),
    )
    if candidate.can_select_report_label:
        _withdraw_fused_selection_superseded_by_entity_adjudication(
            selected,
            candidate.cancer_type,
        )
        _refresh_candidate_mismatch_repair_votes(
            candidate,
            sample_tpm_by_symbol,
        )
        return candidate
    return selected
