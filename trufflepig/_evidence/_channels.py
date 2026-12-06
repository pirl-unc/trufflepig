"""Evidence channel projections, decision features, and staged evidence graphs."""

from __future__ import annotations

from typing import Any, Mapping

from ._constants import (
    _ENTITY_CONSENSUS_COMPOSITION_AXIS,
    _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_CENTROID,
    _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_LEARNED,
    _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_SIGNATURE,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MAX_CANDIDATE_SUPPORT,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MIN_TOP_SUPPORT,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MAX_RANK,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_MARGIN,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SIGNATURE,
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SUPPORT,
    _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_MARGIN,
    _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_PROBABILITY,
    _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_SUPPORT,
    _FUSED_EVIDENCE_STRONG_LEARNED_LINEAGE_SUPPORT,
)
from ._ontology import (
    _clean,
    _decision_stage_for_selector,
    _learned_hierarchy_support,
    _lineage_path_for_code,
    _registry_family_for_code,
    _safe_float,
    _safe_int,
    _selection_method_label,
)
from ._models import (
    CancerTypeEvidence,
    CancerTypeEvidenceChannel,
    _decision_stage_for_hypothesis,
    _orthogonal_axes_for_hypothesis,
)
from ._context_conflicts import (
    _marker_coherence_unexpected_low_count,
    _orthogonal_axes_that_block_report_label,
    _pan_signature_marker_program_selectable,
    _top_code,
)


def _channel_status(
    hypothesis: CancerTypeEvidence,
    *,
    selector: str = "",
    default: str = "informative",
) -> str:
    if (
        selector
        and hypothesis.can_select_report_label
        and hypothesis.selected_by == selector
    ):
        return "selected_report_label"
    if hypothesis.label_status == "blocked":
        return "blocked"
    return default


def _channel_selects(
    hypothesis: CancerTypeEvidence,
    selector: str,
) -> bool:
    return bool(
        selector
        and hypothesis.can_select_report_label
        and hypothesis.selected_by == selector
    )


def _hypothesis_evidence_channels(
    hypothesis: CancerTypeEvidence,
) -> list[dict[str, Any]]:
    channels: list[CancerTypeEvidenceChannel] = []

    def add(
        *,
        channel: str,
        stage: str,
        role: str,
        support: float | None,
        selector: str = "",
        code: str = "",
        context_code: str = "",
        status: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        support_value = _safe_float(support)
        if support_value <= 0:
            return
        channels.append(
            CancerTypeEvidenceChannel(
                channel=channel,
                stage=stage,
                role=role,
                code=code or hypothesis.cancer_type,
                context_code=context_code,
                support=support_value,
                status=status
                or _channel_status(hypothesis, selector=selector),
                selects_report_label=_channel_selects(hypothesis, selector),
                details=details or {},
            )
        )

    add(
        channel="pan_cancer_signature_ranker",
        stage="coarse_type",
        role="top_ranked_candidate"
        if hypothesis.broad_rna_rank == 1
        else "ranked_candidate",
        support=hypothesis.broad_rna_support,
        status="candidate_generation" if hypothesis.broad_rna_rank == 1 else "",
        details={
            "rank": hypothesis.broad_rna_rank,
            "legacy_metric_alias": "broad_rna_support",
        }
        if hypothesis.broad_rna_rank is not None
        else None,
    )
    add(
        channel="pan_cancer_signature_ranker",
        stage="coarse_type",
        role="related_signature_context",
        support=hypothesis.related_context_support,
        code=hypothesis.cancer_type,
        context_code=hypothesis.related_context_code,
        status="context_only",
    )
    add(
        channel="fused_evidence",
        stage=_decision_stage_for_selector("fused_evidence"),
        role="integrated_evidence_selection",
        support=hypothesis.details.get("fused_evidence_score"),
        selector="fused_evidence",
        status="selected_report_label"
        if _channel_selects(hypothesis, "fused_evidence")
        else "informative",
        details={
            **(hypothesis.details.get("fused_evidence_components") or {}),
            **(
                {"blockers": hypothesis.details.get("fused_evidence_blockers")}
                if hypothesis.details.get("fused_evidence_blockers")
                else {}
            ),
            **(
                {
                    "primary_context_conflict": hypothesis.details.get(
                        "fused_evidence_primary_context_conflict"
                    )
                }
                if hypothesis.details.get("fused_evidence_primary_context_conflict")
                else {}
            ),
        },
    )
    structured_abstention = (
        hypothesis.details.get("fallback_context_adjudication") or {}
    )
    if (
        isinstance(structured_abstention, Mapping)
        and structured_abstention.get("mode") == "structured_parent_abstention"
    ):
        add(
            channel="entity_evidence_consensus",
            stage=_decision_stage_for_hypothesis(hypothesis),
            role="structured_parent_abstention",
            support=hypothesis.related_context_support,
            selector="entity_evidence_consensus",
            details=structured_abstention,
        )
    entity_consensus = hypothesis.details.get("entity_evidence_consensus") or {}
    if (
        not structured_abstention
        and isinstance(entity_consensus, Mapping)
        and entity_consensus
    ):
        available_axes = sum(
            bool(axis.get("available"))
            for axis in entity_consensus.get("axes") or []
            if isinstance(axis, Mapping)
        )
        candidate_votes = _safe_int(entity_consensus.get("candidate_votes"))
        selected_votes = _safe_int(entity_consensus.get("selected_votes"))
        if hypothesis.cancer_type == entity_consensus.get("candidate_code"):
            supporting_axes = candidate_votes
        elif hypothesis.cancer_type == entity_consensus.get("selected_code"):
            supporting_axes = selected_votes
        elif (
            hypothesis.details.get("entity_consensus_adjudication_mode")
            == "common_ancestor_abstention"
        ):
            # The parent is a neutral abstention rather than either leaf. Its
            # support reflects the smaller opposing bloc that made the leaf
            # conflict material, not the winning leaf's vote count.
            supporting_axes = min(candidate_votes, selected_votes)
        else:
            supporting_axes = 0
        add(
            channel="entity_evidence_consensus",
            stage=_decision_stage_for_hypothesis(hypothesis),
            role=(
                "common_ancestor_abstention"
                if hypothesis.details.get("entity_consensus_adjudication_mode")
                == "common_ancestor_abstention"
                else "independent_axis_entity_adjudication"
            ),
            support=(
                supporting_axes / available_axes if available_axes else 0.0
            ),
            selector="entity_evidence_consensus",
            details=entity_consensus,
        )
    add(
        channel="lineage_panel",
        stage="exact_subtype",
        role="positive_negative_marker_panel",
        support=hypothesis.details.get("lineage_panel_score"),
        selector="lineage_panel",
        details={
            "panel": hypothesis.details.get("lineage_panel_top"),
            "margin": hypothesis.details.get("lineage_panel_margin_over_second"),
            "entity_margin": hypothesis.details.get(
                "lineage_panel_margin_over_competing_entity"
            ),
            "decision_basis": hypothesis.details.get(
                "lineage_panel_decision_basis"
            ),
            "rationale": hypothesis.details.get("lineage_panel_rationale"),
            "out_of_beam_rescue": hypothesis.details.get(
                "lineage_panel_out_of_beam_rescue"
            ),
            "parent_marker_coherence": hypothesis.details.get(
                "lineage_panel_parent_marker_coherence"
            ),
        },
    )
    add(
        channel="learned_expression_classifier",
        stage="exact_subtype",
        role="full_profile_discriminative_vote",
        support=hypothesis.learned_expression_support,
        selector="learned_expression_classifier",
        context_code=hypothesis.details.get("learned_expression_context_code") or "",
        details={
            "probability": hypothesis.details.get("learned_expression_probability"),
            "margin": hypothesis.details.get("learned_expression_margin"),
            "context_support": hypothesis.details.get(
                "learned_expression_context_support"
            ),
            "top_predictions": hypothesis.details.get(
                "learned_expression_top_predictions"
            ),
        },
    )
    stage_map = {
        "compartment": "family",
        "family": "family",
        "entity": "coarse_type",
        "subtype_axis": "exact_subtype",
        "mismatch_repair": "orthogonal_state",
    }
    hierarchy_votes = (
        hypothesis.details.get("learned_expression_hierarchy_votes")
        or hypothesis.details.get("learned_expression_hierarchical_votes")
        or []
    )
    for vote in hierarchy_votes:
        learned_stage = _clean(vote.get("stage"))
        label = _clean(vote.get("label"))
        if not learned_stage or not label:
            continue
        add(
            channel="learned_expression_classifier",
            stage=stage_map.get(learned_stage, learned_stage),
            role=f"hierarchical_{learned_stage}_vote",
            support=_safe_float(vote.get("probability")),
            code=label,
            context_code=hypothesis.cancer_type,
            status="admission_context",
            details={
                "learned_stage": learned_stage,
                "label_space": vote.get("label_space"),
                "margin": vote.get("margin"),
                "top_predictions": vote.get("top_predictions"),
                "training_split_policy": vote.get("training_split_policy"),
                "holdout_top1_accuracy": vote.get("holdout_top1_accuracy"),
                "holdout_medoid_top1_accuracy": vote.get(
                    "holdout_medoid_top1_accuracy"
                ),
                "oof_precision_at_threshold": vote.get(
                    "oof_precision_at_threshold"
                ),
                "oof_top3_recovery": vote.get("oof_top3_recovery"),
                "training_sample_count": vote.get("training_sample_count"),
                "training_cohorts": vote.get("training_cohorts") or [],
                "mismatch_repair": vote.get("details") or {},
            },
        )
    add(
        channel="composition_reference",
        stage="coarse_type",
        role="independent_tissue_composition",
        support=hypothesis.adjudication_axis_support(
            _ENTITY_CONSENSUS_COMPOSITION_AXIS
        ),
        selector="coarse_composition_reference",
        details={
            "rho": (
                hypothesis.details.get("coarse_reference_rho")
                or hypothesis.details.get("coarse_reference_context_rho")
            ),
            "margin": hypothesis.details.get("coarse_reference_margin"),
            "type_specific_hits": hypothesis.details.get(
                "coarse_reference_type_specific_hit_count"
            ),
        },
    )
    local_kind = str(hypothesis.details.get("local_reference_kind") or "")
    exact_channel = (
        "deconvolved_tumor_reference"
        if local_kind == "deconvolved_tumor_reference"
        else "exact_expression_reference"
    )
    orthogonal_axes = _orthogonal_axes_for_hypothesis(hypothesis)
    exact_stage = "orthogonal_state" if orthogonal_axes else "exact_subtype"
    exact_role = (
        "orthogonal_status_reference"
        if orthogonal_axes
        else (
            "tumor_program_reference"
            if exact_channel == "deconvolved_tumor_reference"
            else "exact_reference_match"
        )
    )
    add(
        channel=exact_channel,
        stage=exact_stage,
        role=exact_role,
        support=hypothesis.fine_reference_support,
        selector=hypothesis.selected_by
        if hypothesis.selected_by in {"fine_reference", "local_expression_reference"}
        else "",
        context_code=hypothesis.reference_cancer_type,
        details={
            "reference_kind": local_kind,
            "expression_source": hypothesis.details.get(
                "local_reference_expression_source"
            ),
            "source_cohort": hypothesis.details.get("local_reference_source_cohort"),
            "orthogonal_axes": orthogonal_axes,
        },
    )
    add(
        channel="marker_program",
        stage="family",
        role="family_marker_coherence",
        support=hypothesis.family_marker_support,
        selector="tumor_label_refinement",
        details={
            "family": hypothesis.details.get("tumor_label_family")
            or _registry_family_for_code(hypothesis.cancer_type),
        },
    )
    add(
        channel="purity_attribution",
        stage="coarse_type",
        role="background_aware_tumor_label",
        support=hypothesis.background_label_support,
        selector="tumor_label_refinement",
        context_code=hypothesis.details.get("competing_background_code") or "",
        details={
            "background_family": hypothesis.details.get("competing_background_family"),
        },
    )
    add(
        channel="rare_fusion_anchor",
        stage="exact_subtype",
        role="rna_marker_anchor",
        support=hypothesis.rna_marker_support,
        selector="rare_marker",
        context_code=hypothesis.related_context_code,
    )
    add(
        channel="rare_fusion_anchor",
        stage="exact_subtype",
        role="direct_fusion_anchor",
        support=hypothesis.direct_fusion_support,
        selector="direct_fusion",
    )
    add(
        channel="contrast_discriminator",
        stage="exact_subtype",
        role="local_marker_discriminator",
        support=hypothesis.contrast_discriminator_support,
        selector="contrast_discriminator",
        context_code=hypothesis.details.get("contrast_discriminator_context_code") or "",
        details=hypothesis.details.get("contrast_discriminator_active_ambiguity")
        or {},
    )
    return [channel.public_dict() for channel in channels]


def _hypothesis_decision_features(
    hypothesis: CancerTypeEvidence,
    *,
    centroid_support: float | None = None,
) -> dict[str, Any]:
    """Return the flat feature view consumed by fused selection and reports."""

    details = hypothesis.details
    marker_coherence = details.get("pan_cancer_signature_marker_coherence") or {}
    local_marker_coherence = details.get("local_reference_marker_coherence") or {}
    if not isinstance(marker_coherence, Mapping):
        marker_coherence = {}
    if not isinstance(local_marker_coherence, Mapping):
        local_marker_coherence = {}
    selected_by = hypothesis.selected_by if hypothesis.can_select_report_label else ""
    centroid = (
        _safe_float(centroid_support)
        if centroid_support is not None
        else _safe_float(details.get("fused_evidence_centroid_support"))
    )
    pan_marker_selectable = bool(
        details.get("pan_cancer_signature_marker_selectable")
        if "pan_cancer_signature_marker_selectable" in details
        else _pan_signature_marker_program_selectable(marker_coherence)
    )
    learned_compartment_support = _safe_float(
        details.get("learned_expression_compartment_support")
    )
    learned_family_support = _safe_float(
        details.get("learned_expression_family_support")
    )
    learned_entity_support = _safe_float(
        details.get("learned_expression_entity_support")
    )
    learned_margin = _safe_float(details.get("learned_expression_margin"))
    learned_hierarchical_context = _learned_hierarchy_support(details)
    learned_flat_lineage_support = _safe_float(
        details.get("learned_expression_flat_lineage_support")
    )
    learned_entity_label = _clean(details.get("learned_expression_entity_label"))
    learned_family_label = _clean(details.get("learned_expression_family_label"))
    learned_top_family_label = _clean(
        details.get("learned_expression_top_family_label")
    )
    learned_top_family_support = _safe_float(
        details.get("learned_expression_top_family_support")
    )
    learned_top_family_margin = _safe_float(
        details.get("learned_expression_top_family_margin")
    )
    learned_strong_entity_call = bool(
        hypothesis.learned_expression_support
        >= _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_PROBABILITY
        and learned_margin >= _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_MARGIN
        and learned_entity_support >= _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_SUPPORT
        and learned_hierarchical_context
        >= _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_SUPPORT
        and learned_flat_lineage_support
        >= _FUSED_EVIDENCE_STRONG_LEARNED_LINEAGE_SUPPORT
        and learned_entity_label == hypothesis.cancer_type
    )
    learned_family_contradicted = bool(
        learned_top_family_label
        and learned_family_label
        and learned_top_family_label != learned_family_label
        and learned_top_family_support
        >= _FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MIN_TOP_SUPPORT
        and learned_top_family_margin
        >= _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_MARGIN
        and learned_family_support
        <= _FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MAX_CANDIDATE_SUPPORT
    )
    learned_compartment_anchored_context = bool(
        not learned_family_contradicted
        and learned_compartment_support
        >= _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_LEARNED
        and centroid >= _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_CENTROID
        and hypothesis.broad_rna_support
        >= _FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_SIGNATURE
    )
    learned_family_anchored_context = bool(
        learned_family_support >= _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SUPPORT
        and learned_top_family_label == learned_family_label
        and learned_top_family_margin
        >= _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_MARGIN
        and hypothesis.broad_rna_support
        >= _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SIGNATURE
        and hypothesis.broad_rna_rank is not None
        and hypothesis.broad_rna_rank
        <= _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MAX_RANK
        and not _orthogonal_axes_that_block_report_label(hypothesis.cancer_type)
    )
    return {
        "pan_cancer_signature_support": round(
            float(hypothesis.broad_rna_support),
            4,
        ),
        "pan_cancer_signature_rank": hypothesis.broad_rna_rank,
        "pan_cancer_signature_can_select_alone": False,
        "pan_cancer_signature_marker_support": round(
            _safe_float(details.get("pan_cancer_signature_marker_support")),
            4,
        ),
        "pan_cancer_signature_marker_status": _clean(
            details.get("pan_cancer_signature_marker_status")
        ),
        "pan_cancer_signature_marker_selectable": pan_marker_selectable,
        "pan_cancer_signature_marker_unexpected_low_count": (
            _marker_coherence_unexpected_low_count(marker_coherence)
        ),
        "pan_cancer_signature_marker_unexpected_low_genes": list(
            marker_coherence.get("unexpected_low_genes") or []
        ),
        "centroid_support": round(float(centroid), 4),
        "learned_expression_compartment_support": round(
            float(learned_compartment_support),
            4,
        ),
        "learned_expression_compartment_label": _clean(
            details.get("learned_expression_compartment_label")
        ),
        "learned_expression_family_support": round(
            float(learned_family_support),
            4,
        ),
        "learned_expression_family_label": learned_family_label,
        "learned_expression_top_family_label": learned_top_family_label,
        "learned_expression_top_family_support": round(
            learned_top_family_support,
            4,
        ),
        "learned_expression_top_family_margin": round(
            learned_top_family_margin,
            4,
        ),
        "learned_expression_entity_support": round(
            float(learned_entity_support),
            4,
        ),
        "learned_expression_entity_label": learned_entity_label,
        "learned_expression_hierarchy_support": round(
            max(
                learned_hierarchical_context,
                learned_compartment_support,
                learned_family_support,
                learned_entity_support,
            ),
            4,
        ),
        "learned_expression_flat_lineage_support": round(
            learned_flat_lineage_support,
            4,
        ),
        "learned_compartment_anchored_pan_cancer_context": (
            learned_compartment_anchored_context
        ),
        "learned_family_anchored_pan_cancer_context": (
            learned_family_anchored_context
        ),
        "learned_compartment_family_contradicted": learned_family_contradicted,
        "learned_strong_entity_call": learned_strong_entity_call,
        "learned_expression_support": round(
            float(hypothesis.learned_expression_support),
            4,
        ),
        "learned_expression_probability": round(
            _safe_float(details.get("learned_expression_probability")),
            4,
        ),
        "learned_expression_margin": round(
            learned_margin,
            4,
        ),
        "learned_expression_hierarchical_context_support": round(
            learned_hierarchical_context,
            4,
        ),
        "lineage_panel_score": round(
            _safe_float(details.get("lineage_panel_score")),
            4,
        ),
        "lineage_panel_margin_over_second": round(
            _safe_float(details.get("lineage_panel_margin_over_second")),
            4,
        ),
        "fine_reference_support": round(float(hypothesis.fine_reference_support), 4),
        "local_reference_marker_fraction": round(
            _safe_float(details.get("local_reference_marker_fraction")),
            4,
        ),
        "local_reference_marker_burden_ratio": round(
            _safe_float(details.get("local_reference_marker_burden_ratio")),
            4,
        ),
        "local_reference_marker_status": _clean(
            local_marker_coherence.get("status")
        ),
        "local_reference_unexpected_low_lineage_conflict": bool(
            details.get("local_reference_unexpected_low_lineage_conflict")
        ),
        "local_reference_explicit_negative_fusion": bool(
            details.get("local_reference_explicit_negative_fusion")
        ),
        "contrast_discriminator_support": round(
            float(hypothesis.contrast_discriminator_support),
            4,
        ),
        "rare_marker_support": round(float(hypothesis.rna_marker_support), 4),
        "family_marker_support": round(float(hypothesis.family_marker_support), 4),
        "direct_fusion_support": round(float(hypothesis.direct_fusion_support), 4),
        "pre_fused_selector": selected_by,
    }


def _public_evidence_sort_key(evidence: CancerTypeEvidence):
    """Sort key for the public evidence list — highest-priority first,
    *ascending* cancer_type for deterministic tie-break.

    The negation pattern lets the caller use plain ``sorted(...)``
    (ascending) so the alphabetical-tie field stays in natural
    ascending order. Mirrors ``_pick_selected`` in
    ``select_report_scope_from_evidence`` — both must agree so the
    "selected" hypothesis matches the top of the evidence list on
    ties.
    """
    class_rank, strength, tiebreak = evidence.selection_priority
    return (
        -(1 if evidence.can_select_report_label else 0),
        -(1 if evidence.report_label_candidate else 0),
        -class_rank,
        -strength,
        -tiebreak,
        evidence.cancer_type,
    )


def _post_label_context_channels(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Channels that are important context but must not select the diagnosis here."""
    channels: list[CancerTypeEvidenceChannel] = []
    decomp = analysis.get("decomposition_results") or []
    if decomp:
        best = decomp[0]
        channels.append(
            CancerTypeEvidenceChannel(
                channel="deconvolution",
                stage="coarse_type",
                role="post_label_mixture_context",
                code=str(getattr(best, "cancer_type", "") or ""),
                context_code=str(getattr(best, "template", "") or ""),
                support=_safe_float(getattr(best, "score", 0.0)),
                status="not_used_for_report_label",
                details={
                    "purity": round(_safe_float(getattr(best, "purity", 0.0)), 4),
                },
            )
        )
    else:
        channels.append(
            CancerTypeEvidenceChannel(
                channel="deconvolution",
                stage="coarse_type",
                role="post_label_mixture_context",
                status="not_available_pre_label_selection",
            )
        )
    channels.append(
        CancerTypeEvidenceChannel(
            channel="therapy_context",
            stage="exact_subtype",
            role="downstream_compatibility_check",
            status="downstream_consumer_not_selector",
        )
    )
    # Lineage-routed decomposition + purity signals, surfaced alongside the cancer-type evidence so all
    # axes can be reasoned about together (mode / lineage_fit residual / aneuploidy / ESTIMATE gating /
    # purity reconciliation). Context only — never selects the report label.
    purity = analysis.get("purity") or {}
    comps = purity.get("components") or {}
    dc = comps.get("decomposition") if isinstance(comps.get("decomposition"), Mapping) else {}
    if dc and dc.get("mode"):
        channels.append(
            CancerTypeEvidenceChannel(
                channel="lineage_decomposition",
                stage="family",
                role="post_label_lineage_purity_context",
                code=str(dc.get("mode") or ""),
                context_code=str(comps.get("lineage_compartment") or ""),
                support=_safe_float(dc.get("residual_fraction") or 0.0),
                status="not_used_for_report_label",
                details={
                    "residual_fraction": dc.get("residual_fraction"),
                    "aneuploidy_purity": dc.get("aneuploidy_purity"),
                    "expression_lineage": dc.get("expression_lineage"),
                    "lineage_conflict": dc.get("lineage_conflict"),
                    "estimate_gated_for_lineage": comps.get("estimate_gated_for_lineage"),
                    "purity_consistency": purity.get("purity_consistency") or [],
                },
            )
        )
    return [channel.public_dict() for channel in channels]


def _build_staged_evidence_graph(
    rows: list[CancerTypeEvidence],
    selected: CancerTypeEvidence | None,
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the serializable lineage graph plus orthogonal subtype axes."""
    selected_code = selected.cancer_type if selected is not None else _top_code(analysis)
    if selected is None:
        from ..cancer_type_policy import requires_independent_sarcoma_identity

        if requires_independent_sarcoma_identity(selected_code):
            selected_code = ""
    selected_by = selected.selected_by if selected is not None else ""
    selected_stage = _decision_stage_for_hypothesis(selected)
    selected_family = _registry_family_for_code(selected_code)
    reference_code = (
        selected.reference_cancer_type
        if selected is not None and selected.reference_cancer_type
        else selected_code
    )
    lineage_path = _lineage_path_for_code(selected_code)
    selected_axes = _orthogonal_axes_for_hypothesis(selected)
    expression_reference = (
        selected.expression_reference_cancer_type
        if selected is not None and selected.expression_reference_cancer_type
        else reference_code
    )
    exact_selected = bool(selected is not None and selected_stage == "exact_subtype")

    channels: list[dict[str, Any]] = []
    global_learned_roles = {
        "hierarchical_compartment_vote",
        "hierarchical_family_vote",
        "hierarchical_entity_vote",
        "hierarchical_subtype_axis_vote",
    }
    seen_global_learned: set[tuple[str, str]] = set()
    seen_selected_mmr: set[tuple[str, str]] = set()
    for row in sorted(rows, key=_public_evidence_sort_key):
        for channel in _hypothesis_evidence_channels(row):
            channel = dict(channel)
            source = _clean(channel.get("channel"))
            role = _clean(channel.get("role"))
            if source == "learned_expression_classifier" and role in global_learned_roles:
                # These are one sample-level hierarchy vote, copied onto every
                # hypothesis only so candidate scoring can consume it. Emit
                # each vote once in the public graph and attribute it to the
                # label the model actually predicted.
                key = (role, _clean(channel.get("code")))
                if key in seen_global_learned:
                    continue
                seen_global_learned.add(key)
                channel["context_code"] = ""
                channel["candidate_code"] = _clean(channel.get("code"))
            elif (
                source == "learned_expression_classifier"
                and role == "hierarchical_mismatch_repair_vote"
            ):
                # MMR is meaningful only in the selected CRC/STAD/UCEC
                # context. Candidate rows elsewhere are counterfactual model
                # probes and belong in neither the report nor signal matrix.
                if row.cancer_type != selected_code:
                    continue
                details = channel.get("details") or {}
                label_space = (
                    _clean(details.get("label_space"))
                    if isinstance(details, Mapping)
                    else ""
                )
                key = (label_space, _clean(channel.get("code")))
                if key in seen_selected_mmr:
                    continue
                seen_selected_mmr.add(key)
                channel["candidate_code"] = selected_code
                channel["context_code"] = selected_code
            else:
                channel["candidate_code"] = row.cancer_type
            channels.append(channel)
    channels.extend(_post_label_context_channels(analysis))

    return {
        "schema_version": 1,
        "selection_order": ["family", "coarse_type", "exact_subtype"],
        "orthogonal_axis_order": [
            "mismatch_repair",
            "polymerase_epsilon",
            "copy_number_p53",
            "viral_status",
            "expression_subtype",
            "driver_mutation",
            "fusion_driver",
        ],
        "selected": {
            "code": selected_code,
            "family": selected_family,
            "coarse_type": reference_code,
            "expression_reference_cancer_type": expression_reference,
            "selected_by": selected_by,
            "selects_report_label": bool(
                selected is not None and selected.can_select_report_label
            ),
            "status": selected.label_status if selected is not None else "",
            "stage": selected_stage,
            "lineage_path": lineage_path,
            "orthogonal_axes": selected_axes,
        }
        if selected_code
        else None,
        "stages": [
            {
                "stage": "family",
                "status": "inferred" if selected_family else "not_resolved",
                "family": selected_family,
                "code": selected_code,
                "basis": "registry_family_or_broad_lineage",
            },
            {
                "stage": "coarse_type",
                "status": "selected" if reference_code else "not_resolved",
                "code": reference_code,
                "basis": _selection_method_label(selected_by)
                if selected_by
                else "primary_expression_context",
            },
            {
                "stage": "exact_subtype",
                "status": "selected" if exact_selected else "not_resolved",
                "code": selected_code if exact_selected else "",
                "basis": _selection_method_label(selected_by)
                if exact_selected
                else "",
            },
        ],
        "lineage_path": lineage_path,
        "orthogonal_axes": selected_axes,
        "channels": channels,
    }
