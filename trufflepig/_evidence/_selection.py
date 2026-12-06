"""Fused evidence scoring, winner selection, and select_report_scope_from_evidence."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..decomposition.cancer_type_decision import CancerTypeDecision

from ._facade import evidence_attr
from ._constants import (
    _CENTROID_CORROBORATION_MARGIN,
    _CENTROID_SAME_LINEAGE_MARKER_MARGIN,
    _DEFINITIVE_SELECTORS,
    _ENTITY_CONSENSUS_COMPOSITION_AXIS,
    _ENTITY_CONSENSUS_MARKER_AXIS,
    _ENTITY_CONSENSUS_REFERENCE_AXIS,
    _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_BURDEN,
    _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_CENTROID,
    _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_FRACTION,
    _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_SUPPORT,
    _FUSED_EVIDENCE_CENTROID_WEIGHT,
    _FUSED_EVIDENCE_CONTEXT_FREE_CENTROID_SUPPORT,
    _FUSED_EVIDENCE_CONTEXT_FREE_LEARNED_PROBABILITY,
    _FUSED_EVIDENCE_EXACT_REFERENCE_WEIGHT,
    _FUSED_EVIDENCE_EXACT_STAGE_BONUS,
    _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_BASE,
    _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_MIN_COMPONENT,
    _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SIGNATURE_WEIGHT,
    _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SUPPORT_WEIGHT,
    _FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_BURDEN,
    _FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_FRACTION,
    _FUSED_EVIDENCE_LEARNED_WEIGHT,
    _FUSED_EVIDENCE_LINEAGE_PANEL_WEIGHT,
    _FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_BURDEN,
    _FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_FRACTION,
    _FUSED_EVIDENCE_MIN_SCORE,
    _FUSED_EVIDENCE_PAN_SIGNATURE_WEIGHT,
    _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT,
    _LEARNED_EXPRESSION_STRONG_PROBABILITY,
    _LINEAGE_PANEL_MIN_SCORE,
    _LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT,
    _LOCAL_REFERENCE_MIN_SUPPORT,
    _LOGGER,
    _PAN_SIGNATURE_MARKER_PROGRAM_MIN_SUPPORT,
    _SELECTED_BY_TIEBREAK_RANK,
)
from ._ontology import (
    _clean,
    _code_has_registry_ancestor,
    _is_molecular_status_expression_source,
    _learned_hierarchy_support,
    _primary_context_root_for_code,
    _registry_by_code,
    _registry_parent_chain,
    _registry_row_for_code,
    _safe_bool,
    _safe_float,
    _safe_int,
    _same_lineage_subtype_pair,
)
from ._models import (
    CancerTypeEvidence,
    _FINE_REFERENCE_SPECS,
    _hypothesis,
)
from ._context_conflicts import (
    _add_quality_gated_composition_context_features,
    _apply_nutm_adcc_surrogate_conflict,
    _candidate_support_by_code,
    _centroid_and_confidence,
    _centroid_supports_for_hypotheses,
    _dominant_primary_context_competitor,
    _fusion_input_missing_expected_driver_reason,
    _marker_coherence_unexpected_low_count,
    _marker_status_rank,
    _orthogonal_axes_that_block_report_label,
    _pan_signature_marker_program_selectable,
    _persistent_report_label_blockers,
    _rare_marker_channel_admitted,
    _top_code,
    _weak_non_crc_fused_call_conflicts_with_crc_family,
)
from ._channels import (
    _build_staged_evidence_graph,
    _hypothesis_decision_features,
    _public_evidence_sort_key,
)
from ._contrast import _add_contrast_discriminator_features
from ._panels_and_rare import (
    _add_direct_fusion_features,
    _add_lineage_panel_features,
    _add_pan_cancer_signature_marker_features,
    _add_rare_marker_features,
    add_pan_cancer_signature_ranker_evidence,
)
from ._reference_features import (
    _add_coarse_composition_reference_features,
    _add_fine_reference_features,
    _add_local_expression_reference_features,
    _add_tumor_label_refinement_features,
)
from ._learned_classifier import (
    _add_learned_expression_classifier_features,
    _add_learned_hierarchy_candidate_features,
)
from ._learned_consensus import _adjudicate_selection_with_learned_hierarchy


def _centroid_subtype_override_allowed(
    *,
    winner,
    best,
    win_rho: float,
    best_rho: float,
    sample_tpm_by_symbol: Mapping[str, float] | None,
) -> bool:
    """Gate same-lineage centroid subtype swaps with marker expectations.

    Whole-profile centroids are excellent broad-lineage corroborators, but
    within one lineage they can prefer a sibling cohort because of shared stroma,
    differentiation state, or batch effects. For those swaps, require the target
    subtype's positive/negative marker sanity check to corroborate the centroid,
    or demand a wider centroid margin.
    """

    if not _same_lineage_subtype_pair(winner.cancer_type, best.cancer_type):
        return True
    if best_rho - win_rho >= _CENTROID_SAME_LINEAGE_MARKER_MARGIN:
        return True
    if not sample_tpm_by_symbol:
        return False
    try:
        from ..tumor_type_ontology import tumor_type_sanity_check

        best_sanity = tumor_type_sanity_check(best.cancer_type, sample_tpm_by_symbol)
        win_sanity = tumor_type_sanity_check(winner.cancer_type, sample_tpm_by_symbol)
    except Exception:  # noqa: BLE001
        return False

    best_rank = _marker_status_rank(str(best_sanity.get("status") or ""))
    win_rank = _marker_status_rank(str(win_sanity.get("status") or ""))
    best_fraction = float(best_sanity.get("expected_high_detected_fraction") or 0.0)
    win_fraction = float(win_sanity.get("expected_high_detected_fraction") or 0.0)
    if best_rank < _marker_status_rank("consistent"):
        return False
    if win_rank >= _marker_status_rank("partial") and best_fraction <= win_fraction + 0.10:
        return False
    return True


def _pick_selected(
    hypotheses,
    cen=None,
    compartment_confident=False,
    sample_tpm_by_symbol: Mapping[str, float] | None = None,
):
    """Select the report label from the selectable hypotheses (replaces the centroid veto, #98/#99).

    Authority first: among the selectable hypotheses the highest ``selection_priority`` (class_rank,
    then strength, then the source tiebreak; ascending ``cancer_type`` for determinism) wins, and a
    definitive molecular call (a detected fusion) outranks everything else.

    Then the whole-profile centroid CORROBORATES: when the compartment call is confident it re-ranks
    ONLY the already-selectable hypotheses, deferring to the one it best matches if that
    out-correlates the authority winner by ``_CENTROID_CORROBORATION_MARGIN``. This tips a marker tie
    toward the cohort the whole transcriptome actually looks like (NUT carcinoma over the salivary
    ADCC look-alike; osteosarcoma over the MDM2-amplicon liposarcoma) WITHOUT proposing a type no
    selector supported — so it can never promote a tissue contaminant the markers never backed. It
    replaces the centroid veto + its snapshot / conditional-undo + cross-lineage-flip guard.
    """
    sel = [row for row in hypotheses.values() if row.can_select_report_label]
    if not sel:
        return None

    def _authority_key(row):
        return (-row.selection_priority[0], -row.selection_priority[1],
                -row.selection_priority[2], row.cancer_type)

    # Definitive molecular evidence (a detected fusion) is never overridden by expression.
    definitive = [row for row in sel if row.selected_by in _DEFINITIVE_SELECTORS]
    if definitive:
        return min(definitive, key=_authority_key)

    # A complete, unopposed phenotype whose explicit tissue-identity groups
    # passed is more specific than whole-profile morphology. Preserve it over
    # fused/centroid similarity so a basal urothelial tumor is not relabeled as
    # another squamous cancer merely because shared keratins dominate the
    # library. Direct molecular evidence still takes precedence above.
    identity_programs = [
        row
        for row in sel
        if row.selected_by == "lineage_panel"
        and row.details.get("lineage_panel_identity_program_decisive")
    ]
    if identity_programs:
        return min(identity_programs, key=_authority_key)

    winner = min(sel, key=_authority_key)
    if winner.selected_by == "fused_evidence" or winner.details.get("fused_evidence_selected"):
        return winner
    if cen is None or not compartment_confident:
        return winner

    def _rho(code):
        try:
            return float(cen.get(code, float("nan")))
        except (TypeError, ValueError):
            return float("nan")

    win_rho = _rho(winner.cancer_type)
    best, best_rho = winner, win_rho
    for row in sel:
        rho = _rho(row.cancer_type)
        if rho == rho and (best_rho != best_rho or rho > best_rho):  # rho == rho skips NaN
            best, best_rho = row, rho
    # Defer to the best-correlated hypothesis only when BOTH it and the authority winner are
    # centroid-visible and the margin is clear — otherwise keep the authority winner.
    if (
        best is not winner
        and win_rho == win_rho
        and best_rho == best_rho
        and best_rho - win_rho >= _CENTROID_CORROBORATION_MARGIN
        and _centroid_subtype_override_allowed(
            winner=winner,
            best=best,
            win_rho=win_rho,
            best_rho=best_rho,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
        )
    ):
        return best
    return winner


def _fallback_context_selected(
    hypotheses: dict[str, CancerTypeEvidence],
    analysis: Mapping[str, Any],
) -> CancerTypeEvidence | None:
    """Return a structured abstention or the best contextual RNA hypothesis.

    A fused-evidence blocker can carry a structured alternative.  Honor that
    adjudication instead of immediately reintroducing the blocked top ranker
    row as the fallback.  When the blocker names an ontology parent for
    abstention, that parent can select while the supporting child remains the
    expression-reference context.  Otherwise the returned row remains
    context-only.
    """

    top_code = _top_code(analysis)
    if not top_code:
        return None
    hypothesis = hypotheses.get(top_code)
    if hypothesis is None:
        return None
    if "pan_cancer_signature_ranker" not in hypothesis.evidence_sources:
        return None
    structured_abstention = hypothesis.details.get(
        "fused_evidence_structured_parent_abstention"
    )
    if isinstance(structured_abstention, Mapping):
        supporting_candidate = structured_abstention.get("supporting_candidate")
        supporting_code = (
            _clean(supporting_candidate.get("code"))
            if isinstance(supporting_candidate, Mapping)
            else ""
        )
        alternative = hypotheses.get(supporting_code)
        if (
            alternative is not None
            and "pan_cancer_signature_ranker" in alternative.evidence_sources
        ):
            abstention_code = _clean(structured_abstention.get("abstention_code"))
            abstention_is_parent = bool(
                abstention_code
                and abstention_code in evidence_attr("_registry_by_code", _registry_by_code)()
                and (
                    supporting_code == abstention_code
                    or _code_has_registry_ancestor(
                        supporting_code,
                        abstention_code,
                    )
                )
            )
            if abstention_is_parent:
                abstention = _hypothesis(hypotheses, abstention_code)
                abstention.add_source("entity_evidence_consensus")
                abstention.expression_reference_cancer_type = supporting_code
                abstention.reference_cancer_type = supporting_code
                abstention.related_context_code = supporting_code
                abstention.related_context_support = (
                    alternative.broad_rna_support
                )
                abstention.broad_rna_support = alternative.broad_rna_support
                abstention.broad_rna_rank = alternative.broad_rna_rank
                abstention.details["fallback_context_adjudication"] = {
                    "mode": "structured_parent_abstention",
                    "blocked_top_code": top_code,
                    "supporting_child_code": supporting_code,
                    "abstention_code": abstention_code,
                    "conflict": dict(structured_abstention),
                }
                abstention.details["entity_consensus_adjudication_mode"] = (
                    "structured_parent_abstention"
                )
                abstention.basis = (
                    f"{top_code} was vetoed by convergent {abstention_code} "
                    f"family evidence; report scope abstained to "
                    f"{abstention_code} while retaining {supporting_code} as the "
                    "expression-reference context"
                )
                abstention.consider_for_report_label(
                    selected_by="entity_evidence_consensus",
                    can_select=True,
                    blocking_reasons=(),
                    priority=(4, 1.0 + alternative.broad_rna_support),
                )
                return abstention
    # The ranker already exposes calibrated ordinal tiers.  If several sibling
    # leaves occupy the same leading tier and no selector could admit one of
    # them, record their shared parent as the unresolved differential context.
    # Do not manufacture a standalone parent hypothesis: an ordinal tie does
    # not create independent tumor-identity evidence for the parent, and the
    # synthetic row could otherwise become the baseline for later consensus.
    top_tier = hypothesis.details.get("support_rank_tier")
    parent_chain = _registry_parent_chain(top_code)
    parent_code = parent_chain[0] if parent_chain else ""
    if top_tier is not None and parent_code:
        tied_siblings = [
            row
            for row in hypotheses.values()
            if row.cancer_type != top_code
            and "pan_cancer_signature_ranker" in row.evidence_sources
            and (_registry_parent_chain(row.cancer_type) or ("",))[0]
            == parent_code
            and row.details.get("support_rank_tier") == top_tier
        ]
        parent_row = _registry_row_for_code(parent_code) or {}
        if tied_siblings and _safe_bool(
            parent_row.get("is_classification_target"),
            default=True,
        ):
            tied_codes = [top_code, *(row.cancer_type for row in tied_siblings)]
            hypothesis.details["fallback_context_adjudication"] = {
                "mode": "tied_sibling_parent_abstention",
                "abstention_code": parent_code,
                "support_rank_tier": top_tier,
                "tied_sibling_codes": tied_codes,
            }
            hypothesis.related_context_code = parent_code
            hypothesis.related_context_support = max(
                [hypothesis.broad_rna_support]
                + [row.broad_rna_support for row in tied_siblings]
            )
            hypothesis.basis = (
                f"no tumor-identity selector resolved the leading tied siblings "
                f"{', '.join(tied_codes)}; their shared parent {parent_code} "
                "is retained as differential context only"
            )
    hypothesis.report_label_candidate = True
    # This is a BLOCKED fallback context row (no label was selectable) admitted via the
    # pan-cancer signature ranker. Force the selector to the ranker rather than
    # ``or``-preserving whatever is there: a hypothesis that was initially selectable and
    # later demoted by ``_add_fused_evidence_features`` can still carry a stale selectable
    # ``selected_by`` (e.g. ``local_expression_reference``) while ``can_select_report_label``
    # is False. ``_apply_cancer_type_evidence`` treats any non-ranker ``selected_by`` as a
    # report-scope selection, so preserving the stale value would let this blocked hypothesis
    # drive the final report label.
    hypothesis.selected_by = "pan_cancer_signature_ranker"
    hypothesis.label_basis = "pan_cancer_signature_ranker"
    if hypothesis.label_status in {"", "not_considered"}:
        hypothesis.label_status = "blocked"
    if not hypothesis.blocking_reasons:
        hypothesis.blocking_reasons = (
            "pan-cancer signature-ranker evidence is candidate/context only; "
            "fused evidence must supply an independent admission path before "
            "it can select the report label",
        )
    return hypothesis


def _centroid_anchored_expression_reference_supported(
    hypothesis: CancerTypeEvidence,
    *,
    centroid_support: float,
) -> bool:
    """Return true when centroid + local markers can rescue a blocked reference.

    This is the fused-evidence replacement for the old "first-pass context must
    already be right" escape hatch. It is intentionally narrower than ordinary
    local-reference selection: the whole-profile centroid must make the
    expression reference a top match, and the local marker program must be
    present without relying on the pan-cancer signature-ranker context.
    """

    if "local_expression_reference" not in hypothesis.evidence_sources:
        return False
    if hypothesis.can_select_report_label and hypothesis.selected_by in {
        "fine_reference",
        "local_expression_reference",
    }:
        return False
    details = hypothesis.details
    if details.get("local_reference_explicit_negative_fusion"):
        return False
    expression_source = _clean(details.get("local_reference_expression_source"))
    child_expression_source = _clean(
        details.get("local_reference_child_expression_source")
    )
    if _is_molecular_status_expression_source(
        expression_source
    ) or _is_molecular_status_expression_source(child_expression_source):
        return False
    if (
        centroid_support
        < _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_CENTROID
    ):
        return False
    if (
        hypothesis.fine_reference_support
        < _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_SUPPORT
    ):
        return False
    marker_fraction = _safe_float(details.get("local_reference_marker_fraction"))
    burden_ratio = _safe_float(details.get("local_reference_marker_burden_ratio"))
    if marker_fraction < _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_FRACTION:
        return False
    if burden_ratio < _FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_BURDEN:
        return False
    marker_coherence = details.get("local_reference_marker_coherence") or {}
    if not isinstance(marker_coherence, Mapping):
        return False
    if _marker_coherence_unexpected_low_count(marker_coherence) > 0:
        return False
    status = _clean(marker_coherence.get("status")).lower()
    detected = _safe_int(marker_coherence.get("detected"), 0)
    return bool(status in {"consistent", "partial"} and detected >= 3)


def _fused_component_scores(
    hypothesis: CancerTypeEvidence,
    *,
    centroid_support: float,
) -> dict[str, float]:
    details = hypothesis.details
    features = _hypothesis_decision_features(
        hypothesis,
        centroid_support=centroid_support,
    )
    selected_by = hypothesis.selected_by if hypothesis.can_select_report_label else ""
    admissible_exact_reference = _safe_float(
        hypothesis.adjudication_axis_support(_ENTITY_CONSENSUS_REFERENCE_AXIS)
    )
    admissible_contrast = _safe_float(
        hypothesis.adjudication_axis_support(_ENTITY_CONSENSUS_MARKER_AXIS)
    )
    admissible_composition = _safe_float(
        hypothesis.adjudication_axis_support(_ENTITY_CONSENSUS_COMPOSITION_AXIS)
    )
    exact_reference_admitted = bool(
        admissible_exact_reference > 0
        and selected_by in {"fine_reference", "local_expression_reference"}
    )
    lineage_panel_admitted = selected_by == "lineage_panel"
    rare_marker_admitted = _rare_marker_channel_admitted(hypothesis)
    strong_rare_rna_surrogate = bool(
        (details.get("strong_fusion_defined_rna_surrogate") or {}).get("strong")
    )
    rare_marker_component_admitted = bool(
        rare_marker_admitted
        and (not exact_reference_admitted or strong_rare_rna_surrogate)
    )
    contrast_admitted = bool(
        admissible_contrast > 0
        and selected_by == "contrast_discriminator"
    )
    refinement_admitted = selected_by == "tumor_label_refinement"
    composition_admitted = selected_by == "coarse_composition_reference"
    lineage_panel = _safe_float(details.get("lineage_panel_score"))
    pan_signature_marker_support = _safe_float(
        features.get("pan_cancer_signature_marker_support")
    )
    pan_signature_marker_selectable = bool(
        features.get("pan_cancer_signature_marker_selectable")
    )
    signature_anchor_specificity = (
        details.get("local_reference_signature_anchor_specificity") or {}
    )
    signature_anchor_specific_fraction = _safe_float(
        signature_anchor_specificity.get("specific_fraction")
        if isinstance(signature_anchor_specificity, Mapping)
        else 0.0
    )
    signature_anchored_exact_reference = bool(
        exact_reference_admitted
        and details.get("local_reference_signature_anchored")
    )
    status_child_parent_reference = bool(
        details.get("local_reference_status_child_code")
    )
    local_marker_coherence = details.get("local_reference_marker_coherence") or {}
    marker_coherent_reference = bool(
        admissible_exact_reference > 0
        and
        "local_expression_reference" in hypothesis.evidence_sources
        and not exact_reference_admitted
        and isinstance(local_marker_coherence, Mapping)
        and _marker_coherence_unexpected_low_count(local_marker_coherence) == 0
        and str(local_marker_coherence.get("status") or "").strip().lower()
        == "consistent"
        and _safe_float(details.get("local_reference_marker_fraction"))
        >= _FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_FRACTION
        and _safe_float(details.get("local_reference_marker_burden_ratio"))
        >= _FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_BURDEN
    )
    centroid_anchored_reference = bool(
        admissible_exact_reference > 0
        and _centroid_anchored_expression_reference_supported(
            hypothesis,
            centroid_support=centroid_support,
        )
    )
    components = {
        "pan_cancer_signature_ranker": (
            _FUSED_EVIDENCE_PAN_SIGNATURE_WEIGHT * hypothesis.broad_rna_support
        ),
        "pan_cancer_signature_marker_program": (
            0.75 * pan_signature_marker_support
            if hypothesis.broad_rna_support >= _PAN_SIGNATURE_MARKER_PROGRAM_MIN_SUPPORT
            and pan_signature_marker_selectable
            else 0.0
        ),
        "centroid_spearman": _FUSED_EVIDENCE_CENTROID_WEIGHT * centroid_support,
        "learned_compartment_anchored_pan_cancer_context": (
            0.50
            + 0.30
            * min(
                1.0,
                _safe_float(features.get("learned_expression_compartment_support")),
            )
            + 0.20 * min(1.0, hypothesis.broad_rna_support)
            if features.get("learned_compartment_anchored_pan_cancer_context")
            else 0.0
        ),
        "learned_family_anchored_pan_cancer_context": (
            _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_BASE
            + _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SUPPORT_WEIGHT
            * min(
                1.0,
                _safe_float(features.get("learned_expression_family_support")),
            )
            + _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SIGNATURE_WEIGHT
            * min(1.0, hypothesis.broad_rna_support)
            if features.get("learned_family_anchored_pan_cancer_context")
            else 0.0
        ),
        "learned_expression_classifier": (
            _FUSED_EVIDENCE_LEARNED_WEIGHT * hypothesis.learned_expression_support
        ),
        "exact_expression_reference": (
            (
                0.35
                if status_child_parent_reference
                else _FUSED_EVIDENCE_EXACT_REFERENCE_WEIGHT
            )
            * admissible_exact_reference
            if exact_reference_admitted
            else 0.15 * admissible_exact_reference
        ),
        "signature_anchored_exact_reference": (
            _FUSED_EVIDENCE_EXACT_STAGE_BONUS
            + 0.35 * signature_anchor_specific_fraction
            + 0.25
            * _safe_float(details.get("local_reference_signature_anchor_support"))
            if signature_anchored_exact_reference
            else 0.0
        ),
        "marker_coherent_expression_reference": (
            0.30
            + 0.20 * min(1.0, _safe_float(details.get("local_reference_marker_fraction")))
            if marker_coherent_reference
            else 0.0
        ),
        "centroid_anchored_expression_reference": (
            0.55
            + 0.25 * min(1.0, _safe_float(details.get("local_reference_marker_fraction")))
            + 0.20 * min(1.0, _safe_float(details.get("local_reference_marker_burden_ratio")))
            if centroid_anchored_reference
            else 0.0
        ),
        "lineage_panel": (
            _FUSED_EVIDENCE_LINEAGE_PANEL_WEIGHT * lineage_panel
            if lineage_panel_admitted
            else 0.0
        ),
        "contrast_discriminator": (
            1.10 * admissible_contrast
            if contrast_admitted
            else 0.0
        ),
        "direct_fusion": 2.0 * hypothesis.direct_fusion_support,
        "rare_marker": (
            2.00 * hypothesis.rna_marker_support
            if rare_marker_component_admitted
            else 0.0
        ),
        "marker_program": (
            0.60 * max(hypothesis.family_marker_support, hypothesis.rna_marker_support)
            if refinement_admitted or rare_marker_component_admitted
            else 0.0
        ),
        "background_label": (
            1.00 * hypothesis.background_label_support if refinement_admitted else 0.0
        ),
        "coarse_composition_reference": (
            1.00 * admissible_composition
            if composition_admitted
            else 0.0
        ),
    }
    if (
        "pan_cancer_signature_subtype" in hypothesis.evidence_sources
        and hypothesis.label_status != "blocked"
    ):
        components["pan_cancer_signature_subtype"] = (
            _FUSED_EVIDENCE_EXACT_STAGE_BONUS
            + 0.25 * hypothesis.broad_rna_support
        )
    return {
        key: round(float(value), 4)
        for key, value in components.items()
        if _safe_float(value) > 0
    }


def _group_fused_evidence_components(
    components: Mapping[str, float],
) -> dict[str, float]:
    """Collapse correlated feature views into independent evidence groups.

    Flat, hierarchical, family-anchored, and compartment-anchored learned
    scores are views of one trained expression model, not four votes.
    Likewise, subtype/signature, reference, curated-marker, and composition
    variants each describe one biological evidence source. Keeping their raw
    components in the audit is useful, but summing them lets one source
    overwhelm several genuinely independent lines of evidence.
    """

    groups = {
        "learned_expression_model": (
            "learned_expression_classifier",
            "learned_compartment_anchored_pan_cancer_context",
            "learned_family_anchored_pan_cancer_context",
        ),
        "pan_cancer_signature": (
            "pan_cancer_signature_ranker",
            "pan_cancer_signature_subtype",
            "pan_cancer_signature_marker_program",
        ),
        "expression_reference": (
            "exact_expression_reference",
            "signature_anchored_exact_reference",
            "marker_coherent_expression_reference",
            "centroid_anchored_expression_reference",
        ),
        "curated_marker_program": (
            "lineage_panel",
            "contrast_discriminator",
            "rare_marker",
            "marker_program",
        ),
        "composition_context": (
            "background_label",
            "coarse_composition_reference",
        ),
    }
    grouped: dict[str, float] = {}
    grouped_keys = {key for keys in groups.values() for key in keys}
    for group, keys in groups.items():
        support = max(
            (_safe_float(components.get(key)) for key in keys),
            default=0.0,
        )
        if support > 0:
            grouped[group] = round(float(support), 4)
    for key, value in components.items():
        support = _safe_float(value)
        if key not in grouped_keys and support > 0:
            grouped[key] = round(float(support), 4)
    return grouped


def _fused_evidence_eligible(
    hypothesis: CancerTypeEvidence,
    analysis: Mapping[str, Any],
    *,
    score: float,
    centroid_support: float,
    components: Mapping[str, float],
) -> tuple[bool, list[str]]:
    if hypothesis.direct_fusion_support > 0:
        return True, []
    blockers: list[str] = []
    features = _hypothesis_decision_features(
        hypothesis,
        centroid_support=centroid_support,
    )
    learned = hypothesis.learned_expression_support
    learned_hierarchy = _learned_hierarchy_support(hypothesis.details)
    lineage_panel = _safe_float(hypothesis.details.get("lineage_panel_score"))
    admissible_exact_reference = _safe_float(
        hypothesis.adjudication_axis_support(_ENTITY_CONSENSUS_REFERENCE_AXIS)
    )
    admissible_contrast = _safe_float(
        hypothesis.adjudication_axis_support(_ENTITY_CONSENSUS_MARKER_AXIS)
    )
    raw_selected_by = _clean(hypothesis.selected_by)
    selected_by = raw_selected_by if hypothesis.can_select_report_label else ""
    learned_admitted = selected_by == "learned_expression_classifier"
    exact_reference_admitted = bool(
        admissible_exact_reference > 0
        and selected_by
        in {
            "fine_reference",
            "local_expression_reference",
        }
    )
    signature_anchor_specificity = (
        hypothesis.details.get("local_reference_signature_anchor_specificity") or {}
    )
    signature_anchor_specific_fraction = _safe_float(
        signature_anchor_specificity.get("specific_fraction")
        if isinstance(signature_anchor_specificity, Mapping)
        else 0.0
    )
    signature_anchored_exact_reference = bool(
        exact_reference_admitted
        and hypothesis.details.get("local_reference_signature_anchored")
        and signature_anchor_specific_fraction >= 0.75
    )
    learned_hierarchy_available = bool(
        hypothesis.details.get("learned_expression_hierarchy_votes")
    )
    learned_neighborhood_support_for_candidate = max(
        _safe_float(features.get("learned_expression_compartment_support")),
        _safe_float(features.get("learned_expression_family_support")),
        _safe_float(features.get("learned_expression_entity_support")),
    )
    signature_anchor_learned_contraindicated = bool(
        signature_anchored_exact_reference
        and learned_hierarchy_available
        and _safe_float(features.get("learned_expression_flat_lineage_support")) < 0.30
        and learned_neighborhood_support_for_candidate < 0.20
    )
    refinement_learned_contraindicated = bool(
        raw_selected_by == "tumor_label_refinement"
        and learned_hierarchy_available
        and _safe_float(features.get("learned_expression_flat_lineage_support")) < 0.30
        and learned_neighborhood_support_for_candidate < 0.20
        and _safe_int(
            features.get("pan_cancer_signature_marker_unexpected_low_count"),
            0,
        )
        > 0
    )
    signature_anchor_can_escape_expected_low = bool(
        signature_anchored_exact_reference
        and not signature_anchor_learned_contraindicated
    )
    strong_learned_entity_call = bool(features.get("learned_strong_entity_call"))
    strong_independent_learned_call = bool(
        strong_learned_entity_call
        or (
            learned_admitted
            and learned >= _LEARNED_EXPRESSION_STRONG_PROBABILITY
            and (
                learned_hierarchy >= _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT
                or centroid_support >= 0.85
            )
        )
    )
    rare_marker_admitted = _rare_marker_channel_admitted(hypothesis)
    crc_family_conflict = _weak_non_crc_fused_call_conflicts_with_crc_family(
        hypothesis,
        features,
    )
    if (
        crc_family_conflict
        and not strong_independent_learned_call
        and not exact_reference_admitted
        and selected_by
        not in {
            "lineage_panel",
            "rare_marker",
            "contrast_discriminator",
            "tumor_label_refinement",
            "coarse_composition_reference",
        }
    ):
        supporting_candidate = (
            crc_family_conflict.get("supporting_candidate") or {}
        )
        blockers.append(
            "weak non-CRC epithelial fused evidence is competing with close "
            f"CRC-family RNA support ({supporting_candidate.get('code', 'CRC')} "
            f"rank {supporting_candidate.get('rank', '?')}, "
            f"{_safe_float(supporting_candidate.get('support_fraction_of_top')):.2f}x top; "
            f"family support {_safe_float(supporting_candidate.get('family_support')):.2f}); "
            "require stronger learned, exact-reference, marker, lineage-panel, "
            "fusion, or contrast support before selecting the non-CRC label"
        )
        hypothesis.details["fused_evidence_structured_parent_abstention"] = (
            crc_family_conflict
        )
    orthogonal_blocking_axes = _orthogonal_axes_that_block_report_label(
        hypothesis.cancer_type
    )
    if orthogonal_blocking_axes and not (
        hypothesis.direct_fusion_support > 0 or rare_marker_admitted
    ):
        axes = ", ".join(
            sorted({_clean(axis.get("axis")) for axis in orthogonal_blocking_axes})
        )
        blockers.append(
            f"{hypothesis.cancer_type} encodes orthogonal molecular/status "
            f"state ({axes}); keep it as an annotation on the parent diagnosis "
            "unless definitive molecular evidence makes the state itself the label"
        )
        hypothesis.details["fused_evidence_orthogonal_status_axes"] = (
            orthogonal_blocking_axes
        )
    if hypothesis.details.get("local_reference_explicit_negative_fusion"):
        details = (
            hypothesis.details.get("local_reference_explicit_negative_fusion_details")
            or {}
        )
        blockers.append(
            _fusion_input_missing_expected_driver_reason(details)
            if isinstance(details, Mapping)
            else "fusion-driven expression reference conflicts with supplied fusion evidence"
        )
    if (
        hypothesis.details.get("local_reference_unexpected_low_lineage_conflict")
        and not strong_independent_learned_call
        and not signature_anchor_can_escape_expected_low
    ):
        conflict = (
            hypothesis.details.get(
                "local_reference_unexpected_low_lineage_conflict_details"
            )
            or {}
        )
        if isinstance(conflict, Mapping):
            genes = ", ".join(conflict.get("unexpected_low_genes") or [])
            blockers.append(
                "local expression reference has expected-low marker conflict"
                f"{f' ({genes})' if genes else ''} supporting close "
                f"{conflict.get('conflicting_lineage', 'alternate-lineage')} "
                f"candidate {conflict.get('close_candidate', '')}"
            )
        else:
            blockers.append(
                "local expression reference has expected-low marker conflict"
            )
        if signature_anchor_learned_contraindicated:
            blockers.append(
                "signature-anchored expression reference is contradicted by the "
                "learned expression neighborhood for this lineage"
            )
    if refinement_learned_contraindicated:
        blockers.append(
            "tumor-label refinement is contradicted by the learned expression "
            "neighborhood and expected-low marker conflicts for this lineage"
        )
    if score < _FUSED_EVIDENCE_MIN_SCORE:
        blockers.append(
            f"integrated evidence score {score:.2f} is below "
            f"{_FUSED_EVIDENCE_MIN_SCORE:.2f}"
        )
    refinement_admitted = selected_by == "tumor_label_refinement"
    lineage_panel_admitted = selected_by == "lineage_panel"
    contrast_admitted = selected_by == "contrast_discriminator"
    composition_admitted = selected_by == "coarse_composition_reference"
    centroid_anchored_expression_reference = bool(
        _safe_float(components.get("centroid_anchored_expression_reference")) > 0
    )
    learned_compartment_anchored_context = bool(
        _safe_float(
            components.get("learned_compartment_anchored_pan_cancer_context")
        )
        >= 0.75
    )
    learned_family_anchored_context = bool(
        _safe_float(
            components.get("learned_family_anchored_pan_cancer_context")
        )
        >= _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_MIN_COMPONENT
    )
    pan_signature_marker_program = bool(
        features.get("pan_cancer_signature_marker_selectable")
        and _safe_float(components.get("pan_cancer_signature_marker_program"))
        >= _PAN_SIGNATURE_MARKER_PROGRAM_MIN_SUPPORT
    )
    pan_marker_coherence = (
        hypothesis.details.get("pan_cancer_signature_marker_coherence") or {}
    )
    pan_signature_identity_specific = bool(
        pan_signature_marker_program
        and isinstance(pan_marker_coherence, Mapping)
        and _clean(pan_marker_coherence.get("code"))
        == hypothesis.cancer_type
        and _pan_signature_marker_program_selectable(pan_marker_coherence)
    )
    primary_context_conflict = _dominant_primary_context_competitor(
        hypothesis,
        analysis,
    )
    learned_component = _safe_float(components.get("learned_expression_classifier"))
    context_free_learned_triplet = bool(
        learned >= _FUSED_EVIDENCE_CONTEXT_FREE_LEARNED_PROBABILITY
        and learned_hierarchy >= _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT
        and centroid_support >= _FUSED_EVIDENCE_CONTEXT_FREE_CENTROID_SUPPORT
    )
    weak_reference_for_learned = bool(
        learned_component > 0
        and "local_expression_reference" in hypothesis.evidence_sources
        and not exact_reference_admitted
        and not context_free_learned_triplet
        and not strong_learned_entity_call
        and (
            _safe_float(hypothesis.details.get("local_reference_marker_fraction"))
            < _FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_FRACTION
            or _safe_float(hypothesis.details.get("local_reference_marker_burden_ratio"))
            < _FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_BURDEN
        )
    )
    if weak_reference_for_learned:
        blockers.append(
            "learned fused support is paired only with a weak or blocked "
            "local expression reference; require coherent marker fraction and "
            "burden before overriding the pan-cancer signature context"
        )
    identity_specific_override = bool(
        exact_reference_admitted
        or lineage_panel_admitted
        or rare_marker_admitted
        or contrast_admitted
        or refinement_admitted
        or signature_anchor_can_escape_expected_low
        or centroid_anchored_expression_reference
        or pan_signature_identity_specific
    )
    broad_top_code = _top_code(analysis)
    unsupported_cross_context_fusion = bool(
        broad_top_code
        and broad_top_code != hypothesis.cancer_type
        and _primary_context_root_for_code(broad_top_code)
        != _primary_context_root_for_code(hypothesis.cancer_type)
        and not strong_independent_learned_call
        and not identity_specific_override
        and (
            not hypothesis.can_select_report_label
            or selected_by == "learned_expression_classifier"
        )
    )
    if unsupported_cross_context_fusion:
        blockers.append(
            "fused evidence cannot create a cross-context entity from broad "
            "signature, centroid, family, or compartment similarity alone; "
            "require an admitted entity selector, a strong learned entity, "
            "an entity-specific marker program, or an expression reference"
        )
        hypothesis.details[
            "fused_evidence_unsupported_cross_context_fusion"
        ] = dict(
            primary_context_conflict
            or {
                "code": broad_top_code,
                "context": _primary_context_root_for_code(broad_top_code),
                "candidate_code": hypothesis.cancer_type,
                "candidate_context": _primary_context_root_for_code(
                    hypothesis.cancer_type
                ),
            }
        )
    primary_context_override = bool(
        strong_independent_learned_call
        or exact_reference_admitted
        or lineage_panel_admitted
        or rare_marker_admitted
        or contrast_admitted
        or refinement_admitted
        or composition_admitted
        or signature_anchor_can_escape_expected_low
        or centroid_anchored_expression_reference
        or learned_family_anchored_context
        or pan_signature_identity_specific
        or hypothesis.direct_fusion_support > 0
    )
    if primary_context_conflict and not primary_context_override:
        blockers.append(
            "integrated evidence conflicts with a stronger pan-cancer "
            "primary-context ranker hypothesis "
            f"({primary_context_conflict['code']} -> "
            f"{primary_context_conflict['context']}, rank "
            f"{primary_context_conflict['rank']}, "
            f"{_safe_float(primary_context_conflict['support_fraction_of_top']):.2f}x top); "
            "require admitted exact/reference, marker, lineage-panel, fusion, "
            "contrast, composition/refinement, or strong learned evidence before "
            f"selecting {hypothesis.cancer_type}"
        )
        hypothesis.details["fused_evidence_primary_context_conflict"] = (
            primary_context_conflict
        )
    has_admission_path = bool(
        (
            learned >= _LEARNED_EXPRESSION_STRONG_PROBABILITY
            and (
                learned_admitted
                or centroid_support >= 0.45
                or signature_anchored_exact_reference
                or exact_reference_admitted
                or context_free_learned_triplet
                or strong_learned_entity_call
            )
            and (
                learned_hierarchy >= _LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT
                or centroid_support >= 0.45
                or hypothesis.broad_rna_support >= 0.45
                or admissible_exact_reference >= 0.45
            )
        )
        or (
            centroid_support >= 0.95
            and (
                learned >= 0.20
                or exact_reference_admitted
                or lineage_panel_admitted
                or rare_marker_admitted
                or contrast_admitted
                or refinement_admitted
                or composition_admitted
                or signature_anchored_exact_reference
                or hypothesis.direct_fusion_support > 0
            )
            and (
                learned >= 0.20
                or admissible_exact_reference >= 0.15
                or lineage_panel >= _LINEAGE_PANEL_MIN_SCORE
                or hypothesis.rna_marker_support >= 0.20
                or admissible_contrast >= 0.20
                or hypothesis.coarse_composition_support >= 0.20
            )
        )
        or (
            admissible_exact_reference >= _LOCAL_REFERENCE_MIN_SUPPORT
            and hypothesis.can_select_report_label
            and hypothesis.selected_by in {"fine_reference", "local_expression_reference"}
            and (
                hypothesis.related_context_support >= _LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT
                or centroid_support >= 0.45
                or learned >= _LEARNED_EXPRESSION_STRONG_PROBABILITY
                or signature_anchored_exact_reference
            )
        )
        or centroid_anchored_expression_reference
        or learned_compartment_anchored_context
        or learned_family_anchored_context
        or pan_signature_marker_program
        or composition_admitted
        or contrast_admitted
        or (
            lineage_panel >= _LINEAGE_PANEL_MIN_SCORE
            and hypothesis.can_select_report_label
            and hypothesis.selected_by == "lineage_panel"
        )
        or refinement_admitted
        or rare_marker_admitted
    )
    if not has_admission_path:
        blockers.append(
            "integrated evidence lacks a non-ranker admission path: no strong "
            "learned/hierarchical context, centroid-backed exact reference, "
            "centroid-anchored expression reference, learned-compartment "
            "or learned-family anchored pan-cancer context, ranker marker program, "
            "lineage panel, rare marker, contrast discriminator, or "
            "another candidate-specific tumor-identity selector"
        )
    return not blockers, blockers


def _add_fused_evidence_features(
    hypotheses: dict[str, CancerTypeEvidence],
    analysis: Mapping[str, Any],
    *,
    sample_tpm_by_symbol: Mapping[str, float] | None = None,
    cen=None,
    centroid_confident: bool = False,
) -> None:
    if not hypotheses:
        return
    centroid_supports = evidence_attr("_centroid_supports_for_hypotheses", _centroid_supports_for_hypotheses)(
        hypotheses,
        cen if centroid_confident else None,
    )
    scored: list[tuple[float, str, CancerTypeEvidence, list[str]]] = []
    for code, hypothesis in hypotheses.items():
        hypothesis.details["fused_evidence_preselector"] = (
            hypothesis.selected_by if hypothesis.can_select_report_label else ""
        )
        centroid_support = _safe_float(centroid_supports.get(code))
        components = _fused_component_scores(
            hypothesis,
            centroid_support=centroid_support,
        )
        grouped_components = _group_fused_evidence_components(components)
        score = round(float(sum(grouped_components.values())), 4)
        can_select, blockers = _fused_evidence_eligible(
            hypothesis,
            analysis,
            score=score,
            centroid_support=centroid_support,
            components=components,
        )
        hypothesis.details["fused_evidence_score"] = score
        hypothesis.details["fused_evidence_components"] = dict(components)
        hypothesis.details["fused_evidence_grouped_components"] = dict(
            grouped_components
        )
        hypothesis.details["fused_evidence_centroid_support"] = round(
            float(centroid_support),
            4,
        )
        hypothesis.details["fused_evidence_can_select"] = bool(can_select)
        if blockers:
            hypothesis.details["fused_evidence_blockers"] = list(blockers)
        hard_blockers = _persistent_report_label_blockers(hypothesis)
        if hard_blockers:
            blockers = list(
                dict.fromkeys((*blockers, *hard_blockers))
            )
            can_select = False
            hypothesis.details["fused_evidence_can_select"] = False
            hypothesis.details["fused_evidence_blockers"] = list(blockers)
        if hypothesis.can_select_report_label and hard_blockers:
            hypothesis.can_select_report_label = False
            hypothesis.label_status = "blocked"
            hypothesis.label_basis = hypothesis.selected_by
            hypothesis.blocking_reasons = tuple(
                dict.fromkeys((*hypothesis.blocking_reasons, *hard_blockers))
            )
            hypothesis.selection_priority = (0, 0.0, 0)
        if (
            hypothesis.can_select_report_label
            and hypothesis.selected_by
            in {"fine_reference", "local_expression_reference"}
            and any(
                "signature-anchored expression reference is contradicted"
                in reason
                for reason in blockers
            )
        ):
            hypothesis.can_select_report_label = False
            hypothesis.label_status = "blocked"
            hypothesis.label_basis = hypothesis.selected_by
            hypothesis.blocking_reasons = tuple(blockers)
            hypothesis.selection_priority = (0, 0.0, 0)
        if (
            hypothesis.can_select_report_label
            and hypothesis.selected_by == "tumor_label_refinement"
            and any(
                "tumor-label refinement is contradicted"
                in reason
                for reason in blockers
            )
        ):
            hypothesis.can_select_report_label = False
            hypothesis.label_status = "blocked"
            hypothesis.label_basis = hypothesis.selected_by
            hypothesis.blocking_reasons = tuple(blockers)
            hypothesis.selection_priority = (0, 0.0, 0)
        if (
            hypothesis.can_select_report_label
            and hypothesis.selected_by == "learned_expression_classifier"
            and blockers
        ):
            # A learned-classifier self-admission is a weak, subordinate channel, and every fused
            # blocker that can survive to here for it is a genuine withhold-directive: the
            # strong-learned escape hatches (strong_independent_learned_call → primary_context_override
            # and has_admission_path) suppress the primary-context / CRC-family / admission-path
            # blockers BEFORE they are appended, so a surviving blocker means the learned call is weak
            # AND conflicts with a dominant pan-cancer context. Enforce it — otherwise _pick_selected
            # would still choose the label the fused layer just said "must not be selected" (e.g. a
            # weak STAD learned call self-selecting over a dominant READ/CRC primary context).
            hypothesis.can_select_report_label = False
            hypothesis.label_status = "blocked"
            hypothesis.label_basis = hypothesis.selected_by
            hypothesis.blocking_reasons = tuple(blockers)
            hypothesis.selection_priority = (0, 0.0, 0)
        scored.append((score, code, hypothesis, blockers))
    if not scored:
        return

    scored.sort(key=lambda item: (-item[0], item[1]))
    for rank, (_score, _code, hypothesis, _blockers) in enumerate(scored, start=1):
        hypothesis.details["fused_evidence_rank"] = rank
    eligible = [
        (score, code, hypothesis, blockers)
        for score, code, hypothesis, blockers in scored
        if not blockers
    ]
    if not eligible:
        return
    best_score, _best_code, best, best_blockers = eligible[0]
    runner_score = eligible[1][0] if len(eligible) > 1 else 0.0
    best.details["fused_evidence_margin"] = round(float(best_score - runner_score), 4)
    best.details["fused_evidence_selected"] = True
    best.basis = best.basis or "integrated RNA evidence consensus"
    if best.can_select_report_label and best.selected_by:
        best.selection_priority = max(
            best.selection_priority,
            (
                3,
                best_score,
                _SELECTED_BY_TIEBREAK_RANK.get(best.selected_by, 0),
            ),
        )
        best.details["fused_evidence_preserved_selector"] = best.selected_by
    else:
        best.consider_for_report_label(
            selected_by="fused_evidence",
            can_select=True,
            blocking_reasons=(),
            priority=(3, best_score),
        )


def select_report_scope_from_evidence(
    df_expr,
    analysis: Mapping[str, Any],
    *,
    rare_marker_hypotheses: Sequence[Mapping[str, Any]] | None = None,
    fusion_scope_inference: Mapping[str, Any] | None = None,
    cancer_type_decision: CancerTypeDecision | None = None,
) -> dict[str, Any]:
    """Build cancer-type hypotheses and return the selected report label."""
    if cancer_type_decision is None:
        cancer_type_decision = CancerTypeDecision(
            status="not_evaluable",
            current_code=_top_code(analysis),
        )
    elif not isinstance(cancer_type_decision, CancerTypeDecision):
        raise TypeError("cancer_type_decision must be a CancerTypeDecision")
    try:
        from ..common import build_sample_tpm_by_gene_id, build_sample_tpm_by_symbol
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "trufflepig.common is unavailable; sample TPM lookup will be empty",
            exc_info=True,
        )
        sample_tpm_by_symbol: Mapping[str, float] = {}
        sample_tpm_by_gene_id: Mapping[str, float] = {}
    else:
        try:
            sample_tpm_by_symbol = build_sample_tpm_by_symbol(df_expr)
        except (KeyError, ValueError, TypeError):
            evidence_attr("_LOGGER", _LOGGER).warning(
                "build_sample_tpm_by_symbol failed; sample TPM lookup will be empty",
                exc_info=True,
            )
            sample_tpm_by_symbol = {}
        try:
            sample_tpm_by_gene_id = build_sample_tpm_by_gene_id(df_expr)
        except (KeyError, ValueError, TypeError):
            evidence_attr("_LOGGER", _LOGGER).warning(
                "build_sample_tpm_by_gene_id failed; ID lookup will be empty",
                exc_info=True,
            )
            sample_tpm_by_gene_id = {}

    hypotheses: dict[str, CancerTypeEvidence] = {}
    add_pan_cancer_signature_ranker_evidence(hypotheses, analysis)
    evidence_attr("_add_pan_cancer_signature_marker_features", _add_pan_cancer_signature_marker_features)(hypotheses, sample_tpm_by_symbol)
    evidence_attr("_add_learned_expression_classifier_features", _add_learned_expression_classifier_features)(
        hypotheses,
        sample_tpm_by_symbol,
        analysis,
    )
    evidence_attr("_add_coarse_composition_reference_features", _add_coarse_composition_reference_features)(
        hypotheses,
        sample_tpm_by_symbol,
        analysis,
    )
    _add_quality_gated_composition_context_features(hypotheses, analysis)
    _add_tumor_label_refinement_features(hypotheses, analysis)
    _add_direct_fusion_features(hypotheses, fusion_scope_inference or {}, analysis)
    for spec in evidence_attr("_FINE_REFERENCE_SPECS", _FINE_REFERENCE_SPECS):
        _add_fine_reference_features(
            hypotheses,
            spec,
            sample_tpm_by_symbol,
            analysis,
        )
    evidence_attr("_add_local_expression_reference_features", _add_local_expression_reference_features)(
        hypotheses,
        sample_tpm_by_symbol,
        sample_tpm_by_gene_id,
        analysis,
    )
    lineage_panel_evidence = evidence_attr("_add_lineage_panel_features", _add_lineage_panel_features)(
        hypotheses,
        sample_tpm_by_symbol,
        analysis,
        sample_tpm_by_gene_id=sample_tpm_by_gene_id,
    )
    evidence_attr("_add_contrast_discriminator_features", _add_contrast_discriminator_features)(
        hypotheses,
        sample_tpm_by_symbol,
        analysis,
    )
    for finding in rare_marker_hypotheses or []:
        _add_rare_marker_features(
            hypotheses,
            finding,
            analysis,
            sample_tpm_by_symbol,
        )

    evidence_attr("_add_learned_hierarchy_candidate_features", _add_learned_hierarchy_candidate_features)(
        hypotheses,
        sample_tpm_by_symbol,
    )
    _apply_nutm_adcc_surrogate_conflict(hypotheses)

    # One whole-profile centroid pass.  Correlations become selection evidence
    # only when the associated compartment call is confident; otherwise they
    # remain characterization data and cannot be normalized into a vote.
    _cen, _cen_confident = evidence_attr("_centroid_and_confidence", _centroid_and_confidence)(sample_tpm_by_symbol)
    evidence_attr("_add_fused_evidence_features", _add_fused_evidence_features)(
        hypotheses,
        analysis,
        sample_tpm_by_symbol=sample_tpm_by_symbol,
        cen=_cen,
        centroid_confident=_cen_confident,
    )

    selected = _pick_selected(
        hypotheses,
        cen=_cen,
        compartment_confident=_cen_confident,
        sample_tpm_by_symbol=sample_tpm_by_symbol,
    )
    if selected is None:
        selected = _fallback_context_selected(hypotheses, analysis)
    selected = _adjudicate_selection_with_learned_hierarchy(
        hypotheses,
        selected,
        sample_tpm_by_symbol=sample_tpm_by_symbol,
        cen=_cen,
        centroid_confident=_cen_confident,
        cancer_type_decision=cancer_type_decision,
    )
    # The fallback context and hierarchy can create rows after fused scoring.
    # Apply persistent identity constraints at the public selection boundary,
    # including the legacy context-only fallback. Keep raw scores for audit.
    from ..cancer_type_policy import (
        SARCOMA_IDENTITY_REASON,
        requires_independent_sarcoma_identity,
    )

    for row in hypotheses.values():
        if requires_independent_sarcoma_identity(row.cancer_type) and row.direct_fusion_support <= 0:
            row.can_select_report_label = False
            row.selection_offers.clear()
            row.label_status = "blocked"
            row.blocking_reasons = tuple(dict.fromkeys((*row.blocking_reasons, SARCOMA_IDENTITY_REASON)))
            row.details["independent_sarcoma_identity_required"] = True
            if selected is row:
                selected = None
    rows = list(hypotheses.values())

    primary_context = _top_code(analysis)
    primary_context_support = _candidate_support_by_code(analysis).get(
        primary_context,
        0.0,
    )

    return {
        "selected": selected.public_dict() if selected is not None else None,
        "evidence": [
            row.public_dict()
            for row in sorted(rows, key=_public_evidence_sort_key)
        ],
        "staged_evidence_graph": _build_staged_evidence_graph(
            rows,
            selected,
            analysis,
        ),
        "primary_expression_context": {
            "cancer_type": primary_context,
            "support": round(float(primary_context_support), 4),
        }
        if primary_context
        else None,
        # Back-compat alias for older report code/tests.
        "top_reference_cancer_type": primary_context,
        # Wiring point #2 (lineage_panels.py contract): expose the
        # panel verdict so analysis-parameters.json and report
        # rendering can surface it without re-running the evaluator.
        "lineage_panel_evidence": lineage_panel_evidence,
        "cancer_type_decision": cancer_type_decision.to_dict(),
    }
