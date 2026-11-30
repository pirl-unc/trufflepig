"""Local, fine, coarse-composition, and tumor-label expression reference features."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ._facade import evidence_attr
from ._constants import (
    _ADCC_PROMOTING_MIN_MYB_TPM,
    _COARSE_REFERENCE_MIN_MARGIN,
    _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT,
    _COARSE_REFERENCE_MIN_RHO,
    _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS,
    _CRC_REGISTRY_ROOT,
    _ENTITY_CONSENSUS_COMPOSITION_AXIS,
    _ENTITY_CONSENSUS_REFERENCE_AXIS,
    _FUSION_DRIVEN_REFERENCE_STATES,
    _LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR,
    _LOCAL_REFERENCE_CONTEXT_FOCUS_PRIORITY_BONUS,
    _LOCAL_REFERENCE_DECONVOLVED_PRIORITY_BONUS,
    _LOCAL_REFERENCE_MIN_BURDEN_RATIO,
    _LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT,
    _LOCAL_REFERENCE_MIN_MARKER_FRACTION,
    _LOCAL_REFERENCE_MIN_MARKER_FRACTION_BY_CODE,
    _LOCAL_REFERENCE_MIN_SUPPORT,
    _LOCAL_REFERENCE_NEAR_TOP_CONTEXT_MIN_SUPPORT,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_GENERIC_PRIMARY_TISSUES,
    _LOCAL_REFERENCE_STATUS_PARENT_PRIORITY_PENALTY,
    _RHABDOID_CODES,
    _RHABDOID_SMARCB1_MAX_TPM_BY_CODE,
    _SELECTED_BY_TIEBREAK_RANK,
    _TUMOR_LABEL_MIN_FAMILY_SUPPORT,
    _TUMOR_LABEL_MIN_SIGNATURE_RATIO,
    _TUMOR_LABEL_MIN_SUPPORT,
)
from ._ontology import (
    _broad_lineage_for_code,
    _clean,
    _code_has_registry_ancestor,
    _code_lineage_token,
    _is_molecular_status_expression_source,
    _primary_tissue_for_code,
    _primary_tissue_key_for_code,
    _registry_by_code,
    _registry_family_for_code,
    _safe_float,
    _safe_int,
)
from ._models import (
    CancerTypeEvidence,
    FineReferenceSpec,
    _SPECIAL_FINE_REFERENCE_CODES,
    _hypothesis,
)
from ._context_conflicts import (
    _adcc_breast_program_conflict,
    _background_top_compartment_conflict,
    _broad_coarse_consensus_context,
    _candidate_rows,
    _coarse_reference_support_by_code,
    _context_support_by_code,
    _crc_family_locked_against_non_crc_composition,
    _family_marker_support,
    _fusion_defined_context_conflict_reason,
    _fusion_input_missing_expected_driver,
    _fusion_input_missing_expected_driver_reason,
    _hepb_adult_liver_context_conflict,
    _is_background_like_candidate,
    _local_reference_background_compartment_conflict,
    _local_reference_cross_lineage_conflict,
    _local_reference_unexpected_low_lineage_conflict,
    _marker_coherence,
    _marker_coherence_selection_grade,
    _marker_coherence_strong,
    _marker_coherence_unexpected_low_count,
    _marker_coherence_unexpected_low_lineages,
    _primary_context_codes,
    _resolved_coarse_reference,
    _same_tissue_close_coarse_codes,
    _strong_conflicting_coarse_reference,
    _structural_mesenchymal_tissue_only_ambiguity,
    _tissue_composition_signal_value,
    _top_code,
    _top_label_can_yield_to_crc_family,
    _unconfirmed_fusion_defined_context_conflict,
)
from ._reference_panels import (
    _burden_ratio,
    _is_high_confidence_local_reference,
    _local_expression_reference_panels,
    _local_reference_anchor_specificity,
    _local_reference_context_focus,
    _local_reference_family_specificity_bonus,
    _local_reference_first_pass_context_blocker,
    _local_reference_marker_support,
    _local_reference_signature_anchor_context_blocked,
    _local_reference_signature_anchor_support,
    _marker_fraction_against_reference,
    _matched_local_reference_context,
    _near_top_context_is_supported,
    _reference_medians,
    _threshold_blocking_reasons,
)


def _add_coarse_composition_reference_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
    analysis: Mapping[str, Any],
) -> None:
    """Promote a strong independent cancer-reference composition match.

    This selector is intentionally data-derived: it uses the pan-reference
    tissue-composition screen plus tumor-up-vs-matched-normal hits for that
    top cohort. It is only allowed to change the report label when the
    first-pass RNA candidate is ambiguous or marker-incoherent, so a clean
    broad classifier call is not displaced by generic tissue background.
    """
    signal = analysis.get("healthy_vs_tumor")
    if signal is None:
        return
    resolved = _resolved_coarse_reference(analysis)
    if not resolved:
        return
    top_code = _clean(resolved.get("code"))
    top_rho = _safe_float(resolved.get("rho"))
    if top_rho < _COARSE_REFERENCE_MIN_RHO:
        return
    if top_code not in evidence_attr("_registry_by_code", _registry_by_code)():
        return

    cancer_hint = _clean(
        _tissue_composition_signal_value(signal, "cancer_hint", "")
    ).lower()
    if cancer_hint not in {"tumor-consistent", "possibly-tumor"}:
        return

    second_rho = _safe_float(resolved.get("second_rho"))
    margin = _safe_float(resolved.get("margin"))
    type_specific_cohort = _clean(
        str(
            _tissue_composition_signal_value(signal, "type_specific_cohort", "")
            or ""
        ).removesuffix("_TPM")
    )
    type_specific_hits = list(
        _tissue_composition_signal_value(signal, "type_specific_hits", []) or []
    )
    type_specific_count = (
        len(type_specific_hits) if type_specific_cohort == top_code else 0
    )
    primary_tissue_score = _safe_float(resolved.get("primary_tissue_score"))
    same_tissue_close_codes = _same_tissue_close_coarse_codes(resolved)
    tissue_only_same_tissue_ambiguity = bool(
        margin < _COARSE_REFERENCE_MIN_MARGIN
        and type_specific_count < _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS
        and primary_tissue_score >= _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT
        and same_tissue_close_codes
    )
    structural_tissue_only_ambiguity = (
        _structural_mesenchymal_tissue_only_ambiguity(
            top_code=top_code,
            resolved=resolved,
            margin=margin,
            type_specific_count=type_specific_count,
            primary_tissue_score=primary_tissue_score,
        )
    )

    fit_quality = analysis.get("fit_quality") or {}
    fit_label = ""
    if isinstance(fit_quality, Mapping):
        fit_label = _clean(fit_quality.get("label")).lower()
    broad_uncertain = fit_label in {"weak", "ambiguous"}
    broad_top_code = _top_code(analysis)
    broad_top_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(
        broad_top_code,
        sample_tpm_by_symbol,
    )
    broad_marker_incoherent = bool(
        broad_top_marker_coherence
        and not _marker_coherence_selection_grade(broad_top_marker_coherence)
    )
    same_as_broad_top = bool(broad_top_code and broad_top_code == top_code)
    close_codes = list(resolved.get("close_codes") or [])
    broad_top_is_close_coarse_match = bool(
        broad_top_code
        and broad_top_code != top_code
        and broad_top_code in close_codes
    )
    broad_and_composition_share_entity_context = bool(
        broad_top_code
        and broad_top_code != top_code
        and _registry_family_for_code(broad_top_code)
        and _primary_tissue_key_for_code(broad_top_code)
        and _registry_family_for_code(broad_top_code)
        == _registry_family_for_code(top_code)
        and _primary_tissue_key_for_code(broad_top_code)
        == _primary_tissue_key_for_code(top_code)
    )
    has_specificity = (
        margin >= _COARSE_REFERENCE_MIN_MARGIN
        or type_specific_count >= _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS
        or primary_tissue_score >= _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT
        or bool(resolved.get("tissue_tiebreak_applied"))
    )

    blockers: list[str] = []
    if not same_as_broad_top and not (broad_uncertain or broad_marker_incoherent):
        blockers.append(
            f"first-pass top-1 ({broad_top_code or 'unknown'}) is not ambiguous "
            "or marker-incoherent, so composition remains contextual"
        )
    if not has_specificity:
        blockers.append(
            "top cancer-reference composition lacks separation or type-specific "
            "tumor-up evidence"
        )
    if tissue_only_same_tissue_ambiguity:
        blockers.append(
            "primary-tissue composition supports "
            f"{resolved.get('primary_tissue') or 'the selected tissue'}, but "
            f"does not distinguish {top_code} from same-tissue close cohort(s) "
            f"{', '.join(same_tissue_close_codes)}; exact report-label "
            "selection requires cancer-reference separation, type-specific "
            "tumor-up evidence, or an exact-reference selector"
        )
    if broad_and_composition_share_entity_context:
        blockers.append(
            "composition supports the same tissue and cancer family as the "
            f"resolved first-pass entity {broad_top_code}, so it cannot by "
            f"itself distinguish sibling entity {top_code}; preserve the "
            "resolved entity unless an entity-specific marker, exact "
            "reference, or learned consensus supports the change"
        )
    if structural_tissue_only_ambiguity:
        blockers.append(
            "primary normal-tissue composition supports structural "
            f"{resolved.get('primary_tissue') or 'mesenchymal'} context, but "
            f"does not distinguish {top_code} tumor from host/background "
            "mesenchymal signal; sarcoma selection requires cancer-reference "
            "separation, type-specific tumor-up hits, an exact reference, "
            "marker panel, fusion, or learned family/entity support"
        )
    if (
        broad_top_is_close_coarse_match
        and margin < _COARSE_REFERENCE_MIN_MARGIN
        and primary_tissue_score < _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT
        and not bool(resolved.get("tissue_tiebreak_applied"))
    ):
        blockers.append(
            "top cancer-reference composition is tied with the first-pass RNA "
            f"winner ({broad_top_code}); type-specific tumor-up evidence alone "
            "does not override the broad RNA call"
        )
    crc_family_lock = _crc_family_locked_against_non_crc_composition(
        broad_top_code=broad_top_code,
        top_code=top_code,
        type_specific_count=type_specific_count,
        analysis=analysis,
        sample_tpm_by_symbol=sample_tpm_by_symbol,
    )
    if crc_family_lock:
        blockers.append(
            "first-pass RNA support is concentrated in the CRC family "
            f"({', '.join(row['code'] for row in crc_family_lock['crc_candidates'])}); "
            f"{top_code} composition remains contextual unless an exact-reference "
            "selector or a coherent marker program corroborates that non-CRC "
            "report label"
        )

    support = float(
        np.clip(
            0.70 * top_rho
            + 0.20 * min(type_specific_count / 4.0, 1.0)
            + 0.10 * _safe_float(resolved.get("primary_tissue_score")),
            0.0,
            1.0,
        )
    )
    hypothesis = _hypothesis(hypotheses, top_code)
    hypothesis.add_source("coarse_composition_reference")
    hypothesis.expression_reference_cancer_type = (
        hypothesis.expression_reference_cancer_type or top_code
    )
    hypothesis.reference_cancer_type = hypothesis.reference_cancer_type or top_code
    hypothesis.related_context_code = hypothesis.related_context_code or top_code
    hypothesis.related_context_support = max(
        hypothesis.related_context_support,
        _coarse_reference_support_by_code(analysis).get(top_code, 0.0),
    )
    hypothesis.coarse_composition_support = max(
        hypothesis.coarse_composition_support,
        support,
    )
    hypothesis.basis = hypothesis.basis or (
        f"independent tissue-composition screen favored {top_code} and "
        "matched its tumor-up expression evidence"
    )
    top_hit_symbols: list[dict[str, Any]] = []
    for item in type_specific_hits[:8]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            top_hit_symbols.append(
                {"gene": str(item[0]), "tpm": round(_safe_float(item[1]), 3)}
            )
    hypothesis.details.update(
        {
            "coarse_reference_rho": round(float(top_rho), 4),
            "coarse_reference_second_rho": round(float(second_rho), 4),
            "coarse_reference_margin": round(float(margin), 4),
            "coarse_reference_raw_top_code": resolved.get("top_code") or top_code,
            "coarse_reference_raw_top_rho": round(
                _safe_float(resolved.get("top_rho")),
                4,
            ),
            "coarse_reference_close_codes": close_codes,
            "coarse_reference_primary_tissue": resolved.get("primary_tissue") or "",
            "coarse_reference_primary_tissue_score": round(
                primary_tissue_score,
                4,
            ),
            "coarse_reference_same_tissue_close_codes": same_tissue_close_codes,
            "coarse_reference_structural_tissue_only_ambiguity": (
                structural_tissue_only_ambiguity
            ),
            "coarse_reference_tissue_tiebreak_applied": bool(
                resolved.get("tissue_tiebreak_applied")
            ),
            "coarse_reference_cancer_hint": cancer_hint,
            "coarse_reference_type_specific_cohort": type_specific_cohort,
            "coarse_reference_type_specific_hit_count": type_specific_count,
            "coarse_reference_crc_family_lock": crc_family_lock,
            "coarse_reference_top_type_specific_hits": top_hit_symbols,
            "coarse_reference_broad_top_code": broad_top_code,
            "coarse_reference_same_tissue_family_broad_top": (
                broad_and_composition_share_entity_context
            ),
            "coarse_reference_broad_fit_label": fit_label,
            "coarse_reference_broad_top_marker_coherence": broad_top_marker_coherence,
        }
    )
    hypothesis.admit_adjudication_support(
        _ENTITY_CONSENSUS_COMPOSITION_AXIS,
        support,
        selector="coarse_composition_reference",
        blocking_reasons=blockers,
    )
    if broad_and_composition_share_entity_context:
        # Same-tissue composition cannot select between sibling entities, but
        # it remains one legitimate corroborating axis for a later learned or
        # marker-led entity consensus.
        hypothesis.admit_adjudication_support(
            _ENTITY_CONSENSUS_COMPOSITION_AXIS,
            support,
            selector="same_tissue_family_composition_context",
        )
    hypothesis.consider_for_report_label(
        selected_by="coarse_composition_reference",
        can_select=not blockers,
        blocking_reasons=blockers,
        priority=(1, support),
    )


def _add_tumor_label_refinement_features(
    hypotheses: dict[str, CancerTypeEvidence],
    analysis: Mapping[str, Any],
) -> None:
    """Select a tumor label when the top broad label is likely background."""
    rows = _candidate_rows(analysis)
    if len(rows) < 2:
        return
    top = rows[0]
    top_is_background_like = _is_background_like_candidate(top)
    crc_family_context: dict[str, Any] = {}
    if not top_is_background_like:
        crc_family_context = _top_label_can_yield_to_crc_family(top, analysis)
    if not top_is_background_like and not crc_family_context:
        return

    top_code = _clean(top.get("code"))
    # Default 0.0 for missing ``support_fraction_of_top`` — the original default of
    # 1.0 silently treated a missing-field background candidate as fully
    # supported, which would have permitted refinement promotion in
    # degenerate traces where the top row was missing its support entry.
    top_support = _safe_float(top.get("support_fraction_of_top"), default=0.0)
    top_signature = _safe_float(top.get("signature_score"))
    if not top_code or top_support <= 0 or top_signature <= 0:
        return
    top_compartment_conflict = _background_top_compartment_conflict(top)

    best: dict[str, Any] | None = None
    best_priority = 0.0
    basal_brca_best: dict[str, Any] | None = None
    for row in rows[1:]:
        code = _clean(row.get("code"))
        if not code or _is_background_like_candidate(row):
            continue
        if crc_family_context and not _code_has_registry_ancestor(
            code,
            _CRC_REGISTRY_ROOT,
        ):
            continue
        support = _safe_float(row.get("support_fraction_of_top"))
        signature = _safe_float(row.get("signature_score"))
        # ``top_signature > 0`` is guaranteed by the outer guard above —
        # the conditional is kept defensive but is always-true here.
        signature_ratio = signature / top_signature
        family_support = _family_marker_support(row)
        basal_brca_override = (
            code == "BRCA"
            and _clean(row.get("winning_subtype")) == "BRCA_Basal"
        )
        row_in_conflict_compartment = bool(
            top_compartment_conflict
            and _code_lineage_token(code) == top_compartment_conflict
        )
        min_support = (
            0.60
            if basal_brca_override
            else (0.90 if row_in_conflict_compartment else _TUMOR_LABEL_MIN_SUPPORT)
        )
        if support < min_support:
            continue
        min_signature_ratio = (
            0.60
            if basal_brca_override
            else (
                0.70
                if row_in_conflict_compartment
                else _TUMOR_LABEL_MIN_SIGNATURE_RATIO
            )
        )
        if signature_ratio < min_signature_ratio:
            continue
        effective_family_support = max(
            family_support,
            1.0 if basal_brca_override else 0.0,
        )
        if effective_family_support < _TUMOR_LABEL_MIN_FAMILY_SUPPORT:
            continue
        priority = (
            0.55 * support
            + 0.25 * min(signature_ratio, 1.0)
            + 0.20 * effective_family_support
            + (0.30 if basal_brca_override else 0.0)
            + (0.10 if row_in_conflict_compartment else 0.0)
        )
        if best is None or priority > best_priority:
            best = dict(row)
            best["tumor_label_basal_brca_override"] = basal_brca_override
            best["tumor_label_effective_family_support"] = effective_family_support
            best["tumor_label_compartment_conflict_override"] = (
                row_in_conflict_compartment
            )
            best["tumor_label_compartment_conflict_lineage"] = (
                top_compartment_conflict
            )
            best_priority = float(priority)
        if basal_brca_override:
            basal_brca_best = dict(row)
            basal_brca_best["tumor_label_basal_brca_override"] = True
            basal_brca_best["tumor_label_effective_family_support"] = (
                effective_family_support
            )
            basal_brca_best["tumor_label_priority"] = float(priority)

    if basal_brca_best is not None:
        best = basal_brca_best
    if best is None:
        return

    code = _clean(best.get("code"))
    support = _safe_float(best.get("support_fraction_of_top"))
    signature = _safe_float(best.get("signature_score"))
    # ``top_signature > 0`` is guaranteed by the outer guard at line 854.
    signature_ratio = signature / top_signature
    family_support = _safe_float(
        best.get("tumor_label_effective_family_support"),
        default=_family_marker_support(best),
    )
    hypothesis = _hypothesis(hypotheses, code)
    hypothesis.add_source("tumor_label_refinement")
    hypothesis.expression_reference_cancer_type = code
    hypothesis.reference_cancer_type = code
    hypothesis.related_context_code = top_code
    hypothesis.related_context_support = max(
        hypothesis.related_context_support,
        top_support,
    )
    hypothesis.family_marker_support = max(
        hypothesis.family_marker_support,
        family_support,
    )
    hypothesis.background_label_support = max(
        hypothesis.background_label_support,
        top_support,
    )
    hypothesis.basis = hypothesis.basis or (
        f"{code} is the strongest non-background tumor label while the top "
        f"{top_code} signal is background-like"
    )
    hypothesis.details.update(
        {
            "competing_background_code": top_code,
            "competing_background_family": _clean(top.get("family_label")),
            "competing_background_support_fraction_of_top": round(float(top_support), 4),
            "tumor_label_support_fraction_of_top": round(float(support), 4),
            "tumor_label_signature_ratio": round(float(signature_ratio), 4),
            "tumor_label_family": _clean(best.get("family_label")),
            "tumor_label_family_support": round(float(family_support), 4),
            "tumor_label_basal_brca_override": bool(
                best.get("tumor_label_basal_brca_override")
            ),
            "tumor_label_compartment_conflict_override": bool(
                best.get("tumor_label_compartment_conflict_override")
            ),
            "tumor_label_compartment_conflict_lineage": _clean(
                best.get("tumor_label_compartment_conflict_lineage")
            ),
            "tumor_label_crc_family_context": crc_family_context,
        }
    )
    hypothesis.consider_for_report_label(
        selected_by="tumor_label_refinement",
        can_select=True,
        blocking_reasons=(),
        priority=(1, best_priority),
    )


def _add_fine_reference_features(
    hypotheses: dict[str, CancerTypeEvidence],
    spec: FineReferenceSpec,
    sample_tpm_by_symbol: Mapping[str, float],
    analysis: Mapping[str, Any],
) -> None:
    support_by_code = _context_support_by_code(analysis)
    context_support = support_by_code.get(spec.reference_cancer_type, 0.0)
    if context_support <= 0:
        return

    ref = evidence_attr("_reference_medians", _reference_medians)(spec.reference_code)
    if not ref:
        return

    metrics: dict[str, float] = {"related_context_support": context_support}
    marker_details_by_group: dict[str, list[dict[str, Any]]] = {}
    for group_name, genes in spec.marker_groups.items():
        fraction, marker_details = _marker_fraction_against_reference(
            sample_tpm_by_symbol,
            genes,
            ref,
        )
        burden = _burden_ratio(sample_tpm_by_symbol, genes, ref)
        metrics[f"{group_name}_marker_fraction"] = fraction
        metrics[f"{group_name}_burden_ratio"] = burden
        marker_details_by_group[group_name] = marker_details

    metrics["all_marker_fraction"] = metrics.get("all_markers_marker_fraction", 0.0)
    fine_reference_support = sum(
        weight * min(metrics.get(metric, 0.0), 1.0)
        for metric, weight in spec.selection_terms
    )

    blockers = _threshold_blocking_reasons(
        metrics,
        spec.minimum_metrics,
        {
            "related_context_support": f"broad {spec.reference_cancer_type} support",
            "osteogenic_burden_ratio": "osteogenic marker burden",
            "osteogenic_marker_fraction": "osteogenic marker fraction",
        },
    )
    if fine_reference_support < spec.min_fine_reference_support:
        blockers.append(
            "fine-reference support "
            f"{fine_reference_support:.2f} is below {spec.min_fine_reference_support:.2f}"
        )

    all_markers = marker_details_by_group.get("all_markers", [])
    top_markers = sorted(
        all_markers,
        key=lambda row: (
            -_safe_float(row.get("ratio_to_reference")),
            row.get("gene", ""),
        ),
    )[:8]

    hypothesis = _hypothesis(hypotheses, spec.cancer_type)
    hypothesis.add_source("fine_reference")
    hypothesis.expression_reference_cancer_type = spec.reference_code
    hypothesis.reference_cancer_type = spec.reference_cancer_type
    hypothesis.related_context_code = spec.reference_cancer_type
    hypothesis.related_context_support = max(
        hypothesis.related_context_support,
        context_support,
    )
    hypothesis.related_context_is_top = spec.reference_cancer_type in _primary_context_codes(analysis)
    hypothesis.fine_reference_support = max(
        hypothesis.fine_reference_support,
        fine_reference_support,
    )
    hypothesis.basis = hypothesis.basis or spec.basis
    hypothesis.details.update(
        {
            "parent_support_fraction_of_top": round(float(context_support), 4),
            f"{spec.reference_cancer_type.lower()}_support_fraction_of_top": round(
                float(context_support),
                4,
            ),
            "fine_reference_strength": round(float(fine_reference_support), 4),
            "marker_fraction": round(metrics.get("all_marker_fraction", 0.0), 4),
            "osteogenic_fraction": round(
                metrics.get("osteogenic_marker_fraction", 0.0),
                4,
            ),
            "osteogenic_burden_ratio": round(
                metrics.get("osteogenic_burden_ratio", 0.0),
                4,
            ),
            "matrix_fraction": round(metrics.get("matrix_marker_fraction", 0.0), 4),
            "amplicon_fraction": round(metrics.get("amplicon_marker_fraction", 0.0), 4),
            "top_markers": top_markers,
            "osteogenic_markers": marker_details_by_group.get("osteogenic", []),
            "amplicon_markers": marker_details_by_group.get("amplicon", []),
        }
    )
    hypothesis.admit_adjudication_support(
        _ENTITY_CONSENSUS_REFERENCE_AXIS,
        fine_reference_support,
        selector="fine_reference",
        blocking_reasons=blockers,
    )
    hypothesis.consider_for_report_label(
        selected_by="fine_reference",
        can_select=not blockers,
        blocking_reasons=blockers,
        priority=(2, fine_reference_support),
    )


def _add_local_expression_reference_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
    sample_tpm_by_gene_id: Mapping[str, float],
    analysis: Mapping[str, Any],
) -> None:
    # No exact-expression marker program can be evaluated without measured
    # expression. Return before materializing the shared reference panels;
    # empty-input adjudication still retains ranker/refinement metadata from
    # ``analysis`` but no longer pays a large setup cost for an axis that must
    # abstain.
    if not sample_tpm_by_symbol and not sample_tpm_by_gene_id:
        return
    support_by_code = _context_support_by_code(analysis)
    primary_contexts = _primary_context_codes(analysis)
    top = primary_contexts[0] if primary_contexts else _top_code(analysis)
    if not support_by_code or not top:
        return

    # Always request the unfiltered panel set so the lru_cache hits a
    # single ``()`` key. The earlier code passed ``tuple(sorted(support_by_code))``
    # as an early-skip optimization, but ``support_by_code`` varies per
    # sample, which thrashed the cache and rebuilt the panels for every
    # analyzed sample. The consumer below filters by each panel's own
    # ``context_codes`` vs the live ``support_by_code``, so semantically
    # we lose nothing by building all panels once.
    panels = evidence_attr("_local_expression_reference_panels", _local_expression_reference_panels)()
    if not panels:
        return

    for code, panel in panels.items():
        if code in support_by_code:
            continue
        if code in _SPECIAL_FINE_REFERENCE_CODES:
            continue
        context_codes = tuple(_clean(c) for c in panel.get("context_codes") or ())
        if not context_codes:
            continue
        context_support = max(
            (support_by_code.get(context_code, 0.0) for context_code in context_codes),
            default=0.0,
        )
        context_is_top = any(context in context_codes for context in primary_contexts)
        matched_context = _matched_local_reference_context(
            context_codes,
            primary_contexts,
            support_by_code,
            context_is_top=context_is_top,
        )
        consensus_context = _broad_coarse_consensus_context(analysis)
        context_conflicts_with_consensus = bool(
            consensus_context and consensus_context not in context_codes
        )
        parent_code = _clean(panel.get("parent_code"))
        expression_source = _clean(panel.get("expression_source"))
        molecular_status_source = _is_molecular_status_expression_source(
            expression_source
        ) or _is_molecular_status_expression_source(
            code
        ) or _is_molecular_status_expression_source(
            panel.get("source_cohort")
        )
        fusion_driven = _clean(panel.get("fusion_driven")).lower()
        existing_hypothesis = hypotheses.get(code)
        has_direct_fusion = bool(
            existing_hypothesis and existing_hypothesis.direct_fusion_support > 0
        )
        markers = tuple(panel.get("markers") or ())
        ref_medians = dict(panel.get("ref_medians") or {})
        marker_fraction, burden_ratio, marker_details = _local_reference_marker_support(
            sample_tpm_by_symbol,
            markers,
            ref_medians,
        )
        if marker_fraction <= 0 and burden_ratio <= 0:
            continue
        burden_support = min(burden_ratio / _LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR, 1.0)
        local_support = (
            0.40 * context_support
            + 0.35 * marker_fraction
            + 0.25 * burden_support
        )
        reference_high_confidence = _is_high_confidence_local_reference(
            context_support=context_support,
            marker_fraction=marker_fraction,
            burden_ratio=burden_ratio,
            local_support=local_support,
        )
        code_marker_coherence: dict[str, Any] = {}
        strong_code_marker_coherence = False
        marker_coherence_supported_reference = False
        if (
            not reference_high_confidence
            and local_support >= 0.80
            and context_support >= 0.75
            and marker_fraction >= 0.60
            and burden_ratio >= 0.30
        ):
            code_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)
            strong_code_marker_coherence = _marker_coherence_strong(
                code_marker_coherence
            )
            marker_coherence_supported_reference = bool(
                strong_code_marker_coherence
                and context_support >= 0.80
                and marker_fraction >= 0.65
                and burden_ratio >= 0.35
            )
        high_confidence_local_reference = bool(
            reference_high_confidence or marker_coherence_supported_reference
        )
        cross_lineage_marker_conflict: dict[str, Any] = {}
        if not code_marker_coherence:
            code_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)
        active_context_codes = (
            (matched_context or top,) if (matched_context or top) else context_codes
        )
        if code_marker_coherence:
            cross_lineage_marker_conflict = (
                evidence_attr("_local_reference_cross_lineage_conflict", _local_reference_cross_lineage_conflict)(
                    code,
                    tuple(c for c in active_context_codes if c),
                    code_marker_coherence,
                )
            )
            if not cross_lineage_marker_conflict and primary_contexts:
                cross_lineage_marker_conflict = (
                    evidence_attr("_local_reference_cross_lineage_conflict", _local_reference_cross_lineage_conflict)(
                        code,
                        tuple(c for c in primary_contexts if c),
                        code_marker_coherence,
                    )
                )
                if cross_lineage_marker_conflict:
                    cross_lineage_marker_conflict["basis"] = "first_pass_context"
        unexpected_low_lineage_conflict: dict[str, Any] = {}
        if code_marker_coherence:
            unexpected_low_lineage_conflict = (
                _local_reference_unexpected_low_lineage_conflict(
                    code,
                    code_marker_coherence,
                    analysis,
                )
            )
        primary_tissue = _clean(panel.get("primary_tissue")).lower()
        coherent_code_marker_program = bool(
            code_marker_coherence
            and _marker_coherence_selection_grade(code_marker_coherence)
            and _marker_coherence_unexpected_low_count(code_marker_coherence) == 0
        )
        marker_program_allows_signature_anchor = bool(
            not code_marker_coherence or coherent_code_marker_program
        )
        signature_anchor_support = (
            0.0
            if (
                molecular_status_source
                or not marker_program_allows_signature_anchor
                or context_support >= _LOCAL_REFERENCE_NEAR_TOP_CONTEXT_MIN_SUPPORT
                or primary_tissue
                in _LOCAL_REFERENCE_SIGNATURE_ANCHOR_GENERIC_PRIMARY_TISSUES
                or _local_reference_signature_anchor_context_blocked(
                    primary_tissue,
                    tuple(c for c in primary_contexts if c),
                )
            )
            else _local_reference_signature_anchor_support(
                marker_fraction=marker_fraction,
                burden_ratio=burden_ratio,
                marker_coherence=code_marker_coherence,
                context_codes=tuple(c for c in active_context_codes if c),
            )
        )
        signature_anchored = signature_anchor_support > 0
        signature_anchor_specificity = (
            _local_reference_anchor_specificity(
                code_marker_coherence,
                tuple(c for c in active_context_codes if c),
            )
            if code_marker_coherence
            else {}
        )
        if (
            not context_is_top
            and marker_coherence_supported_reference
            and context_support >= 0.80
        ):
            consensus_lineage = _broad_lineage_for_code(consensus_context)
            context_lineages = {
                _broad_lineage_for_code(context_code)
                for context_code in context_codes
            }
            if not consensus_context or (
                consensus_lineage and consensus_lineage in context_lineages
            ):
                context_is_top = True
        if not context_is_top and _near_top_context_is_supported(
            context_codes,
            support_by_code,
            analysis,
            local_support=local_support,
            allow_consensus_override=(
                high_confidence_local_reference and not parent_code
            ),
        ):
            context_is_top = True
        matched_context = _matched_local_reference_context(
            context_codes,
            primary_contexts,
            support_by_code,
            context_is_top=context_is_top,
        )
        blockers: list[str] = []
        competing_composition_code = next(
            (
                candidate_code
                for candidate_code, candidate in sorted(hypotheses.items())
                if candidate_code != code
                and candidate.can_select_report_label
                and candidate.selected_by == "coarse_composition_reference"
                and _broad_lineage_for_code(candidate_code)
                != _broad_lineage_for_code(code)
            ),
            "",
        )
        if competing_composition_code and not coherent_code_marker_program:
            blockers.append(
                "cross-lineage exact-reference refinement conflicts with an "
                "independently selectable composition identity "
                f"({competing_composition_code}) and lacks a coherent "
                "code-specific expected-high/expected-low marker program"
            )
        if len(markers) < 2 and parent_code:
            blockers.append(
                "a single-gene child expression reference is contextual "
                "evidence, not a coherent program for refining its parent "
                f"{parent_code}"
            )
        first_pass_context_blocker = _local_reference_first_pass_context_blocker(
            primary_tissue,
            primary_contexts,
            context_codes,
        )
        if first_pass_context_blocker:
            blockers.append(first_pass_context_blocker)
        if (
            context_conflicts_with_consensus
            and not context_is_top
            and not signature_anchored
        ):
            blockers.append(
                "pan-cancer signature-ranker context and coarse reference matching both support "
                f"{consensus_context}; exact-reference context "
                f"{', '.join(context_codes)} is only a secondary near-match"
            )
        if cross_lineage_marker_conflict and not signature_anchored:
            unexpected_low = _safe_int(
                cross_lineage_marker_conflict.get("unexpected_low_detected"),
                0,
            )
            unexpected_low_clause = ""
            if unexpected_low:
                genes = ", ".join(
                    cross_lineage_marker_conflict.get("unexpected_low_genes") or []
                )
                unexpected_low_clause = (
                    f"; {unexpected_low} expected-low marker"
                    f"{'' if unexpected_low == 1 else 's'}"
                    f"{f' ({genes})' if genes else ''} contradict the label"
                )
            blockers.append(
                "cross-lineage exact-reference refinement requires a coherent "
                f"{code} marker program; observed "
                f"{cross_lineage_marker_conflict['detected']}/"
                f"{cross_lineage_marker_conflict['total']} expected high "
                f"markers ({cross_lineage_marker_conflict['marker_status']}) "
                f"{unexpected_low_clause} "
                "while the compatible RNA context is "
                f"{', '.join(cross_lineage_marker_conflict['context_codes'])}"
            )
        if unexpected_low_lineage_conflict and not signature_anchored:
            genes = ", ".join(
                unexpected_low_lineage_conflict.get("unexpected_low_genes") or []
            )
            blockers.append(
                "expected-low marker conflict: "
                f"{genes or 'unexpected-low markers'} support a close "
                f"{unexpected_low_lineage_conflict['conflicting_lineage']} "
                "first-pass candidate "
                f"{unexpected_low_lineage_conflict['close_candidate']} "
                f"({unexpected_low_lineage_conflict['close_candidate_support']:.2f}x "
                "top support), so the local expression reference is recorded "
                "as context rather than selecting the report label"
            )
        # A child absent from the first-pass beam is being introduced solely by
        # its local reference here. Expected-low genes that resolve to another
        # lineage make that leaf internally contradictory even when no close
        # sibling happened to enter the truncated ranker beam. Preserve the
        # established parent rather than manufacturing unsupported precision.
        divergent_expected_low = _marker_coherence_unexpected_low_lineages(
            code_marker_coherence
        )
        if (
            parent_code
            and parent_code != code
            and not has_direct_fusion
            and divergent_expected_low
            and not signature_anchored
        ):
            blockers.append(
                "child exact-reference refinement has a contradictory "
                "expected-low lineage program ("
                + "; ".join(
                    f"{lineage}: {', '.join(genes)}"
                    for lineage, genes in sorted(divergent_expected_low.items())
                )
                + "); retain the established parent until independent identity "
                "evidence resolves the leaf"
            )
        background_compartment_conflict = (
            _local_reference_background_compartment_conflict(
                code,
                panel,
                analysis,
            )
        )
        if background_compartment_conflict:
            blockers.append(
                "mesenchymal exact-reference support is treated as "
                "background/context because the broad top is background-like "
                f"({background_compartment_conflict['background_top_code']}) "
                "while the whole-profile compartment and a close broad "
                "candidate support "
                f"{background_compartment_conflict['centroid_compartment_lineage']} "
                f"({background_compartment_conflict['close_compartment_candidate']})"
            )
        molecular_status_blocker = (
            "molecular-status expression reference requires direct molecular "
            "evidence before it can select the report label"
        )
        if molecular_status_source:
            blockers.append(
                molecular_status_blocker
            )
        parent_context_required = bool(
            parent_code
            and parent_code != code
            and parent_code in context_codes
            and parent_code not in support_by_code
            and not _primary_tissue_for_code(parent_code)
        )
        if parent_context_required:
            parent_hypothesis = hypotheses.get(parent_code)
            parent_context_established = bool(
                parent_hypothesis
                and parent_hypothesis.can_select_report_label
            )
            if not parent_context_established:
                blockers.append(
                    f"{code} subgroup expression reference requires established "
                    f"{parent_code} parent-context support before it can select "
                    "the report label"
                )
        smarcb1_tpm = _safe_float(sample_tpm_by_symbol.get("SMARCB1"))
        rhabdoid_smarcb1_max = _RHABDOID_SMARCB1_MAX_TPM_BY_CODE.get(code)
        if (
            code in _RHABDOID_CODES
            and rhabdoid_smarcb1_max is not None
            and smarcb1_tpm > rhabdoid_smarcb1_max
        ):
            blockers.append(
                "rhabdoid exact-reference promotion requires SMARCB1-loss-compatible "
                f"RNA; SMARCB1 is {smarcb1_tpm:.1f} TPM"
            )
        hepb_adult_liver_context_conflict: dict[str, Any] = {}
        if code == "HEPB":
            hepb_adult_liver_context_conflict = _hepb_adult_liver_context_conflict(
                top_code=top,
                context_codes=context_codes,
                support_by_code=support_by_code,
                sample_tpm_by_symbol=sample_tpm_by_symbol,
            )
            if hepb_adult_liver_context_conflict:
                blockers.append(
                    "HEPB exact-reference promotion over a strong LIHC context "
                    "requires fetal-liver anchor support (DLK1, SALL4, or IGF2)"
                )
        adcc_breast_program_conflict: dict[str, Any] = {}
        if code == "ADCC" and fusion_driven == "defining" and not has_direct_fusion:
            myb_tpm = _safe_float(sample_tpm_by_symbol.get("MYB"))
            adcc_breast_program_conflict = _adcc_breast_program_conflict(
                sample_tpm_by_gene_id,
                analysis,
                myb_tpm=myb_tpm,
            )
            if (
                adcc_breast_program_conflict
                or (
                    myb_tpm < _ADCC_PROMOTING_MIN_MYB_TPM
                    and not high_confidence_local_reference
                )
            ):
                if adcc_breast_program_conflict:
                    program = _clean(
                        adcc_breast_program_conflict.get("program")
                    ) or "BRCA"
                    blockers.append(
                        "no-fusion ADCC RNA surrogate conflicts with a strong "
                        f"{program} lineage program in BRCA-compatible "
                        "expression context"
                    )
                else:
                    blockers.append(
                        "ADCC MYB promoter signal "
                        f"{myb_tpm:.1f} TPM is below "
                        f"{_ADCC_PROMOTING_MIN_MYB_TPM:.1f} TPM"
                    )
        fusion_input_driver_conflict: dict[str, Any] = {}
        if fusion_driven in _FUSION_DRIVEN_REFERENCE_STATES and not has_direct_fusion:
            fusion_input_driver_conflict = _fusion_input_missing_expected_driver(
                driver=_clean(panel.get("fusion_driver")),
                analysis=analysis,
            )
            if fusion_input_driver_conflict:
                blockers.append(
                    _fusion_input_missing_expected_driver_reason(
                        fusion_input_driver_conflict
                    )
                )
        fusion_defined_context_conflict: dict[str, Any] = {}
        if (
            fusion_driven == "defining"
            and not has_direct_fusion
            and not fusion_input_driver_conflict
        ):
            fusion_defined_context_conflict = (
                _unconfirmed_fusion_defined_context_conflict(
                    code=code,
                    context_codes=context_codes,
                    primary_tissue=_clean(panel.get("primary_tissue")),
                    analysis=analysis,
                    sample_tpm_by_symbol=sample_tpm_by_symbol,
                )
            )
            if fusion_defined_context_conflict:
                blockers.append(
                    _fusion_defined_context_conflict_reason(
                        fusion_defined_context_conflict
                    )
                )
        fusion_confirmation_caveat = ""
        if (
            fusion_driven in _FUSION_DRIVEN_REFERENCE_STATES
            and not has_direct_fusion
            and not fusion_input_driver_conflict
        ):
            if high_confidence_local_reference:
                driver = _clean(panel.get("fusion_driver")) or "the defining fusion"
                fusion_confirmation_caveat = (
                    f"{code} has high-confidence exact expression-reference support, "
                    f"but this entity is fusion-defined ({driver}); confirm the "
                    "fusion before treating the RNA label as definitive."
                )
            elif fusion_driven == "defining":
                blockers.append(
                    "fusion-defined expression reference requires a matching fusion "
                    "or high-confidence exact expression-reference support before it "
                    "can select the report label"
                )
        if not context_is_top and not signature_anchored:
            blockers.append(
                "expression-reference context is not the top compatible context "
                f"({', '.join(context_codes)})"
            )
        if (
            context_support < _LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT
            and not signature_anchored
        ):
            blockers.append(
                "compatible first-pass RNA support "
                f"{context_support:.2f} is below "
                f"{_LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT:.2f}"
            )
        min_marker_fraction = _LOCAL_REFERENCE_MIN_MARKER_FRACTION_BY_CODE.get(
            code,
            _LOCAL_REFERENCE_MIN_MARKER_FRACTION,
        )
        if marker_fraction < min_marker_fraction:
            blockers.append(
                "local-reference marker fraction "
                f"{marker_fraction:.2f} is below "
                f"{min_marker_fraction:.2f}"
            )
        if burden_ratio < _LOCAL_REFERENCE_MIN_BURDEN_RATIO:
            blockers.append(
                "local-reference marker burden "
                f"{burden_ratio:.2f} is below "
                f"{_LOCAL_REFERENCE_MIN_BURDEN_RATIO:.2f}"
            )
        if local_support < _LOCAL_REFERENCE_MIN_SUPPORT and not signature_anchored:
            blockers.append(
                "local-reference support "
                f"{local_support:.2f} is below "
                f"{_LOCAL_REFERENCE_MIN_SUPPORT:.2f}"
            )
        reference_kind = str(panel.get("reference_kind") or "")
        context_focus = _local_reference_context_focus(context_codes, matched_context)
        specificity_bonus = _local_reference_family_specificity_bonus(
            str(panel.get("family") or "")
        )
        priority_support = local_support + (
            _LOCAL_REFERENCE_DECONVOLVED_PRIORITY_BONUS
            if reference_kind == "deconvolved_tumor_reference"
            else 0.0
        ) + (
            _LOCAL_REFERENCE_CONTEXT_FOCUS_PRIORITY_BONUS * context_focus
        ) + specificity_bonus

        hypothesis = _hypothesis(hypotheses, code)
        hypothesis.add_source("local_expression_reference")
        hypothesis.expression_reference_cancer_type = (
            hypothesis.expression_reference_cancer_type or code
        )
        hypothesis.reference_cancer_type = hypothesis.reference_cancer_type or (
            matched_context or top
        )
        hypothesis.related_context_code = ",".join(context_codes)
        hypothesis.related_context_support = max(
            hypothesis.related_context_support,
            context_support,
        )
        # ``related_context_is_top`` reflects the *best* panel — the one
        # whose ``local_support`` becomes the hypothesis-level strength.
        # OR-accumulating would let a passing-but-weaker panel's True
        # leak forward to a stronger panel whose context isn't top
        # (silently inflating the reader's confidence about which
        # context backed the call).
        if local_support > hypothesis.fine_reference_support:
            hypothesis.related_context_is_top = context_is_top
        hypothesis.fine_reference_support = max(
            hypothesis.fine_reference_support,
            local_support,
        )
        hypothesis.basis = hypothesis.basis or (
            f"{code} has an exact local expression reference inside the "
            f"{hypothesis.reference_cancer_type} RNA context"
        )
        if fusion_confirmation_caveat and not hypothesis.caveat:
            hypothesis.caveat = fusion_confirmation_caveat
        if fusion_confirmation_caveat and not hypothesis.confirmatory_tests:
            driver = _clean(panel.get("fusion_driver")) or "defining fusion"
            hypothesis.confirmatory_tests = f"{driver} fusion testing"
        hypothesis.details.update(
            {
                "local_reference_context_codes": list(context_codes),
                "local_reference_parent_code": parent_code,
                "local_reference_primary_context_codes": list(primary_contexts),
                "local_reference_matched_context": matched_context,
                "local_reference_context_is_top": context_is_top,
                "local_reference_strength": round(float(local_support), 4),
                "local_reference_marker_fraction": round(
                    float(marker_fraction),
                    4,
                ),
                "local_reference_marker_count": len(markers),
                "local_reference_marker_burden_ratio": round(
                    float(burden_ratio),
                    4,
                ),
                "local_reference_context_focus": round(float(context_focus), 4),
                "local_reference_high_confidence": bool(
                    high_confidence_local_reference
                ),
                "local_reference_reference_high_confidence": bool(
                    reference_high_confidence
                ),
                "local_reference_marker_coherence_supported": bool(
                    marker_coherence_supported_reference
                ),
                "local_reference_signature_anchored": bool(signature_anchored),
                "local_reference_competing_composition_code": (
                    competing_composition_code
                ),
                "local_reference_coherent_code_marker_program": bool(
                    coherent_code_marker_program
                ),
                "local_reference_signature_anchor_support": round(
                    float(signature_anchor_support),
                    4,
                ),
                "local_reference_signature_anchor_specificity": (
                    signature_anchor_specificity
                ),
                "local_reference_specificity_bonus": round(
                    float(specificity_bonus),
                    4,
                ),
                "local_reference_priority_support": round(float(priority_support), 4),
                "local_reference_family": panel.get("family") or "",
                "local_reference_primary_tissue": panel.get("primary_tissue") or "",
                "local_reference_source_cohort": panel.get("source_cohort") or "",
                "local_reference_kind": reference_kind,
                "local_reference_expression_source": expression_source,
                "local_reference_fusion_driven": panel.get("fusion_driven") or "",
                "local_reference_fusion_driver": panel.get("fusion_driver") or "",
                "local_reference_requires_fusion_confirmation": bool(
                    fusion_confirmation_caveat
                ),
                "local_reference_explicit_negative_fusion": bool(
                    fusion_input_driver_conflict
                ),
                "local_reference_cross_lineage_marker_conflict": bool(
                    cross_lineage_marker_conflict
                ),
                "local_reference_unexpected_low_lineage_conflict": bool(
                    unexpected_low_lineage_conflict
                ),
                "local_reference_background_compartment_conflict": bool(
                    background_compartment_conflict
                ),
                "fusion_defined_context_conflict": bool(
                    fusion_defined_context_conflict
                ),
                "hepb_adult_liver_context_conflict": bool(
                    hepb_adult_liver_context_conflict
                ),
                "adcc_low_myb_basal_breast_conflict": bool(
                    adcc_breast_program_conflict
                    and adcc_breast_program_conflict.get("reason")
                    == "low_myb_basal_mammary"
                ),
                "adcc_breast_program_conflict": bool(
                    adcc_breast_program_conflict
                ),
                "local_reference_registry_notes": panel.get("registry_notes") or "",
                "top_markers": marker_details[:8],
            }
        )
        if adcc_breast_program_conflict:
            hypothesis.details["adcc_breast_program_conflict_details"] = (
                adcc_breast_program_conflict
            )
        if fusion_defined_context_conflict:
            hypothesis.details["fusion_defined_context_conflict_details"] = (
                fusion_defined_context_conflict
            )
        if fusion_input_driver_conflict:
            hypothesis.details["local_reference_explicit_negative_fusion_details"] = (
                fusion_input_driver_conflict
            )
        if hepb_adult_liver_context_conflict:
            hypothesis.details["hepb_adult_liver_context_conflict_details"] = (
                hepb_adult_liver_context_conflict
            )
        if code_marker_coherence:
            hypothesis.details["local_reference_marker_coherence"] = (
                code_marker_coherence
            )
        if cross_lineage_marker_conflict:
            hypothesis.details["local_reference_cross_lineage_marker_conflict_details"] = (
                cross_lineage_marker_conflict
            )
        if unexpected_low_lineage_conflict:
            hypothesis.details[
                "local_reference_unexpected_low_lineage_conflict_details"
            ] = unexpected_low_lineage_conflict
        if background_compartment_conflict:
            hypothesis.details["local_reference_background_compartment_conflict_details"] = (
                background_compartment_conflict
            )
        hypothesis.admit_adjudication_support(
            _ENTITY_CONSENSUS_REFERENCE_AXIS,
            local_support,
            selector="local_expression_reference",
            blocking_reasons=blockers,
        )
        hypothesis.consider_for_report_label(
            selected_by="local_expression_reference",
            can_select=not blockers,
            blocking_reasons=blockers,
            priority=(
                2 if (high_confidence_local_reference or signature_anchored) else 1,
                max(priority_support, signature_anchor_support),
            ),
        )
        if (
            parent_code
            and parent_code != code
            and molecular_status_source
            and high_confidence_local_reference
        ):
            parent_blockers = [
                reason for reason in blockers if reason != molecular_status_blocker
            ]
            if not (
                _code_has_registry_ancestor(top, parent_code)
                or _code_has_registry_ancestor(parent_code, top)
            ):
                parent_blockers.append(
                    f"{code} molecular/status expression can annotate or refine "
                    f"only an established {parent_code} parent diagnosis; the "
                    f"primary RNA context is {top}"
                )
            parent_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(
                parent_code,
                sample_tpm_by_symbol,
            )
            if (
                parent_marker_coherence
                and not _marker_coherence_selection_grade(parent_marker_coherence)
                and parent_code != top
            ):
                parent_blockers.append(
                    f"{parent_code} marker program is "
                    f"{parent_marker_coherence.get('status')} "
                    f"({parent_marker_coherence.get('detected')}/"
                    f"{parent_marker_coherence.get('total')} expected high markers; "
                    f"{parent_marker_coherence.get('required_for_consistent')} "
                    "required), so a molecular/status expression subtype cannot "
                    "promote the parent label by itself"
                )
            conflicting_coarse = _strong_conflicting_coarse_reference(
                analysis,
                parent_code,
            )
            if conflicting_coarse:
                parent_blockers.append(
                    "molecular/status expression subtype conflicts with a strong "
                    f"independent composition reference ({conflicting_coarse['code']} "
                    f"rho {conflicting_coarse['rho']:.2f}; "
                    f"{conflicting_coarse['type_specific_hit_count']} "
                    "type-specific tumor-up hits)"
                )
            parent = _hypothesis(hypotheses, parent_code)
            parent.add_source("local_expression_reference")
            parent.expression_reference_cancer_type = (
                parent.expression_reference_cancer_type or parent_code
            )
            parent.reference_cancer_type = parent.reference_cancer_type or (
                matched_context or parent_code
            )
            parent.related_context_code = ",".join(context_codes)
            parent.related_context_support = max(
                parent.related_context_support,
                context_support,
            )
            parent_priority = (
                1,
                max(
                    0.0,
                    priority_support
                    - _LOCAL_REFERENCE_STATUS_PARENT_PRIORITY_PENALTY,
                ),
            )
            parent_full_priority = (
                parent_priority[0],
                parent_priority[1],
                _SELECTED_BY_TIEBREAK_RANK.get("local_expression_reference", 0),
            )
            parent_details_match_selection = bool(
                not parent_blockers
                and parent_full_priority > parent.selection_priority
            )
            parent_has_selected_local_reference = bool(
                parent.can_select_report_label
                and parent.selected_by == "local_expression_reference"
            )
            parent_details_should_update = bool(
                parent_details_match_selection
                or (
                    not parent_has_selected_local_reference
                    and local_support > parent.fine_reference_support
                )
            )
            if parent_details_should_update:
                parent.related_context_is_top = context_is_top
                parent.details.update(
                    {
                        "local_reference_status_child_code": code,
                        "local_reference_context_codes": list(context_codes),
                        "local_reference_primary_context_codes": list(primary_contexts),
                        "local_reference_matched_context": matched_context,
                        "local_reference_context_is_top": context_is_top,
                        "local_reference_strength": round(float(local_support), 4),
                        "local_reference_marker_fraction": round(
                            float(marker_fraction),
                            4,
                        ),
                        "local_reference_marker_burden_ratio": round(
                            float(burden_ratio),
                            4,
                        ),
                        "local_reference_context_focus": round(
                            float(context_focus),
                            4,
                        ),
                        "local_reference_high_confidence": bool(
                            high_confidence_local_reference
                        ),
                        "local_reference_priority_support": round(
                            float(priority_support),
                            4,
                        ),
                        "local_reference_child_expression_source": expression_source,
                        "local_reference_source_cohort": panel.get("source_cohort") or "",
                        "local_reference_kind": reference_kind,
                        "local_reference_parent_marker_coherence": parent_marker_coherence,
                        "local_reference_conflicting_coarse_reference": conflicting_coarse,
                        "top_markers": marker_details[:8],
                    }
                )
            parent.fine_reference_support = max(
                parent.fine_reference_support,
                local_support,
            )
            parent.basis = parent.basis or (
                f"{parent_code} is supported by a high-confidence {code} "
                "expression reference; the molecular/status subtype itself "
                "requires orthogonal evidence"
            )
            parent.admit_adjudication_support(
                _ENTITY_CONSENSUS_REFERENCE_AXIS,
                local_support,
                selector="local_expression_reference",
                blocking_reasons=parent_blockers,
            )
            parent.consider_for_report_label(
                selected_by="local_expression_reference",
                can_select=not parent_blockers,
                blocking_reasons=parent_blockers,
                # A molecular/status child cohort can corroborate its parent
                # cancer type, but it is not the same evidentiary object as a
                # direct exact cancer-type reference. Keep it below
                # high-confidence direct references so mutation- or
                # expression-status cohorts do not overrule a coherent
                # cancer-type cohort match.
                priority=parent_priority,
            )
