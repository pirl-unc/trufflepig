"""Composition context, marker coherence, centroid support, and conflict gates."""

from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np

from ._facade import evidence_attr
from ._constants import (
    _ADCC_LOW_MYB_BASAL_BREAST_MIN_BRCA_CONTEXT,
    _ADCC_LOW_MYB_BASAL_BREAST_MIN_SCORE,
    _ADCC_LUMINAL_BREAST_MIN_POSITIVE_HITS,
    _ADCC_LUMINAL_BREAST_MIN_SCORE,
    _ADCC_PROMOTING_MIN_MYB_TPM,
    _BACKGROUND_LIKE_FAMILIES,
    _COARSE_REFERENCE_MIN_MARGIN,
    _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT,
    _COARSE_REFERENCE_MIN_RHO,
    _COARSE_REFERENCE_MIN_TISSUE_TIE_SCORE,
    _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS,
    _COARSE_REFERENCE_TISSUE_TIE_MIN_DELTA,
    _COARSE_REFERENCE_TISSUE_TIE_WINDOW,
    _CRC_FAMILY_COMPETITOR_MAX_RANK,
    _CRC_FAMILY_COMPETITOR_MIN_FAMILY_SUPPORT,
    _CRC_FAMILY_COMPETITOR_MIN_SUPPORT,
    _CRC_REGISTRY_ROOT,
    _ENTITY_CONSENSUS_COMPOSITION_AXIS,
    _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_MARGIN,
    _FUSION_DEFINED_NATIVE_TISSUE_MIN_SCORE,
    _FUSION_DEFINED_NATIVE_TISSUE_TIE_WINDOW,
    _FUSION_DEFINED_STRONG_RNA_SURROGATES,
    _FUSION_DRIVER_GENE_RE,
    _HEPB_ADULT_LIVER_CONTEXT_CODES,
    _HEPB_FETAL_ANCHOR_MIN_TPM,
    _LEARNED_EXPRESSION_MIN_PROBABILITY,
    _LOCAL_REFERENCE_CROSS_LINEAGE_MARKER_STATUSES,
    _LOGGER,
    _MTC_NEURAL_CREST_COMPETITOR_CODES,
    _MTC_NEURAL_CREST_CONTEXT_CODES,
    _MTC_SPECIFIC_ANCHOR_MIN_TPM,
    _PERMISSIVE_BACKGROUND_EXPECTED_LOW_GENES,
    _PRIMARY_CONTEXT_DOMINANCE_MIN_RATIO,
    _PRIMARY_CONTEXT_DOMINANCE_MIN_SUPPORT,
    _REPORT_LABEL_BLOCKING_ORTHOGONAL_AXES,
    _STRUCTURAL_MESENCHYMAL_PRIMARY_TISSUES,
    _UNEXPECTED_LOW_GENE_LINEAGE,
)
from ._ontology import (
    _broad_lineage_for_code,
    _clean,
    _code_has_registry_ancestor,
    _code_lineage_token,
    _lineage_token,
    _orthogonal_axes_for_code,
    _primary_context_root_for_code,
    _primary_tissue_for_code,
    _primary_tissue_key_for_code,
    _registry_by_code,
    _registry_parent_chain,
    _registry_row_for_code,
    _row_bool,
    _safe_bool,
    _safe_float,
    _safe_int,
)
from ._models import (
    CancerTypeEvidence,
    _hypothesis,
)


def _candidate_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(row) for row in (analysis.get("candidate_trace") or [])]


def _candidate_support_by_code(analysis: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in _candidate_rows(analysis):
        code = _clean(row.get("code"))
        if code:
            out[code] = max(out.get(code, 0.0), _safe_float(row.get("support_fraction_of_top")))
    return out


def _coarse_reference_pairs(analysis: Mapping[str, Any]) -> list[tuple[str, float]]:
    signal = analysis.get("healthy_vs_tumor")
    cohorts = list(getattr(signal, "top_tcga_cohorts", None) or [])
    if not cohorts and isinstance(signal, Mapping):
        cohorts = list(signal.get("top_tcga_cohorts") or [])
    pairs: list[tuple[str, float]] = []
    for item in cohorts:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        code = _clean(str(item[0]).removesuffix("_TPM"))
        rho = _safe_float(item[1])
        if code and rho > 0:
            pairs.append((code, rho))
    return pairs


def _coarse_reference_support_by_code(analysis: Mapping[str, Any]) -> dict[str, float]:
    """Return observed correlations without manufacturing relative confidence.

    A weak 0.010 versus 0.009 match must remain weak rather than becoming
    1.0 versus 0.9 after normalization. The selecting composition path below
    owns the absolute-quality and specificity checks.
    """

    out: dict[str, float] = {}
    for code, rho in _coarse_reference_pairs(analysis):
        out[code] = max(out.get(code, 0.0), float(np.clip(rho, 0.0, 1.0)))
    return out


def _add_quality_gated_composition_context_features(
    hypotheses: dict[str, CancerTypeEvidence],
    analysis: Mapping[str, Any],
) -> None:
    """Admit credible raw cohort fits without normalizing weak noise.

    The resolved top cohort is owned by the selecting composition helper: if
    that helper blocks a cross-code promotion, this context pass must not add
    it back. Secondary cohorts are still useful independent evidence when
    their *own* absolute correlation is informative. A top cohort that agrees
    with the broad winner is also safe context because it cannot relabel the
    sample.
    """

    signal = analysis.get("healthy_vs_tumor")
    cancer_hint = _clean(
        _tissue_composition_signal_value(signal, "cancer_hint", "")
    ).lower()
    if cancer_hint not in {"tumor-consistent", "possibly-tumor"}:
        return
    resolved_top = _clean(_resolved_coarse_reference(analysis).get("code"))
    broad_top = _top_code(analysis)
    for code, rho in _coarse_reference_support_by_code(analysis).items():
        if rho < _COARSE_REFERENCE_MIN_RHO or code not in evidence_attr("_registry_by_code", _registry_by_code)():
            continue
        hypothesis = _hypothesis(hypotheses, code)
        if hypothesis.details.get(
            "coarse_reference_structural_tissue_only_ambiguity"
        ):
            # The selecting composition pass already established that this is
            # host/structural context rather than tumor identity. Do not
            # re-admit the same correlation through a generic context channel.
            continue
        if (
            code == resolved_top
            and code != broad_top
            and hypothesis.adjudication_axis_support(
                _ENTITY_CONSENSUS_COMPOSITION_AXIS
            )
            <= 0
        ):
            continue
        hypothesis.add_source("coarse_composition_reference")
        hypothesis.details["coarse_reference_context_rho"] = round(rho, 4)
        hypothesis.admit_adjudication_support(
            _ENTITY_CONSENSUS_COMPOSITION_AXIS,
            rho,
            selector="quality_gated_composition_context",
        )


def _tissue_composition_signal_value(
    signal: object,
    attr: str,
    default: Any = None,
) -> Any:
    if isinstance(signal, Mapping):
        return signal.get(attr, default)
    return getattr(signal, attr, default)


def _normal_tissue_score_by_name(analysis: Mapping[str, Any]) -> dict[str, float]:
    signal = analysis.get("healthy_vs_tumor")
    tissues = list(_tissue_composition_signal_value(signal, "top_normal_tissues", []) or [])
    out: dict[str, float] = {}
    for item in tissues:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        tissue = str(item[0] or "").strip().removesuffix("_nTPM")
        score = _safe_float(item[1])
        if tissue and score > 0:
            out[tissue] = max(out.get(tissue, 0.0), score)
    return out


def _structural_mesenchymal_tissue_only_ambiguity(
    *,
    top_code: str,
    resolved: Mapping[str, Any],
    margin: float,
    type_specific_count: int,
    primary_tissue_score: float,
) -> bool:
    return bool(
        _code_lineage_token(top_code) == "mesenchymal"
        and _clean(resolved.get("primary_tissue")).lower().replace(" ", "_")
        in _STRUCTURAL_MESENCHYMAL_PRIMARY_TISSUES
        and margin < _COARSE_REFERENCE_MIN_MARGIN
        and type_specific_count < _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS
        and primary_tissue_score >= _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT
        and not bool(resolved.get("tissue_tiebreak_applied"))
    )


def _resolved_coarse_reference(analysis: Mapping[str, Any]) -> dict[str, Any]:
    pairs = _coarse_reference_pairs(analysis)
    if not pairs:
        return {}
    top_code, top_rho = pairs[0]
    normal_scores = _normal_tissue_score_by_name(analysis)
    close = [
        (code, rho)
        for code, rho in pairs[:3]
        if float(top_rho - rho) <= _COARSE_REFERENCE_TISSUE_TIE_WINDOW
    ]
    selected_code = top_code
    selected_rho = top_rho
    tissue_tiebreak_applied = False
    selected_tissue = _primary_tissue_for_code(top_code)
    selected_tissue_score = _normal_tissue_lookup_score(normal_scores, selected_tissue)
    if len(close) > 1 and normal_scores:
        best = max(
            close,
            key=lambda item: (
                _normal_tissue_lookup_score(
                    normal_scores,
                    _primary_tissue_for_code(item[0]),
                ),
                item[1],
            ),
        )
        best_tissue = _primary_tissue_for_code(best[0])
        best_tissue_score = _normal_tissue_lookup_score(normal_scores, best_tissue)
        if (
            best[0] != top_code
            and best_tissue_score >= _COARSE_REFERENCE_MIN_TISSUE_TIE_SCORE
            and best_tissue_score
            >= selected_tissue_score + _COARSE_REFERENCE_TISSUE_TIE_MIN_DELTA
        ):
            selected_code, selected_rho = best
            selected_tissue = best_tissue
            selected_tissue_score = best_tissue_score
            tissue_tiebreak_applied = True
    second_rho = max((rho for code, rho in pairs if code != selected_code), default=0.0)
    # When the tissue tie-break deliberately picks a close non-top cohort, this
    # margin can be negative. Consumers must read it with tissue_tiebreak_applied.
    return {
        "code": selected_code,
        "rho": float(selected_rho),
        "top_code": top_code,
        "top_rho": float(top_rho),
        "second_rho": float(second_rho),
        "margin": float(selected_rho - second_rho),
        "primary_tissue": selected_tissue,
        "primary_tissue_score": float(selected_tissue_score),
        "tissue_tiebreak_applied": bool(tissue_tiebreak_applied),
        "close_codes": [code for code, _rho in close],
    }


def _same_tissue_close_coarse_codes(resolved: Mapping[str, Any]) -> list[str]:
    selected_code = _clean(resolved.get("code"))
    selected_tissue = _primary_tissue_key_for_code(selected_code)
    if not selected_code or not selected_tissue:
        return []
    out: list[str] = []
    for code in resolved.get("close_codes") or []:
        code = _clean(code)
        if (
            code
            and code != selected_code
            and _primary_tissue_key_for_code(code) == selected_tissue
        ):
            out.append(code)
    return out


def _marker_coherence(
    code: str,
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    code = _clean(code)
    if not code or not sample_tpm_by_symbol:
        return {}
    try:
        from ..tumor_type_ontology import tumor_type_sanity_check
    except ImportError:
        return {}
    try:
        sanity = tumor_type_sanity_check(code, sample_tpm_by_symbol)
    except Exception:  # noqa: BLE001
        evidence_attr("_LOGGER", _LOGGER).warning("tumor-type marker coherence failed for %s", code, exc_info=True)
        return {}
    if not sanity:
        return {}
    return {
        "code": _clean(sanity.get("code")),
        "status": _clean(sanity.get("status")),
        "detected": len(sanity.get("expected_high_detected") or []),
        "total": len(sanity.get("expected_high") or []),
        "unexpected_low_detected": len(sanity.get("expected_low_present") or []),
        "unexpected_low_genes": [
            _clean(row.get("gene") or row.get("symbol"))
            for row in (sanity.get("expected_low_present") or [])
            if _clean(row.get("gene") or row.get("symbol"))
        ],
        "required_for_consistent": _safe_int(
            sanity.get("required_high_for_consistent"),
            0,
        ),
        "detected_fraction": round(
            _safe_float(sanity.get("expected_high_detected_fraction")),
            4,
        ),
        "detected_genes": [
            _clean(row.get("gene") or row.get("symbol"))
            for row in (sanity.get("expected_high_detected") or [])
            if _clean(row.get("gene") or row.get("symbol"))
        ],
        "summary": sanity.get("summary") or "",
    }


def _marker_coherence_unexpected_low_count(coherence: Mapping[str, Any]) -> int:
    return _safe_int(coherence.get("unexpected_low_detected"), 0)


def _marker_coherence_unexpected_low_lineages(
    coherence: Mapping[str, Any],
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for gene in coherence.get("unexpected_low_genes") or []:
        gene = _clean(gene).upper()
        lineage = _UNEXPECTED_LOW_GENE_LINEAGE.get(gene)
        if lineage:
            out.setdefault(lineage, []).append(gene)
    return out


def _marker_coherence_selection_grade(coherence: Mapping[str, Any]) -> bool:
    status = _clean(coherence.get("status"))
    # Mixed means the positive lineage program is present but expected-low
    # genes are also seen, usually from background/TME; it should add caution,
    # not erase a coherent tumor-lineage call.
    return status in {"consistent", "mixed", "not_evaluable", ""}


def _marker_coherence_strong(coherence: Mapping[str, Any]) -> bool:
    status = _clean(coherence.get("status"))
    detected = _safe_int(coherence.get("detected"), 0)
    total = _safe_int(coherence.get("total"), 0)
    required = _safe_int(coherence.get("required_for_consistent"), 0)
    fraction = _safe_float(coherence.get("detected_fraction"))
    return bool(
        status in {"consistent", "mixed"}
        and total >= 4
        and detected >= max(required, 3)
        and fraction >= 0.75
        and _marker_coherence_unexpected_low_count(coherence) == 0
    )


def _marker_coherence_positive_complete(coherence: Mapping[str, Any]) -> bool:
    status = _clean(coherence.get("status"))
    detected = _safe_int(coherence.get("detected"), 0)
    total = _safe_int(coherence.get("total"), 0)
    required = _safe_int(coherence.get("required_for_consistent"), 0)
    fraction = _safe_float(coherence.get("detected_fraction"))
    return bool(
        status in {"consistent", "mixed"}
        and total >= 4
        and detected >= max(required, 3)
        and fraction >= 0.75
    )


def _permissive_background_expected_low_only(coherence: Mapping[str, Any]) -> bool:
    genes = [
        _clean(gene).upper()
        for gene in (coherence.get("unexpected_low_genes") or [])
        if _clean(gene)
    ]
    if not genes:
        return True
    return bool(
        len(genes) == 1
        and genes[0] in _PERMISSIVE_BACKGROUND_EXPECTED_LOW_GENES
    )


def _pan_signature_marker_program_selectable(coherence: Mapping[str, Any]) -> bool:
    """Return true when ranker marker evidence can admit a candidate.

    Positive marker completeness is stronger than isolated immune background.
    A single permissive expected-low immune marker (for example PTPRC) is kept
    as a caveat but does not erase a complete positive tumor program. Broader
    expected-low mixtures still stay contextual only.
    """

    return bool(
        _marker_coherence_positive_complete(coherence)
        and _permissive_background_expected_low_only(coherence)
    )


def _background_top_compartment_conflict(top: Mapping[str, Any]) -> str:
    """Return the centroid compartment when a background-like broad top conflicts.

    Background-like broad labels such as SARC can win by stromal/smooth-muscle
    expression. If the same candidate row carries a whole-profile compartment
    outside that lineage, downstream exact references should treat the
    background label as context rather than a report-scope anchor.
    """
    if not _is_background_like_candidate(top):
        return ""
    compartment_lineage = _lineage_token(top.get("centroid_coarse_lineage"))
    if not compartment_lineage:
        return ""
    top_lineage = _code_lineage_token(_clean(top.get("code")))
    if not top_lineage or top_lineage == compartment_lineage:
        return ""
    if "compartment_in_set" in top and _row_bool(top, "compartment_in_set", True):
        return ""
    return compartment_lineage


def _close_trace_candidate_for_lineage(
    rows: list[dict[str, Any]],
    lineage: str,
    *,
    min_support: float = 0.80,
) -> dict[str, Any]:
    lineage_token = _lineage_token(lineage)
    best: dict[str, Any] = {}
    best_support = 0.0
    for rank, row in enumerate(rows, start=1):
        code = _clean(row.get("code"))
        support = _safe_float(row.get("support_fraction_of_top"))
        if support <= 0 and rank == 1:
            support = 1.0
        if (
            code
            and support >= min_support
            and _code_lineage_token(code) == lineage_token
            and support > best_support
        ):
            best = dict(row)
            best_support = support
    return best


def _local_reference_unexpected_low_lineage_conflict(
    code: str,
    coherence: Mapping[str, Any],
    analysis: Mapping[str, Any],
    *,
    min_support: float = 0.60,
) -> dict[str, Any]:
    code_lineage = _broad_lineage_for_code(code)
    low_lineages = _marker_coherence_unexpected_low_lineages(coherence)
    if not code_lineage or not low_lineages:
        return {}
    rows = _candidate_rows(analysis)
    for lineage, genes in sorted(low_lineages.items()):
        if lineage == code_lineage:
            continue
        candidate = _close_trace_candidate_for_lineage(
            rows,
            lineage,
            min_support=min_support,
        )
        if candidate:
            return {
                "code": _clean(code),
                "code_lineage": code_lineage,
                "conflicting_lineage": lineage,
                "unexpected_low_genes": list(genes),
                "close_candidate": _clean(candidate.get("code")),
                "close_candidate_support": round(
                    _safe_float(candidate.get("support_fraction_of_top")),
                    4,
                ),
                "min_support": float(min_support),
            }
    return {}


def _crc_family_locked_against_non_crc_composition(
    *,
    broad_top_code: str,
    top_code: str,
    type_specific_count: int,
    analysis: Mapping[str, Any],
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    """Return context when a close CRC-family RNA call should not yield to site.

    COAD/READ/CRC subtype labels are intentionally allowed to mix up with one
    another, but a generic GI composition/reference signal should not move a
    tight CRC-family RNA call to another GI site unless that site contributes
    coherent marker evidence. This keeps host/normal tissue context from
    becoming a second cancer-type classifier.
    """
    if _code_has_registry_ancestor(top_code, _CRC_REGISTRY_ROOT):
        return {}
    broad_top_is_crc = _code_has_registry_ancestor(broad_top_code, _CRC_REGISTRY_ROOT)
    crc_candidate = _best_crc_family_trace_candidate(
        analysis,
        min_support=0.75 if broad_top_is_crc else _CRC_FAMILY_COMPETITOR_MIN_SUPPORT,
        min_family_support=0.0 if broad_top_is_crc else _CRC_FAMILY_COMPETITOR_MIN_FAMILY_SUPPORT,
    )
    if not crc_candidate:
        return {}
    support_by_code = _candidate_support_by_code(analysis)
    top_support = _safe_float(support_by_code.get(top_code))
    crc_support = _safe_float(crc_candidate.get("support_fraction_of_top"))
    if not broad_top_is_crc and top_support > 0 and crc_support < 0.95 * top_support:
        return {}
    marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(top_code, sample_tpm_by_symbol)
    if not broad_top_is_crc:
        if not marker_coherence:
            return {}
        if (
            _marker_coherence_strong(marker_coherence)
            and _marker_coherence_unexpected_low_count(marker_coherence) == 0
        ):
            return {}
    return {
        "broad_top_code": broad_top_code,
        "blocked_code": top_code,
        "blocked_code_support_fraction_of_top": round(float(top_support), 4),
        "blocked_code_marker_coherence": marker_coherence,
        "crc_candidates": [
            {
                "code": _clean(crc_candidate.get("code")),
                "support_fraction_of_top": round(float(crc_support), 4),
                "rank": _safe_int(crc_candidate.get("rank"), 0),
                "family_support": round(
                    _safe_float(crc_candidate.get("family_support")),
                    4,
                ),
            }
        ],
        "required_type_specific_hits": _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS,
        "observed_type_specific_hits": int(type_specific_count),
    }


def _best_crc_family_trace_candidate(
    analysis: Mapping[str, Any],
    *,
    min_support: float = _CRC_FAMILY_COMPETITOR_MIN_SUPPORT,
    min_family_support: float = _CRC_FAMILY_COMPETITOR_MIN_FAMILY_SUPPORT,
    max_rank: int = _CRC_FAMILY_COMPETITOR_MAX_RANK,
) -> dict[str, Any]:
    """Return the strongest close COAD/READ/CRC trace row with marker support."""

    best: dict[str, Any] = {}
    best_priority = 0.0
    for rank, row in enumerate(_candidate_rows(analysis), start=1):
        if rank > max_rank:
            break
        code = _clean(row.get("code"))
        if not code or not _code_has_registry_ancestor(code, _CRC_REGISTRY_ROOT):
            continue
        support = _safe_float(row.get("support_fraction_of_top"))
        family_support = _family_marker_support(row)
        if support < min_support or family_support < min_family_support:
            continue
        priority = support + 0.20 * family_support - 0.01 * rank
        if not best or priority > best_priority:
            best = {
                "code": code,
                "rank": rank,
                "support_fraction_of_top": round(float(support), 4),
                "signature_score": round(_safe_float(row.get("signature_score")), 4),
                "family_label": _clean(row.get("family_label")),
                "family_score": round(_safe_float(row.get("family_score")), 4),
                "family_support": round(float(family_support), 4),
                "min_support": float(min_support),
                "min_family_support": float(min_family_support),
            }
            best_priority = float(priority)
    return best


def _top_label_can_yield_to_crc_family(
    top: Mapping[str, Any],
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Context for a likely immune/background top label yielding to CRC evidence."""

    top_code = _clean(top.get("code"))
    if not top_code or _code_has_registry_ancestor(top_code, _CRC_REGISTRY_ROOT):
        return {}
    top_lineage = _code_lineage_token(top_code)
    if top_lineage != "hematolymphoid":
        return {}
    crc_candidate = _best_crc_family_trace_candidate(analysis)
    if not crc_candidate:
        return {}
    return {
        "competing_top_code": top_code,
        "competing_top_lineage": top_lineage,
        "competing_top_support_fraction_of_top": round(
            _safe_float(top.get("support_fraction_of_top")),
            4,
        ),
        "crc_candidate": crc_candidate,
        "reason": (
            "hematolymphoid top-ranked RNA context has a close CRC-family "
            "candidate with explicit family-marker support"
        ),
    }


def _mtc_neural_crest_conflict(
    *,
    top_code: str,
    support_by_code: Mapping[str, float],
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    """Return why an MTC RNA prompt is not specific enough in neural-crest context."""
    pcpg_support = max(
        float(top_code in _MTC_NEURAL_CREST_CONTEXT_CODES),
        max(
            (
                _safe_float(support_by_code.get(context_code))
                for context_code in _MTC_NEURAL_CREST_CONTEXT_CODES
            ),
            default=0.0,
        ),
    )
    if pcpg_support < 0.90:
        return {}
    anchors = {
        symbol: _safe_float(sample_tpm_by_symbol.get(symbol))
        for symbol, threshold in _MTC_SPECIFIC_ANCHOR_MIN_TPM.items()
        if _safe_float(sample_tpm_by_symbol.get(symbol)) >= threshold
    }
    if anchors:
        return {}
    competitors: list[dict[str, Any]] = []
    for competitor_code in _MTC_NEURAL_CREST_COMPETITOR_CODES:
        coherence = evidence_attr("_marker_coherence", _marker_coherence)(competitor_code, sample_tpm_by_symbol)
        if _marker_coherence_strong(coherence):
            competitors.append(
                {
                    "code": competitor_code,
                    "status": coherence.get("status"),
                    "detected": coherence.get("detected"),
                    "total": coherence.get("total"),
                    "detected_genes": coherence.get("detected_genes") or [],
                }
            )
    if not competitors:
        return {}
    return {
        "context_code": "PCPG",
        "context_support": round(float(pcpg_support), 4),
        "specific_anchor_thresholds": dict(_MTC_SPECIFIC_ANCHOR_MIN_TPM),
        "competing_marker_programs": competitors,
    }


def _hepb_adult_liver_context_conflict(
    *,
    top_code: str,
    context_codes: tuple[str, ...],
    support_by_code: Mapping[str, float],
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    """Return details when an HEPB reference lacks fetal-liver anchors.

    Adult LIHC and HEPB share liver/oncofetal markers such as AFP, GPC3,
    EPCAM, KRT8 and KRT18. When the broad RNA context is already coherent
    LIHC, the pediatric label needs at least one fetal-liver anchor before it
    replaces the adult liver call.
    """
    active_contexts = {
        code
        for code in context_codes
        if code in _HEPB_ADULT_LIVER_CONTEXT_CODES
        and _safe_float(support_by_code.get(code)) > 0
    }
    if top_code in _HEPB_ADULT_LIVER_CONTEXT_CODES:
        active_contexts.add(top_code)
    if not active_contexts:
        return {}
    context_support = max(
        (_safe_float(support_by_code.get(code)) for code in active_contexts),
        default=0.0,
    )
    if context_support < 0.75:
        return {}
    observed = {
        symbol: _safe_float(sample_tpm_by_symbol.get(symbol))
        for symbol in _HEPB_FETAL_ANCHOR_MIN_TPM
    }
    passing = {
        symbol: tpm
        for symbol, tpm in observed.items()
        if tpm >= _HEPB_FETAL_ANCHOR_MIN_TPM[symbol]
    }
    if passing:
        return {}
    return {
        "context_codes": sorted(active_contexts),
        "context_support": round(float(context_support), 4),
        "observed_anchor_tpm": {
            symbol: round(float(tpm), 3) for symbol, tpm in observed.items()
        },
        "anchor_thresholds": dict(_HEPB_FETAL_ANCHOR_MIN_TPM),
    }


def _local_reference_cross_lineage_conflict(
    code: str,
    context_codes: tuple[str, ...],
    coherence: Mapping[str, Any],
) -> dict[str, Any]:
    registry = evidence_attr("_registry_by_code", _registry_by_code)()
    code_family = _clean(registry.get(_clean(code), {}).get("family")).lower()
    context_families = {
        _clean(registry.get(_clean(context_code), {}).get("family")).lower()
        for context_code in context_codes
    }
    if code_family.startswith("cns-") and any(
        family.startswith("cns-") for family in context_families
    ):
        return {}
    code_lineage = _broad_lineage_for_code(code)
    context_lineages = {
        _broad_lineage_for_code(context_code)
        for context_code in context_codes
        if _broad_lineage_for_code(context_code)
    }
    if not code_lineage or not context_lineages or code_lineage in context_lineages:
        return {}
    total = _safe_int(coherence.get("total"), 0)
    if total <= 0:
        return {}
    status = _clean(coherence.get("status"))
    unexpected_low_count = _marker_coherence_unexpected_low_count(coherence)
    if (
        status in _LOCAL_REFERENCE_CROSS_LINEAGE_MARKER_STATUSES
        and unexpected_low_count <= 0
    ):
        return {}
    detected = _safe_int(coherence.get("detected"), 0)
    required = _safe_int(coherence.get("required_for_consistent"), 0)
    return {
        "code": _clean(code),
        "code_lineage": code_lineage,
        "context_codes": list(context_codes),
        "context_lineages": sorted(context_lineages),
        "marker_status": status or "not_evaluable",
        "detected": detected,
        "total": total,
        "required_for_consistent": required,
        "unexpected_low_detected": unexpected_low_count,
        "unexpected_low_genes": list(coherence.get("unexpected_low_genes") or []),
    }


def _local_reference_background_compartment_conflict(
    code: str,
    panel: Mapping[str, Any],
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Block mesenchymal exact references against an epithelial compartment.

    Mesenchymal programs can be real biology in an epithelial specimen, but
    they are often matched-normal/stromal signal. If the first-pass broad top
    is background-like, the whole-profile compartment points elsewhere, and a
    close candidate exists in that compartment, the local exact reference is
    annotation unless another selector supplies a more specific tumor anchor.
    """
    if _code_lineage_token(code) != "mesenchymal":
        return {}
    primary_tissue = _clean(panel.get("primary_tissue")).lower()
    rows = _candidate_rows(analysis)
    if not rows:
        return {}
    top = rows[0]
    compartment_lineage = _background_top_compartment_conflict(top)
    if not compartment_lineage:
        return {}
    close_candidate = _close_trace_candidate_for_lineage(
        rows[1:],
        compartment_lineage,
        min_support=0.80,
    )
    if not close_candidate:
        return {}
    return {
        "code": _clean(code),
        "local_reference_primary_tissue": primary_tissue,
        "background_top_code": _clean(top.get("code")),
        "background_top_family": _clean(top.get("family_label")),
        "centroid_compartment_lineage": compartment_lineage,
        "close_compartment_candidate": _clean(close_candidate.get("code")),
        "close_compartment_candidate_support": round(
            _safe_float(close_candidate.get("support_fraction_of_top")),
            4,
        ),
    }


def _strong_conflicting_coarse_reference(
    analysis: Mapping[str, Any],
    code: str,
) -> dict[str, Any]:
    resolved = _resolved_coarse_reference(analysis)
    if not resolved:
        return {}
    top_code = _clean(resolved.get("code"))
    top_rho = _safe_float(resolved.get("rho"))
    code = _clean(code)
    if not top_code or top_code == code or top_rho < _COARSE_REFERENCE_MIN_RHO:
        return {}
    signal = analysis.get("healthy_vs_tumor")
    cancer_hint = _clean(
        _tissue_composition_signal_value(signal, "cancer_hint", "")
    ).lower()
    if cancer_hint not in {"tumor-consistent", "possibly-tumor"}:
        return {}
    fit_quality = analysis.get("fit_quality") or {}
    fit_label = ""
    if isinstance(fit_quality, Mapping):
        fit_label = _clean(fit_quality.get("label")).lower()
    if fit_label not in {"weak", "ambiguous"}:
        return {}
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
    if (
        tissue_only_same_tissue_ambiguity
        and _primary_tissue_key_for_code(code)
        == _primary_tissue_key_for_code(top_code)
    ):
        return {}
    if structural_tissue_only_ambiguity:
        return {}
    if (
        margin < _COARSE_REFERENCE_MIN_MARGIN
        and type_specific_count < _COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS
        and primary_tissue_score < _COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT
        and not bool(resolved.get("tissue_tiebreak_applied"))
    ):
        return {}
    return {
        "code": top_code,
        "rho": round(float(top_rho), 4),
        "second_rho": round(float(second_rho), 4),
        "margin": round(float(margin), 4),
        "type_specific_hit_count": type_specific_count,
        "fit_label": fit_label,
        "primary_tissue": resolved.get("primary_tissue") or "",
        "primary_tissue_score": round(primary_tissue_score, 4),
        "same_tissue_close_codes": list(same_tissue_close_codes),
        "tissue_tiebreak_applied": bool(resolved.get("tissue_tiebreak_applied")),
    }


def _top_coarse_reference_code(analysis: Mapping[str, Any]) -> str:
    pairs = _coarse_reference_pairs(analysis)
    return pairs[0][0] if pairs else ""


def _context_support_by_code(analysis: Mapping[str, Any]) -> dict[str, float]:
    out = _candidate_support_by_code(analysis)
    for code, support in _coarse_reference_support_by_code(analysis).items():
        out[code] = max(out.get(code, 0.0), support)
    return out


def _top_code(analysis: Mapping[str, Any]) -> str:
    rows = _candidate_rows(analysis)
    if rows:
        return _clean(rows[0].get("code"))
    return _clean(analysis.get("cancer_type"))


def _primary_context_codes(analysis: Mapping[str, Any]) -> tuple[str, ...]:
    codes: list[str] = []
    for code in (_top_code(analysis),):
        if code and code not in codes:
            codes.append(code)
    top_coarse = _top_coarse_reference_code(analysis)
    if top_coarse and top_coarse not in codes:
        codes.append(top_coarse)
    return tuple(codes)


def _broad_coarse_consensus_context(analysis: Mapping[str, Any]) -> str:
    top = _top_code(analysis)
    top_coarse = _top_coarse_reference_code(analysis)
    if top and top == top_coarse:
        return top
    return ""


def _adcc_breast_program_conflict(
    sample_tpm_by_gene_id: Mapping[str, float],
    analysis: Mapping[str, Any],
    *,
    myb_tpm: float,
) -> dict[str, Any]:
    """Return mammary-program conflict evidence for no-fusion ADCC RNA calls.

    This is intentionally a combined-program veto, not a single-marker
    exception: ADCC can still be RNA-provisional without a fusion when the
    sample matches the exact ADCC cohort cleanly, but exact-reference support
    should not override a coherent conventional mammary program in
    BRCA-compatible expression context without direct fusion support.
    """
    if not sample_tpm_by_gene_id:
        return {}
    brca_context_support = _safe_float(_context_support_by_code(analysis).get("BRCA"))
    if brca_context_support < _ADCC_LOW_MYB_BASAL_BREAST_MIN_BRCA_CONTEXT:
        return {}
    try:
        from ..lineage_panels import LINEAGE_PANELS, score_panel
    except ImportError:
        return {}
    panels = {
        p.name: p
        for p in LINEAGE_PANELS
        if p.name in {"BRCA_BASAL", "BRCA_LUMINAL"}
    }
    if not panels:
        return {}
    try:
        evidence_by_panel = {
            name: score_panel(panel, sample_tpm_by_gene_id)
            for name, panel in panels.items()
        }
    except Exception:  # noqa: BLE001
        evidence_attr("_LOGGER", _LOGGER).warning(
            "BRCA conflict check failed; continuing without ADCC veto",
            exc_info=True,
        )
        return {}

    evidence = evidence_by_panel.get("BRCA_BASAL")
    if (
        myb_tpm < _ADCC_PROMOTING_MIN_MYB_TPM
        and evidence is not None
        and _safe_float(evidence.score) >= _ADCC_LOW_MYB_BASAL_BREAST_MIN_SCORE
    ):
        return {
            "program": evidence.panel_name,
            "score": round(_safe_float(evidence.score), 4),
            "brca_context_support": round(float(brca_context_support), 4),
            "rationale": evidence.rationale,
            "reason": "low_myb_basal_mammary",
        }

    evidence = evidence_by_panel.get("BRCA_LUMINAL")
    if evidence is None:
        return {}
    score = _safe_float(evidence.score)
    positive_hits = len(getattr(evidence, "high_hits", ()) or ())
    if (
        score < _ADCC_LUMINAL_BREAST_MIN_SCORE
        or positive_hits < _ADCC_LUMINAL_BREAST_MIN_POSITIVE_HITS
    ):
        return {}
    return {
        "program": evidence.panel_name,
        "score": round(score, 4),
        "positive_hits": positive_hits,
        "brca_context_support": round(float(brca_context_support), 4),
        "rationale": evidence.rationale,
        "reason": "luminal_mammary_program",
    }


def _normal_tissue_lookup_score(
    scores_by_name: Mapping[str, float],
    tissue: str,
) -> float:
    tissue = _clean(tissue).lower()
    if not tissue:
        return 0.0
    normalized_scores = {
        _clean(name).lower(): _safe_float(score)
        for name, score in scores_by_name.items()
    }
    variants = {
        tissue,
        tissue.replace("_", " "),
        tissue.replace(" ", "_"),
    }
    return max(
        (normalized_scores.get(variant, 0.0) for variant in variants),
        default=0.0,
    )


def _strong_fusion_defined_rna_surrogate(
    code: str,
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    markers = _FUSION_DEFINED_STRONG_RNA_SURROGATES.get(_clean(code), ())
    if not markers:
        return {}
    best_gene = ""
    best_tpm = 0.0
    best_threshold = 0.0
    for gene, threshold in markers:
        tpm = _safe_float(sample_tpm_by_symbol.get(gene))
        if tpm > best_tpm:
            best_gene = gene
            best_tpm = tpm
            best_threshold = float(threshold)
    return {
        "strong": bool(best_gene and best_tpm >= best_threshold),
        "gene": best_gene,
        "tpm": round(float(best_tpm), 4),
        "threshold_tpm": round(float(best_threshold), 4),
        "markers": [
            {"gene": gene, "threshold_tpm": threshold}
            for gene, threshold in markers
        ],
    }


def _fusion_driver_gene_sets(driver: str) -> tuple[frozenset[str], ...]:
    """Return alternative expected gene sets for a registry driver string."""
    alternatives: list[frozenset[str]] = []
    for part in re.split(r"[;,]", _clean(driver).upper()):
        genes = frozenset(
            gene
            for gene in _FUSION_DRIVER_GENE_RE.findall(part)
            if gene not in {"FUSION", "REARRANGEMENT", "TRANSLOCATION"}
        )
        if genes:
            alternatives.append(genes)
    return tuple(alternatives)


def _fusion_record_genes(record: Any) -> frozenset[str]:
    values: list[Any] = []
    if isinstance(record, Mapping):
        values.extend(
            record.get(key)
            for key in ("gene_a", "gene_b", "pair", "pair_key", "raw_name")
        )
    else:
        values.extend(
            getattr(record, key, "")
            for key in ("gene_a", "gene_b", "pair_key", "raw_name")
        )
        pair = getattr(record, "pair", "")
        if pair:
            values.append(pair)
    genes: set[str] = set()
    for value in values:
        for gene in _FUSION_DRIVER_GENE_RE.findall(str(value or "").upper()):
            if gene not in {"FUSION", "GENE"}:
                genes.add(gene)
    return frozenset(genes)


def _fusion_input_missing_expected_driver(
    *,
    driver: str,
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a blocker when supplied fusion evidence excludes a driver.

    RNA-only expression references for fusion-driven entities are allowed when
    no fusion data were supplied. Once a fusion file is supplied, absence of
    the expected driver genes is treated as negative evidence for that
    fusion-driven refinement unless a direct fusion rule already selected it.
    """
    if not analysis.get("fusion_inputs_supplied"):
        return {}
    expected_sets = _fusion_driver_gene_sets(driver)
    if not expected_sets:
        return {}
    records = tuple(analysis.get("fusion_records") or ())
    observed_sets = tuple(_fusion_record_genes(record) for record in records)
    for expected in expected_sets:
        if any(expected.issubset(observed) for observed in observed_sets):
            return {}
    return {
        "expected_driver": _clean(driver),
        "expected_gene_sets": [sorted(genes) for genes in expected_sets],
        "observed_gene_sets": [sorted(genes) for genes in observed_sets],
        "fusion_record_count": len(records),
    }


def _fusion_input_missing_expected_driver_reason(
    conflict: Mapping[str, Any],
) -> str:
    driver = _clean(conflict.get("expected_driver")) or "the expected driver"
    record_count = int(_safe_float(conflict.get("fusion_record_count")))
    return (
        "fusion-driven expression reference is not allowed to select because "
        f"fusion input was supplied ({record_count} parsed call"
        f"{'' if record_count == 1 else 's'}) but did not contain {driver}"
    )


def _unconfirmed_fusion_defined_context_conflict(
    *,
    code: str,
    context_codes: tuple[str, ...],
    primary_tissue: str,
    analysis: Mapping[str, Any],
    sample_tpm_by_symbol: Mapping[str, float],
) -> dict[str, Any]:
    """Return native-context conflict for fusion-defined RNA refinements.

    A fusion-defined fine label may refine a broad fallback cohort without
    direct fusion evidence when the RNA surrogate is very specific, or when
    the sample itself has expression support for the fine label's primary
    tissue. It should not override a broad/coarse native-context consensus on
    ordinary lineage/background expression alone.
    """
    code = _clean(code)
    if code not in _FUSION_DEFINED_STRONG_RNA_SURROGATES:
        return {}
    consensus_context = _broad_coarse_consensus_context(analysis)
    if (
        not consensus_context
        or consensus_context == code
        or consensus_context not in context_codes
    ):
        return {}
    surrogate = _strong_fusion_defined_rna_surrogate(code, sample_tpm_by_symbol)
    if surrogate.get("strong"):
        return {}

    normal_scores = _normal_tissue_score_by_name(analysis)
    native_tissue = _primary_tissue_for_code(consensus_context)
    native_score = _normal_tissue_lookup_score(normal_scores, native_tissue)
    fine_score = _normal_tissue_lookup_score(normal_scores, primary_tissue)
    fine_primary_tissue_supported = bool(
        fine_score >= _FUSION_DEFINED_NATIVE_TISSUE_MIN_SCORE
        and fine_score + _FUSION_DEFINED_NATIVE_TISSUE_TIE_WINDOW >= native_score
    )
    if fine_primary_tissue_supported:
        return {}
    return {
        "code": code,
        "consensus_context": consensus_context,
        "native_tissue": native_tissue,
        "native_tissue_score": round(float(native_score), 4),
        "fine_primary_tissue": primary_tissue,
        "fine_primary_tissue_score": round(float(fine_score), 4),
        "fine_primary_tissue_supported": bool(fine_primary_tissue_supported),
        "surrogate": surrogate,
    }


def _fusion_defined_context_conflict_reason(
    conflict: Mapping[str, Any],
) -> str:
    code = _clean(conflict.get("code")) or "fusion-defined label"
    context = _clean(conflict.get("consensus_context")) or "native context"
    surrogate = conflict.get("surrogate") or {}
    gene = _clean(surrogate.get("gene")) or "driver-axis"
    tpm = _safe_float(surrogate.get("tpm"))
    threshold = _safe_float(surrogate.get("threshold_tpm"))
    return (
        f"unconfirmed fusion-defined {code} RNA refinement conflicts with a "
        f"native {context} broad/coarse expression consensus; direct fusion "
        f"evidence or strong {gene} RNA surrogate is required "
        f"({gene} {tpm:.1f} TPM < {threshold:.1f} TPM)"
    )


def _context_support_for_code_or_parent(
    code: str,
    support_by_code: Mapping[str, float],
) -> tuple[float, str]:
    code = _clean(code)
    for candidate in (code, *_registry_parent_chain(code)):
        support = _safe_float(support_by_code.get(candidate))
        if support > 0:
            return support, candidate
    return 0.0, ""


def _raw_signature_support(hypothesis: CancerTypeEvidence) -> float:
    """Signature-only support, falling back for legacy/test callers."""

    if "signature_score" in hypothesis.details:
        return _safe_float(hypothesis.details.get("signature_score"))
    return _safe_float(hypothesis.broad_rna_support)


def _persistent_report_label_blockers(
    hypothesis: CancerTypeEvidence,
) -> tuple[str, ...]:
    """Return vetoes that expression-only adjudication must never clear.

    Ordinary admission blockers can be overcome by genuinely independent RNA
    evidence. Explicit molecular negatives, registry-declared orthogonal
    states, and curated mutually exclusive identity conflicts cannot be
    cleared by a stronger generic expression score. Keep this structural so a
    later selector cannot accidentally erase a safety decision by calling
    ``consider_for_report_label(can_select=True)``.
    """

    if hypothesis.direct_fusion_support > 0:
        return ()
    from ..cancer_type_policy import (
        SARCOMA_IDENTITY_REASON,
        requires_independent_sarcoma_identity,
    )
    details = hypothesis.details
    registry_row = _registry_row_for_code(hypothesis.cancer_type)
    declared_blockers = details.get("hard_report_label_blockers") or ()
    if isinstance(declared_blockers, str):
        declared_blockers = (declared_blockers,)
    blockers = [
        _clean(reason)
        for reason in declared_blockers
        if _clean(reason)
    ]
    if requires_independent_sarcoma_identity(hypothesis.cancer_type):
        blockers.append(SARCOMA_IDENTITY_REASON)
    if registry_row and not _safe_bool(
        registry_row.get("is_classification_target"),
        default=True,
    ):
        blockers.append(
            f"{hypothesis.cancer_type} is registry-declared as a hypothesis/"
            "context code rather than a classification target; direct "
            "molecular evidence is required before it can become the report "
            "label"
        )
    if details.get("local_reference_explicit_negative_fusion"):
        conflict = details.get("local_reference_explicit_negative_fusion_details") or {}
        blockers.append(
            _fusion_input_missing_expected_driver_reason(conflict)
            if isinstance(conflict, Mapping)
            else "fusion-driven expression reference conflicts with supplied fusion evidence"
        )
    orthogonal_axes = _orthogonal_axes_that_block_report_label(
        hypothesis.cancer_type
    )
    if orthogonal_axes and not _rare_marker_channel_admitted(hypothesis):
        axes = ", ".join(
            sorted({_clean(axis.get("axis")) for axis in orthogonal_axes})
        )
        blockers.append(
            f"{hypothesis.cancer_type} encodes orthogonal molecular/status "
            f"state ({axes}); direct molecular evidence is required before "
            "that state can become the report label"
        )
    return tuple(dict.fromkeys(blockers))


def _family_marker_support(row: Mapping[str, Any]) -> float:
    score = _safe_float(row.get("family_score"))
    if score <= 0:
        return 0.0
    return float(min(score / 0.5, 1.0))


def _is_background_like_candidate(row: Mapping[str, Any]) -> bool:
    # ``family_label`` describes the expression program that drove this row,
    # not the registry lineage of its code.  A mesenchymal program attached to
    # an epithelial code (for example UCS) is precisely the situation where
    # the broad label may be tracking background rather than tumor identity.
    return _clean(row.get("family_label")) in _BACKGROUND_LIKE_FAMILIES


def _analysis_has_expression_concentration_warning(analysis: Mapping[str, Any]) -> bool:
    """Whether broad whole-profile calls should be treated as technically fragile."""

    def _level_is_concentrated(value: Any) -> bool:
        return _clean(value).lower() in {"high", "extreme"}

    def _flags_have_concentration(flags: Any) -> bool:
        return any(
            "concentration" in str(flag).lower()
            or "dominated by a tiny transcript set" in str(flag).lower()
            for flag in (flags or [])
        )

    for key in ("expression_scale_qc", "raw_expression_scale_qc"):
        scale_qc = analysis.get(key)
        if not isinstance(scale_qc, Mapping):
            continue
        if _level_is_concentrated(
            scale_qc.get("expression_concentration_level")
            or scale_qc.get("concentration_level")
        ):
            return True
        if _flags_have_concentration(scale_qc.get("warnings")):
            return True
        if _safe_float(scale_qc.get("top_gene_share_of_total_tpm")) >= 0.20:
            return True

    sample_context = analysis.get("sample_context")
    if isinstance(sample_context, Mapping):
        signals = sample_context.get("signals") or {}
        flags = sample_context.get("flags") or []
    else:
        signals = getattr(sample_context, "signals", {}) if sample_context is not None else {}
        flags = getattr(sample_context, "flags", []) if sample_context is not None else []
    if isinstance(signals, Mapping):
        if _level_is_concentrated(signals.get("expression_concentration_level")):
            return True
        if _safe_float(signals.get("top_gene_share_of_total_tpm")) >= 0.20:
            return True
    if _flags_have_concentration(flags):
        return True

    quality = analysis.get("quality")
    if isinstance(quality, Mapping) and _flags_have_concentration(
        quality.get("filtered_flags") or quality.get("flags")
    ):
        return True
    return False


def _analysis_has_expression_lineage_conflict(analysis: Mapping[str, Any]) -> bool:
    """Whether decomposition says the selected code and expression lineage diverge."""

    def _mapping_has_conflict(payload: Any) -> bool:
        if not isinstance(payload, Mapping):
            return False
        if _safe_bool(payload.get("lineage_conflict"), default=False):
            return True
        expression_lineage = _clean(
            payload.get("expression_lineage_compartment")
            or payload.get("expression_lineage")
            or payload.get("compartment")
        ).lower()
        code_lineage = _clean(
            payload.get("lineage_compartment")
            or payload.get("code_lineage")
            or payload.get("expected_lineage_compartment")
            or payload.get("expected_lineage")
        ).lower()
        return bool(
            expression_lineage
            and code_lineage
            and expression_lineage != code_lineage
        )

    if _mapping_has_conflict(analysis):
        return True
    purity = analysis.get("purity")
    if _mapping_has_conflict(purity):
        return True
    if isinstance(purity, Mapping):
        components = purity.get("components")
        if _mapping_has_conflict(components):
            return True
        if isinstance(components, Mapping):
            for key in ("decomposition", "expression_decomposition"):
                if _mapping_has_conflict(components.get(key)):
                    return True
        for key in ("decomposition", "expression_decomposition"):
            if _mapping_has_conflict(purity.get(key)):
                return True
    for key in ("decomposition", "expression_decomposition"):
        if _mapping_has_conflict(analysis.get(key)):
            return True
    return False


def _marker_status_rank(status: str) -> int:
    return {"consistent": 3, "partial": 2, "mixed": 1, "weak": 0}.get(
        str(status or "").strip(),
        0,
    )


def _centroid_and_confidence(sample_tpm_by_symbol: Mapping[str, float]):
    """``(centroid_correlations Series, compartment-confident bool)`` for selection, or ``(None, False)``.

    One whole-profile centroid pass, used by ``_pick_selected`` to corroborate the selectable
    hypotheses. Fail-open (``(None, False)``) so selection simply falls back to authority priority
    on any error.
    """
    if not sample_tpm_by_symbol:
        return None, False
    try:
        from ..cancer_type_centroid import centroid_correlations, compartment_call

        cen = centroid_correlations(sample_tpm_by_symbol)
        comp = compartment_call(sample_tpm_by_symbol, _corr=cen)
        return cen, bool(comp.get("confident"))
    except Exception:  # noqa: BLE001
        return None, False


def _centroid_supports_for_hypotheses(
    hypotheses: Mapping[str, CancerTypeEvidence],
    cen,
) -> dict[str, float]:
    if cen is None or not len(cen):
        return {}
    raw: dict[str, float] = {}
    for code, hypothesis in hypotheses.items():
        centroid_codes = [
            code,
            hypothesis.reference_cancer_type,
            hypothesis.expression_reference_cancer_type,
            hypothesis.related_context_code,
            hypothesis.details.get("winning_subtype"),
            hypothesis.details.get("winning_subtype_from_candidate_trace"),
        ]
        # Aggregate registry entities (for example CRC) may not have their own
        # centroid because their observed references live at child cohorts
        # (COAD and READ). Roll those loadable descendants up for the entity
        # comparison while keeping the final label at the parent.
        centroid_codes.extend(
            centroid_code
            for centroid_code in getattr(cen, "index", ())
            if _code_has_registry_ancestor(_clean(centroid_code), code)
        )
        best_rho = float("nan")
        for centroid_code in centroid_codes:
            cleaned = _clean(centroid_code)
            if not cleaned or "," in cleaned:
                continue
            try:
                rho = float(cen.get(cleaned, float("nan")))
            except (TypeError, ValueError):
                rho = float("nan")
            if rho == rho and (best_rho != best_rho or rho > best_rho):
                best_rho = rho
        if best_rho == best_rho:
            raw[code] = best_rho
    if not raw:
        return {}
    top = max(raw.values())
    return {
        code: float(np.clip(1.0 - max(0.0, top - rho) / 0.08, 0.0, 1.0))
        for code, rho in raw.items()
    }


def _weak_non_crc_fused_call_conflicts_with_crc_family(
    hypothesis: CancerTypeEvidence,
    features: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the close CRC competitor context for a weak non-CRC epithelial call."""

    if _code_has_registry_ancestor(hypothesis.cancer_type, _CRC_REGISTRY_ROOT):
        return {}
    if _code_lineage_token(hypothesis.cancer_type) != "epithelial":
        return {}
    competitor = hypothesis.details.get("pan_cancer_signature_crc_family_competitor")
    if not isinstance(competitor, Mapping):
        return {}
    competitor_support = _safe_float(competitor.get("support_fraction_of_top"))
    if competitor_support <= 0:
        return {}
    if hypothesis.broad_rna_support > 0 and competitor_support < (
        0.90 * hypothesis.broad_rna_support
    ):
        return {}
    learned = _safe_float(features.get("learned_expression_probability"))
    learned_entity = _safe_float(features.get("learned_expression_entity_support"))
    learned_margin = _safe_float(features.get("learned_expression_margin"))
    learned_is_weak = bool(
        learned < _LEARNED_EXPRESSION_MIN_PROBABILITY
        or learned_entity < _LEARNED_EXPRESSION_MIN_PROBABILITY
        or learned_margin < _FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_MARGIN
    )
    if not learned_is_weak:
        return {}
    marker_status = _clean(
        features.get("pan_cancer_signature_marker_status")
    ).lower()
    marker_unexpected_low = _safe_int(
        features.get("pan_cancer_signature_marker_unexpected_low_count"),
        0,
    )
    marker_mixed = bool(marker_unexpected_low > 0 or "mixed" in marker_status)
    if not marker_mixed:
        return {}
    return {
        "candidate_code": hypothesis.cancer_type,
        "candidate_support_fraction_of_top": round(
            float(hypothesis.broad_rna_support),
            4,
        ),
        "candidate_learned_probability": round(float(learned), 4),
        "candidate_learned_entity_support": round(float(learned_entity), 4),
        "candidate_learned_margin": round(float(learned_margin), 4),
        "candidate_marker_status": marker_status,
        "candidate_unexpected_low_marker_count": int(marker_unexpected_low),
        "supporting_candidate": dict(competitor),
        "abstention_code": _CRC_REGISTRY_ROOT,
    }


def _ranker_context_row_is_primary_like(
    row: Mapping[str, Any],
    *,
    candidate_code: str,
) -> bool:
    code = _clean(row.get("code"))
    if not code:
        return False
    if _is_background_like_candidate(row):
        return False
    row_lineage = _code_lineage_token(code)
    candidate_lineage = _code_lineage_token(candidate_code)
    # Heme/immune top rows often reflect sample composition. Do not let them
    # block solid-tumor candidates unless the candidate is also heme-lineage.
    if (
        row_lineage == "hematolymphoid"
        and candidate_lineage
        and candidate_lineage != row_lineage
    ):
        return False
    return True


def _dominant_primary_context_competitor(
    hypothesis: CancerTypeEvidence,
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a stronger ranker primary context that conflicts with a fused call."""

    candidate_code = hypothesis.cancer_type
    candidate_context = _primary_context_root_for_code(candidate_code)
    if not candidate_context:
        return {}
    candidate_support = _safe_float(hypothesis.broad_rna_support)
    context_support = candidate_support
    for rank, row in enumerate(_candidate_rows(analysis), start=1):
        code = _clean(row.get("code"))
        if not code:
            continue
        if _primary_context_root_for_code(code) != candidate_context:
            continue
        support = _safe_float(row.get("support_fraction_of_top"))
        if support <= 0 and rank == 1:
            support = 1.0
        context_support = max(context_support, support)
    best: dict[str, Any] = {}
    best_priority = 0.0
    for rank, row in enumerate(_candidate_rows(analysis), start=1):
        code = _clean(row.get("code"))
        if not code or not _ranker_context_row_is_primary_like(
            row,
            candidate_code=candidate_code,
        ):
            continue
        support = _safe_float(row.get("support_fraction_of_top"))
        if support <= 0 and rank == 1:
            support = 1.0
        if support < _PRIMARY_CONTEXT_DOMINANCE_MIN_SUPPORT:
            continue
        context = _primary_context_root_for_code(code)
        if not context or context == candidate_context:
            continue
        if (
            context_support > 0
            and context_support
            >= _PRIMARY_CONTEXT_DOMINANCE_MIN_RATIO * support
        ):
            continue
        priority = support - 0.01 * rank
        if not best or priority > best_priority:
            best = {
                "code": code,
                "context": context,
                "rank": rank,
                "support_fraction_of_top": round(float(support), 4),
                "candidate_code": candidate_code,
                "candidate_context": candidate_context,
                "candidate_support_fraction_of_top": round(
                    float(candidate_support),
                    4,
                ),
                "candidate_context_support_fraction_of_top": round(
                    float(context_support),
                    4,
                ),
                "min_support": _PRIMARY_CONTEXT_DOMINANCE_MIN_SUPPORT,
                "min_ratio": _PRIMARY_CONTEXT_DOMINANCE_MIN_RATIO,
            }
            best_priority = float(priority)
    return best


def _orthogonal_axes_that_block_report_label(code: str) -> list[dict[str, Any]]:
    axes = _orthogonal_axes_for_code(code)
    return [
        axis
        for axis in axes
        if _clean(axis.get("axis")) in _REPORT_LABEL_BLOCKING_ORTHOGONAL_AXES
        # Registry metadata can describe an etiologic property of a base
        # diagnosis itself (for example, HPV is defining for CESC). That is
        # report context, not a child status label to strip away. Orthogonal
        # axes block selection only when the registry supplies a distinct
        # diagnosis node that can carry the state.
        and bool(_clean(axis.get("parent_code")))
        and _clean(axis.get("base_code")) != _clean(axis.get("code"))
    ]


def _rare_marker_channel_admitted(hypothesis: CancerTypeEvidence) -> bool:
    """Whether rare-marker evidence can contribute as an admitted evidence channel."""

    return bool(
        hypothesis.can_select_report_label
        and hypothesis.rna_marker_support > 0
        and "rare_marker" in hypothesis.evidence_sources
        and hypothesis.details.get("rare_marker_can_select")
    )


def _apply_nutm_adcc_surrogate_conflict(
    hypotheses: dict[str, CancerTypeEvidence],
) -> None:
    """Withhold a no-fusion ADCC label when an admitted NUTM1 axis conflicts.

    The ADCC local-reference panel can score highly on MYB and NFIB in a NUT
    carcinoma. The curated NUTM/squamous pair instead uses ectopic NUTM1 as
    its discriminator. Require a strong, context-admitted NUTM hypothesis;
    a directly observed ADCC fusion remains definitive.
    """

    nutm = hypotheses.get("NUTM")
    adcc = hypotheses.get("ADCC")
    if nutm is None or adcc is None or adcc.direct_fusion_support > 0:
        return
    anchor = nutm.details.get("fusion_defined_rna_anchor") or {}
    if not (
        nutm.can_select_report_label
        and nutm.details.get("rare_marker_can_select")
        and anchor.get("strong")
        and _clean(anchor.get("gene")) == "NUTM1"
    ):
        return
    reason = (
        "no-fusion ADCC RNA label conflicts with a strong NUTM1 surrogate "
        "in an admitted NUT carcinoma expression context"
    )
    declared = adcc.details.get("hard_report_label_blockers") or ()
    blockers: list[Any] = [declared] if isinstance(declared, str) else list(declared)
    if reason not in blockers:
        blockers.append(reason)
    adcc.details["hard_report_label_blockers"] = blockers
    adcc.details["nutm1_competitor_conflict"] = {
        "competitor_code": "NUTM",
        "gene": "NUTM1",
        "tpm": anchor.get("tpm"),
        "threshold_tpm": anchor.get("threshold_tpm"),
        "context_codes": nutm.details.get("context_codes") or [],
    }
