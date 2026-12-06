"""Cached local expression reference panels and cohort median lookups."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ._facade import evidence_attr
from ._constants import (
    _LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR,
    _LOCAL_REFERENCE_CONTEXT_CODES_BY_FAMILY,
    _LOCAL_REFERENCE_FAMILY_SPECIFICITY_PRIORITY_BONUS,
    _LOCAL_REFERENCE_GENERIC_ANCHOR_MARKERS,
    _LOCAL_REFERENCE_HIGH_CONFIDENCE_BURDEN_RATIO,
    _LOCAL_REFERENCE_HIGH_CONFIDENCE_CONTEXT_SUPPORT,
    _LOCAL_REFERENCE_HIGH_CONFIDENCE_MARKER_FRACTION,
    _LOCAL_REFERENCE_HIGH_CONFIDENCE_SUPPORT,
    _LOCAL_REFERENCE_MIN_LOG2_VS_PAN,
    _LOCAL_REFERENCE_MIN_TPM,
    _LOCAL_REFERENCE_NEAR_TOP_CONTEXT_MIN_SUPPORT,
    _LOCAL_REFERENCE_NEAR_TOP_MAX_TOP_RATIO,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_BLOCKED_LINEAGES_BY_PRIMARY_TISSUE,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_BURDEN_RATIO,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_MARKER_FRACTION,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_FRACTION,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_MARKERS,
    _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SUPPORT,
    _LOCAL_REFERENCE_SKIP_FAMILIES,
    _LOCAL_REFERENCE_TOP_MARKERS,
    _LOGGER,
)
from ._ontology import (
    _broad_lineage_for_code,
    _clean,
    _registry_by_code,
    _safe_float,
    _safe_int,
)
from ._context_conflicts import (
    _broad_coarse_consensus_context,
    _marker_coherence_positive_complete,
    _top_code,
)


def _matched_local_reference_context(
    context_codes: tuple[str, ...],
    primary_contexts: tuple[str, ...],
    support_by_code: Mapping[str, float],
    *,
    context_is_top: bool,
) -> str:
    if context_is_top:
        primary_match = next(
            (context for context in primary_contexts if context in context_codes),
            "",
        )
        if primary_match:
            return primary_match
    return max(
        context_codes,
        key=lambda context_code: _safe_float(support_by_code.get(context_code)),
    )


def _near_top_context_is_supported(
    context_codes: tuple[str, ...],
    support_by_code: Mapping[str, float],
    analysis: Mapping[str, Any],
    *,
    local_support: float,
    allow_consensus_override: bool = False,
) -> bool:
    if local_support < 0.90:
        return False
    consensus_context = _broad_coarse_consensus_context(analysis)
    if (
        consensus_context
        and consensus_context not in context_codes
    ):
        if not allow_consensus_override:
            return False
        consensus_lineage = _broad_lineage_for_code(consensus_context)
        if not consensus_lineage:
            return False
        if not any(
            _broad_lineage_for_code(context_code) == consensus_lineage
            for context_code in context_codes
        ):
            return False
    top = _top_code(analysis)
    top_support = _safe_float(support_by_code.get(top))
    if not top or top_support <= 0:
        return False
    context_support = max(
        (_safe_float(support_by_code.get(context_code)) for context_code in context_codes),
        default=0.0,
    )
    if context_support < _LOCAL_REFERENCE_NEAR_TOP_CONTEXT_MIN_SUPPORT:
        return False
    return (top_support / max(context_support, 1e-9)) <= _LOCAL_REFERENCE_NEAR_TOP_MAX_TOP_RATIO


def _is_high_confidence_local_reference(
    *,
    context_support: float,
    marker_fraction: float,
    burden_ratio: float,
    local_support: float,
) -> bool:
    return (
        local_support >= _LOCAL_REFERENCE_HIGH_CONFIDENCE_SUPPORT
        and context_support >= _LOCAL_REFERENCE_HIGH_CONFIDENCE_CONTEXT_SUPPORT
        and marker_fraction >= _LOCAL_REFERENCE_HIGH_CONFIDENCE_MARKER_FRACTION
        and burden_ratio >= _LOCAL_REFERENCE_HIGH_CONFIDENCE_BURDEN_RATIO
    )


def _context_expected_high_genes(context_codes: tuple[str, ...]) -> frozenset[str]:
    if not context_codes:
        return frozenset()
    try:
        from ..tumor_type_ontology import tumor_type_ontology_entry
    except ImportError:
        return frozenset()
    genes: set[str] = set()
    for context_code in context_codes:
        try:
            entry = tumor_type_ontology_entry(context_code)
        except Exception:  # noqa: BLE001
            entry = None
        if entry is None:
            continue
        genes.update(getattr(entry, "expected_high_genes", ()) or ())
    return frozenset(_clean(gene) for gene in genes if _clean(gene))


def _local_reference_anchor_specificity(
    marker_coherence: Mapping[str, Any],
    context_codes: tuple[str, ...],
) -> dict[str, Any]:
    detected = [
        _clean(gene)
        for gene in (marker_coherence.get("detected_genes") or [])
        if _clean(gene)
    ]
    if not detected:
        return {
            "detected": 0,
            "specific": 0,
            "specific_fraction": 0.0,
            "specific_genes": [],
        }
    context_genes = _context_expected_high_genes(context_codes)
    generic = _LOCAL_REFERENCE_GENERIC_ANCHOR_MARKERS
    specific_genes = [
        gene
        for gene in detected
        if gene not in context_genes and gene not in generic
    ]
    specific_fraction = float(len(specific_genes) / len(detected))
    return {
        "detected": len(detected),
        "specific": len(specific_genes),
        "specific_fraction": round(specific_fraction, 4),
        "specific_genes": specific_genes,
    }


def _local_reference_signature_anchor_support(
    *,
    marker_fraction: float,
    burden_ratio: float,
    marker_coherence: Mapping[str, Any],
    context_codes: tuple[str, ...],
) -> float:
    """Context-independent exact-reference support from the candidate program.

    Broad TCGA context is allowed to be wrong when a rare/local reference has a
    clean, high-burden marker program. This score is deliberately based on the
    exact panel plus ontology marker coherence, not on the broad cohort rank, so
    it can rescue cases like organ-background-dominated GIST liver metastasis
    without letting weak one-off marker hits select a report label.
    """
    if not _marker_coherence_positive_complete(marker_coherence):
        return 0.0
    if marker_fraction < _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_MARKER_FRACTION:
        return 0.0
    if burden_ratio < _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_BURDEN_RATIO:
        return 0.0
    specificity = _local_reference_anchor_specificity(
        marker_coherence,
        context_codes,
    )
    if (
        _safe_int(specificity.get("specific"), 0)
        < _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_MARKERS
    ):
        return 0.0
    if (
        _safe_float(specificity.get("specific_fraction"))
        < _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_FRACTION
    ):
        return 0.0
    burden_support = min(burden_ratio / _LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR, 1.0)
    coherence_fraction = _safe_float(marker_coherence.get("detected_fraction"))
    support = (
        0.45 * marker_fraction
        + 0.35 * burden_support
        + 0.20 * coherence_fraction
    )
    return float(support if support >= _LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SUPPORT else 0.0)


def _local_reference_signature_anchor_context_blocked(
    primary_tissue: str,
    context_codes: tuple[str, ...],
) -> bool:
    blocked_lineages = (
        _LOCAL_REFERENCE_SIGNATURE_ANCHOR_BLOCKED_LINEAGES_BY_PRIMARY_TISSUE.get(
            _clean(primary_tissue).lower(),
            frozenset(),
        )
    )
    if not blocked_lineages:
        return False
    context_lineages = {
        _broad_lineage_for_code(context_code)
        for context_code in context_codes
        if _broad_lineage_for_code(context_code)
    }
    return bool(context_lineages & blocked_lineages)


def _local_reference_first_pass_context_blocker(
    primary_tissue: str,
    primary_contexts: tuple[str, ...],
    context_codes: tuple[str, ...],
) -> str:
    first_context = _clean(primary_contexts[0]) if primary_contexts else ""
    if not first_context or first_context in context_codes:
        return ""
    blocked_lineages = (
        _LOCAL_REFERENCE_SIGNATURE_ANCHOR_BLOCKED_LINEAGES_BY_PRIMARY_TISSUE.get(
            _clean(primary_tissue).lower(),
            frozenset(),
        )
    )
    first_lineage = _broad_lineage_for_code(first_context)
    if not first_lineage or first_lineage not in blocked_lineages:
        return ""
    primary = _clean(primary_tissue).lower() or "generic"
    return (
        f"{primary} exact-reference refinement cannot override first-pass "
        f"{first_context} {first_lineage} context without direct compatible "
        "first-pass expression support"
    )


def _local_reference_context_focus(
    context_codes: tuple[str, ...],
    matched_context: str,
) -> float:
    if not context_codes or not matched_context:
        return 0.0
    try:
        from ..cancer_type_ontology import broad_lineage
    except ImportError:
        return 0.0
    try:
        matched_lineage = _clean(broad_lineage(matched_context))
    except Exception:  # noqa: BLE001
        matched_lineage = ""
    if not matched_lineage:
        return 0.0
    same_lineage = 0
    considered = 0
    for context in context_codes:
        try:
            lineage = _clean(broad_lineage(context))
        except Exception:  # noqa: BLE001
            continue
        if not lineage:
            continue
        considered += 1
        if lineage == matched_lineage:
            same_lineage += 1
    if not considered:
        return 0.0
    return float(same_lineage / considered)


def _local_reference_family_specificity_bonus(family: str) -> float:
    family = _clean(family).lower()
    if "-" not in family:
        return 0.0
    return _LOCAL_REFERENCE_FAMILY_SPECIFICITY_PRIORITY_BONUS


def _local_reference_context_codes(
    code: str,
    registry_row: Mapping[str, Any],
) -> tuple[str, ...]:
    parent = _clean(registry_row.get("parent_code"))
    if parent:
        return (parent,)
    family = _clean(registry_row.get("family")).lower()
    primary_tissue = _clean(registry_row.get("primary_tissue")).lower()
    if family == "embryonal" and "liver" in primary_tissue:
        return ("LIHC",)
    contexts = _LOCAL_REFERENCE_CONTEXT_CODES_BY_FAMILY.get(family)
    if contexts:
        return tuple(contexts)
    if "-" in family:
        root_family = family.split("-", 1)[0]
        return tuple(_LOCAL_REFERENCE_CONTEXT_CODES_BY_FAMILY.get(root_family, ()))
    return ()


@lru_cache(maxsize=32)
def _local_expression_reference_panels(
    compatible_contexts: tuple[str, ...] = (),
) -> dict[str, dict[str, Any]]:
    """Build marker panels for exact non-TCGA expression references.

    Observed pirlygenes cancer references and trufflepig deconvolved
    references both contribute here. Deconvolved references are preferred
    when both exist for a code because they represent tumor-cell expression;
    observed references fill in codes that do not have a deconvolved artifact.
    The broad RNA classifier still provides the coarse context.

    Tests that monkeypatch ``subtype_deconvolved_expression`` or
    ``cancer_reference_expression`` should call
    ``_local_expression_reference_panels.cache_clear()`` first (and again
    after the test) — the cache key only includes ``compatible_contexts``,
    so a patched underlying frame is not seen otherwise.
    """
    try:
        from pirlygenes.gene_sets_cancer import is_extended_housekeeping_symbol

        from ..reference import (
            cancer_reference_expression,
            pan_cancer_expression,
            subtype_deconvolved_expression,
        )
        from ..tumor_purity import _compile_excluded_gene_matcher
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "trufflepig.reference / tumor_purity imports failed; local "
            "expression reference panels will be empty",
            exc_info=True,
        )
        return {}

    try:
        pan = (
            pan_cancer_expression(technical_rna_normalize=True)
            .drop_duplicates(subset="Symbol")
            .set_index("Symbol")
        )
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "pan_cancer_expression failed to load; local expression "
            "reference panels will be empty",
            exc_info=True,
        )
        return {}

    cohort_cols = [col for col in pan.columns if str(col).endswith("_TPM")]
    if not cohort_cols:
        return {}
    pan_median = pan[cohort_cols].astype(float).median(axis=1)
    pan_symbols = set(pan.index.astype(str))
    is_excluded = _compile_excluded_gene_matcher()
    registry = evidence_attr("_registry_by_code", _registry_by_code)()
    compatible_context_set = {
        _clean(context) for context in compatible_contexts if _clean(context)
    }
    eligible_codes: set[str] = set()
    for code, row in registry.items():
        family = _clean(row.get("family")).lower()
        if family in _LOCAL_REFERENCE_SKIP_FAMILIES:
            continue
        context_codes = _local_reference_context_codes(code, row)
        if not context_codes:
            continue
        if compatible_context_set and not (
            set(context_codes) & compatible_context_set
        ):
            continue
        eligible_codes.add(code)
    if compatible_context_set and not eligible_codes:
        return {}

    panels: dict[str, dict[str, Any]] = {}

    def add_panel(
        *,
        code_value: Any,
        ref: Any,
        value_col: str,
        symbol_col: str,
        reference_kind: str,
        source_label: str,
        priority: int,
    ) -> None:
        code = _clean(code_value)
        if not code:
            return
        registry_row = registry.get(code, {})
        family = _clean(registry_row.get("family")).lower()
        if family in _LOCAL_REFERENCE_SKIP_FAMILIES:
            return
        context_codes = _local_reference_context_codes(code, registry_row)
        if not context_codes:
            return
        context_cols = [
            f"{context_code}_TPM"
            for context_code in context_codes
            if f"{context_code}_TPM" in pan.columns
        ]
        if context_cols:
            context_base = pan[context_cols].astype(float).median(axis=1)
            base_by_symbol = pd.concat(
                [pan_median.rename("pan"), context_base.rename("context")],
                axis=1,
            ).max(axis=1)
        else:
            base_by_symbol = pan_median
        ref = (
            ref.groupby(symbol_col, as_index=False)[value_col]
            .median()
            .reset_index(drop=True)
        )
        # Vectorized over the grouped reference. This replaced a per-row
        # ``iterrows`` that built ~37k pandas Series PER PANEL (×100+ panels =
        # millions of Series, each triggering ``__finalize__`` attrs-deepcopy) —
        # historically the single largest analyze-time cost. Same filters, same
        # ordering, same outputs; ``is_excluded`` (a compiled matcher) now runs
        # only on the surviving symbols rather than every row.
        syms_arr = ref[symbol_col].map(_clean).to_numpy()
        vals = pd.to_numeric(ref[value_col], errors="coerce").fillna(0.0).to_numpy()
        keep = (syms_arr != "") & (vals >= _LOCAL_REFERENCE_MIN_TPM)
        keep &= np.fromiter(
            (symbol in pan_symbols for symbol in syms_arr),
            dtype=bool,
            count=len(syms_arr),
        )
        if keep.any():
            kept_idx = np.where(keep)[0]
            excluded = np.fromiter(
                (
                    is_excluded(syms_arr[i])
                    or is_extended_housekeeping_symbol(syms_arr[i], scope="markers")
                    for i in kept_idx
                ),
                dtype=bool,
                count=len(kept_idx),
            )
            keep[kept_idx[excluded]] = False
        if not keep.any():
            return
        k_syms = syms_arr[keep]
        k_vals = vals[keep]
        base = np.fromiter(
            (_safe_float(base_by_symbol.get(s), default=0.0) for s in k_syms),
            dtype=float,
            count=len(k_syms),
        )
        log2 = np.log2((k_vals + 1.0) / (base + 1.0))
        passes = log2 >= _LOCAL_REFERENCE_MIN_LOG2_VS_PAN
        if not passes.any():
            return
        f_syms = k_syms[passes]
        f_vals = k_vals[passes]
        f_log2 = log2[passes]
        ranked = sorted(
            (
                (float(lg), float(v), -len(s), s)
                for lg, v, s in zip(f_log2, f_vals, f_syms)
            ),
            key=lambda item: (-item[0], -item[1], item[3]),
        )
        markers = tuple(
            symbol
            for _log2, _value, _length, symbol in ranked[
                :_LOCAL_REFERENCE_TOP_MARKERS
            ]
        )
        marker_set = set(markers)
        ref_by_symbol: dict[str, float] = {
            s: float(v)
            for s, v in zip(f_syms, f_vals)
            if s in marker_set
        }
        old = panels.get(code)
        if old is not None and int(old.get("_priority", 0)) > priority:
            return
        panels[code] = {
            "markers": markers,
            "ref_medians": ref_by_symbol,
            "context_codes": context_codes,
            "parent_code": _clean(registry_row.get("parent_code")),
            "family": _clean(registry_row.get("family")),
            "primary_tissue": _clean(registry_row.get("primary_tissue")),
            "expression_source": _clean(registry_row.get("expression_source")),
            "fusion_driven": _clean(registry_row.get("fusion_driven")),
            "fusion_driver": _clean(registry_row.get("fusion_driver")),
            "registry_notes": _clean(registry_row.get("notes")),
            "source_cohort": source_label,
            "reference_kind": reference_kind,
            "_priority": priority,
        }

    try:
        observed = cancer_reference_expression(
            cancer_types=tuple(sorted(eligible_codes)) if eligible_codes else None,
            normalize="tpm_clean",
            format="long",
            include_provenance=True,
        )
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "cancer_reference_expression failed to load; observed-cohort "
            "panels will be skipped",
            exc_info=True,
        )
        observed = None
    if observed is not None and not observed.empty:
        if "normalization" in observed.columns:
            observed = observed[
                observed["normalization"].astype(str).str.lower().eq("tpm_clean")
            ].copy()
        for code_value, group in observed.groupby("cancer_code"):
            cohorts: list[str] = []
            if "source_cohort" in group.columns:
                cohorts = [
                    _clean(value)
                    for value in group["source_cohort"].dropna().unique()
                    if _clean(value)
                ]
            add_panel(
                code_value=code_value,
                ref=group,
                value_col="expression",
                symbol_col="Symbol",
                reference_kind="observed_bulk_reference",
                source_label=", ".join(sorted(cohorts)) or "pirlygenes",
                priority=1,
            )

    try:
        sub = subtype_deconvolved_expression(technical_rna_normalize=True)
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "subtype_deconvolved_expression failed to load; deconvolved "
            "panels will be skipped",
            exc_info=True,
        )
        sub = None
    if sub is not None and not sub.empty:
        if eligible_codes and "cancer_code" in sub.columns:
            sub = sub[
                sub["cancer_code"].astype(str).str.upper().isin(eligible_codes)
            ].copy()
        if "subtype" in sub.columns:
            subtype_values = (
                sub["subtype"].fillna("").astype(str).map(_clean)
            )
            sub = sub[subtype_values == ""].copy()
        # When the dataframe lacks a ``subtype`` column at all, treat
        # every row as having empty subtype (the historical fallback
        # tried ``sub[scalar_bool]`` which silently mis-indexed).
        for code_value, group in sub.groupby("cancer_code"):
            cohorts = []
            if "source_cohort" in group.columns:
                cohorts = [
                    _clean(value)
                    for value in group["source_cohort"].dropna().unique()
                    if _clean(value)
                ]
            add_panel(
                code_value=code_value,
                ref=group,
                value_col="tumor_tpm_median",
                symbol_col="symbol",
                reference_kind="deconvolved_tumor_reference",
                source_label=", ".join(sorted(cohorts)) or "trufflepig",
                priority=2,
            )

    for panel in panels.values():
        panel.pop("_priority", None)
    return panels


@lru_cache(maxsize=None)
def _reference_medians(reference_code: str) -> dict[str, float]:
    try:
        from ..reference import subtype_deconvolved_expression
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "trufflepig.reference is unavailable; %s reference medians "
            "will be empty",
            reference_code,
            exc_info=True,
        )
        return {}
    try:
        df = subtype_deconvolved_expression()
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "subtype_deconvolved_expression failed to load; %s reference "
            "medians will be empty",
            reference_code,
            exc_info=True,
        )
        return {}
    if df is None or df.empty:
        return {}
    if "cancer_code" in df.columns:
        df = df[df["cancer_code"].astype(str).str.upper() == reference_code.upper()]
    if df.empty:
        return {}
    if df["symbol"].duplicated().any():
        df = (
            df.groupby("symbol", as_index=False)["tumor_tpm_median"]
            .median()
            .reset_index(drop=True)
        )
    symbols = df["symbol"] if "symbol" in df.columns else []
    medians = (
        df["tumor_tpm_median"]
        if "tumor_tpm_median" in df.columns
        else [None] * len(df)
    )
    return {
        str(sym): _safe_float(med)
        for sym, med in zip(symbols, medians)
        if _clean(sym)
    }


@lru_cache(maxsize=None)
def _cohort_bulk_gene_median(reference_code: str, gene: str) -> float | None:
    """Cohort-median BULK clean-TPM for one gene, or ``None`` if unavailable.

    Bulk (not deconvolved) on purpose: the denominator must match the *bulk* sample
    MLH1 clean-TPM the classifier surfaces so cohort-relative comparisons stay on
    the same scale. This comparison is an RNA observation only and does not
    establish MLH1 protein retention, promoter methylation, or MMR status.
    """
    code = _clean(reference_code)
    if not code or not gene:
        return None
    try:
        from ..reference import cancer_reference_expression
    except ImportError:
        return None
    try:
        df = cancer_reference_expression(
            cancer_types=(code,),
            genes=(gene,),
            normalize="tpm_clean",
            format="long",
            include_provenance=False,
        )
    except (FileNotFoundError, KeyError, ValueError):
        return None
    if df is None or df.empty or "expression" not in df.columns:
        return None
    if "normalization" in df.columns:
        df = df[df["normalization"].astype(str).str.lower().eq("tpm_clean")]
    if "Symbol" in df.columns:
        df = df[df["Symbol"].astype(str) == gene]
    values = [
        float(v)
        for v in df["expression"]
        if isinstance(v, (int, float)) and float(v) == float(v)
    ]
    return float(values[0]) if values else None


def _enrich_mmr_vote_mlh1_cohort_context(
    vote_dict: Mapping[str, Any],
    reference_code: str,
) -> dict[str, Any]:
    """Add MLH1's cohort-relative level to an MMR vote's details.

    Divide the sample's bulk MLH1 clean-TPM by the bulk reference median where
    that cohort is in scope. This is an expression comparison, not a call of
    protein retention, functional MMR or promoter methylation. Without a usable
    reference, preserve the sample measurement without inventing a comparison.
    """
    vote_dict = dict(vote_dict)
    # The release vote's details are flat here (``mlh1_expression`` is a direct key);
    # they are re-nested under ``mismatch_repair`` when the evidence channel is built.
    details = vote_dict.get("details")
    if not isinstance(details, Mapping):
        return vote_dict
    mlh1 = details.get("mlh1_expression")
    tpm = mlh1.get("tpm") if isinstance(mlh1, Mapping) else None
    if not isinstance(tpm, (int, float)) or isinstance(tpm, bool) or not np.isfinite(tpm) or tpm < 0:
        return vote_dict
    median = evidence_attr("_cohort_bulk_gene_median", _cohort_bulk_gene_median)(reference_code, "MLH1") if reference_code else None
    if not isinstance(median, (int, float)) or median <= 0:
        return vote_dict
    mlh1 = dict(mlh1)
    mlh1["cohort_median_tpm"] = round(float(median), 3)
    mlh1["cohort_ratio"] = round(float(tpm) / float(median), 4)
    details = dict(details)
    details["mlh1_expression"] = mlh1
    vote_dict["details"] = details
    return vote_dict


def _marker_fraction_against_reference(
    sample_tpm_by_symbol: Mapping[str, float],
    genes: tuple[str, ...],
    ref_medians: Mapping[str, float],
) -> tuple[float, list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    hits = 0
    considered = 0
    for gene in genes:
        ref = _safe_float(ref_medians.get(gene))
        if ref <= 0:
            continue
        considered += 1
        observed = _safe_float(sample_tpm_by_symbol.get(gene))
        ratio = observed / ref
        hit = observed >= ref
        hits += int(hit)
        details.append(
            {
                "gene": gene,
                "observed_tpm": round(observed, 3),
                "reference_median_tpm": round(ref, 3),
                "ratio_to_reference": round(ratio, 3),
                "meets_reference_median": bool(hit),
            }
        )
    return (float(hits / considered) if considered else 0.0), details


def _burden_ratio(
    sample_tpm_by_symbol: Mapping[str, float],
    genes: tuple[str, ...],
    ref_medians: Mapping[str, float],
) -> float:
    observed = sum(_safe_float(sample_tpm_by_symbol.get(gene)) for gene in genes)
    reference = sum(_safe_float(ref_medians.get(gene)) for gene in genes)
    if reference <= 0:
        return 0.0
    return float(observed / reference)


def _local_reference_marker_support(
    sample_tpm_by_symbol: Mapping[str, float],
    markers: tuple[str, ...],
    ref_medians: Mapping[str, float],
) -> tuple[float, float, list[dict[str, Any]]]:
    hits = 0
    considered = 0
    observed_sum = 0.0
    reference_sum = 0.0
    details: list[dict[str, Any]] = []
    for gene in markers:
        reference = _safe_float(ref_medians.get(gene))
        if reference <= 0:
            continue
        observed = _safe_float(sample_tpm_by_symbol.get(gene))
        threshold = max(2.0, 0.10 * reference)
        hit = observed >= threshold
        hits += int(hit)
        considered += 1
        observed_sum += observed
        reference_sum += reference
        details.append(
            {
                "gene": gene,
                "observed_tpm": round(observed, 3),
                "reference_median_tpm": round(reference, 3),
                "threshold_tpm": round(threshold, 3),
                "meets_threshold": bool(hit),
            }
        )
    marker_fraction = float(hits / considered) if considered else 0.0
    burden_ratio = float(observed_sum / reference_sum) if reference_sum > 0 else 0.0
    details.sort(
        key=lambda row: (
            not bool(row.get("meets_threshold")),
            -_safe_float(row.get("observed_tpm")),
            str(row.get("gene") or ""),
        )
    )
    return marker_fraction, burden_ratio, details


def _threshold_blocking_reasons(
    metrics: Mapping[str, float],
    minimums: Mapping[str, float],
    labels: Mapping[str, str],
) -> list[str]:
    reasons: list[str] = []
    for metric, minimum in minimums.items():
        observed = _safe_float(metrics.get(metric))
        if observed < minimum:
            label = labels.get(metric, metric.replace("_", " "))
            reasons.append(f"{label} {observed:.2f} is below {minimum:.2f}")
    return reasons
