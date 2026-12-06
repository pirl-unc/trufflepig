"""Output paths, advisory locking, input sniffing, QC flags, and target helpers."""

import re
from functools import lru_cache
from pathlib import Path
from typing import (
    Optional,
    Set,
)
from trufflepig.expression_qc import technical_rna_component_phrase
from ..sample_context import library_prep_display_label
from ..therapy_response import infer_mapk_activity_sources
from ..format import render_fold
from ..reporting import (
    component_display_label,
    target_reliability_status,
)

from ._facade import main_attr
from ._constants import (
    _CORE_ISG_SURFACE,
    _GENERIC_OUTPUT_NAME_PARTS,
    _LOCKFILE_NAME,
    _MT_EXPECTED_MISSING_PREPS,
    _NOOP_PLOT_RESTORE_QUEUE,
    _PREFERRED_SAMPLE_ID_PATTERNS,
    _TX_HEADER_TOKENS,
)


def _parse_always_label_genes(always_label_genes: Optional[str]) -> Set[str]:
    if always_label_genes is None:
        return set()
    return {token.strip() for token in always_label_genes.split(",") if token.strip()}


def _metabolic_axes_rows(evidence) -> list[tuple[str, str, str]]:
    """Return (axis, signal, therapy) rows for active metabolic programs (#158).

    The tissue-composition screen already computes proliferation / hypoxia / glycolysis
    channel scores on :class:`TumorEvidenceScore`. This helper converts
    those scores into therapy-report rows so readers see actionable
    metabolic axes (CA9-directed ADC, MCT inhibitors, CDK4/6) without
    having to cross-reference the tissue-composition narrative against the target
    landscape. Rows emit only when the corresponding channel is
    meaningfully elevated so the section is silent on non-metabolic
    tumors.
    """
    if evidence is None:
        return []
    rows: list[tuple[str, str, str]] = []

    hypoxia = float(getattr(evidence, "hypoxia", 0.0) or 0.0)
    ca9_tpm = float(getattr(evidence, "ca9_tpm", 0.0) or 0.0)
    if hypoxia >= 0.5 or ca9_tpm >= 20.0:
        rows.append(
            (
                "Hypoxia / CA9",
                f"CA9 observed {ca9_tpm:.0f} TPM (hypoxia score {hypoxia:.2f})",
                "Nominates CA9 and hypoxia-directed trial review. Check a "
                "disease-matched protocol and the required clinical biomarkers; "
                "this RNA program does not select a drug.",
            )
        )

    glycolysis = float(getattr(evidence, "glycolysis", 0.0) or 0.0)
    glyc_fold = float(getattr(evidence, "glycolysis_geomean_fold", 0.0) or 0.0)
    if glycolysis >= 0.5:
        rows.append(
            (
                "Glycolysis / MCT",
                f"Panel geomean {glyc_fold:.1f}× over median (score {glycolysis:.2f})",
                "Nominates glycolysis and MCT-pathway trial review. Check a "
                "disease-matched protocol; this RNA program does not select a drug.",
            )
        )

    prolif = float(getattr(evidence, "proliferation", 0.0) or 0.0)
    prolif_log2 = float(getattr(evidence, "prolif_log2", 0.0) or 0.0)
    if prolif >= 0.6:
        rows.append(
            (
                "Proliferation / cell-cycle",
                f"Panel log2-TPM {prolif_log2:.2f} (score {prolif:.2f})",
                "Nominates CDK inhibitor or other cell-cycle-directed trial review. "
                "Check disease context, the required biomarkers, and protocol "
                "availability; this RNA program does not select a drug.",
            )
        )

    return rows


def compose_disease_state_narrative(analysis) -> str:
    """Synthesize the disease-state narrative line (#78).

    As of #202 the per-cancer logic lives in ``disease-state-rules.csv``
    and ``narrative-gene-sets.csv``. This function only prepares the
    three inputs the rule engine consumes (axis states + lineage-
    retained / lineage-collapsed gene sets) and dispatches.

    Adding a new cancer-specific narrative is a CSV edit — no Python
    change. This keeps the analyze pipeline uniform across cancer
    types; differences live in data, not in ``if/elif cancer_code``
    branches.
    """
    from ..disease_state_rules import synthesize_disease_state

    cancer_code = analysis.get("cancer_type")
    therapy_scores = analysis.get("therapy_response_scores") or {}
    purity = analysis.get("purity") or {}
    components = purity.get("components") or {}
    lineage = components.get("lineage") or {}
    per_gene = lineage.get("per_gene") or []

    retained: set[str] = set()
    collapsed: set[str] = set()
    for g in per_gene:
        sym = g.get("gene")
        est = g.get("purity")
        if not sym or est is None:
            continue
        if est >= 0.30:
            retained.add(sym)
        elif est < 0.05:
            collapsed.add(sym)

    axis_states: dict[str, Optional[str]] = {}
    for axis_name, score in therapy_scores.items():
        axis_states[axis_name] = getattr(score, "state", None)

    return synthesize_disease_state(
        cancer_code=cancer_code,
        axis_states=axis_states,
        retained=retained,
        collapsed=collapsed,
    )


def annotate_surface_targets_with_cross_signals(ranges_df, therapy_scores):
    """Return a map ``{symbol: note}`` annotating surface / intracellular
    targets whose elevation is likely *driven by* an active therapy-
    response axis rather than tumor-cell specificity (issue #78).

    Currently covers IFN: when ``IFN_response`` axis is active and the
    gene is a core ISG, tag with "IFN-driven". The renderer attaches
    these notes inline in the target tables so a high fold-change
    isn't read as pure tumor-cell selectivity.
    """
    ifn = therapy_scores.get("IFN_response")
    if ifn is None or getattr(ifn, "state", None) != "up":
        return {}
    return {sym: "IFN-driven" for sym in _CORE_ISG_SURFACE}


def _tumor_tpm_by_symbol_from_ranges(ranges_df) -> dict[str, float]:
    if ranges_df is None or "symbol" not in ranges_df.columns:
        return {}
    value_col = "attr_tumor_tpm" if "attr_tumor_tpm" in ranges_df.columns else None
    if value_col is None and "median_est" in ranges_df.columns:
        value_col = "median_est"
    if value_col is None:
        return {}
    import pandas as pd

    mapping: dict[str, float] = {}
    from ..common import ranges_records
    from ..reporting import tumor_attribution_context
    for row in ranges_records(ranges_df):
        if tumor_attribution_context(row)["source_uncertain"]:
            continue
        symbol = str(row.get("symbol") or "").strip()
        if not symbol or symbol.lower() == "nan":
            continue
        raw_value = row.get(value_col)
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if pd.isna(value):
            continue
        mapping[symbol] = value
    return mapping


def _store_variant_effect_reasoning(
    analysis,
    *,
    fusion_records=None,
    variant_records=None,
    sample_tpm_by_symbol=None,
    ranges_df=None,
    cancer_code=None,
) -> dict:
    """Attach uncertainty-aware downstream variant-effect evidence."""
    tumor_tpm_by_symbol = _tumor_tpm_by_symbol_from_ranges(ranges_df)
    if tumor_tpm_by_symbol:
        analysis["tumor_tpm_by_symbol"] = tumor_tpm_by_symbol
    else:
        analysis.pop("tumor_tpm_by_symbol", None)
    try:
        from ..fusion_effects import (
            infer_fusion_expression_hypotheses,
            match_fusion_expression_effects,
        )

        fusion_effects = match_fusion_expression_effects(
            fusion_records or [],
            sample_tpm_by_symbol,
            tumor_tpm_by_symbol=tumor_tpm_by_symbol,
        )
        fusion_hypotheses = (
            []
            if fusion_records
            else infer_fusion_expression_hypotheses(
                sample_tpm_by_symbol,
                tumor_tpm_by_symbol=tumor_tpm_by_symbol,
                cancer_code=cancer_code or analysis.get("cancer_type"),
                candidate_trace=analysis.get("candidate_trace") or [],
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[variant-effects] fusion-effect evaluation skipped: {exc}")
        fusion_effects = []
        fusion_hypotheses = []

    try:
        from ..variant_effects import infer_variant_expression_hypotheses

        variant_hypotheses = infer_variant_expression_hypotheses(
            sample_tpm_by_symbol,
            tumor_tpm_by_symbol=tumor_tpm_by_symbol,
            cancer_code=cancer_code or analysis.get("cancer_type"),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[variant-effects] mutation-effect evaluation skipped: {exc}")
        variant_hypotheses = []

    analysis["fusion_expression_effects"] = fusion_effects
    analysis["fusion_expression_hypotheses"] = fusion_hypotheses
    analysis["variant_expression_hypotheses"] = variant_hypotheses
    pathway_inferences = infer_mapk_activity_sources(analysis, ranges_df=ranges_df)
    analysis["pathway_activity_inferences"] = pathway_inferences
    if variant_records is not None:
        analysis["variant_records"] = [
            record.public_dict() if hasattr(record, "public_dict") else dict(record)
            for record in variant_records
        ]
    analysis["variant_effect_summary"] = {
        "fusion_effects": len(fusion_effects),
        "fusion_expression_hypotheses": len(fusion_hypotheses),
        "variant_expression_hypotheses": len(variant_hypotheses),
        "pathway_activity_inferences": len(pathway_inferences),
        "supplied_variants": len(variant_records or []),
        "expression_source": "tumor_inferred" if tumor_tpm_by_symbol else "bulk",
    }
    return analysis["variant_effect_summary"]


def _select_actionable_plot_genes(
    ranges_df, cancer_code, target_panel=None, max_genes=18
):
    """Return a compact gene list for the default actionable-target plot.

    The simple figure should not drift away from the curated report
    panel, but it also should not hide strong sample-specific surface
    targets that sit outside that panel (for example FAP in a bone-rich
    sarcoma sample). Use the curated panel when available, then append
    strong therapy-linked sample hits ranked by tumor-source support.
    """
    try:
        from ..plot_target_deep_dive import actionable_surface_targets
    except Exception:
        actionable_surface_targets = None

    curated = []
    if (
        target_panel is not None
        and len(target_panel)
        and "symbol" in target_panel.columns
    ):
        curated = [
            str(sym).strip()
            for sym in target_panel["symbol"].dropna().astype(str)
            if str(sym).strip() and str(sym).strip().lower() != "nan"
        ]
    elif actionable_surface_targets is not None:
        try:
            curated = actionable_surface_targets(cancer_code)
        except Exception:
            curated = []

    if ranges_df is None or len(ranges_df) == 0 or "symbol" not in ranges_df.columns:
        return list(dict.fromkeys(curated))[:max_genes]

    reliability_rank = {"supported": 0, "provisional": 1, "unsupported": 2}
    extras = []
    therapy_supported_set: set[str] = set()
    from ..common import ranges_records
    for row in ranges_records(ranges_df):
        sym = str(row.get("symbol") or "").strip()
        if not sym or sym.lower() == "nan":
            continue
        try:
            observed = float(row.get("observed_tpm") or 0.0)
        except Exception:
            observed = 0.0
        if observed < 1.0:
            continue
        therapies = str(row.get("therapies") or "").strip()
        therapy_list = [
            piece.strip() for piece in therapies.split(",") if piece.strip()
        ]
        therapy_supported = row.get("therapy_supported") is True
        category = str(row.get("category") or "").strip()
        is_surface = bool(row.get("is_surface"))
        if not therapy_list and not therapy_supported and category != "therapy_target":
            continue
        if not is_surface and category != "therapy_target":
            continue
        reliability = target_reliability_status(row)
        extras.append(
            (
                reliability_rank.get(reliability, 9),
                0 if therapy_supported or therapy_list else 1,
                0 if is_surface else 1,
                -len(therapy_list),
                -float(row.get("attr_tumor_tpm") or 0.0),
                -observed,
                sym,
            )
        )
        if therapy_supported:
            therapy_supported_set.add(sym)

    ranked_extras = [sym for *_unused, sym in sorted(extras)]
    # Sample-specific therapy_supported hits are the strongest signal we
    # have for a target, so they ride ahead of the curated cohort panel —
    # otherwise a 5-slot figure full of cohort defaults starves the one
    # genuinely actionable sample finding (e.g. FAP in a bone-rich
    # sarcoma).  Other sample hits stay after the curated panel.
    priority_extras = [sym for sym in ranked_extras if sym in therapy_supported_set]
    other_extras = [sym for sym in ranked_extras if sym not in therapy_supported_set]
    genes: list[str] = []
    for sym in priority_extras + list(curated) + other_extras:
        if sym not in genes:
            genes.append(sym)
    return genes[:max_genes]


def _filter_quality_flags_against_context(flags, sample_context):
    """Drop / rewrite quality flags that the step-1 SampleContext
    already explains (issue #77).

    Specifically: the "Suspicious MT fraction" warning fires whenever
    MT detection is near zero, but that's *expected* under the poly-A
    and exome-capture library preps we already inferred. In those
    cases the warning is noise — replace it with an informational
    line so readers see the reason rather than a false alarm.
    """
    if sample_context is None:
        return list(flags)
    prep = getattr(sample_context, "library_prep", None)
    out = []
    for flag in flags:
        if "Suspicious MT fraction" in flag and prep in _MT_EXPECTED_MISSING_PREPS:
            prep_label = library_prep_display_label(prep)
            out.append(
                f"MT fraction near zero — consistent with {prep_label} "
                "library prep; degradation signal from MT fold is not "
                "assessable (this is informational, not a warning)"
            )
        else:
            out.append(flag)
    return out


def _technical_qc_quality_flags(
    *,
    expression_qc_rescue: Optional[dict],
    raw_expression_scale_qc: Optional[dict],
    rna_quant_qc: Optional[dict],
) -> list[str]:
    """Promote expression-scale/read-level QC into the shared quality state."""

    out: list[str] = []
    rescue = expression_qc_rescue or {}
    raw_scale = raw_expression_scale_qc or {}
    if rescue.get("high_burden"):
        removed = float(rescue.get("removed_fraction") or 0.0)
        technical_phrase = technical_rna_component_phrase(
            rescue.get("qc_class_shares") or raw_scale
        )
        top_removed = rescue.get("top_removed_genes") or []
        top_clause = ""
        if top_removed:
            top = top_removed[0]
            gene = str(top.get("gene") or "").strip()
            qc_class = str(top.get("qc_class") or "").strip()
            share = float(top.get("share") or 0.0)
            if gene:
                top_clause = f"; top removed feature {gene}"
                if qc_class:
                    top_clause += f" ({qc_class}"
                    if share:
                        top_clause += f", {share:.0%} of raw TPM"
                    top_clause += ")"
        component_clause = (
            f" ({technical_phrase}; {removed:.0%} removed)"
            if technical_phrase
            else f" ({removed:.0%} removed)"
        )
        out.append(
            "Expression concentration QC: raw TPM dominated by technical RNA "
            f"features{component_clause}{top_clause}"
        )
    elif raw_scale.get("warnings"):
        out.append(f"Expression concentration QC: {raw_scale['warnings'][0]}")

    for warning in (rna_quant_qc or {}).get("warnings") or []:
        out.append(f"RNA quantification QC: {warning}")
    return out


def _render_vs_tcga_cell(row):
    """Render the "vs TCGA" column for a target-table row.

    The naive ``render_fold(row["pct_cancer_median"])`` produces ``∞×``
    whenever the TCGA cohort's tumor-component deconvolves to ~0 for
    this gene — which happens in two biologically distinct cases:

    - **not_in_cohort**: the raw cohort median is itself ~0 (the gene
      genuinely isn't expressed at cohort median — the CTA-in-solid-
      cohort case). Here ``∞×`` is not wrong but is degenerate for a
      clinician; instead show the raw cohort TPM so the reader sees
      "gene is absent from the reference cohort".
    - **tme_explained**: the raw cohort was non-trivial but the TME
      deconvolution zeroed the tumor component. The ratio isn't
      meaningful because the deconvolution subtracted everything;
      label as "TME-only" with the raw cohort TPM for context.

    Keeps the column narrow; preserves information rather than capping.
    """
    import math as _math
    import pandas as _pd

    from ..common import VS_TCGA_REF_FLOOR_TPM

    state = row.get("tcga_ref_state")
    vs_tcga = row.get("pct_cancer_median")
    cohort_tpm = row.get("tcga_cohort_median_tpm")

    if state == "finite" and _pd.notna(vs_tcga):
        # #85.3: a "finite" cohort median that is still below the detection
        # floor makes the fold a near-zero-denominator artifact (e.g. NTRK1
        # "137×" off a ~0.16 TPM cohort median). Show the reference TPM
        # instead — the same honest rendering as ``not_in_cohort`` below — so a
        # noise-amplified ratio isn't surfaced as over-expression. The numeric
        # ``pct_cancer_median`` is untouched; only this display cell changes.
        if cohort_tpm is not None and cohort_tpm < VS_TCGA_REF_FLOOR_TPM:
            return f"ref {cohort_tpm:.2f} TPM" if cohort_tpm > 0 else "ref 0"
        return render_fold(vs_tcga)
    if state == "not_in_cohort":
        if cohort_tpm is not None and cohort_tpm > 0:
            return f"ref {cohort_tpm:.2f} TPM"
        return "ref 0"
    if state == "tme_explained":
        if cohort_tpm is not None:
            return f"external background reference only ({cohort_tpm:.1f} TPM)"
        return "external background reference only"
    if state == "both_absent":
        return "—"
    # Back-compat: when tcga_ref_state is missing (older ranges_df),
    # fall back to the raw fold. Inf still lands here and renders ∞×;
    # new runs always set the state.
    if vs_tcga is None or (isinstance(vs_tcga, float) and _math.isinf(vs_tcga)):
        if cohort_tpm is not None and cohort_tpm > 0:
            return f"ref {cohort_tpm:.2f} TPM"
        return "ref 0"
    return render_fold(vs_tcga) if _pd.notna(vs_tcga) else "—"


def _format_attribution_cell(row):
    """Compact per-target Attribution cell for targets.md (#108, #128).

    Renders "tumor T / comp C" when the decomposition produced a per-
    compartment attribution for this gene; returns "—" when attribution
    isn't available.

    For genes flagged ``broadly_expressed`` (#128), appends a brief
    "broadly expr." tag so the reader can't mistake a high
    tumor-attribution number for a specificity claim.
    """
    try:
        observed = float(row.get("observed_tpm") or 0.0)
    except (TypeError, ValueError):
        observed = 0.0
    if observed <= 0:
        return "—"
    attribution = row.get("attribution")
    try:
        attr_tumor = float(row.get("attr_tumor_tpm") or 0.0)
        top_comp = row.get("attr_top_compartment") or ""
        top_tpm = float(row.get("attr_top_compartment_tpm") or 0.0)
    except (TypeError, ValueError):
        return "—"
    broadly = bool(row.get("broadly_expressed"))
    amplified = bool(row.get("amplified_over_healthy"))
    over_predicted = bool(row.get("matched_normal_over_predicted"))
    sm_leakage = bool(row.get("smooth_muscle_stromal_leakage"))
    try:
        amp_fold = float(row.get("amplification_fold") or 0.0)
    except (TypeError, ValueError):
        amp_fold = 0.0

    def _tag():
        # Over-prediction is the strongest caveat — when matched-normal
        # alone predicts more of the gene than we observed, the
        # attribution math can't say anything reliable about the tumor
        # contribution (#131). Surface this first so a reader looking
        # at e.g. KLK3 / TACSTD2 on a CRPC sample knows the "tumor 0"
        # number isn't independent evidence that tumor cells aren't
        # expressing the gene — it means the reference over-predicted.
        if over_predicted:
            return "external tissue reference predicts more RNA than measured"
        # #59 item 1: smooth-muscle stromal leakage. Fibromuscular-
        # stroma density varies sample-to-sample; matched-normal
        # references carry the cohort-average and under-subtract
        # SM-lineage genes when the biopsy is SM-rich. The tumor
        # story for TAGLN / ACTA2 / MYH11 / CNN1 should be read with
        # that caveat.
        if sm_leakage:
            return "likely smooth muscle background"
        # Amplification is a positive specificity signal and takes
        # precedence over the broadly-expressed caution (#128). A gene
        # that's broadly expressed at baseline but observed >= 5× over
        # the peak healthy tissue is telling an amplification /
        # overexpression story — HER2 in HER2+ BRCA, MDM2 in WD/DD-LPS.
        if amplified and amp_fold >= 1.5:
            return f"amplified {amp_fold:.1f}\u00d7"
        if broadly:
            return "broadly expressed"
        return ""

    tag = _tag()
    if not attribution or not isinstance(attribution, dict):
        if tag:
            return tag
        return "—"
    if not top_comp:
        base = f"estimated tumor {attr_tumor:.0f} (RNA model)"
    else:
        comp_label = component_display_label(top_comp)
        base = (
            f"estimated tumor {attr_tumor:.0f} / "
            f"{comp_label} {top_tpm:.0f} (RNA model)"
        )
    if tag:
        base += f" · {tag}"
    return base


def _ci_confidence_tier(overall_lower, overall_upper):
    """Map a (lower, upper) span to a confidence tier (issue #79).

    Reader-facing tags on the purity estimate so a 19–100% CI is
    visibly different from a 58–70% CI in the report.

    A *zero-width* CI (``lower == upper == estimate``) is degenerate —
    the estimator saw no per-gene variation, which happens on synthetic
    / deterministic inputs (TCGA cohort medians, decomposition
    templates, expected-expression probes). Surfacing that as "high
    confidence" is misleading — the estimator couldn't produce
    uncertainty, not because the answer is certain but because the
    input has no spread to bound it with (#161).
    """
    try:
        span = float(overall_upper) - float(overall_lower)
    except (TypeError, ValueError):
        return "unknown"
    if span <= 1e-9:
        return "degenerate"
    if span < 0.15:
        return "high"
    if span < 0.35:
        return "moderate"
    return "low"


def _default_output_dir() -> str:
    from datetime import datetime

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"trufflepig-{ts}"


def _pid_is_alive(pid: int) -> bool:
    """Cheap liveness check.

    ``os.kill(pid, 0)`` raises :class:`ProcessLookupError` when the
    process does not exist and :class:`PermissionError` when it
    exists but the caller can't signal it (which still counts as
    alive for our purposes — we don't want a lock held by another
    user to look stale just because we can't ping it).
    """
    if pid <= 0:
        return False
    import os as _os

    try:
        _os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _acquire_output_dir_lock(out_dir, force: bool = False):
    """Claim the output dir for this process. Returns the lockfile Path
    so the caller can unlink on exit.

    Raises :class:`RuntimeError` with a clear message when another
    trufflepig process is already writing there and ``force`` is
    False. Stale locks (pid no longer alive) are reclaimed with a
    console note.
    """
    import json
    import os as _os
    from datetime import datetime

    lock_path = out_dir / _LOCKFILE_NAME
    if lock_path.exists():
        try:
            payload = json.loads(lock_path.read_text() or "{}")
            holder_pid = int(payload.get("pid") or 0)
            holder_started = str(payload.get("started_at") or "unknown time")
        except (ValueError, OSError):
            holder_pid = 0
            holder_started = "unknown time"
        if holder_pid and _pid_is_alive(holder_pid):
            if not force:
                raise RuntimeError(
                    f"Another trufflepig analyze process (pid={holder_pid}, "
                    f"started {holder_started}) is writing to {out_dir}. "
                    "Use a different --output-dir, wait for it to finish, "
                    "or pass --force to override (only do this if you're "
                    "sure the lock is stale)."
                )
            print(
                f"[output] --force: ignoring live lock held by pid={holder_pid} "
                f"(started {holder_started})"
            )
        else:
            print(
                f"[output] Cleaning stale lockfile (pid={holder_pid} "
                f"not running, started {holder_started})"
            )

    lock_path.write_text(
        json.dumps(
            {
                "pid": _os.getpid(),
                "started_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    return lock_path


def _clean_prefix_outputs(out_dir: Path, prefix_path: str) -> int:
    """Delete stale files from a prior run sharing the same output prefix.

    Removes files in ``out_dir`` (and the ``figures/`` subdir) whose name
    starts with ``{prefix_basename}-``, so a partial rerun cannot leave
    misleading artifacts from an earlier successful run. Only touches
    files matching our prefix — anything else the user placed in the
    directory is preserved (issue #30).

    Also removes ``{prefix_basename}-vs-cancer`` scatter subdirectories.
    Returns the number of files deleted.
    """
    base = Path(prefix_path).name
    if not base:
        return 0
    stale_prefix = f"{base}-"
    removed = 0
    for directory in (out_dir, out_dir / "figures", out_dir / "figures" / "deprecated"):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.is_file() and path.name.startswith(stale_prefix):
                path.unlink()
                removed += 1
            elif path.is_dir() and path.name.startswith(stale_prefix):
                for child in path.iterdir():
                    if child.is_file():
                        child.unlink()
                        removed += 1
                try:
                    path.rmdir()
                except OSError:
                    pass
    return removed


def _sanitize_output_basename(value: Optional[str]) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if "/" in text or "\\" in text:
        text = Path(text).name
    stem = Path(text).stem.strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("._-")
    return slug


def _derive_sample_display_id(
    input_path: str, sample_id_value: Optional[str] = None
) -> str:
    explicit = _sanitize_output_basename(sample_id_value)
    if explicit:
        return explicit

    path = Path(str(input_path))
    parts = [path.stem] + [parent.name for parent in path.parents if parent.name]
    for pattern in _PREFERRED_SAMPLE_ID_PATTERNS:
        for part in parts:
            match = pattern.search(part)
            if match:
                derived = _sanitize_output_basename(match.group(1))
                if derived:
                    return derived

    for part in parts:
        derived = _sanitize_output_basename(part)
        if derived and derived.lower() not in _GENERIC_OUTPUT_NAME_PARTS:
            return derived
    return "sample"


def _sniff_input_level(path: str) -> str:
    """Read the header of a tabular file and guess whether it contains
    transcript-level or gene-level quantification.

    Returns ``"transcript"`` or ``"gene"``.
    """
    import csv

    with open(path) as f:
        reader = csv.reader(
            f, delimiter="\t" if path.endswith((".sf", ".tsv")) else ","
        )
        try:
            header = next(reader)
        except StopIteration:
            return "gene"
    lower = {h.strip().lower() for h in header}
    if lower & _TX_HEADER_TOKENS:
        return "transcript"
    return "gene"


def _restore_noop_plot_patches() -> None:
    """Reverse every entry in ``_NOOP_PLOT_RESTORE_QUEUE`` and clear it.

    Best-effort: a failed restore on one entry must not block the
    others (e.g. a module that was unloaded between patch and
    restore). Idempotent: clearing the queue means a second call
    returns immediately.
    """
    while _NOOP_PLOT_RESTORE_QUEUE:
        target, attr, original = _NOOP_PLOT_RESTORE_QUEUE.pop()
        try:
            if isinstance(target, dict):
                target[attr] = original
            else:
                setattr(target, attr, original)
        except (AttributeError, TypeError):
            pass


def _render_therapy_pathway_state(
    *,
    enabled,
    prefix,
    therapy_scores,
    cancer_code,
    disease_state_caption,
    output_dpi,
):
    """Render the current pathway state and remove any stale prior artifact."""

    if not enabled:
        return None
    output_path = Path(
        f"{prefix}-therapy-pathway-state.png"
        if prefix
        else "therapy-pathway-state.png"
    )
    try:
        from ..plot_therapy import plot_therapy_pathway_state

        figure = plot_therapy_pathway_state(
            therapy_response_scores=therapy_scores,
            cancer_code=cancer_code,
            disease_state_caption=disease_state_caption,
            save_to_filename=str(output_path),
            save_dpi=output_dpi,
        )
    except Exception as exc:  # noqa: BLE001 - optional report artifact
        print(f"[warn] Therapy-pathway state plot failed: {exc}")
        figure = None
    if figure is None:
        output_path.unlink(missing_ok=True)
        output_path.with_suffix(".pdf").unlink(missing_ok=True)
        return None
    return str(output_path)


def _entity_consensus_refit_message(
    previous_cancer_code,
    cancer_code,
    consensus,
):
    """Describe the decision rule that survived final-scope refitting."""

    consensus = consensus or {}
    if consensus.get("majority_decisive_candidate"):
        rule = "Entity evidence majority reproduced after final-scope refit"
    elif consensus.get("decomposition_decision_was_decisive"):
        rule = (
            "Background-separated tumor program reproduced after "
            "final-scope refit"
        )
    else:
        rule = "Entity consensus reproduced after final-scope refit"
    return f"[analysis] {rule}: {previous_cancer_code} → {cancer_code}"


def _final_cancer_call_outputs(
    analysis,
    *,
    cancer_code,
    reference_cancer_code,
    inferred_site_context,
    initial_cancer_type="",
):
    """Build the canonical final cancer-call manifest payload."""

    outputs = {
        "cancer_type": cancer_code,
        "reference_cancer_type": reference_cancer_code,
        "cancer_type_context": analysis.get("cancer_type_context"),
        "cancer_call_rescue": (analysis.get("cancer_call_rescue") or {}).get(
            "kind"
        ),
        "sample_mode": analysis.get("sample_mode"),
        "purity": {
            "overall_estimate": (analysis.get("purity") or {}).get(
                "overall_estimate"
            ),
            "overall_lower": (analysis.get("purity") or {}).get(
                "overall_lower"
            ),
            "overall_upper": (analysis.get("purity") or {}).get(
                "overall_upper"
            ),
        },
        "inferred_site_context": inferred_site_context,
    }
    if initial_cancer_type and initial_cancer_type != cancer_code:
        outputs["initial_cancer_type"] = initial_cancer_type
        outputs["finalized_after_decomposition"] = True
    return outputs


@lru_cache(maxsize=256)
def _has_operational_analysis_reference(code):
    """Whether ``code`` can anchor purity/decomposition analysis directly.

    A TCGA-style pan-cancer column is sufficient, but not required: some
    pirlygenes cohorts (SCLC, NBL, MBL, RT, ...) have observed/deconvolved
    expression references plus marker support even though they are absent from
    the broad TCGA matrix. Those should still be usable as the analysis anchor
    for a refined child label.
    """
    if not code:
        return False
    if _has_pan_cancer_expression_cohort(code):
        return True
    try:
        from ..analyze.cancer_type_context import expression_reference_options
        from ..tumor_purity import _has_direct_purity_markers

        direct_refs = expression_reference_options(code, include_fallback=False)
        has_deconvolved_ref = any(
            record.source_kind == "deconvolved_tumor_reference"
            for record in direct_refs
        )
        return has_deconvolved_ref and bool(_has_direct_purity_markers(code))
    except Exception:
        return False


def _is_defining_fusion_label(code):
    """True for rare labels whose diagnosis should stay report-scoped.

    These may have exact expression references, but a broad lineage fallback can
    still be useful for cohort-normalized plots/pathway context. NUT carcinoma
    is the canonical case: the report label is NUTM, while squamous fallback
    context remains helpful unless the fusion/diagnostic layer asks otherwise.
    """
    if not code:
        return False
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        match = reg[reg["code"].astype(str) == str(code)]
        if match.empty:
            return False
        return str(match.iloc[0].get("fusion_driven") or "").strip().lower() == (
            "defining"
        )
    except Exception:
        return False


def _registry_parent_analysis_scope(report_scope):
    """Return an operational parent scope for a registry child label."""
    if not report_scope:
        return None
    try:
        from trufflepig.cancer_ontology import cancer_type_registry
        from ..plot import resolve_cancer_type

        reg = cancer_type_registry()
        match = reg[reg["code"].astype(str) == str(report_scope)]
        if match.empty:
            return None
        parent = str(match.iloc[0].get("parent_code") or "").strip()
        if not parent:
            return None
        parent_code = resolve_cancer_type(parent)
        if not main_attr("_has_operational_analysis_reference", _has_operational_analysis_reference)(parent_code):
            return None
        return parent_code
    except Exception:
        return None


@lru_cache(maxsize=1)
def _pan_cancer_expression_cohort_codes():
    """Codes with actual broad TPM columns in the analysis reference matrix."""
    try:
        from ..reference import pan_cancer_expression

        df = pan_cancer_expression(technical_rna_normalize=True)
        return frozenset(
            str(col).removesuffix("_TPM")
            for col in df.columns
            if str(col).endswith("_TPM")
        )
    except Exception:
        return None


def _has_pan_cancer_expression_cohort(code):
    """True when ``code`` has a broad pan-cancer TPM column."""
    if not code:
        return False
    codes = main_attr("_pan_cancer_expression_cohort_codes", _pan_cancer_expression_cohort_codes)()
    if codes is None:
        # Preserve older control flow if the reference loader is unavailable;
        # the downstream lookup will surface the original failure.
        return True
    return str(code).strip().upper() in codes


def _is_registry_only_label(code):
    """True when the code has a registry row but no expression cohort.

    Used to distinguish curated-only labels (NUT carcinoma, ...) from
    full expression-cohort codes (COAD, SARC, OS, ...). Registry-only
    labels carry ``source_cohort = LITERATURE_CURATED`` (or empty).
    """
    if not code:
        return False
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        match = reg[reg["code"].astype(str) == str(code)]
        if match.empty:
            return False
        source = str(match.iloc[0].get("source_cohort") or "").strip().upper()
        return source in {"LITERATURE_CURATED", ""}
    except Exception:
        return False
