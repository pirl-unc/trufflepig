"""Brief and detailed text/markdown/HTML/PDF report assembly."""

from ..analyze import cancer_type_context_from_analysis
from trufflepig.expression_qc import (
    expression_qc_rescue_summary_line,
    qc_category_levels_lines,
    technical_rna_component_phrase,
)
from ..plot import CANCER_TYPE_NAMES
from ..cancer_ontology import cancer_codes_entity_compatible
from ..sample_context import (
    heuristic_support_label,
    length_pair_display_label,
    length_pair_index_available,
    library_prep_clause,
    library_prep_display_label,
    mt_signal_limit_label,
)
from ..rna_qc import rna_quant_qc_markdown
from ..format import render_fold
from ..reporting import (
    cancer_code_display_name,
    component_display_label,
    report_disease_state_text,
)

from ._constants import (
    _LINEAGE_EXPRESSED_TPM_FLOOR,
    _MT_EXPECTED_MISSING_PREPS,
)
from ._io_and_qc import compose_disease_state_narrative
from ._display import (
    _background_section_config,
    _cancer_label,
    _decomposition_section_title,
    _extract_markdown_section,
    _format_purity_interval,
    _lineage_caveat_text,
    _purity_ci_phrase,
    _purity_metric_label,
    _sample_mode_display,
    _selected_report_scope_caveat,
    _strip_terminal_punctuation,
)
from ._decomposition_purity import (
    _hypothesis_display_label,
    _hypothesis_label,
)
from ._report_differential import (
    _cancer_type_context_line,
    _cancer_type_vote_summary_markdown,
    _format_tissue_driver_genes,
    _integrated_evidence_bullets,
    _retained_cancer_type_differential_markdown,
    _summarize_sample_call,
    _tumor_type_sanity_markdown,
)
from ._report_evidence import (
    _fusion_evidence_markdown,
    _rare_marker_hypotheses_markdown,
    _variant_effect_markdown,
)


def _classify_lineage_calibration_genes(sorted_genes, median_p):
    """Split lineage-calibration genes for the purity-per-gene narration.

    Returns ``(retained, expressed_below_scale, possibly_lost)``:

    - ``retained`` — per-gene purity within half the median: a reliable anchor.
    - Genes below that half-median threshold are excluded from the estimate as
      outliers; the reason matters for how they read:
      - ``expressed_below_scale`` — still expressed (sample TPM ≥
        ``_LINEAGE_EXPRESSED_TPM_FLOOR``): the low ratio is reference scaling,
        not loss.
      - ``possibly_lost`` — low ratio AND low expression: a genuine low/absent
        signal that can honestly read as de-differentiation.
    """
    if median_p is None or median_p <= 0:
        return list(sorted_genes), [], []
    retained, expressed_below_scale, possibly_lost = [], [], []
    for g in sorted_genes:
        if g["purity"] >= median_p * 0.5:
            retained.append(g)
        elif (g.get("sample_tpm") or 0.0) >= _LINEAGE_EXPRESSED_TPM_FLOOR:
            expressed_below_scale.append(g)
        else:
            possibly_lost.append(g)
    return retained, expressed_below_scale, possibly_lost


def _generate_text_reports(
    analysis,
    report_view,
    embedding_meta,
    prefix,
    decomp_results=None,
    input_path=None,
    ranges_df=None,
    sample_id=None,
    df_expr=None,
    report_content=None,
):
    """Write the detailed ``*-analysis.md`` report."""
    cancer_code = analysis["cancer_type"]
    purity = analysis["purity"]
    conclusion = report_view.purity
    mhc1 = analysis["mhc1"]
    top_tissues = analysis["tissue_scores"][:5]
    tissue_score_details = {
        row.get("tissue"): row
        for row in (analysis.get("tissue_score_details") or [])
        if row.get("tissue")
    }
    candidate_trace = analysis.get("candidate_trace", [])
    family_summary = analysis.get("family_summary", {})
    fit_quality = analysis.get("fit_quality", {})
    sample_mode = analysis.get("sample_mode", "auto")
    constraints = analysis.get("analysis_constraints", {})
    cancer_type_context = cancer_type_context_from_analysis(analysis)
    reference_cancer_code = cancer_type_context.code_for("reference") or cancer_code
    reference_cancer_name = cancer_code_display_name(
        reference_cancer_code,
        CANCER_TYPE_NAMES.get(reference_cancer_code, reference_cancer_code),
    )
    call_summary = analysis.get("call_summary") or _summarize_sample_call(
        analysis,
        decomp_results or [],
        sample_mode=sample_mode,
    )
    best_decomp = decomp_results[0] if decomp_results else None
    family_display = family_summary.get("display")
    subtype_clause = family_summary.get("subtype_clause")

    sample_context = analysis.get("sample_context")

    # Disease-state synthesis (#78) — still used by analysis.md.
    disease_state_paragraph = compose_disease_state_narrative(analysis)
    disease_state_display = report_disease_state_text(
        disease_state_paragraph,
        analysis=analysis,
    )

    # The old free-form ``*-summary.md`` paragraph (disease-state +
    # QC + headline + composition + therapy-response state) was
    # retired in 4.41.0 — every block already lived in analysis.md.
    # The name ``summary.md`` now carries what used to be
    # ``brief.md`` (the 1-page clinician file).

    # --- Detailed report ---
    lines = ["# Detailed Sample Analysis\n"]
    if report_content:
        from ..report_language import report_literal

        lines[0] = "# Detailed Sample Analysis: " + report_literal(report_content.identity["title"]) + "\n"
        lines.extend(block["text"] + "\n" for block in report_content.specimen_blocks)
    if input_path:
        # Input path at the top so the file is self-identifying even
        # without sample_context downstream. Propagated from
        # ``analyze()`` along with the rest of the analysis dict.
        lines.append(f"*Input*: `{input_path}`\n")

    lines.append("## Sample framing\n")
    if sample_context is not None:
        prep_clause = library_prep_clause(sample_context.library_prep)
        pres_label = sample_context.preservation.replace("_", " ")
        if pres_label == "fresh frozen":
            pres_label = "fresh/frozen-like"
        lines.append(
            f"- **Input type**: {prep_clause}; "
            f"preservation inferred as {pres_label} from RNA QC."
        )
    scale_qc = analysis.get("expression_scale_qc") or {}
    if scale_qc.get("converted_from") == "log2_tpm_plus_one":
        post_sum = scale_qc.get("post_conversion_sum_tpm") or scale_qc.get("sum_tpm")
        sum_clause = f"; post-conversion sum {post_sum/1_000_000:.2f}M" if post_sum else ""
        lines.append(
            "- **Expression scale QC**: input resembled log2(TPM+1); converted "
            f"to linear TPM before interpretation{sum_clause}."
        )
    elif scale_qc.get("warnings"):
        lines.append(f"- **Expression scale QC**: {scale_qc['warnings'][0]}.")
    rna_qc = analysis.get("rna_quant_qc") or {}
    if rna_qc.get("summary"):
        warning_clause = ""
        if rna_qc.get("warnings"):
            warning_clause = f"; caution: {str(rna_qc['warnings'][0]).rstrip('.')}"
        lines.append(f"- **RNA quantification QC**: {rna_qc['summary']}{warning_clause}.")
    rescue_line = expression_qc_rescue_summary_line(
        analysis.get("expression_qc_rescue")
    )
    if rescue_line:
        lines.append("- " + rescue_line)
    if call_summary.get("label_options"):
        active_label = call_summary["label_options"][0]
        call_is_provisional = (
            report_view.call_confidence.tier == "low"
            or len(call_summary["label_options"]) > 1
        )
        if call_is_provisional:
            lines.append(
                f"- **Working cancer call**: {_cancer_label(active_label)} "
                "(provisional; retained alternatives are summarized under "
                "Cancer-Type Differential)."
            )
        else:
            lines.append(f"- **Working cancer call**: {_cancer_label(active_label)}.")
    context_line = _cancer_type_context_line(cancer_type_context)
    if context_line:
        lines.append(context_line)
    if reference_cancer_code != cancer_code:
        if cancer_type_context.fine_expression_available:
            lines.append(
                f"- **Fallback expression reference**: exact {_cancer_label(cancer_code)} "
                "expression is preferred where supported; broad cohort-normalized "
                f"steps fall back to {reference_cancer_code} ({reference_cancer_name}) "
                "for purity/range context, pathway fold-changes, and reference-space plots."
            )
        else:
            lines.append(
                f"- **Fallback expression reference**: {reference_cancer_code} "
                f"({reference_cancer_name}) is used for cohort-normalized expression, "
                "purity/range context, pathway fold-changes, and reference-space plots because "
                "an exact expression reference is not available; "
                f"{_cancer_label(cancer_code)} remains the report label."
            )
    purity_heading = _purity_metric_label(sample_mode).title()
    if conclusion.status == "discordant_estimators":
        if conclusion.unresolved_reason == "cancer_type_unresolved":
            lines.append(
                "- **Quantitative conclusion**: **unresolved** — tumor identity "
                "is unestablished; the modeled residual may include benign muscle or stroma."
            )
        elif conclusion.unresolved_reason == "same_lineage_not_identifiable":
            stress = (
                f" Same-lineage stress-test range {conclusion.same_lineage_range[0]:.0%}–"
                f"{conclusion.same_lineage_range[1]:.0%} (assumption range, not a confidence interval)."
                if conclusion.same_lineage_range else ""
            )
            lines.append(
                f"- **{purity_heading}**: **quantitatively unresolved** because "
                "tumor and benign bone/mesenchymal cells share the modeled RNA "
                "programs; operating estimate "
                f"{_format_purity_interval(conclusion.estimate, conclusion.lower, conclusion.upper)}."
                + stress
            )
        else:
            lines.append(
                f"- **{purity_heading}**: **quantitatively unresolved**; operational "
                f"model {_format_purity_interval(conclusion.estimate, conclusion.lower, conclusion.upper)} "
                "for downstream calculations only."
            )
    else:
        lines.append(
            f"- **{purity_heading}**: "
            f"{_purity_ci_phrase(conclusion.estimate, conclusion.lower, conclusion.upper)}."
        )
    if call_summary.get("site_indeterminate"):
        lines.append("- **Background/site context**: indeterminate.")
    elif call_summary.get("reported_site"):
        lines.append(f"- **Background/site context**: {call_summary['reported_site']}.")
    if call_summary.get("site_note"):
        lines.append(
            f"- **Note**: {_strip_terminal_punctuation(call_summary['site_note'])}."
        )
    lines.append("")

    if disease_state_display:
        disease_state_markdown = str(disease_state_display).replace(
            " **Active IFN response**",
            "\n\n**Active IFN response**",
        )
        lines.append("## Disease and pathway state\n")
        lines.append(disease_state_markdown)
        lines.append("")

    integrated_bullets = _integrated_evidence_bullets(
        analysis,
        decomp_results or [],
    )
    if integrated_bullets:
        lines.append("## Integrated evidence synthesis\n")
        lines.extend(integrated_bullets)
        lines.append("")

    fusion_body = _fusion_evidence_markdown(analysis)
    if fusion_body:
        lines.append(fusion_body)
        lines.append("")
    rare_marker_body = _rare_marker_hypotheses_markdown(analysis)
    if rare_marker_body:
        lines.append(rare_marker_body)
        lines.append("")
    variant_body = _variant_effect_markdown(
        analysis,
        heading="## Mutation/CNV expression-effect hypotheses",
    )
    if variant_body:
        lines.append(variant_body)
        lines.append("")

    # Tissue-composition screen (#149) — same signal that drives the
    # brief banner and the summary top-line, surfaced here with the
    # full top-3 tissues / top-3 cohorts so a reader doing a deep
    # analysis.md read sees the tissue-composition prior inline.
    hvt = analysis.get("healthy_vs_tumor")
    if hvt is not None and hvt.top_normal_tissues:
        from pirlygenes.gene_sets_cancer import proliferation_panel_gene_names

        _prolif_panel_size = len(proliferation_panel_gene_names())
        lines.append("## Tissue Composition Screen\n")
        lines.append(f"- **Cancer hint**: {hvt.cancer_hint}")
        lines.append(
            f"- **Proliferation panel**: "
            f"{hvt.proliferation_log2_mean:.2f} log2-TPM mean across "
            f"{hvt.proliferation_genes_observed}/{_prolif_panel_size} genes observed"
        )
        hpa_line = ", ".join(
            f"{t.removesuffix('_nTPM').replace('_', ' ')} (ρ={rho:.2f})"
            for t, rho in hvt.top_normal_tissues[:3]
        )
        lines.append(
            f"- **Top external healthy-tissue reference matches**: {hpa_line}"
        )
        tcga_line = ", ".join(
            f"{t.removesuffix('_TPM')} (ρ={rho:.2f})"
            for t, rho in hvt.top_tcga_cohorts[:3]
        )
        lines.append(f"- **Top cancer-reference matches**: {tcga_line}")
        # Surface the reasoning trace (which rule fired + rationale)
        # so a reader can audit how the tissue-composition screen arrived at the hint.
        # Full tumor-evidence breakdown (per-channel scores + aggregate)
        # so the hint isn't a black box.
        lines.append(f"- **Evidence**: {hvt.evidence.synthesis()}")
        lines.append("")

    # Input characterization (#68) — surfaced before quality/decomp so
    # readers see whether the file we analysed was transcript-level vs
    # gene-level, whole-transcriptome vs panel, poly-A vs total RNA,
    # before they scrutinise downstream numbers.
    if sample_context is not None:
        ctx_signals = sample_context.signals or {}
        lines.append("## Input characterization\n")
        if input_path:
            lines.append(f"- **Source file**: `{input_path}`")
        lines.append(
            f"- **Library prep**: {library_prep_display_label(sample_context.library_prep)} "
            f"({heuristic_support_label(sample_context.library_prep_confidence)})"
        )
        lines.append(
            f"- **Preservation**: {sample_context.preservation.replace('_', ' ')}"
            + f"; length-pair {length_pair_display_label(sample_context)}"
        )
        raw_scale_qc = analysis.get("raw_expression_scale_qc") or {}
        scale_qc = analysis.get("expression_scale_qc") or {}
        if raw_scale_qc:
            lines.append(
                f"- **Expression scale QC (raw)**: sum {raw_scale_qc.get('sum_tpm', 0.0):.0f}; "
                f"max {raw_scale_qc.get('max_tpm', 0.0):.1f}; "
                f"housekeeping median {raw_scale_qc.get('housekeeping_median_tpm', 0.0):.1f}."
            )
            technical_phrase = technical_rna_component_phrase(raw_scale_qc)
            if technical_phrase:
                lines.append(
                    f"- **Technical RNA burden (raw)**: {technical_phrase}."
                )
                if length_pair_index_available(sample_context):
                    lines.append(
                        "- **QC-axis interpretation**: the degradation index is a "
                        "long/short transcript-pair check. It does not clear "
                        "rRNA-pseudogene or rDNA/repeat-mapping denominator artifacts; "
                        "interpret both QC axes together."
                    )
            lines.extend(qc_category_levels_lines(raw_scale_qc))
        if scale_qc and analysis.get("expression_qc_rescue", {}).get("applied"):
            lines.append(
                f"- **Expression scale QC (analysis TPM)**: sum {scale_qc.get('sum_tpm', 0.0):.0f}; "
                f"max {scale_qc.get('max_tpm', 0.0):.1f}; "
                "mtDNA/rRNA/pseudogene-like features set to zero before renormalization."
            )
        rescue_line = expression_qc_rescue_summary_line(
            analysis.get("expression_qc_rescue")
        )
        if rescue_line:
            lines.append("- " + rescue_line)
            lines.append(
                "- **QC figures**: see `*-expression-top-features-qc.png`, "
                "`*-expression-concentration-curve-qc.png`, "
                "`*-qc-reference-mtdna.png`, and "
                "`*-qc-reference-technical-rna-burden.png`."
            )
        rna_qc_body = rna_quant_qc_markdown(
            analysis.get("rna_quant_qc"),
            heading="### Run-level quantifier QC",
        )
        if rna_qc_body:
            lines.append("")
            lines.append(rna_qc_body)
        n_det = ctx_signals.get("genes_detected_above_1_tpm")
        if n_det is not None:
            # Labeled by frame so it is not read as contradicting the
            # "Gene detection" count in the run-level quantifier QC table:
            # that count is the raw quantifier frame at >=1 TPM, this one is
            # the symbol-collapsed (transcript/proteoform-folded) frame at
            # >1 TPM, so the two legitimately differ (#85 minor).
            lines.append(
                f"- **Detection breadth** (gene-symbol frame): {n_det} genes with TPM > 1 "
                f"({ctx_signals.get('genes_detected_above_10_tpm', 0)} with TPM > 10, "
                f"{ctx_signals.get('genes_detected_above_0p5_tpm', 0)} with TPM > 0.5); "
                "counted on symbol-collapsed TPM, so it can differ from the run-level "
                "quantifier detection count."
            )
        top50 = ctx_signals.get("top_50_share_of_total_tpm")
        top2000 = ctx_signals.get("top_2000_share_of_total_tpm")
        if top50 is not None:
            concentration = (
                f"- **Concentration**: top 50 genes carry {top50:.0%} of total TPM"
            )
            if top2000 is not None:
                concentration += f"; top 2000 carry {top2000:.0%}"
            lines.append(concentration)
        concentration_level = str(
            ctx_signals.get("expression_concentration_level") or ""
        ).strip()
        if concentration_level in {"high", "extreme"}:
            dominant = ctx_signals.get("dominant_expression_genes") or []
            top_bits = []
            for row in dominant[:5]:
                gene = str(row.get("gene") or "").strip()
                share = row.get("share")
                qc_class = str(row.get("qc_class") or "").strip()
                if gene and isinstance(share, (int, float)):
                    class_suffix = (
                        f" ({qc_class})"
                        if qc_class and qc_class != "protein-coding/other"
                        else ""
                    )
                    top_bits.append(f"{gene} {share:.0%}{class_suffix}")
            suffix = f"; dominant genes: {', '.join(top_bits)}" if top_bits else ""
            lines.append(
                f"- **Expression concentration QC**: {concentration_level}ly concentrated "
                "TPM distribution; this can reflect technical RNA, "
                "ribosomal-pseudogene/small-RNA carryover, blood or immune-clone "
                f"dominance, low library complexity, or assay/input issues{suffix}."
            )
        if ctx_signals.get("likely_targeted_panel"):
            lines.append(
                "- **Likely targeted panel** (few detected genes or >90% TPM "
                "concentrated in top 2000 genes) — downstream scores assume "
                "whole-transcriptome input; interpret carefully."
            )
        log2_med = ctx_signals.get("log2_tpm_median")
        if log2_med is not None:
            lines.append(
                f"- **Expression range**: log2(TPM+1) median={log2_med:.2f}, "
                f"IQR={ctx_signals.get('log2_tpm_iqr', 0):.2f}, "
                f"p95={ctx_signals.get('log2_tpm_p95', 0):.2f}"
            )
        if sample_context.missing_mt:
            lines.append(
                f"- **Mitochondrial signal limited**: {mt_signal_limit_label(ctx_signals)}; "
                "degradation signal from MT fraction is unreliable."
            )
        lines.append("")

    # Sample quality — driven by the step-1 SampleContext so the
    # three report sections (summary / analysis / targets) agree
    # (#77). The raw sample_quality output is still used for its
    # tissue-matched baselines, but the top-level "is this sample
    # degraded?" answer comes from sample_context.preservation.
    quality = analysis.get("quality")
    if quality:
        lines.append("## Sample Quality\n")
        deg = quality["degradation"]
        cul = quality["culture"]

        if sample_context is not None:
            # Preservation call is the sample_context call; the
            # sample_quality raw-signal read is shown as supporting
            # detail under it, not as a competing verdict.
            preservation_label = sample_context.preservation.replace("_", " ")
            prep = getattr(sample_context, "library_prep", "unknown")
            prep_label = prep.replace("_", " ")
            lines.append(
                f"**Preservation**: {preservation_label} "
                f"(library prep inferred as *{prep_label}*, "
                f"{heuristic_support_label(sample_context.library_prep_confidence)})"
            )
            if (
                sample_context.degradation_severity
                and sample_context.degradation_severity != "none"
            ):
                lines.append(
                    f"- Severity: {sample_context.degradation_severity}"
                    + (
                        f" (length-pair index {sample_context.degradation_index:.2f})"
                        if length_pair_index_available(sample_context)
                        else ""
                    )
                )
        else:
            lines.append(f"**RNA degradation**: {deg['level']}")
        if sample_context is not None and ctx_signals.get("mt_genes_valid", 0) == 0:
            lines.append("- Mitochondrial fraction: unavailable (no valid MT gene TPM values)")
        elif (
            sample_context is not None
            and ctx_signals.get("mt_genes_valid", 0)
            < ctx_signals.get("mt_genes_total", 0) - 3
        ):
            lines.append(
                f"- Mitochondrial fraction (partial MT panel, "
                f"{ctx_signals['mt_genes_valid']}/{ctx_signals['mt_genes_total']} valid): "
                f"{deg['mt_fraction']:.1%}; not used to infer library prep."
            )
        else:
            lines.append(f"- Mitochondrial fraction: {deg['mt_fraction']:.1%}")
        lines.append(f"- Ribosomal protein fraction: {deg['rp_fraction']:.1%}")
        if deg.get("long_short_ratio") is not None:
            lines.append(
                f"- Long/short transcript index: {deg['long_short_ratio']:.2f}"
            )
        # #77: only echo the raw sample_quality "MT filtered" message
        # when the inferred library prep doesn't already explain it.
        prep = getattr(sample_context, "library_prep", None) if sample_context else None
        mt_expected_missing = prep in _MT_EXPECTED_MISSING_PREPS
        suppress_mt_rp_baseline = (
            mt_expected_missing and deg.get("mt_fraction", 1.0) < 0.005
        )
        if deg.get("matched_tissue") and not suppress_mt_rp_baseline:
            lines.append(
                f"- External healthy-tissue reference QC baseline: {deg['matched_tissue']} "
                f"(expected MT={deg['baseline_mt']:.1%}, RP={deg['baseline_rp']:.1%})"
            )
            if deg.get("mt_fold") is not None:
                lines.append(
                    f"- Relative to that QC baseline: MT {deg['mt_fold']:.1f}×, "
                    f"RP {deg['rp_fold']:.1f}×"
                )
        elif deg.get("matched_tissue") and suppress_mt_rp_baseline:
            lines.append(
                "- MT/RP baseline comparison is not emphasized here because this "
                "library prep can under-represent mitochondrial reads; preservation "
                "is judged mainly from the long/short transcript index."
            )
        if deg["level"] not in ("normal", "unknown"):
            lines.append(f"- *{deg['message']}*")
        elif deg["level"] == "unknown" and not mt_expected_missing:
            lines.append(f"- *{deg['message']}*")
        lines.append("")

        # Cell-culture / stress section is only meaningful when the
        # sample may plausibly be a cell line. Skip for solid-tumor
        # biopsies (#77) — the HSP90AA1 / GLS elevated pattern is
        # almost always hypoxia / tumor metabolism, already covered
        # by the therapy-response hypoxia axis.
        skip_culture = sample_mode == "solid"
        if not skip_culture:
            lines.append(
                f"**Cell culture / cell line**: {cul['level'].replace('_', ' ')}"
            )
            lines.append(f"- Culture-stress z-score: {cul['stress_score']:.1f}")
            lines.append(
                f"- External stromal/immune reference marker mean: "
                f"{cul['tme_mean_tpm']:.1f} TPM "
                f"({'absent' if cul['tme_absent'] else 'present'})"
            )
            if cul["top_stress_genes"]:
                top_genes_str = ", ".join(
                    f"{g}={t:.0f}" for g, t in cul["top_stress_genes"][:5]
                )
                lines.append(f"- Top stress genes: {top_genes_str}")
            if cul["level"] != "normal":
                lines.append(f"- *{cul['message']}*")
            lines.append("")

    # Cancer type identification
    lines.append("## Cancer Type Identification\n")
    lines.append(f"- **Sample mode**: {_sample_mode_display(sample_mode)}")
    # #33 source attribution — show whether the call was auto-detected
    # or user-specified. Used to live only in the retired summary.md.
    source_label = {
        "auto-detected": "auto-detected",
        "user-specified": "user-specified",
    }.get(analysis.get("cancer_type_source"))
    if source_label:
        lines.append(f"- **Call source**: {source_label}")
    if fit_quality.get("label"):
        lines.append(f"- **Fit quality**: {fit_quality['label']}")
    if fit_quality.get("message"):
        lines.append(f"- **Fit note**: {fit_quality['message']}")
    if call_summary.get("label_options"):
        active_label = call_summary["label_options"][0]
        lines.append(f"- **Report label**: {_cancer_label(active_label)}")
        scope_caveat = _selected_report_scope_caveat(analysis)
        if scope_caveat:
            lines.append(f"- **Report-label caveat**: {scope_caveat}")
        if len(call_summary["label_options"]) >= 2:
            lines.append(
                "- **Retained alternatives**: see Cancer-Type Differential below; "
                "these are not active downstream report labels."
            )
    if family_display:
        lines.append(f"- **Broad family context**: {family_display}")
        if subtype_clause:
            family_codes = [str(code) for code in family_summary.get("codes") or []]
            if len(family_codes) >= 2:
                lines.append(
                    f"- **Broad reference candidates within family**: {subtype_clause}"
                )
            elif reference_cancer_code != cancer_code and family_codes:
                lines.append(
                    f"- **Reference cohort within family**: {_cancer_label(family_codes[0])} "
                    "is used for broad expression context; it is not a separate "
                    "refined report label."
                )
            elif family_codes:
                lines.append(
                    f"- **Top reference candidate within family**: {_cancer_label(family_codes[0])}"
                )
    if constraints:
        if constraints.get("cancer_type"):
            lines.append(
                f"- **Externally supplied report label**: {constraints['cancer_type']}"
            )
        if constraints.get("sample_mode"):
            lines.append(
                f"- **Requested sample mode**: {_sample_mode_display(constraints['sample_mode'])}"
            )
        if constraints.get("tumor_context"):
            lines.append(
                f"- **Requested tumor context**: {constraints['tumor_context']}"
            )
        if constraints.get("site_hint"):
            lines.append(f"- **Requested site hint**: {constraints['site_hint']}")
        if constraints.get("decomposition_templates"):
            lines.append(
                "- **Requested decomposition templates**: "
                + ", ".join(constraints["decomposition_templates"])
            )
    inferred_site = analysis.get("inferred_site_context") or {}
    if inferred_site:
        lines.append(
            "- **RNA background context**: external reference comparison "
            f"matched {str(inferred_site.get('tissue') or '').replace('_', ' ')} "
            f"(score {float(inferred_site.get('score') or 0.0):.2f}); the model uses "
            f"a {str(inferred_site.get('site') or '').replace('_', ' ')} background, "
            "but this does not establish the biopsy site or a metastatic site."
        )
    # Display candidates in the order of the stated ranking metric (Normalized =
    # support_fraction_of_top, top = 1.0). The stored trace order can lag this,
    # which previously rendered a lower-scoring row above a higher-scoring one.
    ranked_candidates = (
        sorted(
            candidate_trace,
            key=lambda r: (
                float(r.get("support_fraction_of_top") or 0.0),
                float(r.get("support_geomean") or 0.0),
            ),
            reverse=True,
        )
        if candidate_trace
        else []
    )
    if not candidate_trace:
        top_cancers = analysis.get(
            "top_cancers", [(cancer_code, analysis["cancer_score"])]
        )
        for code, score in top_cancers[:5]:
            lines.append(f"- **{_cancer_label(code)}**: {score:.3f}")
    tumor_type_sanity = _tumor_type_sanity_markdown(analysis)
    if tumor_type_sanity:
        lines.append("")
        lines.append(tumor_type_sanity)
    lines.append("")

    if candidate_trace:
        vote_summary = _cancer_type_vote_summary_markdown(
            analysis,
            call_summary=call_summary,
        )
        if vote_summary:
            lines.append("")
            lines.append(vote_summary)
        differential = _retained_cancer_type_differential_markdown(
            analysis,
            call_summary=call_summary,
            decomp_results=decomp_results or [],
        )
        if differential:
            lines.append("")
            lines.append(differential)
        lines.append("")
        lines.append("### Cancer Type Inference — Candidate Ranking\n")
        lines.append(
            "Each row is a top-level cancer-code hypothesis considered by the classifier. "
            "Most of these labels are broad reference cohorts, but later steps can also "
            "use finer subtype and decomposition references from non-TCGA sources. Three scores summarize the "
            "match; the top row is the pan-cancer signature-ranker leader, which may differ from the "
            "active report label when stronger orthogonal evidence selects another row.\n\n"
            "- **Signature** (0–1): raw match quality between the sample's expression and "
            "this candidate's broad reference signature, computed as the mean fixed-universe "
            "within-sample percentile of cancer-type-enriched genes. Interpretable on its "
            "own — higher means the candidate program dominates the sample transcriptome. "
            "Does not account for purity or lineage concordance.\n"
            "- **Geomean** (0–1): the geometric mean of the five factors that feed the "
            "ranking (signature × purity × lineage support × signature stability × family "
            "factor). Stays bounded on [0, 1] so it's comparable across samples, unlike "
            "the raw product which collapses toward zero.\n"
            "- **Normalized** (0–1, top = 1.0): each candidate's composite support score "
            "divided by the top candidate's. Use this to judge separation — if the runner-up "
            "is ≪ 1.0, the top call is well-isolated; values near 1.0 mean the call is "
            "ambiguous between rows.\n\n"
            "Supporting columns: **Purity** is the overall tumor-purity estimate under "
            "this hypothesis; **Lineage** is a purity estimate derived only from the "
            "curated lineage genes for that candidate cancer type; **Concordance** is "
            "how well those lineage genes match the expected pattern for that candidate.\n"
        )
        lines.append(
            "| Cancer | Family | Signature | Geomean | Normalized | Purity | Lineage | Concordance |"
        )
        lines.append(
            "|--------|--------|-----------|---------|------------|--------|---------|-------------|"
        )
        for row in ranked_candidates[:8]:
            lineage = row.get("lineage_purity")
            concordance = row.get("lineage_concordance")
            lines.append(
                f"| {_cancer_label(row['code'])} | {row.get('family_label') or '—'} | "
                f"{row.get('signature_score', 0.0):.3f} | "
                f"{row.get('support_geomean', 0.0):.3f} | "
                f"{row.get('support_fraction_of_top', 0.0):.3f} | "
                f"{row.get('purity_estimate', 0.0):.3f} | "
                f"{'%.3f' % lineage if lineage is not None else '—'} | "
                f"{'%.3f' % concordance if concordance is not None else '—'} |"
            )
        rescue_row = next(
            (row for row in candidate_trace[:8] if row.get("support_override")),
            None,
        )
        if rescue_row:
            support_override = rescue_row.get("support_override") or {}
            rescue_kind = str(support_override.get("kind") or "")
            lines.append("")
            if rescue_kind == "low_purity_prad_stromal_context":
                lines.append(
                    "*Pitfall-aware ranking note*: the PRAD row was promoted above the "
                    "stromal/SARC row because prostate tissue markers and the raw PRAD "
                    "signature were strong while the epithelial PRAD lineage program was "
                    "attenuated. The SARC row remains visible as a near-tied stromal/"
                    "smooth-muscle alternative, not as a resolved diagnosis."
                )
            elif rescue_kind == "coarse_tcga_orphan_context":
                recommended = str(
                    support_override.get("recommended_code")
                    or rescue_row.get("code")
                    or ""
                )
                competitor = str(support_override.get("competing_code") or "")
                competitor_clause = (
                    f" over {_cancer_label(competitor)}" if competitor else ""
                )
                lines.append(
                    "*Context-aware ranking note*: "
                    f"{_cancer_label(recommended)} was promoted{competitor_clause} "
                    "because tissue-composition context and direct cancer evidence supported "
                    "the orphan cancer type more strongly than the broad-family penalty "
                    "allowed."
                )
            else:
                lines.append(
                    "*Context-aware ranking note*: the leading row was promoted by a "
                    "documented cancer-call rescue rule; treat the alternatives as "
                    "visible unresolved hypotheses until pathology/clinical context "
                    "confirms the label."
                )
        lines.append("")

        # Per-candidate evidence tables (pirl-unc/trufflepig#29) — let an
        # LLM consumer re-derive the cancer-biology rationale from
        # tabulated TPMs without re-running the pipeline.
        try:
            from ..evidence_tables import build_candidate_evidence_block

            sample_tpm_by_symbol = {}
            if df_expr is not None and "TPM" in df_expr.columns:
                sym_col = (
                    "gene_symbol"
                    if "gene_symbol" in df_expr.columns
                    else (
                        "canonical_gene_name"
                        if "canonical_gene_name" in df_expr.columns
                        else None
                    )
                )
                if sym_col is not None:
                    grouped = df_expr.groupby(sym_col)["TPM"].max()
                    sample_tpm_by_symbol = {
                        str(k): float(v) for k, v in grouped.items()
                    }
            evidence_lines = build_candidate_evidence_block(
                candidate_trace,
                sample_tpm_by_symbol,
                top_k=3,
                analysis=analysis,
            )
            if evidence_lines:
                lines.extend(evidence_lines)
        except Exception as exc:  # noqa: BLE001 — never let evidence tables break the report
            lines.append(
                f"*Per-candidate evidence tables unavailable: {type(exc).__name__}*"
            )

    # Embedding features. The per-cancer-type / per-normal-tissue reference gene
    # lists are STATIC reference-panel documentation (identical for every sample),
    # so they are collected into an appendix flushed at the end of the report rather
    # than interrupting ~100 lines of sample-specific decision content mid-document.
    embedding_gene_appendix: list[str] = []
    lines.append("## Embedding Features\n")
    lines.append(f"- **Method**: {embedding_meta.get('method', 'unknown')}")
    feature_kind = embedding_meta.get("feature_kind")
    if feature_kind == "hierarchical_scores":
        lines.append(
            f"- **Feature space**: {embedding_meta['n_features']} features built from "
            "family-aware cancer support scores, site/background context, and a purity anchor"
        )
        if embedding_meta.get("families"):
            lines.append(
                f"- **Families represented**: {', '.join(embedding_meta['families'])}"
            )
        if embedding_meta.get("sites"):
            lines.append(
                f"- **Site/background axes**: {', '.join(embedding_meta['sites'][:8])}"
                + (" ..." if len(embedding_meta["sites"]) > 8 else "")
            )
        lines.append(f"- **Cancer types represented**: {embedding_meta['n_types']}/33")
        lines.append("")
        lines.append(
            "The hierarchy embedding uses the same broad-family gating and subtype "
            "support logic as the main classifier, while adding host/background "
            "context axes. The 2D embedding therefore reflects the same evidence "
            "hierarchy shown in the candidate trace rather than a flat gene-only space."
        )
    elif feature_kind == "pan_reference_genes":
        lines.append(f"- **Total genes**: {embedding_meta['n_genes']}")
        lines.append(f"- **Cancer types represented**: {embedding_meta['n_types']}/33")
        lines.append(
            "- **Healthy-tissue reference panels represented**: "
            f"{embedding_meta.get('n_normals', 0)}"
        )
        lines.append(
            f"- **Selection density**: {embedding_meta.get('n_genes_per_type', 'NA')} "
            "genes per TCGA cancer type; "
            f"{embedding_meta.get('n_genes_per_normal', 'NA')} per healthy-tissue reference"
        )
        if embedding_meta.get("anchor_added"):
            lines.append(
                f"- **Curated tissue anchors added**: "
                f"{', '.join(embedding_meta['anchor_added'])}"
            )
        lines.append("")
        lines.append(
            "The pan-reference embedding is a shared external-reference map: it "
            "selects discriminating genes for TCGA cancer medians and HPA healthy-"
            "tissue reference panels, then scales cancer cohorts, subtype references, "
            "healthy-tissue references, and the "
            "sample in one robust log-expression space. It is intended for visual "
            "orientation, not as the cancer-call classifier."
        )
        lines.append("")
        lines.append(
            "Per-cancer-type and per-healthy-tissue reference gene lists are tabulated "
            "in the **Reference-panel gene sets** appendix at the end of this report."
        )
        embedding_gene_appendix.append("### Genes per cancer type\n")
        embedding_gene_appendix.append("| Cancer | Genes |")
        embedding_gene_appendix.append("|--------|-------|")
        for ct in sorted(embedding_meta["per_type"]):
            genes = embedding_meta["per_type"][ct]
            if genes:
                embedding_gene_appendix.append(f"| {ct} | {', '.join(genes)} |")
        embedding_gene_appendix.append("")
        embedding_gene_appendix.append("### Genes per healthy-tissue reference\n")
        embedding_gene_appendix.append("| Tissue | Genes |")
        embedding_gene_appendix.append("|--------|-------|")
        for tissue in sorted(embedding_meta.get("per_normal", {})):
            genes = embedding_meta["per_normal"][tissue]
            if genes:
                embedding_gene_appendix.append(f"| {tissue} | {', '.join(genes)} |")
    else:
        lines.append(f"- **Total genes**: {embedding_meta['n_genes']}")
        lines.append(f"- **Cancer types represented**: {embedding_meta['n_types']}/33")
        if embedding_meta.get("fallback_types"):
            lines.append(
                f"- **Fallback types** (z-score only, no S/N filter): "
                f"{', '.join(embedding_meta['fallback_types'])}"
            )
        if embedding_meta.get("cta_added"):
            lines.append(
                f"- **Curated CTAs added**: {', '.join(embedding_meta['cta_added'])}"
            )
        lines.append("")
        lines.append(
            "Per-cancer-type reference gene lists are tabulated in the "
            "**Reference-panel gene sets** appendix at the end of this report."
        )
        embedding_gene_appendix.append("### Genes per cancer type\n")
        embedding_gene_appendix.append("| Cancer | Genes |")
        embedding_gene_appendix.append("|--------|-------|")
        for ct in sorted(embedding_meta["per_type"]):
            genes = embedding_meta["per_type"][ct]
            if genes:
                embedding_gene_appendix.append(f"| {ct} | {', '.join(genes)} |")
    lines.append("")

    # Purity / composition
    lines.append(f"## {_purity_metric_label(sample_mode).title()}\n")
    from ..report_language import render_report_paragraph

    lines.append(render_report_paragraph(
        "purity_summary", purity=conclusion, show_confidence_reasons=True,
    ))
    purity_source = conclusion.method or ""
    if conclusion.unresolved_reason == "cancer_type_unresolved":
        lines.append(
            "- **Quantitative basis**: exploratory background subtraction. Neither "
            "the residual fraction nor the shared lineage markers establish tumor identity."
        )
    elif purity_source == "background_residual":
        residual_fraction = (
            (purity.get("components") or {})
            .get("decomposition", {})
            .get("residual_fraction")
        )
        fitted_background = (
            1.0 - float(residual_fraction)
            if isinstance(residual_fraction, (int, float))
            else None
        )
        basis = (
            f" after fitting {fitted_background:.0%} as non-tumor background"
            if fitted_background is not None
            else ""
        )
        lines.append(
            "- **Quantitative basis**: background-residual decomposition"
            f"{basis}. No calibrated tumor-specific signature estimate was "
            "available; lineage markers support tumor identity but are not "
            "treated as a purity percentage."
        )
    stability = (analysis.get("decomposition") or {}).get("purity_stability") or {}
    decomp_code = str(
        (analysis.get("decomposition") or {}).get("best_cancer_type") or ""
    )
    uncertainty_basis = []
    if decomp_code and decomp_code != str(reference_cancer_code or ""):
        try:
            decomp_is_descendant = cancer_codes_entity_compatible(
                decomp_code, reference_cancer_code
            )
        except (KeyError, TypeError, ValueError):
            decomp_is_descendant = False
        if decomp_is_descendant:
            uncertainty_basis.append(
                f"the {decomp_code} descendant decomposition supplies the quantitative "
                f"point without refining the {reference_cancer_code} report label"
            )
    if stability.get("tme_overexplained"):
        uncertainty_basis.append(
            "the fit is marked fragile because background components can over-absorb "
            "tumor expression"
        )
    if stability.get("estimator_disagreement"):
        uncertainty_basis.append(
            "different quantitative estimators support non-overlapping scenarios"
        )
    caveat = purity.get("degradation_caveat") or {}
    if caveat.get("severity") and caveat.get("severity") != "none":
        uncertainty_basis.append(
            f"{caveat.get('severity')} RNA degradation widens the interval"
        )
    if uncertainty_basis:
        lines.append("- **Uncertainty basis**: " + "; ".join(uncertainty_basis) + ".")
    components = purity.get("components", {})
    purity_reference_source = str(
        purity.get("reference_expression_source") or ""
    )
    bulk_purity_reference = (
        not purity_reference_source
        or purity_reference_source
        in {
            "pan_cancer",
            "parent_pan_cancer",
            "member_union_pan_cancer",
        }
    )
    enrichment_reference_label = (
        f"{reference_cancer_code} bulk cohort reference"
        if bulk_purity_reference
        else f"{reference_cancer_code} tumor-only expression reference"
    )
    for comp_name in ("stromal", "immune"):
        comp = components.get(comp_name, {})
        if isinstance(comp, dict):
            enrichment = comp.get("enrichment", 0)
            lines.append(
                f"- **{comp_name.title()}** enrichment: {render_fold(enrichment)} "
                f"vs {enrichment_reference_label}"
            )
    integration = components.get("integration", {})
    if integration.get("signature_deprioritized"):
        lines.append(
            "- **Integration note**: the tumor-specific signature panel was weaker and less stable "
            "than the lineage panel, so it was downweighted rather than used as a hard lower bound."
        )
    interval_cap = components.get("decomposition_interval_cap", {})
    if isinstance(interval_cap, dict) and interval_cap:
        lines.append(
            "- **Decomposition interval cap**: upper purity bound constrained from "
            f"{interval_cap.get('original_upper', 0):.0%} to "
            f"{interval_cap.get('constrained_upper', 0):.0%} because the best-fit "
            "decomposition assigns "
            f"{interval_cap.get('modeled_non_tumor_fraction', 0):.0%} of the sample "
            "to estimated external non-tumor reference components."
        )
    if sample_mode == "pure":
        lines.append(
            "- **Interpretation**: in pure-population mode this estimate is a consistency check "
            "against the matched lineage profile, not a bulk admixture fraction."
        )
    elif sample_mode == "heme":
        lines.append(
            "- **Interpretation**: in heme mode this estimate is a malignant-lineage proxy, "
            "not a strict tumor-vs-immune split."
        )

    # Lineage gene narrative
    lineage = components.get("lineage", {})
    lineage_genes = lineage.get("per_gene", [])
    fine_lineage_fallback = bulk_purity_reference and reference_cancer_code != cancer_code
    if lineage_genes and conclusion.unresolved_reason == "cancer_type_unresolved":
        lines.append(
            "\nPer-gene lineage ratios are withheld as purity estimates because "
            "shared muscle or stromal expression establishes neither sarcoma "
            "identity nor a malignant-cell fraction.\n"
        )
    elif lineage_genes:
        lines.append("")
        if bulk_purity_reference:
            lines.append("### Lineage Gene Calibration\n")
            if fine_lineage_fallback:
                lines.append(
                    f"This calibration uses the broad {reference_cancer_code} "
                    f"lineage panel because no separate {cancer_code} purity panel "
                    "is available. Its genes are not specific to the fine report "
                    "label. Each per-gene ratio compares sample clean-TPM "
                    "expression with the broad bulk cohort reference (adjusted "
                    "for that cohort's median purity); none can independently "
                    "resolve malignant cells from benign cells of the same lineage.\n"
                )
            else:
                lines.append(
                    "Purity was refined using cancer-type lineage genes — genes with "
                    "known high expression in this tumor type and low external "
                    "stromal/immune reference background. "
                    "Each gene independently estimates purity by comparing the sample's "
                    "clean-TPM expression to the bulk cohort reference (adjusted for "
                    "the cohort's median purity).\n"
                )
        else:
            lines.append("### Lineage Identity Genes\n")
            lines.append(
                "These genes support the selected tumor identity by comparing the "
                "sample with a tumor-only expression reference. They do **not** "
                "provide a calibrated tumor-purity estimate; the quantitative "
                "purity above comes from background-residual decomposition.\n"
            )

        # Sort genes into clusters
        sorted_genes = sorted(lineage_genes, key=lambda g: g["purity"], reverse=True)
        median_p = lineage.get("purity")

        # Identify retained vs excluded, and split the excluded cluster by
        # whether the gene is actually expressed — a high-TPM low-ratio gene is a
        # reference-scaling outlier, not de-differentiation (#85.2).
        retained, expressed_below_scale, possibly_lost = (
            _classify_lineage_calibration_genes(sorted_genes, median_p)
        )

        # Not found in sample — but distinguish genuinely absent from
        # detected-but-uninformative. The estimator skips lineage genes
        # whose TME bleed-through in the reference exceeds their tumor
        # contribution; those genes are still present in the sample at
        # real TPM, they just can't anchor a lineage purity. The
        # canonical case is SARC-ACTA2: ACTA2 at ~190 TPM in the
        # sample but TME-dominated at the TCGA SARC reference.
        from ..tumor_purity import LINEAGE_GENES

        cancer_code_local = purity.get("cancer_type", cancer_code)
        all_lineage = LINEAGE_GENES.get(cancer_code_local, [])
        found_names = {g["gene"] for g in lineage_genes}
        skipped_detected = {
            entry["gene"]: entry for entry in lineage.get("skipped_detected", [])
        }
        # Model participation is not a detection assay. A gene can be absent
        # from ``per_gene`` because a cancer-specific filter or a winning
        # subtype panel excluded it even though the input contains measurable
        # expression. Use the sample itself as the final authority on
        # detection so those genes are described as detected-but-not-used,
        # never as absent.
        if df_expr is not None:
            from ..common import build_sample_tpm_by_symbol

            sample_tpm = build_sample_tpm_by_symbol(df_expr)
            for gene_name in all_lineage:
                if gene_name in found_names or gene_name in skipped_detected:
                    continue
                sample_value = float(sample_tpm.get(gene_name, 0.0) or 0.0)
                if sample_value > 0:
                    skipped_detected[gene_name] = {
                        "gene": gene_name,
                        "sample_tpm": sample_value,
                        "reason": "not_used_in_lineage_calibration",
                    }
        not_found = [
            g for g in all_lineage if g not in found_names and g not in skipped_detected
        ]

        if fine_lineage_fallback:
            lines.append(
                f"**Parent-panel ratio** per row = expression relative to the "
                f"broad {reference_cancer_code} bulk cohort after its median "
                "cohort impurity is accounted for. These are conditional model "
                f"ratios, not independent {cancer_code} malignant-cell purity estimates.\n"
            )
            value_heading = "Parent-panel ratio"
        elif bulk_purity_reference:
            lines.append(
                "**Purity est.** per row = an independent purity estimate from "
                "that gene alone: sample expression divided by the bulk reference "
                "after its median cohort impurity is accounted for.\n"
            )
            value_heading = "Purity est."
        else:
            lines.append(
                "**Relative expression** per row = sample expression relative to "
                "the tumor-only reference, capped at 100%. It is identity evidence, "
                "not a tumor-fraction measurement.\n"
            )
            value_heading = "Relative expression"
        lines.append(
            f"**Lineage caveat**: {_lineage_caveat_text(sample_mode, cancer_code_local)}\n"
        )
        lines.append(f"| Gene | {value_heading} | Interpretation |")
        lines.append("|------|------------|----------------|")
        _interp_by_gene = {}
        for g in retained:
            _interp_by_gene[g["gene"]] = (
                "retained in parent panel" if fine_lineage_fallback else "retained — reliable"
            )
        for g in expressed_below_scale:
            _interp_by_gene[g["gene"]] = "expressed — below reference scale"
        for g in possibly_lost:
            _interp_by_gene[g["gene"]] = "likely de-differentiated / low"
        for g in sorted_genes:
            interp = _interp_by_gene.get(
                g["gene"],
                "retained in parent panel" if fine_lineage_fallback else "retained — reliable",
            )
            lines.append(f"| {g['gene']} | {g['purity']:.1%} | {interp} |")
        for gene_name, entry in skipped_detected.items():
            s_tpm = entry["sample_tpm"]
            # Keep resolution proportional to magnitude so a 0.3 TPM
            # gene doesn't render as "0 TPM".
            if s_tpm < 0.01:
                tpm_str = "<0.01"
            elif s_tpm < 0.1:
                tpm_str = f"{s_tpm:.2f}"
            elif s_tpm < 10:
                tpm_str = f"{s_tpm:.1f}"
            else:
                tpm_str = f"{s_tpm:.0f}"
            reason = entry.get("reason")
            if reason == "tme_dominated":
                explanation = (
                    "estimated stromal/immune background exceeds the patient "
                    "tumor expression estimate for this cancer type"
                )
            elif reason in {
                "not_in_cancer_specific_panel",
                "not_used_in_lineage_calibration",
            }:
                explanation = (
                    "not specific enough to this cancer type for purity "
                    "calibration"
                )
            else:
                explanation = (
                    "the matching cohort/gene reference is unavailable for "
                    "calibration"
                )
            lines.append(
                f"| {gene_name} | — | detected {tpm_str} TPM — "
                f"uninformative ({explanation}) |"
            )
        for g in not_found:
            lines.append(f"| {g} | — | not detected |")

        lines.append("")

        if retained:
            retained_names = ", ".join(g["gene"] for g in retained)
            if bulk_purity_reference and all(
                lineage.get(key) is not None for key in ("purity", "lower", "upper")
            ):
                lines.append(
                    f"**{'Parent-panel cluster' if fine_lineage_fallback else 'Reliable cluster'}** ({lineage['purity']:.0%}, "
                    f"IQR {lineage['lower']:.0%}\u2013{lineage['upper']:.0%}): "
                    f"{retained_names}. "
                    "These genes are expressed at levels consistent with their "
                    "bulk cohort reference, indicating retained lineage identity "
                    "(does not distinguish tumor cells from normal cells of the same lineage)."
                )
            elif bulk_purity_reference:
                lines.append(
                    f"**{'Parent-panel cluster' if fine_lineage_fallback else 'Reliable cluster'}**: {retained_names}. "
                    "These genes are expressed at levels consistent with their "
                    "bulk cohort reference, indicating retained lineage identity "
                    "(does not distinguish tumor cells from normal cells of the same lineage)."
                )
            else:
                lines.append(
                    f"**Identity-consistent cluster**: {retained_names}. "
                    "These genes are expressed at levels consistent with their "
                    "tumor-only reference. This supports lineage identity but is "
                    "not a tumor-fraction measurement."
                )
        if expressed_below_scale:
            exp_names = ", ".join(g["gene"] for g in expressed_below_scale)
            if bulk_purity_reference:
                lines.append(
                    f"\n**Expressed, below reference scale**: {exp_names}. "
                    "These genes are expressed in this sample (see the bulk TPM in the "
                    "target tables) but give low per-gene purity ratios against a high "
                    "bulk cohort reference — a reference-scaling effect, not loss of "
                    "expression. They are excluded from the purity estimate as scaling "
                    "outliers, not read as de-differentiation."
                )
            else:
                lines.append(
                    f"\n**Expressed, below tumor-reference scale**: {exp_names}. "
                    "These genes are detected in the sample but are lower than the "
                    "tumor-only reference. This can reflect reference scaling or "
                    "biologic variation; it is not used to estimate tumor fraction."
                )
        if possibly_lost:
            lost_names = ", ".join(g["gene"] for g in possibly_lost)
            lines.append(
                f"\n**Possible low / de-differentiated**: {lost_names}. "
                "These genes give much lower purity estimates and are expressed at "
                "low TPM, so the tumor may have reduced or lost expression of these "
                "markers — common in metastatic or treatment-resistant disease. "
                "These are excluded from the purity estimate."
            )
        if not_found:
            lines.append(f"\n**Not detected**: {', '.join(not_found)}.")

    lines.append("")

    # MHC expression
    lines.append("## MHC Expression\n")
    lines.append("| Gene | TPM |")
    lines.append("|------|-----|")
    for gene in ["HLA-A", "HLA-B", "HLA-C", "B2M"]:
        lines.append(f"| {gene} | {mhc1.get(gene, 0):.0f} |")
    mhc2 = analysis.get("mhc2", {})
    if mhc2:
        for gene, val in sorted(mhc2.items()):
            lines.append(f"| {gene} | {val:.0f} |")
    lines.append("")

    # Background / context signatures
    bg_title, bg_intro = _background_section_config(sample_mode)
    lines.append(f"## {bg_title}\n")
    lines.append(bg_intro)
    lines.append("| Reference tissue/program | Score | N genes | Top matching genes |")
    lines.append("|--------------------------|-------|---------|--------------------|")
    for tissue, score, n in top_tissues:
        detail = tissue_score_details.get(tissue, {})
        drivers = _format_tissue_driver_genes(detail.get("drivers"))
        lines.append(f"| {tissue} | {score:.3f} | {n} | {drivers} |")
    lines.append("")

    if (
        decomp_results
        or call_summary.get("site_indeterminate")
        or call_summary.get("hypothesis_display")
    ):
        lines.append(f"## {_decomposition_section_title(sample_mode)}\n")
        if call_summary.get("site_indeterminate"):
            lines.append("Reported site/template call: **indeterminate**.\n")
        elif call_summary.get("reported_site") is not None:
            lines.append(
                f"Reported template/site call: **{call_summary['reported_site']}**"
                + (
                    f" ({call_summary['reported_context']})\n"
                    if call_summary.get("reported_context")
                    else "\n"
                )
            )
        if call_summary.get("site_note"):
            lines.append(call_summary["site_note"] + "\n")
        if len(call_summary.get("hypothesis_display", [])) == 2:
            lines.append(
                (
                    "Exploratory decomposition: best-fitting reference model is **"
                    if analysis.get("cancer_type_abstention")
                    else "Decomposition model comparison: selected report-compatible fit is **"
                )
                + _hypothesis_label(
                    call_summary["hypothesis_display"][0],
                    primary_code=cancer_code,
                    analysis=analysis,
                )
                + "**; closest alternative is **"
                + _hypothesis_label(
                    call_summary["hypothesis_display"][1],
                    primary_code=cancer_code,
                    analysis=analysis,
                )
                + (
                    "**. Neither fit establishes tumor identity or a malignant-cell fraction.\n"
                    if analysis.get("cancer_type_abstention")
                    else "**. The alternative is context, not a second report label.\n"
                )
            )
        if decomp_results:
            lines.append(
                "| Hypothesis | Use | Score | "
                + ("Conditional residual fraction" if analysis.get("cancer_type_abstention") else "Estimated tumor fraction")
                + " | Tissue score | Warnings |"
            )
            lines.append("|------------|-----|-------|----------------|--------------|----------|")
            for row in decomp_results[:6]:
                warnings = "; ".join(row.warnings) if row.warnings else ""
                warnings = warnings.replace(
                    "TME background",
                    "external stromal/immune reference background",
                )
                use = "selected" if row is best_decomp else "comparison"
                lines.append(
                    f"| {_hypothesis_display_label(row, primary_code=cancer_code, analysis=analysis)} | "
                    f"{use} | {row.score:.3f} | {row.purity:.3f} | "
                    f"{row.template_tissue_score:.3f} | {warnings} |"
                )
            lines.append("")

        if best_decomp is not None and not best_decomp.component_trace.empty:
            lines.append("### Estimated RNA Components\n")
            lines.append(
                "These are model-wide RNA mixture weights, not the percentage of "
                "every gene that is subtracted. Per-gene subtraction depends on "
                "that gene's abundance in each external reference profile; the "
                "gene-attribution TSV records those values.\n"
            )
            lines.append(
                "| External reference component | Estimated share of model | Marker score | Top markers |"
            )
            lines.append("|------------------------------|--------------------------|--------------|-------------|")
            # #79: collapse components with < 0.5% fraction into a
            # single summary row so the useful entries are legible.
            trace_df = best_decomp.component_trace
            shown = trace_df[trace_df["fraction"] >= 0.005]
            hidden = trace_df[trace_df["fraction"] < 0.005]
            for _, row in shown.iterrows():
                comp = row["component"]
                marker_score = row["marker_score"]
                score_cell = (
                    f"{marker_score:.3f}"
                    if isinstance(marker_score, (int, float))
                    and marker_score is not None
                    else (marker_score if marker_score else "—")
                )
                top_markers_cell = row["top_markers"]
                # Matched-normal compartments have no decomposition
                # markers by design (see panels.py); annotate rather
                # than leave the empty cell unexplained (#79).
                if str(comp).startswith("matched_normal_") and (
                    not top_markers_cell or str(top_markers_cell).strip() == ""
                ):
                    top_markers_cell = "*external healthy-tissue reference component — no separate matched normal sample; the fraction comes from the RNA model, not discriminative markers*"
                    if score_cell in ("—", "", "0.000", "0.0"):
                        score_cell = "n/a"
                lines.append(
                    f"| {component_display_label(comp, include_model_role=True)} | "
                    f"{row['fraction']:.3f} | {score_cell} | {top_markers_cell} |"
                )
            if len(hidden):
                lines.append(
                    f"| *other components* | *{hidden['fraction'].sum():.3f} total across "
                    f"{len(hidden)} components < 0.5%* | — | — |"
                )
            lines.append("")

    if ranges_df is not None:
        try:
            from ..brief import build_actionable

            therapy_md = build_actionable(
                analysis,
                ranges_df,
                cancer_code=cancer_code,
                disease_state=disease_state_display,
                sample_id=sample_id,
                report_view=report_view,
            )
            therapy_section = _extract_markdown_section(
                therapy_md,
                "## Therapy Prioritization",
            )
            if therapy_section:
                lines.append(therapy_section)
                lines.append("")
        except Exception as exc:
            print(f"[warn] Could not fold therapy landscape into analysis.md: {exc}")

        lines.append(
            "*Stepwise deductions and the full target tables live in `*-evidence.md`.*"
        )

    # Flush the static reference-panel gene tables as an appendix at the very end,
    # after all sample-specific decision content (see the Embedding Features note).
    if embedding_gene_appendix:
        lines.append("")
        lines.append("## Appendix: reference-panel gene sets\n")
        lines.append(
            "*Static external-reference map gene selection — the discriminating "
            "genes chosen for TCGA cancer medians and HPA healthy-tissue reference "
            "panels. Identical "
            "for every sample; included for provenance, not sample-specific "
            "interpretation.*\n"
        )
        lines.extend(embedding_gene_appendix)

    analysis_path = "%s-analysis.md" % prefix if prefix else "analysis.md"
    with open(analysis_path, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"[report] Saved {analysis_path}")
