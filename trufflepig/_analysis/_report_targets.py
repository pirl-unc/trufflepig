"""Therapeutic target report construction and ranking."""

from ..analyze import cancer_type_context_from_analysis
from pirlygenes.gene_sets_cancer import cancer_therapy_targets
from ..plot import CANCER_TYPE_NAMES
from ..sample_context import length_pair_index_available
from ..rna_biomarker_proxies import rna_biomarker_proxy_therapy_context
from ..format import (
    render_fraction_no_decimal,
    render_tpm,
)
from ..reporting import (
    cancer_code_display_name,
    canonical_target_symbol,
    cancer_therapy_panel_for_analysis,
    context_expression_band_cell,
    expression_independent_indication,
    expression_independent_interpretation,
    expression_independent_rna_context,
    format_missing_observation_cell,
    format_missing_observation_interp,
    normal_expression_context,
    report_disease_state_text,
    subtype_curation_scope_note,
    target_observation_state,
    join_report_clauses,
    therapy_path_context,
    therapy_path_rank,
    therapy_rna_context_conflict,
    therapy_row_rna_context_inactive,
    therapy_state_caution,
    tumor_band_cell,
    target_interpretation_summary,
    target_reliability_reasons,
    target_reliability_status,
    tpm_semantics_note,
    tumor_attribution_band_text,
    tumor_attribution_context,
)

from ._facade import main_attr
from ._io_and_qc import (
    _format_attribution_cell,
    _metabolic_axes_rows,
    _render_vs_tcga_cell,
    annotate_surface_targets_with_cross_signals,
    compose_disease_state_narrative,
)
from ._display import (
    _cancer_label,
    _matched_normal_split_summary,
    _mhc1_status_text,
    _purity_ci_phrase,
    _purity_metric_label,
    _sample_mode_display,
    _selected_report_scope_label,
    _strip_terminal_punctuation,
    _target_report_mode_intro,
    _target_value_label,
)
from ._report_differential import (
    _integrated_evidence_bullets,
    _same_lineage_target_rank_rows,
    _summarize_sample_call,
    _target_reliability_series,
)


def _build_target_report(
    ranges_df,
    analysis,
    cancer_type,
    purity_result,
    decomp_results=None,
):
    """Return tumor-expression range report using purity/decomposition bounds."""
    import pandas as pd
    from ..treatment_history import (
        treatment_history_rank,
        treatment_history_supports_review,
    )

    cancer_type_context = cancer_type_context_from_analysis(analysis)
    cancer_code = cancer_type
    cancer_name = cancer_code_display_name(
        cancer_code,
        CANCER_TYPE_NAMES.get(cancer_code, cancer_code),
    )
    reference_cancer_code = cancer_type_context.code_for("reference") or cancer_code
    reference_cancer_name = cancer_code_display_name(
        reference_cancer_code,
        CANCER_TYPE_NAMES.get(reference_cancer_code, reference_cancer_code),
    )
    sample_mode = analysis.get("sample_mode", "solid")
    value_label = _target_value_label(sample_mode)
    p_lo = purity_result["overall_lower"]
    p_mid = purity_result["overall_estimate"]
    p_hi = purity_result["overall_upper"]

    lines = [f"# Therapeutic Target Analysis — {cancer_code} ({cancer_name})\n"]
    lines.append(_target_report_mode_intro(sample_mode, cancer_code, p_lo, p_mid, p_hi))
    lineage_limit = purity_result.get("same_lineage_limit") or {}
    if lineage_limit.get("scenario_upper") is not None:
        lines.append(
            "> **Same-lineage stress test**: the selected operating purity is "
            f"{p_mid:.0%} (within-model interval {p_lo:.0%}–{p_hi:.0%}); "
            f"reassigning shared external bone/mesenchymal reference signal gives "
            f"an assumption range of {lineage_limit['scenario_lower']:.0%}–"
            f"{lineage_limit['scenario_upper']:.0%}. Target source bands below "
            "span those allocations. A target marked scenario-dependent is "
            "provisional; the external reference is not a separate normal "
            "sample from this patient.\n"
        )
    from ..infantile_spindle import (
        infantile_spindle_driver_spectrum_markdown,
        infantile_spindle_guidance_markdown,
    )

    spindle_guidance = infantile_spindle_guidance_markdown(cancer_code, analysis)
    if spindle_guidance:
        lines.append("\n" + spindle_guidance + "\n")
    from ..sarcoma_therapy import sarcoma_subtype_guidance_markdown

    sarcoma_guidance = sarcoma_subtype_guidance_markdown(cancer_code)
    if sarcoma_guidance:
        lines.append("\n" + sarcoma_guidance + "\n")
    driver_spectrum = infantile_spindle_driver_spectrum_markdown(
        cancer_code, analysis
    )
    if driver_spectrum:
        lines.append("\n" + driver_spectrum + "\n")
    if reference_cancer_code != cancer_code:
        expr_ref_code = cancer_type_context.code_for("expression")
        expr_ref_source = ""
        expr_ref_kind = ""
        if (
            expr_ref_code
            and ranges_df is not None
            and len(ranges_df) > 0
            and "expression_reference_code" in ranges_df.columns
        ):
            expr_rows = ranges_df[
                ranges_df["expression_reference_code"].astype(str).eq(expr_ref_code)
            ]
            if not expr_rows.empty and "expression_reference_source" in expr_rows.columns:
                sources = [
                    str(value).strip()
                    for value in expr_rows["expression_reference_source"].dropna().unique()
                    if str(value).strip()
                ]
                expr_ref_source = sources[0] if sources else ""
            if not expr_rows.empty and "expression_reference_kind" in expr_rows.columns:
                kinds = [
                    str(value).strip()
                    for value in expr_rows["expression_reference_kind"].dropna().unique()
                    if str(value).strip()
                ]
                expr_ref_kind = kinds[0] if kinds else ""
        if (
            expr_ref_code
            and expr_ref_code != reference_cancer_code
            and (expr_ref_source or cancer_type_context.fine_expression_available)
        ):
            source_label = (
                expr_ref_source
                or ", ".join(cancer_type_context.fine_expression_sources)
                or "exact expression"
            )
            kind_text = (
                expr_ref_kind
                or cancer_type_context.best_expression_source_kind
                or "expression_reference"
            )
            reference_kind = {
                "deconvolved_tumor_reference": (
                    "external deconvolved tumor-cell reference-panel"
                ),
                "observed_bulk_reference": (
                    "external observed clean-TPM cohort reference-panel"
                ),
                "observed_pan_cancer_reference": (
                    "external observed clean-TPM cohort reference-panel"
                ),
                "computed_member_union_reference": (
                    "external computed member-union cohort reference-panel"
                ),
            }.get(kind_text, "external clean-TPM reference-panel")
            expression_clause = (
                f" Tumor-expression priors use the exact {expr_ref_code} "
                f"{reference_kind} ({source_label}) where genes are present; "
                "tumor expression is still estimated from this "
                "sample's measured clean TPM, purity, and non-tumor attribution. Genes absent "
                f"from that exact reference and broad-cohort "
                f"percentiles use fallback {reference_cancer_code}."
            )
        else:
            expression_clause = (
                f" Tumor-expression priors and broad-cohort percentiles use fallback "
                f"{reference_cancer_code}."
            )
        lines.append(
            f"> **RNA reference context**: exact {cancer_code} expression is preferred "
            "where supported; decomposition, purity, and broad-cohort context use "
            f"fallback {reference_cancer_code} ({reference_cancer_name}) because this "
            f"stage currently needs a broad pan-reference cohort while {cancer_code} is "
            "the refined/registry report label. Curated therapy rows below remain "
            f"keyed to {cancer_code}.{expression_clause}\n"
        )

    # Low-purity background-inflation caveat (#35). Below 20% purity, every
    # residual TPM is amplified ≥5× by the tumor-value division.
    # Combined with incomplete TME subtraction, this can rank classic
    # stromal / ECM genes (FN1, COL1A1/2, DCN) as high-expressing tumor
    # markers. Users must read the caveat before interpreting the CAR-T
    # / ADC / radioligand target tables.
    if p_mid is not None and p_mid < 0.20:
        lines.append(
            f"> **Low-purity caveat**: estimated tumor fraction is "
            f"**{p_mid:.0%}**, so residual TPM is divided by a small "
            "number and amplified ≥5×. Genes heavily expressed in "
            "external fibroblast / endothelial / immune reference components (FN1, "
            "COL1A1/2, DCN, etc.) can appear high in context-expression "
            "even when most of the signal is stromal. Treat the "
            "estimated background and attribution columns as the primary "
            "source check; for any high context-expression estimate, compare "
            "the estimated tumor TPM from the RNA model with the fitted "
            "stromal/immune reference contribution before acting.\n"
        )

    # Sample-context caveat (step 1 propagation): when the sample was
    # flagged as degraded / FFPE, every marker-selection step down the
    # pipeline is noisier and the target medians are correspondingly
    # less reliable.
    sample_context = analysis.get("sample_context")
    if sample_context is not None and sample_context.is_degraded:
        index_str = (
            f" (length-pair index {sample_context.degradation_index:.2f})"
            if length_pair_index_available(sample_context)
            else ""
        )
        lines.append(
            f"> **Degradation caveat**: sample flagged as "
            f"`{sample_context.degradation_severity}` degradation"
            f"{index_str}. Long-transcript TPMs are under-represented; "
            "tumor-expression estimates for long-gene targets carry "
            "higher uncertainty than the reported ranges suggest.\n"
        )
    if sample_mode == "pure":
        lines.append(
            "Each gene is reported as a bounded expression estimate around the observed sample value, "
            f"then contextualized against fallback {reference_cancer_code} broad-reference context where an exact reference is not used.\n"
        )
    elif sample_mode == "heme":
        lines.append(
            "Each gene is reported as a bounded malignant-lineage-enriched expression estimate across "
            f"hematopoietic background assumptions, then contextualized against fallback {reference_cancer_code} "
            "broad-reference context where an exact reference is not used.\n"
        )
    else:
        lines.append(
            "Each gene is reported as a bounded deconvolution across purity and "
            "stromal/immune reference-background assumptions, then contextualized "
            "against fallback "
            f"{reference_cancer_code} broad-reference context where an exact reference is not used.\n"
        )
    lines.append(tpm_semantics_note() + "\n")

    def _flag_series(df, column):
        if column in df.columns:
            return df[column].fillna(False).astype(bool)
        return pd.Series(False, index=df.index)

    def _format_target_stub(row, *, include_tcga=False):
        source = tumor_attribution_context(row)
        normal = normal_expression_context(row)
        parts = [tumor_attribution_band_text(row), normal["label"]]
        therapies = str(row.get("therapies") or "").strip()
        if therapies:
            parts.append(therapies)
        if include_tcga and pd.notna(row.get("tcga_percentile")):
            parts.append(f"TCGA {row['tcga_percentile']:.0%}")
        if source["tier"] != "tumor_supported":
            parts.append(source["label"])
        if source.get("notes"):
            parts.append(source["notes"][0])
        elif normal.get("details"):
            parts.append(normal["details"][0])
        return f"{row['symbol']} ({'; '.join(parts)})"

    def _target_interpretation_cell(
        target_row, expr_row, *, include_maturity=False, target_panel=None
    ):
        if expr_row is None:
            if target_row is not None and expression_independent_indication(target_row):
                parts = [
                    expression_independent_interpretation(target_row),
                    expression_independent_rna_context(None, observation_state=target_observation_state(target_row.get("symbol"), ranges_df)),
                ]
            else:
                sym_for_state = (
                    str(target_row.get("symbol") or "") if target_row is not None else ""
                )
                state = target_observation_state(sym_for_state, ranges_df)
                parts = [format_missing_observation_interp(state)]
            if target_row is not None:
                path_context = therapy_path_context(
                    target_row,
                    analysis=analysis,
                    disease_state=disease_state,
                )
                if path_context:
                    parts.insert(0, path_context)
                conflict = therapy_rna_context_conflict(
                    target_row,
                    analysis=analysis,
                    disease_state=disease_state,
                )
                if conflict:
                    parts.append(conflict)
                state_caution = therapy_state_caution(
                    target_row,
                    analysis=analysis,
                    disease_state=disease_state,
                )
                if state_caution:
                    parts.append(f"current-therapy check: {state_caution}")
                proxy_context = rna_biomarker_proxy_therapy_context(target_row, analysis)
                if proxy_context:
                    parts.append(proxy_context)
            return join_report_clauses(parts)
        if include_maturity:
            return target_interpretation_summary(
                target_row,
                expr_row,
                target_panel=target_panel,
                analysis=analysis,
                disease_state=disease_state,
            )
        source = tumor_attribution_context(expr_row)
        normal = normal_expression_context(expr_row)
        expr_independent = target_row is not None and expression_independent_indication(
            target_row
        )
        if expr_independent:
            parts = [
                expression_independent_interpretation(target_row),
                expression_independent_rna_context(expr_row),
            ]
        else:
            parts = [source["label"], normal["label"]]
        if expr_independent:
            pass
        elif source.get("notes"):
            parts.append(source["notes"][0])
        elif normal.get("details"):
            parts.append(normal["details"][0])
        if target_row is not None:
            path_context = therapy_path_context(
                target_row,
                analysis=analysis,
                disease_state=disease_state,
            )
            if path_context:
                parts.insert(0, path_context)
            conflict = therapy_rna_context_conflict(
                target_row,
                analysis=analysis,
                disease_state=disease_state,
            )
            if conflict:
                parts.append(conflict)
            state_caution = therapy_state_caution(
                target_row,
                analysis=analysis,
                disease_state=disease_state,
            )
            if state_caution:
                parts.append(f"current-therapy check: {state_caution}")
            proxy_context = rna_biomarker_proxy_therapy_context(target_row, analysis)
            if proxy_context:
                parts.append(proxy_context)
        return join_report_clauses(parts)

    def _low_purity_cap_audit_md(target_symbols):
        if not target_symbols or ranges_df is None or len(ranges_df) == 0:
            return []
        if "symbol" not in ranges_df.columns:
            return []
        if (
            "low_purity_cap_applied" not in ranges_df.columns
            and "tumor_attributed_bulk_tpm_pre_low_purity_cap" not in ranges_df.columns
        ):
            return []

        def _num(value, default=0.0):
            try:
                if value is None or pd.isna(value):
                    return default
                return float(value)
            except Exception:
                return default

        target_set = {str(sym).strip() for sym in target_symbols if str(sym).strip()}
        sub = ranges_df[ranges_df["symbol"].astype(str).isin(target_set)].copy()
        if len(sub) == 0:
            return []
        sub["_cap_applied"] = _flag_series(sub, "low_purity_cap_applied").values
        sub["_observed"] = sub["observed_tpm"].map(_num)
        sub["_post_cap"] = sub.get(
            "tumor_attributed_bulk_tpm", sub.get("attr_tumor_tpm", 0.0)
        ).map(_num)
        if "tumor_attributed_bulk_tpm_pre_low_purity_cap" in sub.columns:
            sub["_pre_cap"] = sub[
                "tumor_attributed_bulk_tpm_pre_low_purity_cap"
            ].map(_num)
        else:
            sub["_pre_cap"] = sub["_post_cap"]
        if "low_purity_cap_tpm" in sub.columns:
            sub["_cap_tpm"] = sub["low_purity_cap_tpm"].map(lambda v: _num(v, None))
        else:
            sub["_cap_tpm"] = None

        sub = sub.sort_values(
            ["_cap_applied", "_observed", "symbol"],
            ascending=[False, False, True],
        ).head(12)
        if len(sub) == 0:
            return []

        capped_n = int(sub["_cap_applied"].sum())
        if capped_n == 0:
            return []
        lines_out = [
            "### Low-purity cap audit\n",
            "When estimated tumor fraction is low, the RNA attribution model caps "
            "estimated tumor TPM at `sample bulk TPM (measured) × "
            "estimated tumor fraction × headroom`. Cap status is "
            "tracked across the purity interval: a row can have cap activity in "
            "a low-purity scenario even when the median post-cap value is unchanged. "
            "The full audit is in `*-tumor-expression-ranges.tsv`.\n",
            f"*Shown for therapy-panel genes; {capped_n} of {len(sub)} shown rows have cap activity in at least one purity scenario.*\n",
            "| Gene | Patient bulk TPM (measured) | Patient tumor-attributed TPM before cap (estimated by RNA model) | Patient tumor-attributed TPM after cap (estimated by RNA model) | Cap ceiling range | Status |",
            "|------|---------:|-------------------------------:|--------------------------------:|------------------:|--------|",
        ]
        for _, row in sub.iterrows():
            cap = row.get("_cap_tpm")
            cap_lo = _num(row.get("low_purity_cap_tpm_low"), None)
            cap_hi = _num(row.get("low_purity_cap_tpm_high"), None)

            def _has_number(value):
                return value is not None and not pd.isna(value)

            if (
                _has_number(cap_lo)
                and _has_number(cap_hi)
                and abs(float(cap_hi) - float(cap_lo)) > 0.05
            ):
                cap_cell = f"{float(cap_lo):.1f}-{float(cap_hi):.1f}"
            elif _has_number(cap):
                cap_cell = f"{float(cap):.1f}"
            else:
                cap_cell = "—"
            delta = max(0.0, float(row["_pre_cap"]) - float(row["_post_cap"]))
            if bool(row.get("_cap_applied")) and delta > 0.05:
                status = "median capped upper bound"
            elif bool(row.get("_cap_applied")):
                status = "cap active in interval"
            else:
                status = "fit below cap / not capped"
            lines_out.append(
                f"| {row['symbol']} | {float(row['_observed']):.1f} | "
                f"{float(row['_pre_cap']):.1f} | {float(row['_post_cap']):.1f} | "
                f"{cap_cell} | {status} |"
            )
        lines_out.append("")
        return lines_out

    def _prad_steap_contrast_md(sym_to_row, targets_df=None):
        if cancer_code != "PRAD":
            return []
        steap_rows = {
            sym: sym_to_row.get(sym)
            for sym in ("STEAP1", "STEAP2")
            if sym_to_row.get(sym) is not None
        }
        if len(steap_rows) < 2:
            return []

        def _agents(sym):
            if targets_df is None or len(targets_df) == 0:
                return "—"
            if "symbol" not in targets_df.columns:
                return "—"
            rows = targets_df[targets_df["symbol"].astype(str) == sym]
            labels = []
            for _, target_row in rows.iterrows():
                agent = str(target_row.get("agent") or "").strip()
                phase = str(target_row.get("phase") or "").replace("_", " ").strip()
                if agent and agent.lower() != "nan":
                    labels.append(f"{agent} ({phase})" if phase else agent)
            return "; ".join(labels) if labels else "—"

        lines_out = [
            "### STEAP1 / STEAP2 contrast\n",
            "These prostate-lineage targets are interpreted separately because "
            "they can diverge under treatment pressure and low purity. A lower "
            "STEAP1 tumor expression estimate should not be collapsed into the "
            "STEAP2 result, and a capped STEAP2 estimate should be read as an "
            "upper-bound expression anchor rather than a precise fitted value.\n",
            "| Target | Patient bulk TPM (measured) | Patient tumor-attributed TPM (estimated by RNA model) | Patient context TPM (RNA model estimate) | Estimated source | Cap status | Curated option |",
            "|--------|---------:|----------------------:|------------:|--------------|------------|----------------|",
        ]
        for sym in ("STEAP1", "STEAP2"):
            row = steap_rows[sym]
            source = tumor_attribution_context(row)
            obs = float(row.get("observed_tpm") or 0.0)
            cap_status = (
                "capped upper bound"
                if bool(row.get("low_purity_cap_applied"))
                else "not capped"
            )
            lines_out.append(
                f"| {sym} | {render_tpm(obs)} | {tumor_band_cell(row)} | "
                f"{context_expression_band_cell(row)} | "
                f"{source['label']} ({source['attr_tumor_fraction']:.0%} tumor bulk fraction) | "
                f"{cap_status} | {_agents(sym)} |"
            )
        lines_out.append(
            "\nPractical reading: prioritize the therapy row by both clinical "
            "maturity and estimated tumor support. A more mature STEAP1 therapy "
            "can still be less sample-supported than STEAP2 if STEAP1 is "
            "mostly background or de-differentiated in this specimen.\n"
        )
        return lines_out

    therapy_scores = analysis.get("therapy_response_scores") or {}
    ts_to_show = [
        (cls, s)
        for cls, s in therapy_scores.items()
        if s.state in ("up", "down") and s.per_gene
    ]
    call_summary = analysis.get("call_summary") or _summarize_sample_call(
        analysis,
        decomp_results or [],
        sample_mode=sample_mode,
    )
    fit_quality = analysis.get("fit_quality", {})
    family_display = (analysis.get("family_summary") or {}).get("display")
    disease_state = report_disease_state_text(
        compose_disease_state_narrative(analysis),
        analysis=analysis,
    )
    matched_normal_summary = _matched_normal_split_summary(ranges_df)
    mhc_status_label, mhc_status_text = _mhc1_status_text(analysis.get("mhc1"))
    panel_target_symbols = set()

    # #110: cancer-type-scoped biomarker panel + therapy landscape.
    # Emitted before the general surface/intracellular tables so a
    # clinician reading top-down sees the curated, decision-relevant
    # rows first. Silently omitted for cancer types that aren't yet
    # curated in ``data/cancer-key-genes.csv`` — that's explicit, not
    # a fallback to the general tables.
    try:
        from pirlygenes.gene_sets_cancer import (
            cancer_biomarker_genes,
            cancer_key_genes_cancer_types,
        )

        panel_code, panel_subtype, targets_df = cancer_therapy_panel_for_analysis(
            cancer_code,
            analysis,
            ranges_df=ranges_df,
            therapy_targets_loader=main_attr("cancer_therapy_targets", cancer_therapy_targets),
        )
        panel_display = (
            f"{panel_code} ({str(panel_subtype).replace('_', ' ')})"
            if panel_subtype
            else panel_code
        )
        has_upstream_panel = panel_code in cancer_key_genes_cancer_types()
        if has_upstream_panel or (targets_df is not None and len(targets_df)):
            # ID-based lookup with symbol fallback: biomarker panel
            # comes in as symbols (curated by cancer_biomarker_genes()),
            # we resolve to Ensembl IDs once and query the ID-keyed
            # ranges view. Falls back to symbol view for legacy
            # ranges_df frames without gene_id (tests, etc.).
            from ..common import (
                ranges_by_gene_id,
                ranges_by_symbol,
                panel_symbols_to_gene_ids,
            )
            biomarker_syms_for_lookup = (
                cancer_biomarker_genes(panel_code, subtype=panel_subtype)
                if has_upstream_panel and panel_subtype
                else cancer_biomarker_genes(panel_code)
                if has_upstream_panel
                else []
            )
            _panel_sym_to_id = panel_symbols_to_gene_ids(biomarker_syms_for_lookup)
            _id_to_row = ranges_by_gene_id(ranges_df)
            _sym_to_row_fallback = ranges_by_symbol(ranges_df)

            class _IdFirstLookup:
                """Symbol-keyed adapter that internally resolves via gene_id."""
                def get(self, sym, default=None):
                    gid = _panel_sym_to_id.get(str(sym).strip())
                    row = _id_to_row.get(gid) if gid else None
                    if row is None:
                        row = _sym_to_row_fallback.get(sym, default)
                    return row if row is not None else default

            sym_to_row = _IdFirstLookup()

            lines.append(f"## Biomarker Panel — {panel_display}\n")
            lines.append(
                "Clinician-relevant biomarkers for this cancer type: "
                "lineage confirmation, disease-state indicators, and "
                "diagnostic markers. **Not therapy targets** — see the "
                "Therapy Landscape below for druggable genes.\n"
            )
            if panel_code != cancer_code or panel_subtype:
                lines.append(
                    "*Curation scope:* "
                    + subtype_curation_scope_note(
                        panel_code,
                        panel_subtype=panel_subtype,
                        base_code=cancer_code,
                        base_name=analysis.get("cancer_name") or cancer_code,
                        noun="biomarker and therapy curation",
                    )
                    + "\n"
                )
            biomarker_syms = biomarker_syms_for_lookup
            if biomarker_syms:
                lines.append(
                    "| Gene | Patient bulk TPM (measured) | Patient tumor-attributed TPM (estimated by RNA model) | Patient context TPM (RNA model estimate) | Estimated source |"
                )
                lines.append(
                    "|------|---------------------|-------------------------------|---------------------|-------------|"
                )
                for raw_sym in biomarker_syms:
                    sym = canonical_target_symbol(raw_sym)
                    row = sym_to_row.get(sym)
                    if row is None:
                        missing_cell = format_missing_observation_cell(
                            target_observation_state(sym, ranges_df)
                        )
                        lines.append(f"| {sym} | {missing_cell} | — | — | — |")
                        continue
                    obs = float(row.get("observed_tpm") or 0.0)
                    attribution_cell = _format_attribution_cell(row)
                    tumor_source = tumor_band_cell(row)
                    context_cell = context_expression_band_cell(row)
                    lines.append(
                        f"| {sym} | {render_tpm(obs)} | {tumor_source} | {context_cell} | "
                        f"{attribution_cell} |"
                    )
                lines.append("")
            else:
                lines.append("*No biomarker genes curated for this cancer type.*\n")

            lines.append(f"## Therapy Target Landscape — {panel_display}\n")
            lines.append(
                "Approved and trialed agents with an indication for this "
                f"{cancer_code_display_name(panel_code, panel_display)}, "
                "cross-referenced against sample expression. Rows where the "
                "target is absent from the sample are still shown to make "
                "that explicit.\n"
            )
            lines.append(
                "Interpretation separates the RNA model's source estimate "
                "(`mostly tumor`, `mixed tumor and background`, `mostly background`) "
                "from **healthy-tissue expression context from external references** "
                "(`also expected in healthy tissue`, `broad healthy tissue "
                "expression`, `important healthy tissue expression`, etc.). Phase / class still carry "
                "the clinical-development tier. Treatment-path context flags "
                "standard options, later-line requirements, trial follow-ups, "
                "and possible current/prior therapy exposure.\n"
            )
            lines.append(
                "The broader **actionable expression** figures are discovery "
                "screens: they include surface/ADC/bispecific/radioligand/TCR "
                "targets with expression signal even when the agent is generic, "
                "approved only in another indication, or not disease-matched. "
                "The **priority** list is intentionally narrower: it ranks the "
                "curated cancer-specific therapy landscape by supplied patient "
                "treatment evidence, sourced clinical outcomes, indication fit, "
                "required variant or HLA evidence, clinical maturity, and "
                "estimated tumor attribution. A target such as HER3/ERBB3 or "
                "ADAM9 can therefore appear in the expression screen without "
                "being a priority recommendation for this sample.\n"
            )
            panel_target_symbols = {
                canon
                for canon in (
                    canonical_target_symbol(sym)
                    for sym in targets_df.get("symbol", pd.Series(dtype=object)).dropna()
                )
                if canon and canon.lower() != "nan"
            }
            if lineage_limit.get("scenario_upper") is not None:
                rank_rows = _same_lineage_target_rank_rows(
                    panel_target_symbols, sym_to_row
                )
                if rank_rows:
                    lines.append("### Same-lineage target source stress test\n")
                    lines.append(
                        "RNA source ranks below compare the selected subtraction, "
                        "half reallocation, and full reallocation of the shared "
                        "external reference. They rank source signal among this "
                        "curated panel only; clinical eligibility and treatment "
                        "ranking remain separate. A shifting rank or materiality "
                        "makes source support provisional.\n"
                    )
                    lines.append(
                        "| Target | Selected rank | Half rank | Full rank | "
                        "Material tumor signal |"
                    )
                    lines.append("|--------|--------------:|----------:|----------:|-----------------------|")
                    labels = {
                        "stable_material": "stable across scenarios",
                        "scenario_dependent": "scenario-dependent",
                        "not_material": "not material in modeled scenarios",
                    }
                    for row in rank_rows:
                        status = labels.get(row["status"], "unclassified")
                        if len(set(row["ranks"])) > 1:
                            status += "; source rank shifts"
                        lines.append(
                            f"| {row['symbol']} | {row['ranks'][0]} | "
                            f"{row['ranks'][1]} | {row['ranks'][2]} | {status} |"
                        )
                    lines.append("")
            if len(targets_df):
                # Approved first, then phase_3, phase_2, phase_1,
                # preclinical. Within phase, agent name for stability.
                phase_order = {
                    "approved": 0,
                    "phase_3": 1,
                    "phase_2": 2,
                    "phase_1": 3,
                    "preclinical": 4,
                }
                targets_sorted = targets_df.assign(
                    _history_key=[
                        treatment_history_rank(trow, analysis)
                        for _, trow in targets_df.iterrows()
                    ],
                    _inactive_key=[
                        1 if therapy_row_rna_context_inactive(
                            trow,
                            analysis=analysis,
                            disease_state=disease_state,
                        ) and not treatment_history_supports_review(trow, analysis) else 0
                        for _, trow in targets_df.iterrows()
                    ],
                    _path_key=[
                        therapy_path_rank(
                            trow,
                            analysis=analysis,
                            disease_state=disease_state,
                        )
                        for _, trow in targets_df.iterrows()
                    ],
                    _phase_key=targets_df["phase"].map(
                        lambda p: phase_order.get(str(p), 99)
                    ),
                ).sort_values(
                    [
                        "_history_key",
                        "_inactive_key",
                        "_path_key",
                        "_phase_key",
                        "symbol",
                        "agent",
                    ]
                )

                def _cell(value):
                    if value is None:
                        return "—"
                    s = str(value).strip()
                    if s == "" or s.lower() == "nan":
                        return "—"
                    return s

                def _target_display_record(trow):
                    sym = canonical_target_symbol(_cell(trow.get("symbol")))
                    agent = _cell(trow.get("agent"))
                    agent_class = _cell(trow.get("agent_class"))
                    phase = _cell(trow.get("phase")).replace("_", " ")
                    indication = _cell(trow.get("indication"))
                    expr = None if sym == "—" else sym_to_row.get(sym)
                    from ..therapy_eligibility import (
                        evaluate_therapy_eligibility,
                        requirement_descriptions,
                    )

                    eligibility = evaluate_therapy_eligibility(trow, analysis, panel_subtype=panel_subtype)
                    history_supported = eligibility.history_supported
                    reliability = "provisional"
                    source_reliability = reliability
                    if expr is None:
                        obs_state = target_observation_state(sym, ranges_df)
                        obs_cell = (
                            "*not measured*" if sym == "—"
                            else format_missing_observation_cell(obs_state)
                        )
                        tumor_source_cell = "—"
                        context_cell = "—"
                        attr_cell = "—"
                        interpretation_cell = _target_interpretation_cell(
                            trow, None, target_panel=targets_df,
                        )
                        reliability = (
                            "provisional"
                            if expression_independent_indication(trow)
                            else "unsupported"
                        )
                        source_reliability = reliability
                    else:
                        # Unify bulk-TPM formatting with the Surface Protein /
                        # target-landscape tables (render_tpm drops the decimal
                        # at >=100 TPM) so a gene like EGFR/IGF1R reads the same
                        # value in every section (#85 minor).
                        obs_cell = render_tpm(expr.get("observed_tpm") or 0.0)
                        tumor_source_cell = tumor_band_cell(expr)
                        context_cell = context_expression_band_cell(expr)
                        attr_cell = _format_attribution_cell(expr)
                        interpretation_cell = _target_interpretation_cell(
                            trow,
                            expr,
                            target_panel=targets_df,
                        )
                        lineage_status = str(expr.get("same_lineage_scenario_status") or "")
                        if lineage_status == "scenario_dependent":
                            interpretation_cell = (
                                "Same-lineage stress test: tumor-source support changes "
                                "across allocations; provisional. " + interpretation_cell
                            )
                        elif lineage_status == "stable_material":
                            interpretation_cell = (
                                "Material tumor-source signal persists across modeled "
                                "same-lineage allocations; malignant-cell origin still unconfirmed. "
                                + interpretation_cell
                            )
                        reliability = target_reliability_status(
                            expr,
                            target_row=trow,
                        )
                        source_reliability = target_reliability_status(expr)
                    rna_unsupported = (
                        source_reliability == "unsupported"
                        and not expression_independent_indication(trow)
                        and not history_supported
                    )
                    audit_only = rna_unsupported or not eligibility.permits_review
                    if rna_unsupported:
                        interpretation_cell = (
                            "not sample-supported; negative/background evidence; "
                            + interpretation_cell
                        )
                    # Each eligibility decision is stated once; history and HLA
                    # sentences already in the treatment-path text are not repeated.
                    reasons = requirement_descriptions(eligibility, stated=interpretation_cell)
                    if reasons:
                        interpretation_cell = " ".join(reasons) + " " + interpretation_cell
                    return {
                        "sym": sym,
                        "agent": agent,
                        "agent_class": agent_class,
                        "phase": phase,
                        "indication": indication,
                        "obs_cell": obs_cell,
                        "tumor_source_cell": tumor_source_cell,
                        "context_cell": context_cell,
                        "attr_cell": attr_cell,
                        "interpretation_cell": interpretation_cell,
                        "audit_only": audit_only,
                    }

                target_records = [
                    _target_display_record(trow)
                    for _, trow in targets_sorted.iterrows()
                ]
                active_records = [row for row in target_records if not row["audit_only"]]
                audit_records = [row for row in target_records if row["audit_only"]]

                def _render_target_records(records):
                    lines.append(
                        "| Target | Agent | Class | Phase | Indication | "
                        "Patient bulk TPM (measured) | Patient tumor-attributed TPM (estimated by RNA model) | Patient context TPM (RNA model estimate) | Estimated source | Interpretation |"
                    )
                    lines.append(
                        "|--------|-------|-------|-------|------------|"
                        "----------|-------------------------------|---------------------|-------------|----------------|"
                    )
                    for rec in records:
                        bold = (
                            "**"
                            if rec["phase"] == "approved" and rec["sym"] != "—"
                            else ""
                        )
                        lines.append(
                            f"| {bold}{rec['sym']}{bold} | {rec['agent']} | {rec['agent_class']} | "
                            f"{rec['phase']} | {rec['indication']} | {rec['obs_cell']} | "
                            f"{rec['tumor_source_cell']} | {rec['context_cell']} | {rec['attr_cell']} | "
                            f"{rec['interpretation_cell']} |"
                        )
                    lines.append("")

                if audit_records:
                    lines.append(
                        "### Supported by patient treatment history, sample evidence, or otherwise "
                        "clinically reviewable rows\n"
                    )
                    if active_records:
                        _render_target_records(active_records)
                    else:
                        lines.append(
                            "*No curated therapy row had mostly tumor or otherwise clinically reviewable RNA evidence in this sample.*\n"
                        )
                    lines.append(
                        "### Other curated rows — eligibility or sample support not established\n"
                    )
                    lines.append(
                        "These rows remain visible for prioritization and audit. Some lack the required "
                        "clinical eligibility assay; others lack estimated tumor support. Read the "
                        "row-level interpretation before carrying a target or therapy forward.\n"
                    )
                    _render_target_records(audit_records)
                else:
                    _render_target_records(active_records)
                lines.extend(_prad_steap_contrast_md(sym_to_row, targets_df))
                lines.extend(_low_purity_cap_audit_md(panel_target_symbols))
            else:
                lines.append(
                    "*No clinician-validated therapy targets curated for "
                    "this cancer type yet. The general Surface / "
                    "Intracellular tables below are ranked by raw "
                    "expression, not by approved indication.*\n"
                )
    except Exception as _lm_err:
        # Never fail the whole report on curation / loader issues.
        print(f"[warn] Could not render cancer-key-genes panel: {_lm_err}")

    # Pre-sort the key target categories so the summary and the full
    # tables agree on what "top" means.
    ctas = ranges_df[
        ranges_df["is_cta"] & (ranges_df["median_est"] > 0.5)
    ].copy()
    cta_rank_column = (
        "attr_tumor_tpm" if "attr_tumor_tpm" in ctas.columns else "median_est"
    )
    ctas = ctas.sort_values(cta_rank_column, ascending=False)
    _excluded = ranges_df.get(
        "excluded_from_ranking", pd.Series(False, index=ranges_df.index)
    )
    surface_targets = (
        ranges_df[
            ranges_df["is_surface"]
            & (ranges_df["median_est"] > 1)
            & ~ranges_df["is_cta"]
            & ~_excluded
        ]
        .sort_values("median_est", ascending=False)
        .copy()
    )
    intracellular = (
        ranges_df[
            ~ranges_df["is_surface"]
            & (ranges_df["median_est"] > 5)
            & (ranges_df["category"].isin(["therapy_target", "CTA"]))
            & ~_excluded
        ]
        .sort_values("median_est", ascending=False)
        .copy()
    )

    surface_status = _target_reliability_series(surface_targets)
    intracellular_status = _target_reliability_series(intracellular)

    def _headline_surface_row(row):
        normal = normal_expression_context(row)
        detail_text = " ".join(normal.get("details") or [])
        therapies = str(row.get("therapies") or "").strip()
        if therapies:
            return True
        if normal["tier"] in {"broad_healthy_expression", "vital_tissue_concern"}:
            return False
        if "broader healthy-tissue signal" in detail_text:
            return False
        return True

    headline_surface = (
        surface_targets[surface_targets.apply(_headline_surface_row, axis=1)].copy()
        if len(surface_targets)
        else surface_targets.head(0).copy()
    )
    if len(headline_surface):
        headline_surface["_status"] = surface_status.loc[headline_surface.index].values
        headline_surface["_status_rank"] = (
            headline_surface["_status"]
            .map({"supported": 0, "provisional": 1, "unsupported": 2})
            .fillna(9)
        )
        headline_surface["_therapy_rank"] = (
            headline_surface["therapies"]
            .fillna("")
            .astype(str)
            .map(lambda text: 0 if text.strip() else 1)
        )
        headline_surface["_therapy_count"] = (
            headline_surface["therapies"]
            .fillna("")
            .astype(str)
            .map(
                lambda text: len([piece for piece in text.split(",") if piece.strip()])
            )
        )
        headline_surface["_category_rank"] = (
            headline_surface["category"]
            .fillna("")
            .astype(str)
            .map(lambda text: 0 if text == "therapy_target" else 1)
        )
        headline_surface = headline_surface.sort_values(
            [
                "_status_rank",
                "_therapy_rank",
                "_category_rank",
                "_therapy_count",
                "median_est",
            ],
            ascending=[True, True, True, False, False],
        )
    else:
        headline_surface = headline_surface.copy()
        headline_surface["_status"] = pd.Series(dtype=object)
        headline_surface["_status_rank"] = pd.Series(dtype=float)
    safe_surface = headline_surface[headline_surface["_status"] == "supported"].head(3)
    mixed_surface = headline_surface[headline_surface["_status"] == "provisional"].head(
        3
    )
    extra_surface = headline_surface[
        (headline_surface["_status"] == "supported")
        & ~headline_surface["symbol"].astype(str).isin(panel_target_symbols)
        & ~headline_surface["symbol"]
        .astype(str)
        .isin(safe_surface["symbol"].astype(str))
    ].head(3)
    best_cta = ctas.head(3)
    clean_intracellular = intracellular[intracellular_status == "supported"].head(3)

    lines.append("## Tumor context for interpretation\n")
    if call_summary.get("label_options"):
        active_label = call_summary["label_options"][0]
        lines.append(f"- **Working label**: **{_cancer_label(active_label)}**.")
        if len(call_summary["label_options"]) >= 2:
            lines.append(
                "- **Retained alternatives**: documented in Cancer-Type Differential; "
                "downstream target and biomarker interpretation below uses the working label."
            )
    else:
        lines.append(f"- **Working label**: **{_cancer_label(cancer_code)}**.")
    supplied_discordant = False
    evidence_selected_discordant = False
    candidate_trace = analysis.get("candidate_trace") or []
    if candidate_trace:
        top_code = str(candidate_trace[0].get("code") or "").strip()
        supplied_discordant = (
            analysis.get("cancer_type_source") == "user-specified"
            and top_code
            and top_code != str(cancer_code).strip()
        )
        evidence_selected_discordant = (
            analysis.get("cancer_type_source") == "auto-detected"
            and top_code
            and top_code != str(cancer_code).strip()
            and _selected_report_scope_label(analysis) == str(cancer_code or "").strip()
        )
    if family_display and (supplied_discordant or evidence_selected_discordant):
        source_label = "supplied" if supplied_discordant else "selected"
        lines.append(
            f"- **RNA family signal**: {family_display}; interpret this as "
            "classifier-conflict/background context, not as a replacement for "
            f"the {source_label} {_cancer_label(cancer_code)} label."
        )
    elif family_display:
        lines.append(f"- **Family-level framing**: {family_display}.")
    if fit_quality.get("label"):
        fit_label = "RNA-reference fit quality" if supplied_discordant else "Fit quality"
        fit_line = f"- **{fit_label}**: {fit_quality['label']}"
        if fit_quality.get("message"):
            fit_line += f" — {_strip_terminal_punctuation(fit_quality['message'])}"
        lines.append(fit_line + ".")
    if call_summary.get("site_indeterminate"):
        lines.append(
            "- **Background/site model**: indeterminate; treat this part of the decomposition as provisional."
        )
    elif call_summary.get("reported_site"):
        lines.append(f"- **Background/site model**: {call_summary['reported_site']}.")
    inferred_site = analysis.get("inferred_site_context") or {}
    if inferred_site:
        lines.append(
            "- **RNA background context**: external reference comparison "
            f"matched {str(inferred_site.get('tissue') or '').replace('_', ' ')} "
            f"(score {float(inferred_site.get('score') or 0.0):.2f}); the model uses "
            f"a {str(inferred_site.get('site') or '').replace('_', ' ')} background, "
            "but this does not establish the biopsy site or a metastatic site."
        )
    lines.append(f"- **Analysis mode**: {_sample_mode_display(sample_mode)}.")
    lines.append(
        f"- **{_purity_metric_label(sample_mode).title()}**: "
        f"{_purity_ci_phrase(p_mid, p_lo, p_hi)}."
    )
    if disease_state:
        lines.append(f"- **Disease-state synthesis**: {disease_state.rstrip('.')}.")
    lines.append(f"- **MHC-I status**: {mhc_status_text}")
    if matched_normal_summary:
        lines.append(
            f"- **Expected lineage-normal reference component**: {matched_normal_summary}"
        )
        lines.append(
            "- **Per-gene provenance**: report tables use patient-facing provenance "
            "labels. The reproducibility TSV also retains internal estimation-path "
            "codes as audit fields."
        )

    context_cautions = []
    integration = purity_result.get("components", {}).get("integration", {})
    if integration.get("signature_deprioritized"):
        context_cautions.append(
            "tumor-specific signature evidence was weaker than lineage/background evidence, so purity leaned more on the latter"
        )
    if p_mid is not None and p_mid < 0.20:
        context_cautions.append("low purity amplifies residual host/background signal")
    if sample_context is not None and sample_context.is_degraded:
        context_cautions.append(
            "RNA degradation widens uncertainty for long transcripts"
        )
    if (
        therapy_scores.get("IFN_response") is not None
        and therapy_scores["IFN_response"].state == "up"
    ):
        context_cautions.append(
            "active IFN response can inflate HLA/MHC-class and other interferon-stimulated targets"
        )
    if context_cautions:
        lines.append(f"- **Interpretation caveats**: {'; '.join(context_cautions)}.")
    integrated_bullets = _integrated_evidence_bullets(analysis, decomp_results or [])
    if integrated_bullets:
        lines.append("")
        lines.append("### Integrated evidence synthesis\n")
        lines.extend(integrated_bullets)
    lines.append("")

    lines.append("## RNA Target and Therapy Priorities at a Glance\n")
    if len(safe_surface):
        lines.append(
            "- **Surface-target RNA priorities**: "
            + ", ".join(_format_target_stub(row) for _, row in safe_surface.iterrows())
            + "."
        )
    elif len(mixed_surface):
        lines.append(
            "- **Surface-target RNA priorities**: no surface target stayed mostly tumor across the current range; "
            "best mixed tumor/background options are "
            + ", ".join(_format_target_stub(row) for _, row in mixed_surface.iterrows())
            + "."
        )
    elif len(surface_targets):
        lines.append(
            "- **Surface-target RNA priorities**: no surface target stayed mostly tumor across the current range; "
            "the leading rows remain mixed tumor/background or mostly background."
        )
    else:
        lines.append(
            "- **Surface-target RNA priorities**: no surface target rose above the reporting threshold."
        )
    if len(extra_surface):
        lines.append(
            "- **Additional non-panel surface leads**: "
            + ", ".join(_format_target_stub(row) for _, row in extra_surface.iterrows())
            + "."
        )
    if len(best_cta):
        lines.append(
            "- **CTA RNA follow-up priorities**: "
            + ", ".join(
                _format_target_stub(row, include_tcga=True)
                for _, row in best_cta.iterrows()
            )
            + "."
        )
    else:
        lines.append(
            "- **CTA RNA follow-up priorities**: no CTA rose above the reporting threshold."
        )
    if mhc_status_label == "adequate" and len(clean_intracellular):
        lines.append(
            "- **Intracellular RNA priorities**: "
            + ", ".join(
                _format_target_stub(row) for _, row in clean_intracellular.iterrows()
            )
            + "."
        )
    elif mhc_status_label == "adequate" and len(intracellular):
        lines.append(
            "- **Intracellular RNA priorities**: the antigen-presentation RNA signal is strong, but the current intracellular rows remain "
            "mixed tumor/background or mostly background under the current RNA estimate."
        )
    elif len(intracellular):
        lines.append(
            "- **Intracellular RNA priorities**: detectable candidates exist, but the antigen-presentation RNA signal is not strong. "
            "Confirm HLA type and peptide presentation before prioritizing a peptide-specific therapy."
        )
    else:
        lines.append(
            "- **Intracellular RNA priorities**: no intracellular target rose above the reporting threshold."
        )

    landscape_cautions = []
    if (
        len(surface_targets)
        and _flag_series(surface_targets.head(10), "tme_dominant").any()
    ):
        landscape_cautions.append(
            "some of the numerically highest surface rows are mostly background and should not be treated as tumor-cell targets"
        )
    if len(surface_targets) and (surface_status.head(10) == "provisional").any():
        landscape_cautions.append(
            "several high-signal surface rows remain mixed between tumor and background"
        )
    if matched_normal_summary:
        landscape_cautions.append("benign parent-tissue admixture is active")
    if (
        "therapy_supported" in ranges_df.columns
        and "therapy_support_note" in ranges_df.columns
    ):
        fn1_blocked = ranges_df[
            ranges_df["symbol"].eq("FN1")
            # Treat missing therapy_supported as True (the common case for
            # rows without any therapy flag set); avoid .fillna on the
            # object-dtype series because pandas 2.x emits a FutureWarning
            # about silent downcasting. Mask + default keeps the intent
            # explicit.
            & ~ranges_df["therapy_supported"].map(
                lambda v: True
                if v is None or (isinstance(v, float) and pd.isna(v))
                else bool(v)
            )
            & ranges_df["therapy_support_note"].fillna("").astype(str).str.len().gt(0)
        ]
        if len(fn1_blocked):
            landscape_cautions.append(
                fn1_blocked.sort_values("observed_tpm", ascending=False).iloc[0][
                    "therapy_support_note"
                ]
            )
    if landscape_cautions:
        cleaned_cautions = [
            _strip_terminal_punctuation(str(item))
            for item in landscape_cautions
            if str(item).strip()
        ]
        lines.append(f"- **Landscape cautions**: {'; '.join(cleaned_cautions)}.")
    lines.append("")

    # Metabolic axes (#158): the tissue-composition screen already computes proliferation /
    # hypoxia / glycolysis channel scores on TumorEvidenceScore but only
    # uses them for the tissue-composition narrative. Surface any meaningfully-
    # elevated metabolic programs here so the therapy report names the
    # axes a reader could act on (CA9-directed ADCs, MCT inhibitors,
    # CDK4/6). Emits nothing when no channel clears the threshold.
    metabolic_rows = _metabolic_axes_rows(
        getattr(analysis.get("healthy_vs_tumor"), "evidence", None)
    )
    if metabolic_rows:
        lines.append("## Metabolic axes\n")
        lines.append(
            "Metabolic programs active in tissue-composition scoring (proliferation / "
            "hypoxia / glycolysis). Rows emit only when the corresponding "
            "channel is meaningfully elevated.\n"
        )
        lines.append("| Axis | Signal | Therapy considerations |")
        lines.append("|------|--------|------------------------|")
        for axis, signal, therapy in metabolic_rows:
            lines.append(f"| {axis} | {signal} | {therapy} |")
        lines.append("")

    # Pathway and treatment-state signals (#57): enumerate the chain of evidence
    # behind any active / suppressed signaling axis so the reader can
    # see *why* specific genes are off-baseline rather than having to
    # reconstruct the pattern from per-gene tables.
    if ts_to_show:
        lines.append("## Pathway and Treatment-State Signals\n")
        lines.append(
            "Cohort-referenced fold changes across curated signaling-axis "
            "panels (#57). Interpretation: a ≥2× up-panel elevation "
            "signals active signaling; a ≤0.5× up-panel drop with elevated "
            "down-panel genes signals therapy exposure (e.g. ADT in PRAD).\n"
        )
        # Render one axis: bold header + the top-8 most-divergent per-gene rows
        # (concrete evidence chain without overflowing the report).
        def _emit_axis(s, label):
            verb = "active" if s.state == "up" else "suppressed"
            lines.append(f"**{label}** — {verb}. {s.message}\n")
            entries = sorted(
                s.per_gene,
                key=lambda e: abs((e["fold_vs_cohort"] or 1.0) - 1.0),
                reverse=True,
            )[:8]
            lines.append(
                "| Gene | Direction | Patient bulk TPM (measured) | Cancer-cohort median (external reference panel) | Fold | Mechanism |"
            )
            lines.append(
                "|------|-----------|------------|---------------|------|-----------|"
            )
            for e in entries:
                lines.append(
                    f"| {e['symbol']} | {e['direction']} | "
                    f"{e['sample_tpm']:.1f} | {e['cohort_median']:.1f} | "
                    f"{e['fold_vs_cohort']:.2f}× | {e['mechanism']} |"
                )
            lines.append("")

        # The aPD1_* axes are not separate agents — they are distinct response /
        # resistance sub-programs under ONE checkpoint marker. Group them so the
        # "aPD1" prefix isn't repeated on every line, and state the regimen
        # implication once (monotherapy vs combination) rather than per axis.
        _CHECKPOINT_PREFIX = "aPD1_"
        checkpoint_axes = [
            (cls, s) for cls, s in ts_to_show if cls.startswith(_CHECKPOINT_PREFIX)
        ]
        for cls, s in ts_to_show:
            if cls.startswith(_CHECKPOINT_PREFIX):
                continue
            _emit_axis(s, cls.replace("_", " "))
        if checkpoint_axes:
            lines.append(
                "### Checkpoint-immunotherapy response axis (anti-PD-1 / anti-PD-L1)\n"
            )
            lines.append(
                "One checkpoint marker and several response or resistance RNA "
                "programs are shown below; they are not separate agents. Active "
                "T-cell-exclusion programs nominate possible resistance mechanisms "
                "for clinical or research review. These RNA signals do not select a "
                "regimen or establish response or resistance.\n"
            )
            for cls, s in checkpoint_axes:
                _emit_axis(s, cls[len(_CHECKPOINT_PREFIX):].replace("_", " "))

    # --- CTA RNA signals ---
    lines.append("## Cancer-Testis Antigen RNA Signals\n")
    lines.append(
        "These RNA signals nominate antigens for follow-up. Prioritize genes with a "
        "material estimated tumor contribution across the model interval, then confirm "
        "tumor protein or peptide presentation, HLA match, and a corresponding therapy "
        "or trial. Bulk RNA alone does not establish those requirements.\n"
    )
    if len(ctas):
        lines.append(
            f"| Gene | {value_label} | Model interval | Patient bulk TPM (measured) | Patient tumor-attributed RNA (estimated by RNA model) | vs selected cancer reference | Cancer-cohort percentile (external reference panel) | Estimated background | Surface | Therapies |"
        )
        lines.append(
            "|------|-----------|----------------|---------------------|-----------------------------|---------|-----------|-----|---------|-----------|"
        )
        for _, row in ctas.head(20).iterrows():
            surf = "yes" if row["is_surface"] else ""
            tme_warn = "could come from healthy tissue" if row.get("tme_explainable") else ""
            lines.append(
                f"| **{row['symbol']}** | {render_tpm(row['median_est'])} | "
                f"{render_tpm(row['est_1'])}\u2013{render_tpm(row['est_9'])} | "
                f"{render_tpm(row['observed_tpm'])} | "
                f"{tumor_attribution_band_text(row)} | "
                f"{_render_vs_tcga_cell(row)} | "
                f"{render_fraction_no_decimal(row['tcga_percentile'])} | "
                f"{tme_warn} | {surf} | {row['therapies']} |"
            )
        high_ctas = ctas[ctas["tcga_percentile"] > 0.7]
        if len(high_ctas):
            names = ", ".join(high_ctas["symbol"].head(5))
            lines.append(
                f"\n**Above broad-reference median for {reference_cancer_code}**: {names}"
            )
        # Propagate healthy-tissue-explainability warnings across all target
        # tables, not just surface (issue #50 point 5). For a CTA this is
        # usually a false alarm (CTAs activated in a subset of tumors),
        # but the flag still conveys real ambiguity — e.g. testis-
        # retained genes in TGCT samples — so surface it consistently.
        if "tme_explainable" in ctas.columns and ctas.head(20)["tme_explainable"].any():
            lines.append(
                "\n`could come from healthy tissue` means the sample signal could be entirely explained by one external healthy-tissue "
                "reference panel. For CTAs this is usually benign (cohort-median "
                "≈ 0 is normal for CTAs), but verify the flagged gene is not a germline "
                "/ germ-cell lineage marker in this sample’s context."
            )
    else:
        lines.append("No CTAs detected above threshold.\n")
    lines.append("")

    # --- Surface therapy targets ---
    # #60: drop extended-housekeeping symbols (excluded_from_ranking)
    # from the ranked output so they can't appear as spurious high
    # tumor-source-supported targets. They remain in the TSV with the flag.
    lines.append("## Surface-Target RNA Signals\n")
    lines.append(
        "These RNA signals nominate genes for protein and cell-surface validation, "
        "safety review, and disease-matched drug or trial review. RNA does not show "
        "that the protein is present or accessible on tumor cells.\n"
    )
    if len(surface_targets):
        lines.append(
            f"| Gene | {value_label} | Model interval | Patient bulk TPM (measured) | vs selected cancer reference | Cancer-cohort percentile (external reference panel) | Estimated background | Estimated attribution | Therapies |"
        )
        lines.append(
            "|------|-----------|----------------|---------------------|---------|-----------|-----|-------------|-----------|"
        )
        # #78: cross-signal annotations — flag IFN-driven surface /
        # MHC targets when the IFN_response axis is active, so the
        # reader knows a 287× HLA-F fold change isn't tumor-specific.
        cross_notes = annotate_surface_targets_with_cross_signals(
            ranges_df, analysis.get("therapy_response_scores") or {}
        )
        for _, row in surface_targets.head(20).iterrows():
            bold = "**" if row["therapies"] else ""
            if row.get("tme_dominant"):
                tme_warn = "mostly background"
            elif row.get("tme_explainable"):
                tme_warn = "could come from healthy tissue"
            else:
                tme_warn = ""
            # Append IFN-driven cross-signal note to the therapies
            # column for core ISGs when IFN is active.
            therapies_cell = row["therapies"]
            cross = cross_notes.get(row["symbol"])
            if cross:
                therapies_cell = (
                    f"{therapies_cell} ({cross})" if therapies_cell else f"*{cross}*"
                )
            attribution_cell = _format_attribution_cell(row)
            lines.append(
                f"| {bold}{row['symbol']}{bold} | {render_tpm(row['median_est'])} | "
                f"{render_tpm(row['est_1'])}\u2013{render_tpm(row['est_9'])} | "
                f"{render_tpm(row['observed_tpm'])} | "
                f"{_render_vs_tcga_cell(row)} | "
                f"{render_fraction_no_decimal(row['tcga_percentile'])} | "
                f"{tme_warn} | {attribution_cell} | {therapies_cell} |"
            )
        head20 = surface_targets.head(20)
        any_dominant = (
            "tme_dominant" in surface_targets.columns and head20["tme_dominant"].any()
        )
        any_explainable = (
            "tme_explainable" in surface_targets.columns
            and head20["tme_explainable"].any()
        )
        if any_dominant:
            lines.append(
                "\n`mostly background` means the RNA model "
                "assigns less than 30% of the observed TPM to the tumor "
                "compartment (#108). These targets are very likely "
                "stromal / immune rather than tumor-cell expressed — "
                "excluding them from therapy-target consideration is the "
                "safest default (#35)."
            )
            lines.append(
                "\nThe estimated source column shows `estimated tumor "
                "{tpm} / {dominant external background reference component} "
                "{tpm}`; `—` means no decomposition "
                "attribution was "
                "available for this gene. A trailing `· broadly expressed` "
                "flag (#128) means the gene is detected above 5 nTPM "
                "in many non-reproductive HPA healthy-tissue reference panels and has no "
                "strongly enriched tissue — tumor-cell specificity is "
                "not supported regardless of the estimated tumor TPM."
            )
        if any_explainable:
            lines.append(
                "\n`could come from healthy tissue` means the sample signal could be entirely explained by one external healthy-tissue "
                "reference panel (maximum across non-reproductive tissues ≥ 50% of "
                "observed TPM). The tumor expression estimate for these genes is "
                "unreliable — consider stromal / immune origin."
            )
    else:
        lines.append("No surface targets above threshold.\n")
    lines.append("")

    # --- Cytosolic / intracellular targets (TCR-T, pMHC) ---
    lines.append("## Intracellular Target RNA Signals\n")
    lines.append(
        "These RNA signals nominate intracellular candidates for HLA typing and "
        "peptide-specific follow-up. RNA abundance does not show that a particular "
        "peptide is processed, presented, or targetable.\n"
    )
    if len(intracellular):
        lines.append(
            f"| Gene | {value_label} | Model interval | vs selected cancer reference | Cancer-cohort percentile (external reference panel) | Estimated background | Estimated attribution | CTA | Therapies |"
        )
        lines.append(
            "|------|-----------|----------------|---------|-----------|-----|-------------|-----|-----------|"
        )
        for _, row in intracellular.head(15).iterrows():
            cta_flag = "yes" if row["is_cta"] else ""
            tme_warn = "could come from healthy tissue" if row.get("tme_explainable") else ""
            attribution_cell = _format_attribution_cell(row)
            lines.append(
                f"| {row['symbol']} | {render_tpm(row['median_est'])} | "
                f"{render_tpm(row['est_1'])}\u2013{render_tpm(row['est_9'])} | "
                f"{_render_vs_tcga_cell(row)} | "
                f"{render_fraction_no_decimal(row['tcga_percentile'])} | "
                f"{tme_warn} | {attribution_cell} | {cta_flag} | {row['therapies']} |"
            )
        if (
            "tme_explainable" in intracellular.columns
            and intracellular.head(15)["tme_explainable"].any()
        ):
            lines.append(
                "\n`could come from healthy tissue` means the sample signal could be entirely explained by one external healthy-tissue "
                "reference panel (maximum across non-reproductive tissues ≥ 50% of "
                "observed TPM). The tumor expression estimate for these genes is "
                "unreliable — consider lineage-retained / stromal origin."
            )
    else:
        lines.append("No intracellular targets above threshold.\n")
    lines.append("")

    # --- Top recommendation summary ---
    # #79: Recommendations must respect the reliability flags from the
    # per-category tables. Previously the top-3 surface targets were
    # chosen by TPM rank alone, which promoted TME-dominant genes
    # dominant / very likely stromal) as "best surface targets" — the
    # opposite of the safe default. Now: skip unsupported rows entirely
    # from the summary; provisional retained rows carry an inline caveat.
    lines.append("## RNA Target Nominations\n")

    def _reliability_badge(row):
        status = target_reliability_status(row)
        if status == "unsupported":
            return "mostly background"
        if status == "provisional":
            return "provisional"
        return ""

    # Best surface — promote only rows that remain supported after the
    # attribution reliability pass.
    safe_surface = headline_surface[headline_surface["_status"] == "supported"].head(3)
    mixed_surface = headline_surface[headline_surface["_status"] == "provisional"].head(
        3
    )
    dropped_dominant = int((surface_status.head(10) == "unsupported").sum())
    if len(safe_surface):
        lines.append("**Surface-target RNA priorities:**")
        for _, row in safe_surface.iterrows():
            badge = _reliability_badge(row)
            reasons = target_reliability_reasons(row)
            caveat = (
                f", {badge}: {reasons[0]}" if badge == "provisional" and reasons else ""
            )
            therapy_note = (
                f" — active in {row['therapies']}" if row["therapies"] else ""
            )
            lines.append(
                f"- **{row['symbol']}** ({row['median_est']:.0f} TPM, "
                f"model interval {row['est_1']:.0f}\u2013{row['est_9']:.0f}"
                f"{caveat}){therapy_note}"
            )
        if dropped_dominant:
            lines.append(
                f"- *{dropped_dominant} top-ranked row"
                + ("s" if dropped_dominant != 1 else "")
                + " excluded from this summary because they remained mostly background"
                " (see Surface Protein Targets table).*"
            )
        lines.append("")
    elif len(mixed_surface):
        lines.append("**Surface-target RNA priorities:**")
        for _, row in mixed_surface.iterrows():
            reasons = target_reliability_reasons(row)
            caveat = f", provisional: {reasons[0]}" if reasons else ""
            therapy_note = (
                f" — active in {row['therapies']}" if row["therapies"] else ""
            )
            lines.append(
                f"- **{row['symbol']}** ({row['median_est']:.0f} TPM, "
                f"{tumor_attribution_band_text(row)}{caveat}){therapy_note}"
            )
        lines.append(
            "- *These remain mixed between tumor and background. Treat them as "
            "follow-up candidates that need protein, source, and safety review.*"
        )
        lines.append("")
    elif dropped_dominant:
        lines.append(
            "**Surface-target RNA priorities:** "
            "all top-ranked rows remained mostly background "
            "after the current uncertainty pass. See Surface Protein Targets "
            "table for full context."
        )
        lines.append("")

    # Best CTAs — same flag respect (though CTA flags usually benign,
    # cohort-median ≈ 0 is normal for CTAs).
    best_cta = ctas.head(3)
    if len(best_cta):
        lines.append("**CTA RNA follow-up priorities:**")
        for _, row in best_cta.iterrows():
            badge = _reliability_badge(row)
            reasons = target_reliability_reasons(row, category="CTA")
            # Don't print the badge twice when the first reason IS the badge
            # (e.g. badge "background-dominant" + reason "background-dominant"
            # rendered "— background-dominant background-dominant").
            caveat = ""
            if badge and reasons:
                caveat = (
                    f" — {badge}"
                    if reasons[0] == badge
                    else f" — {badge} {reasons[0]}"
                )
            lines.append(
                f"- **{row['symbol']}** ({tumor_attribution_band_text(row)}, "
                f"sample bulk {row['observed_tpm']:.0f} TPM, "
                f"external cancer-reference percentile {row['tcga_percentile']:.0%})"
                f"{caveat}"
            )
        lines.append("")

    # MHC context for intracellular targeting
    lines.append(f"**MHC-I status**: {mhc_status_text}")
    lines.append("")

    return "\n".join(lines)
