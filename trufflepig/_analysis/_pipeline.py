"""End-to-end analysis pipeline orchestration and CLI command entrypoints."""

import re
from pathlib import Path
from typing import Optional
from ..analyze import (
    AnalyzeConfig,
    AnalyzeRun,
    apply_sample_context_to_purity,
    build_analysis_parameters,
    build_analyze_paths,
    decomposition_purity_stability,
    resolve_analyze_inputs,
    write_analysis_output_records,
    write_json,
)
from ..tumor_purity import (
    analyze_sample,
    get_tumor_purity_parameters,
    plot_sample_summary as _default_plot_sample_summary,
    plot_tumor_purity,
    plot_purity_method_comparison,
    plot_cancer_type_hypotheses,
    plot_background_tissues,
    plot_mhc_expression,
)
from pirlygenes.gene_sets_cancer import (
    cancer_biomarker_genes,
    cancer_therapy_targets,
    therapy_target_gene_id_to_name,
    pMHC_TCE_target_gene_id_to_name,
    surface_TCE_target_gene_id_to_name,
    cancer_type_gene_sets,
)
from PIL import Image
from ..load_expression import (
    load_expression_data,
    apply_expression_qc_rescue,
)
from ..clean_tpm import (
    assert_clean_tpm,
    normalize_to_reference_space,
    resolve_gene_columns,
)
from trufflepig.expression_qc import technical_rna_component_phrase
from ..plot import (
    plot_gene_expression,
    plot_sample_vs_cancer,
    plot_cancer_type_mds,
    plot_cancer_type_neighborhood,
    plot_therapy_target_tissues,
    plot_cohort_heatmap,
    plot_cohort_disjoint_counts,
    plot_cohort_pca,
    plot_cohort_therapy_targets,
    plot_cohort_surface_proteins,
    plot_cohort_ctas,
    plot_priority_target_context,
    plot_priority_targets,
    get_embedding_feature_metadata,
    estimate_tumor_expression_ranges,
    plot_matched_normal_attribution,
    plot_target_attribution,
    plot_tumor_expression_ranges,
)
from ..decomposition import (
    decide_cancer_type_from_decomposition,
    get_decomposition_parameters,
    infer_sample_mode,
    plot_decomposition_candidates,
    plot_decomposition_component_breakdown,
    plot_decomposition_composition,
)
from ..purity_evidence import (
    build_purity_evidence_record,
    write_purity_evidence_record,
)
from ..sample_context import (
    infer_sample_context,
    plot_degradation_index,
    plot_expression_concentration_curve_qc,
    plot_expression_concentration_top_features_qc,
    plot_reference_mtdna_fraction_qc,
    plot_reference_technical_rna_burden_qc,
    plot_sample_context,
)
from ..sample_quality import assess_sample_quality
from ..rna_qc import collect_rna_quant_qc
from ..therapy_response import score_therapy_signatures
from ..biomarker_proxies import (
    score_rna_biomarker_proxies,
    target_row_uses_her2,
)
from ..rna_biomarker_proxies import (
    resolve_hrd_family,
    resolve_msi_mmr_family,
    resolve_psma_folh1_family,
    resolve_pten_pi3k_family,
    target_row_uses_hrd,
    target_row_uses_msi_mmr,
    target_row_uses_psma_folh1,
    target_row_uses_pten_pi3k,
)
from ..cancer_type_signal_matrix import write_cancer_type_signal_artifacts
from ..format import render_fold
from ..reporting import cancer_therapy_panel_for_analysis

from ._facade import main_attr
from ._constants import (
    _LOGGER,
    _NOOP_PLOT_RESTORE_QUEUE,
    named,
)
from ._io_and_qc import (
    _acquire_output_dir_lock,
    _clean_prefix_outputs,
    _default_output_dir,
    _derive_sample_display_id,
    _entity_consensus_refit_message,
    _filter_quality_flags_against_context,
    _final_cancer_call_outputs,
    _parse_always_label_genes,
    _render_therapy_pathway_state,
    _restore_noop_plot_patches,
    _sanitize_output_basename,
    _select_actionable_plot_genes,
    _sniff_input_level,
    _store_variant_effect_reasoning,
    _technical_qc_quality_flags,
    compose_disease_state_narrative,
)
from ._display import (
    _cancer_label,
    _decomposition_fraction_label,
    _format_purity_interval,
    _purity_metric_label,
    _purity_source_display,
    _sample_mode_display,
)
from ._decomposition_purity import (
    _attach_lineage_panel_decomposition_attribution,
    _clamp_interval_to_cap,
    _effective_met_site_for_background,
    _finalize_fused_purity,
    _fit_report_scope_decompositions,
    _hypothesis_display_label,
    _infer_likely_met_site_context,
    _prioritize_report_compatible_decomposition,
    _reconcile_purity_after_decomposition,
    _supported_decomposition_met_site,
    _template_site_display,
)
from ._scope_context import (
    _analysis_constraints,
    _analysis_input_cancer_type,
    _apply_cancer_type_evidence,
    _propagate_report_scope_selection,
    _restore_report_scope_metadata,
    _synchronize_cancer_type_context,
    _veto_local_reference_lineage_flip,
)
from ._report_differential import (
    _same_lineage_purity_limit,
    _summarize_sample_call,
)
from ._report_evidence import _build_evidence_report
from ._report_text import _generate_text_reports
from ._report_targets import _build_target_report


@named("analyze")
def analyze(
    input_path: str,
    output_dir: str = "trufflepig-output",
    output_image_prefix: Optional[str] = None,
    aggregate_gene_expression: bool = False,
    genes: Optional[str] = None,
    transcripts: Optional[str] = None,
    label_genes: Optional[str] = None,
    gene_name_col: Optional[str] = None,
    gene_id_col: Optional[str] = None,
    sample_id_col: Optional[str] = None,
    sample_id_value: Optional[str] = None,
    output_dpi: int = 300,
    plot_height: float = 14.0,
    plot_aspect: float = 1.4,
    cancer_type: Optional[str] = None,
    sample_mode: str = "auto",
    tumor_context: str = "auto",
    site_hint: Optional[str] = None,
    met_site: Optional[str] = None,
    decomposition_templates: Optional[str] = None,
    hla_types: Optional[str] = None,
    fusions: Optional[str] = None,
    variants: Optional[str] = None,
    variant_genome_build: Optional[str] = None,
    treatment_history: Optional[str] = None,
    clinical_context=None,
    # Deprecated Python compatibility; use ``variants``.
    alterations: Optional[str] = None,
    alignment_qc: Optional[str] = None,
    expression_qc_rescue: str = "auto",
    expression_qc_remove_noncoding: bool = False,
    therapy_target_top_k: int = 10,
    therapy_target_tpm_threshold: float = 30.0,
    deprecated_figures: bool = False,
    no_figures: bool = False,
    force: bool = False,
):
    """Analyze gene expression from a quantification file.

    The positional argument auto-detects whether the input is
    transcript-level (salmon quant.sf, kallisto abundance.tsv) or
    gene-level. Transcript-level inputs are aggregated to gene-level
    automatically. Use --genes / --transcripts for explicit control
    or to supply both simultaneously::

        trufflepig run --sample quant.sf --workspace out                  # auto-detect: transcript → aggregate
        trufflepig run --sample gene_tpm.csv --workspace out               # auto-detect: gene-level
        trufflepig run --genes g.csv --transcripts quant.sf --workspace out  # explicit both
    """
    config = AnalyzeConfig(
        input_path=input_path,
        output_dir=output_dir,
        output_image_prefix=output_image_prefix,
        aggregate_gene_expression=aggregate_gene_expression,
        genes=genes,
        transcripts=transcripts,
        label_genes=label_genes,
        gene_name_col=gene_name_col,
        gene_id_col=gene_id_col,
        sample_id_col=sample_id_col,
        sample_id_value=sample_id_value,
        output_dpi=output_dpi,
        plot_height=plot_height,
        plot_aspect=plot_aspect,
        cancer_type=cancer_type,
        sample_mode=sample_mode,
        tumor_context=tumor_context,
        site_hint=site_hint,
        met_site=met_site,
        decomposition_templates=decomposition_templates,
        hla_types=hla_types,
        fusions=fusions,
        variants=variants,
        variant_genome_build=variant_genome_build,
        treatment_history=treatment_history,
        clinical_context=clinical_context,
        alterations=alterations,
        alignment_qc=alignment_qc,
        expression_qc_rescue=expression_qc_rescue,
        expression_qc_remove_noncoding=expression_qc_remove_noncoding,
        therapy_target_top_k=therapy_target_top_k,
        therapy_target_tpm_threshold=therapy_target_tpm_threshold,
        deprecated_figures=deprecated_figures,
        no_figures=no_figures,
        force=force,
    )

    # Validate met_site before any I/O so bad values fail fast.
    if config.met_site is not None:
        from ..plot import MET_SITE_TISSUE_AUGMENTATION as _MET_SITE_MAP

        if config.met_site not in _MET_SITE_MAP:
            raise ValueError(
                f"--met-site must be one of {sorted(_MET_SITE_MAP.keys())}, got {config.met_site!r}"
            )

    resolution = resolve_analyze_inputs(config, sniff_input_level=_sniff_input_level)
    for note in resolution.notes:
        print(note)

    paths = build_analyze_paths(
        config,
        resolution,
        default_output_dir=_default_output_dir,
        derive_sample_display_id=_derive_sample_display_id,
        sanitize_output_basename=_sanitize_output_basename,
    )
    out_dir = paths.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[output] Writing to {out_dir}/")

    # #82: advisory lock so a second concurrent analyze into the same
    # output dir fails fast instead of silently corrupting artifacts.
    lock_path = _acquire_output_dir_lock(out_dir, force=config.force)
    try:
        _analyze_body(AnalyzeRun(config=config, inputs=resolution, paths=paths))
    finally:
        # Restore any plot_* functions rebound to no-ops by
        # ``--no-figures``; harmless when nothing was patched.
        _restore_noop_plot_patches()
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


@named("compare-analyze")
def compare_analyze(
    output_dirs: str,
    output_path: str = "analyze-comparison.md",
    title: str = "Analyze Sample Comparison",
):
    """Build a comparison Markdown report from analyze output directories.

    ``output_dirs`` is a comma- or newline-separated list of directories
    emitted by ``pirlygenes analyze``.
    """
    from ..analyze import build_analyze_comparison_markdown

    dirs = [
        part.strip() for part in re.split(r"[,\n]+", str(output_dirs)) if part.strip()
    ]
    if len(dirs) < 2:
        raise ValueError(
            "Provide at least two analyze output directories, separated by commas"
        )
    markdown = build_analyze_comparison_markdown(dirs, title=title)
    Path(output_path).write_text(markdown.rstrip() + "\n")
    print(f"[report] Wrote {output_path}")


def _analyze_body(run: AnalyzeRun):
    config = run.config
    resolution = run.inputs
    paths = run.paths

    input_path = resolution.gene_input
    out_dir = paths.out_dir
    output_image_prefix = config.output_image_prefix
    aggregate_gene_expression = resolution.aggregate_gene_expression
    label_genes = config.label_genes
    gene_name_col = config.gene_name_col
    gene_id_col = config.gene_id_col
    sample_id_col = config.sample_id_col
    sample_id_value = config.sample_id_value
    output_dpi = config.output_dpi
    plot_height = config.plot_height
    plot_aspect = config.plot_aspect
    # Single bundled context for plotting. During the per-module migration
    # (trufflepig figure-context series), each plot_* function will accept
    # `ctx` and early-out when ctx.enabled is False; for now the existing
    # positional kwargs stay live and ctx is constructed only so callers
    # adopting it can begin to use it.
    from ..plot_context import PlottingContext as _PlottingContext

    plot_ctx = _PlottingContext(
        enabled=not bool(config.no_figures),
        output_dir=out_dir,
        prefix=output_image_prefix,
        dpi=output_dpi,
        height=plot_height,
        aspect=plot_aspect,
        deprecated_figures=bool(config.deprecated_figures),
    )
    # ``--no-figures`` propagation: call sites now check
    # ``plot_ctx.enabled`` before doing plot work, but keep this as a
    # safety net for already-imported plotting functions while the
    # figure-context migration continues. The originals are appended to
    # ``_NOOP_PLOT_RESTORE_QUEUE`` so ``analyze()``'s try/finally
    # restores them on exit — a second invocation in the same process
    # (tests, batch runners, the upcoming service mode) does not
    # inherit the no-op state.
    if not plot_ctx.enabled:
        import sys as _sys
        def _noop_plot(*_a, **_k):
            return None
        # Patch main.py's own module globals — this catches the
        # ``from .X import plot_Y`` bindings at the top of this file
        # (these are the actual names that the call sites resolve to,
        # not the source modules).
        _main_globals = globals()
        for _key in list(_main_globals.keys()):
            if _key.startswith("plot_") and callable(_main_globals[_key]):
                _NOOP_PLOT_RESTORE_QUEUE.append((_main_globals, _key, _main_globals[_key]))
                _main_globals[_key] = _noop_plot
        _facade_mod = _sys.modules.get("trufflepig.main")
        if _facade_mod is not None:
            for _key in dir(_facade_mod):
                if not _key.startswith("plot_"):
                    continue
                try:
                    _orig = getattr(_facade_mod, _key)
                    if callable(_orig):
                        _NOOP_PLOT_RESTORE_QUEUE.append((_facade_mod, _key, _orig))
                        setattr(_facade_mod, _key, _noop_plot)
                except (AttributeError, TypeError):
                    pass
        # Also patch source modules so any function-level
        # ``from .X import plot_Y`` later in _analyze_body also gets
        # the no-op binding.
        for _mod_name, _mod in list(_sys.modules.items()):
            if _mod is None or not _mod_name.startswith("trufflepig."):
                continue
            if not any(_mod_name.startswith(p) for p in (
                "trufflepig.plot",
                "trufflepig.tumor_purity",
                "trufflepig.provenance",
            )):
                continue
            for _attr in dir(_mod):
                if not _attr.startswith("plot_"):
                    continue
                try:
                    _orig = getattr(_mod, _attr)
                    if callable(_orig):
                        _NOOP_PLOT_RESTORE_QUEUE.append((_mod, _attr, _orig))
                        setattr(_mod, _attr, _noop_plot)
                except (AttributeError, TypeError):
                    pass
    cancer_type = config.cancer_type
    sample_mode = config.sample_mode
    tumor_context = config.tumor_context
    site_hint = config.site_hint
    met_site = config.met_site
    transcript_path = resolution.transcript_input
    fusion_paths = config.fusion_path_list()
    variant_inputs = config.variant_input_list()
    therapy_target_top_k = config.therapy_target_top_k
    therapy_target_tpm_threshold = config.therapy_target_tpm_threshold
    deprecated_figures = bool(config.deprecated_figures)
    sample_display_id = paths.sample_display_id
    prefix = paths.prefix
    analysis_cancer_type, report_scope_cancer_type = _analysis_input_cancer_type(
        cancer_type
    )

    stale_removed = _clean_prefix_outputs(out_dir, prefix)
    legacy_default_prefix = str(out_dir / "sample")
    if not output_image_prefix and prefix != legacy_default_prefix:
        stale_removed += _clean_prefix_outputs(out_dir, legacy_default_prefix)
    if stale_removed:
        print(f"[output] Removed {stale_removed} stale files from prior run")

    df_expr = main_attr("load_expression_data", load_expression_data)(
        input_path,
        aggregate_gene_expression=aggregate_gene_expression,
        gene_name_col=gene_name_col,
        gene_id_col=gene_id_col,
        sample_id_col=sample_id_col,
        sample_id_value=sample_id_value,
        transcript_path=transcript_path,
    )
    df_expr_raw = df_expr
    fusion_records = []
    if fusion_paths:
        from ..fusions import parse_fusion_files

        fusion_records = parse_fusion_files(fusion_paths)
        print(
            f"[fusion] Parsed {len(fusion_records)} fusion calls from "
            f"{len(fusion_paths)} file(s)"
        )
    variant_records = []
    if variant_inputs:
        from ..variants import parse_variant_inputs

        variant_records = parse_variant_inputs(
            variant_inputs,
            genome_build=config.variant_genome_build or "",
        )
        print(
            f"[variant] Parsed {len(variant_records)} variant calls from "
            f"{len(variant_inputs)} input(s)"
        )
    from ..treatment_history import parse_treatment_history

    treatment_records = parse_treatment_history(config.treatment_history)
    if treatment_records:
        print(
            f"[treatment] Parsed {len(treatment_records)} patient treatment "
            f"record(s) from {config.treatment_history}"
        )
    run.note_step(
        "input",
        outputs={
            "rows": int(len(df_expr)),
            "columns": [str(c) for c in df_expr.columns],
            "fusion_files": len(fusion_paths),
            "fusion_records": len(fusion_records),
            "variant_inputs": len(variant_inputs),
            "variant_records": len(variant_records),
            "variant_genome_build": config.variant_genome_build,
            "treatment_history_records": len(treatment_records),
            "clinical_context": config.clinical_context.public_dict(),
            "treatment_history": [
                record.public_dict() for record in treatment_records
            ],
        },
    )
    forced_labels = _parse_always_label_genes(label_genes)
    template_overrides = config.template_overrides()
    raw_expression_scale_qc = dict(df_expr_raw.attrs.get("expression_scale_qc") or {})
    raw_technical_phrase = technical_rna_component_phrase(raw_expression_scale_qc)
    if raw_expression_scale_qc and raw_technical_phrase:
        print(f"[load] Technical RNA burden: {raw_technical_phrase}")
    for warning in raw_expression_scale_qc.get("warnings") or []:
        print(f"[load] Expression scale QC: {warning}")
    rna_quant_qc = collect_rna_quant_qc(
        input_path,
        gene_df=df_expr_raw,
        transcript_path=transcript_path,
        alignment_qc_path=config.alignment_qc,
    )
    if rna_quant_qc.get("available"):
        if rna_quant_qc.get("summary"):
            print(f"[rna-qc] {rna_quant_qc['summary']}")
        for warning in rna_quant_qc.get("warnings") or []:
            print(f"[rna-qc WARNING] {warning}")
        run.note_step(
            "rna_quant_qc",
            status="warning" if rna_quant_qc.get("warnings") else "completed",
            outputs={
                "source": rna_quant_qc.get("source"),
                "summary": rna_quant_qc.get("summary"),
                "warnings": len(rna_quant_qc.get("warnings") or []),
            },
            warnings=list(rna_quant_qc.get("warnings") or []),
        )

    df_expr, expression_qc_rescue = apply_expression_qc_rescue(
        df_expr_raw,
        mode=config.expression_qc_rescue,
        remove_noncoding=config.expression_qc_remove_noncoding,
    )
    # Conform the sample to the cohort reference's clean-TPM space (#74): the
    # reference ships strict-technical-RNA zeroed, but a clean_tpm_v4 input keeps
    # that compartment at a fixed fraction, diluting biological genes ~15-25%
    # relative to the reference. Deterministically zero+renormalize so sample and
    # reference share one space regardless of the clean state the input arrived in.
    _sample_label_col, _sample_id_col = resolve_gene_columns(df_expr)
    df_expr = normalize_to_reference_space(
        df_expr,
        value_cols=["TPM"],
        label_col=_sample_label_col,
        id_col=_sample_id_col,
    )
    assert_clean_tpm(
        df_expr,
        value_cols=["TPM"],
        label_col=_sample_label_col,
        id_col=_sample_id_col,
        context="analysis sample expression",
    )
    expression_scale_qc = dict(df_expr.attrs.get("expression_scale_qc") or {})
    if expression_qc_rescue.get("applied"):
        removed = float(expression_qc_rescue.get("removed_fraction") or 0.0)
        high_burden = bool(expression_qc_rescue.get("high_burden"))
        top_removed = expression_qc_rescue.get("top_removed_genes") or []
        top_clause = ""
        if top_removed:
            top = top_removed[0]
            top_clause = (
                f"; top removed feature {top.get('gene')} "
                f"({top.get('qc_class')}, {float(top.get('share') or 0.0):.0%})"
            )
        print(
            "[load] Expression technical-RNA normalization: zeroed mtDNA/rRNA/"
            f"pseudogene-like features covering {removed:.0%} of raw TPM and "
            "renormalized downstream TPM"
            f"{top_clause}"
        )
        run.note_step(
            "expression_qc_rescue",
            status="warning" if high_burden else "completed",
            outputs={
                "mode": expression_qc_rescue.get("mode"),
                "removed_fraction": expression_qc_rescue.get("removed_fraction"),
                "removed_gene_count": expression_qc_rescue.get("removed_gene_count"),
                "high_burden": high_burden,
                "renormalization_factor": expression_qc_rescue.get(
                    "renormalization_factor"
                ),
            },
            warnings=[
                "Downstream cancer/target/pathway calculations used mtDNA/rRNA-rescued TPM"
            ]
            if high_burden
            else [],
        )
    elif expression_qc_rescue.get("reason"):
        run.note_step(
            "expression_qc_rescue",
            status="completed",
            outputs={
                "mode": expression_qc_rescue.get("mode"),
                "applied": False,
                "reason": expression_qc_rescue.get("reason"),
                "removed_fraction": expression_qc_rescue.get("removed_fraction"),
            },
        )

    # Sample context: infer library prep and preservation before
    # cancer-type inference. Downstream steps (purity CIs, decomposition,
    # tumor-value adjustment, reporting) read from it as the base layer
    # of expression expectations.
    print("[context] Inferring sample context (library prep + preservation)...")
    sample_context = infer_sample_context(df_expr_raw)
    print(f"[context] {sample_context.summary_line()}")
    for flag in sample_context.flags:
        print(f"[context] {flag}")
    run.note_step(
        "sample_context",
        outputs={
            "library_prep": sample_context.library_prep,
            "preservation": sample_context.preservation,
            "degradation_severity": sample_context.degradation_severity,
            "degradation_index": sample_context.degradation_index,
        },
        warnings=list(sample_context.flags),
    )

    # #149: tissue-composition screen. Races the sample against
    # normal-tissue and cancer-reference columns in
    # pan_cancer_expression() and checks the public mitotic
    # proliferation panel from proliferation_panel_gene_names().
    # Fixes the GTEx-style
    # mis-classification where a healthy sample gets force-called
    # into a cancer reference. Informational only — doesn't override
    # cancer-type inference; surfaces as a banner in brief/actionable
    # when the call is "healthy" or "ambiguous".
    from ..healthy_vs_tumor import assess_healthy_vs_tumor

    try:
        healthy_vs_tumor = assess_healthy_vs_tumor(df_expr)
        print(f"[tissue-composition] {healthy_vs_tumor.verdict}")
    except Exception as exc:  # noqa: BLE001
        print(f"[tissue-composition] screen failed: {exc}")
        healthy_vs_tumor = None

    context_png = "%s-sample-context.png" % prefix if prefix else "sample-context.png"
    if plot_ctx.enabled:
        try:
            main_attr("plot_sample_context", plot_sample_context)(
                sample_context, save_to_filename=context_png, save_dpi=output_dpi
            )
            print(f"[plot] Saved sample-context diagnostic to {context_png}")
        except Exception as exc:  # noqa: BLE001 — plotting must not break analyze
            print(f"[plot] sample-context plot failed: {exc}")

    concentration_top_png = (
        "%s-expression-top-features-qc.png" % prefix
        if prefix
        else "expression-top-features-qc.png"
    )
    concentration_curve_png = (
        "%s-expression-concentration-curve-qc.png" % prefix
        if prefix
        else "expression-concentration-curve-qc.png"
    )
    if plot_ctx.enabled:
        try:
            out = main_attr("plot_expression_concentration_top_features_qc", plot_expression_concentration_top_features_qc)(
                df_expr_raw,
                save_to_filename=concentration_top_png,
                save_dpi=output_dpi,
            )
            if out:
                print(
                    f"[plot] Saved expression top-feature QC to {concentration_top_png}"
                )
            out = main_attr("plot_expression_concentration_curve_qc", plot_expression_concentration_curve_qc)(
                df_expr_raw,
                save_to_filename=concentration_curve_png,
                save_dpi=output_dpi,
            )
            if out:
                print(
                    "[plot] Saved expression concentration curve QC to "
                    f"{concentration_curve_png}"
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[plot] expression concentration QC plot failed: {exc}")

    reference_mtdna_qc_png = (
        "%s-qc-reference-mtdna.png" % prefix
        if prefix
        else "qc-reference-mtdna.png"
    )
    if plot_ctx.enabled:
        try:
            out = main_attr("plot_reference_mtdna_fraction_qc", plot_reference_mtdna_fraction_qc)(
                df_expr_raw,
                save_to_filename=reference_mtdna_qc_png,
                save_dpi=output_dpi,
            )
            if out:
                print(f"[plot] Saved mtDNA reference QC to {reference_mtdna_qc_png}")
        except Exception as exc:  # noqa: BLE001
            print(f"[plot] mtDNA reference QC plot failed: {exc}")

    burden_qc_png = (
        "%s-qc-reference-technical-rna-burden.png" % prefix
        if prefix
        else "qc-reference-technical-rna-burden.png"
    )
    if plot_ctx.enabled:
        try:
            out = main_attr("plot_reference_technical_rna_burden_qc", plot_reference_technical_rna_burden_qc)(
                df_expr_raw,
                save_to_filename=burden_qc_png,
                save_dpi=output_dpi,
            )
            if out:
                print(
                    "[plot] Saved combined technical-RNA burden QC to "
                    f"{burden_qc_png}"
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[plot] technical-RNA burden QC plot failed: {exc}")

    # #27: gene-pair degradation index scatter. Emitted whenever any
    # degradation signal is available (including the "none" call, so
    # users can visually confirm a non-degraded sample lies on the
    # diagonal).
    degradation_png = (
        "%s-degradation-index.png" % prefix if prefix else "degradation-index.png"
    )
    if plot_ctx.enabled:
        try:
            out = main_attr("plot_degradation_index", plot_degradation_index)(
                df_expr_raw,
                sample_context,
                save_to_filename=degradation_png,
                save_dpi=output_dpi,
            )
            if out:
                print(f"[plot] Saved degradation-index scatter to {degradation_png}")
        except Exception as exc:  # noqa: BLE001
            print(f"[plot] degradation-index plot failed: {exc}")

    # The raw modality survey is a legacy figure. The clinical report uses the
    # disease-curated therapy panel and its eligibility-aware recommendations.
    if plot_ctx.enabled and deprecated_figures:
        therapy_sets = {
            "TCR-T": main_attr("therapy_target_gene_id_to_name", therapy_target_gene_id_to_name)("TCR-T"),
            "CAR-T": main_attr("therapy_target_gene_id_to_name", therapy_target_gene_id_to_name)("CAR-T"),
            "bispecifics": main_attr("therapy_target_gene_id_to_name", therapy_target_gene_id_to_name)("bispecific-antibodies"),
            "pMHC-TCEs": main_attr("pMHC_TCE_target_gene_id_to_name", pMHC_TCE_target_gene_id_to_name)(),
            "surface-TCEs": main_attr("surface_TCE_target_gene_id_to_name", surface_TCE_target_gene_id_to_name)(),
            "ADCs": main_attr("therapy_target_gene_id_to_name", therapy_target_gene_id_to_name)("ADC"),
            "Radio": main_attr("therapy_target_gene_id_to_name", therapy_target_gene_id_to_name)("radioligand"),
        }
        output_image = f"{prefix}-treatments.png" if prefix else "treatments.png"
        main_attr("plot_gene_expression", plot_gene_expression)(
            df_expr, gene_sets=therapy_sets, save_to_filename=output_image,
            save_dpi=output_dpi, plot_height=plot_height, plot_aspect=plot_aspect,
            always_label_genes=forced_labels, source_file=input_path,
        )

    import matplotlib.pyplot as _plt

    _plt.close("all")

    # Sample composition analysis
    print("[analysis] Running sample composition analysis...")
    analysis = main_attr("analyze_sample", analyze_sample)(
        df_expr,
        cancer_type=analysis_cancer_type,
        tissue_signal=healthy_vs_tumor,
        _exploratory_context=True,
    )
    rna_inferred_cancer_type = analysis.get("cancer_type")
    rna_inferred_cancer_name = analysis.get("cancer_name")
    analysis["inferred_cancer_type"] = rna_inferred_cancer_type
    analysis["expression_reference_cancer_type"] = rna_inferred_cancer_type
    analysis["primary_expression_context"] = {
        "cancer_type": rna_inferred_cancer_type,
        "support": (
            analysis.get("candidate_trace", [{}])[0].get("support_fraction_of_top")
            if analysis.get("candidate_trace")
            else None
        ),
    }
    analysis["healthy_vs_tumor"] = healthy_vs_tumor
    fusion_findings = []
    fusion_scope_inference = None
    analysis["fusion_inputs_supplied"] = bool(fusion_paths)
    analysis["fusion_input_paths"] = list(fusion_paths)
    analysis["clinical_context"] = config.clinical_context.public_dict()
    analysis["report_input"] = {
        "source_path": str(config.input_path),
        "sample_selector": config.sample_id_value or "",
        "selector_column": config.sample_id_col or "",
    }
    analysis["variant_inputs_supplied"] = bool(variant_inputs)
    analysis["variant_inputs"] = list(variant_inputs)
    analysis["expression_scale_qc"] = expression_scale_qc
    analysis["raw_expression_scale_qc"] = raw_expression_scale_qc
    analysis["expression_qc_rescue"] = expression_qc_rescue
    analysis["rna_quant_qc"] = rna_quant_qc
    analysis["fusion_records"] = [
        record.public_dict() if hasattr(record, "public_dict") else dict(record)
        for record in fusion_records
    ]
    analysis["variant_records"] = [
        record.public_dict() if hasattr(record, "public_dict") else dict(record)
        for record in variant_records
    ]
    analysis["treatment_history"] = [
        record.public_dict() for record in treatment_records
    ]
    # One canonical decision stream: dedicated fusion records keep their
    # source-specific provenance but are normalized and deduplicated here with
    # every other exact or symbolic variant.
    from ..variants import variant_evidence_records

    analysis["variant_records"] = variant_evidence_records(analysis)
    variant_records = list(analysis["variant_records"])
    if fusion_records:
        from ..rare_inference import (
            infer_rare_cancer_report_scope_from_fusions,
            match_rare_cancer_fusion_rules,
        )

        fusion_findings = match_rare_cancer_fusion_rules(fusion_records)
        fusion_scope_inference = infer_rare_cancer_report_scope_from_fusions(
            fusion_records,
            analysis,
        )
        analysis["fusion_findings"] = fusion_findings
        if fusion_scope_inference:
            analysis["fusion_report_scope_inference"] = fusion_scope_inference
        run.note_step(
            "fusion_evidence",
            outputs={
                "records": len(fusion_records),
                "rule_matches": len(fusion_findings),
                "report_scope": (fusion_scope_inference or {}).get("cancer_type"),
            },
        )
    else:
        analysis["fusion_findings"] = []
    rare_scope_inference = None
    fine_scope_inference = None
    try:
        from ..rare_inference import infer_rare_cancer_marker_hypotheses_from_rna
    except ImportError:
        main_attr("_LOGGER", _LOGGER).warning(
            "infer_rare_cancer_marker_hypotheses_from_rna unavailable; "
            "rare-marker hypotheses will be empty",
            exc_info=True,
        )
        analysis["rare_marker_hypotheses"] = []
    else:
        try:
            analysis["rare_marker_hypotheses"] = (
                infer_rare_cancer_marker_hypotheses_from_rna(df_expr, analysis)
            )
        except (KeyError, ValueError, TypeError):
            main_attr("_LOGGER", _LOGGER).warning(
                "infer_rare_cancer_marker_hypotheses_from_rna failed; "
                "rare-marker hypotheses will be empty",
                exc_info=True,
            )
            analysis["rare_marker_hypotheses"] = []
    cancer_type_evidence = None
    selected_scope = None
    allow_auto_scope_refinement = not cancer_type and not report_scope_cancer_type
    if allow_auto_scope_refinement:
        (
            cancer_type_evidence,
            selected_scope,
            report_scope_cancer_type,
            rare_scope_inference,
            fine_scope_inference,
        ) = _apply_cancer_type_evidence(
            analysis,
            df_expr,
            rna_inferred_cancer_type=rna_inferred_cancer_type,
            fusion_scope_inference=fusion_scope_inference,
            report_scope_cancer_type=report_scope_cancer_type,
            rare_scope_inference=rare_scope_inference,
            fine_scope_inference=fine_scope_inference,
        )
    # Veto a deconvolved local-reference flip that crosses lineage against an agreeing bulk +
    # compartment call. No-op for fusion, rare-marker, and fine-reference rescues.
    report_scope_cancer_type = _veto_local_reference_lineage_flip(
        analysis, df_expr, report_scope_cancer_type, rna_inferred_cancer_type, selected_scope)
    if not report_scope_cancer_type:
        selected_scope = None  # veto cleared the evidence selection → fall back to the bulk classifier call
    if report_scope_cancer_type:
        main_attr("_propagate_report_scope_selection", _propagate_report_scope_selection)(
            analysis,
            df_expr,
            report_scope_cancer_type=report_scope_cancer_type,
            selected_scope=selected_scope,
            rna_inferred_cancer_type=rna_inferred_cancer_type,
            rna_inferred_cancer_name=rna_inferred_cancer_name,
            analysis_cancer_type=analysis_cancer_type,
            fusion_scope_inference=fusion_scope_inference,
            rare_scope_inference=rare_scope_inference,
            fine_scope_inference=fine_scope_inference,
        )
    analysis["cancer_type_source"] = (
        "user-specified" if cancer_type else "auto-detected"
    )
    analysis["sample_context"] = sample_context

    # Sample-context propagation: widen purity confidence intervals under
    # detected degradation (#26). A noisier sample has a noisier purity
    # estimate; we don't re-estimate, just scale the reported band and
    # attach a ``degradation_caveat`` so downstream consumers (reports,
    # downstream analyses) can cite the reason for the wider band
    # without having to re-derive it from the raw sample_context.
    apply_sample_context_to_purity(analysis, sample_context)
    analysis["sample_mode"] = infer_sample_mode(
        # Decomposition follows the adjudicated cancer call. The ranker trace
        # remains a differential, but must not route a BRCA report through
        # heme templates merely because a quantifier artifact put HL first.
        cancer_types=[analysis.get("cancer_type") or rna_inferred_cancer_type]
        if (analysis.get("cancer_type") or rna_inferred_cancer_type)
        else ([analysis_cancer_type] if analysis_cancer_type else None),
        sample_mode=sample_mode,
    )
    analysis["analysis_constraints"] = _analysis_constraints(
        cancer_type=cancer_type,
        sample_mode=sample_mode,
        tumor_context=tumor_context,
        site_hint=site_hint,
        decomposition_templates=template_overrides,
        met_site=met_site,
        hla_types=config.hla_types,
        variants=config.variants or config.alterations,
    )
    cancer_type_context = main_attr("_synchronize_cancer_type_context", _synchronize_cancer_type_context)(
        analysis,
        supplied_cancer_type=cancer_type,
    )
    cancer_code = cancer_type_context.code_for("report")
    reference_cancer_code = cancer_type_context.code_for("cohort")
    inferred_site_context = _infer_likely_met_site_context(
        analysis,
        explicit_site_hint=site_hint,
        explicit_met_site=met_site,
        tumor_context=tumor_context,
        decomposition_templates=template_overrides,
    )
    if inferred_site_context:
        analysis["inferred_site_context"] = inferred_site_context
    purity = analysis["purity"]
    fit_quality = analysis.get("fit_quality", {})
    candidate_trace_for_print = analysis.get("candidate_trace", [])
    top_row = candidate_trace_for_print[0] if candidate_trace_for_print else None
    if top_row:
        parts = [
            f"signature={top_row.get('signature_score', 0.0):.2f}",
            f"geomean={top_row.get('support_geomean', 0.0):.2f}",
            f"normalized={top_row.get('support_fraction_of_top', 0.0):.2f}",
        ]
        if len(candidate_trace_for_print) > 1:
            runner = candidate_trace_for_print[1]
            parts.append(
                f"(runner-up {runner['code']} {runner.get('support_fraction_of_top', 0.0):.2f})"
            )
        top_code_for_print = str(top_row.get("code") or "").strip()
        supplied_label_diverges = bool(cancer_type) and (
            top_code_for_print != str(cancer_code or "").strip()
        )
        from ..cancer_type_policy import requires_independent_sarcoma_identity, sarcoma_identity_is_supplied

        if requires_independent_sarcoma_identity(cancer_code) and not sarcoma_identity_is_supplied(analysis, cancer_code):
            print(
                f"[analysis] Exploratory reference: {cancer_code}; sarcoma identity "
                "is unestablished. Continuing background-separated adjudication."
            )
        elif report_scope_cancer_type or supplied_label_diverges:
            print(
                f"[analysis] Cancer label context: {analysis['cancer_name']} ({cancer_code}); "
                f"RNA top candidate: {top_code_for_print or rna_inferred_cancer_type}, "
                + ", ".join(parts)
            )
        else:
            print(
                f"[analysis] Cancer type: {analysis['cancer_name']} ({cancer_code}), "
                + ", ".join(parts)
            )
    else:
        print(f"[analysis] Cancer type: {analysis['cancer_name']} ({cancer_code})")
    if fit_quality.get("label"):
        print(
            f"[analysis] Fit quality: {fit_quality['label']} — {fit_quality.get('message', '')}"
        )
    print(f"[analysis] Sample mode: {_sample_mode_display(analysis['sample_mode'])}")
    if analysis["analysis_constraints"]:
        print(f"[analysis] Constraints: {analysis['analysis_constraints']}")
    purity_text = _format_purity_interval(
        purity.get("overall_estimate"),
        purity.get("overall_lower"),
        purity.get("overall_upper"),
    )
    print(
        "[analysis] Initial non-decomposition "
        f"{_purity_metric_label(analysis['sample_mode'])} proxy: {purity_text} "
        "(not the final estimate)"
    )
    print(
        f"[analysis] Stromal enrichment: {render_fold(purity['components']['stromal']['enrichment'])} vs TCGA"
    )
    print(
        f"[analysis] Immune enrichment: {render_fold(purity['components']['immune']['enrichment'])} vs TCGA"
    )
    top_tissues = analysis["tissue_scores"][:3]
    tissue_str = ", ".join(f"{t} ({s:.2f})" for t, s, _ in top_tissues)
    print(f"[analysis] Top background signatures: {tissue_str}")
    if inferred_site_context:
        print(f"[analysis] RNA background context: {inferred_site_context['message']}")
    mhc1 = analysis["mhc1"]
    print(
        f"[analysis] MHC-I: HLA-A={mhc1.get('HLA-A', 0):.0f}, "
        f"HLA-B={mhc1.get('HLA-B', 0):.0f}, "
        f"HLA-C={mhc1.get('HLA-C', 0):.0f}, "
        f"B2M={mhc1.get('B2M', 0):.0f} TPM"
    )
    run.note_step(
        "cancer_call",
        outputs={
            "cancer_type": cancer_code,
            "reference_cancer_type": reference_cancer_code,
            "cancer_type_context": analysis["cancer_type_context"],
            "cancer_type_source": analysis["cancer_type_source"],
            "cancer_call_rescue": (analysis.get("cancer_call_rescue") or {}).get(
                "kind"
            ),
            "sample_mode": analysis["sample_mode"],
            "purity": {
                "overall_estimate": purity.get("overall_estimate"),
                "overall_lower": purity.get("overall_lower"),
                "overall_upper": purity.get("overall_upper"),
            },
            "inferred_site_context": inferred_site_context,
        },
    )

    # Sample quality assessment — run after analysis so tissue_scores
    # are available for tissue-matched degradation baselines.
    # #77: pass the step-1 library_prep so the assessor skips the
    # "Suspicious MT fraction" override (and doesn't clobber the
    # length-pair-derived degradation level) when MT being near-zero is
    # explained by the inferred prep.
    quality = main_attr("assess_sample_quality", assess_sample_quality)(
        df_expr_raw,
        tissue_scores=analysis.get("tissue_scores"),
        library_prep=getattr(sample_context, "library_prep", None)
        if sample_context is not None
        else None,
    )
    analysis["quality"] = quality
    # #77: filter quality flags against the step-1 SampleContext — the
    # "Suspicious MT fraction" warning is a false alarm when the
    # library prep we already inferred (RNA capture / poly-A) legitimately
    # depresses MT/rRNA signal. Same filtered list is used by the markdown reports,
    # so the three documents agree on the same set of concerns.
    filtered_flags = _filter_quality_flags_against_context(
        quality["flags"], sample_context
    )
    technical_quality_flags = _technical_qc_quality_flags(
        expression_qc_rescue=expression_qc_rescue,
        raw_expression_scale_qc=raw_expression_scale_qc,
        rna_quant_qc=rna_quant_qc,
    )
    if technical_quality_flags and filtered_flags == ["No quality concerns detected"]:
        filtered_flags = []
    filtered_flags.extend(technical_quality_flags)
    quality["filtered_flags"] = filtered_flags
    if technical_quality_flags:
        quality["has_issues"] = True
    for flag in filtered_flags:
        qtag = "[quality]" if not quality["has_issues"] else "[quality WARNING]"
        print(f"{qtag} {flag}")
    run.note_step(
        "sample_quality",
        status="warning" if quality["has_issues"] else "completed",
        outputs={
            "degradation_level": quality["degradation"]["level"],
            "culture_level": quality["culture"]["level"],
        },
        warnings=list(filtered_flags),
    )

    # Therapy-response signatures (#57) — score each applicable axis
    # (AR / ER / HER2 / MAPK-EGFR / NE / EMT / hypoxia / IFN) so the
    # report can explain *why* individual genes are high or low
    # (e.g. KLK3 ↓ + FOLH1 ↑ → AR-suppressed, consistent with ADT).
    sample_tpm_by_symbol = None
    try:
        from ..common import build_sample_tpm_by_symbol

        sample_tpm_by_symbol = build_sample_tpm_by_symbol(df_expr)
        therapy_scores = score_therapy_signatures(
            sample_tpm_by_symbol, reference_cancer_code
        )
    except (KeyError, ValueError, TypeError) as exc:
        print(f"[therapy-response] scoring skipped: {exc}")
        therapy_scores = {}
    analysis["tumor_type_sanity"] = {}
    if sample_tpm_by_symbol is not None:
        try:
            from ..tumor_type_ontology import tumor_type_sanity_check

            analysis["tumor_type_sanity"] = tumor_type_sanity_check(
                cancer_code,
                sample_tpm_by_symbol,
            )
        except Exception as exc:
            print(f"[cancer-type] marker sanity check skipped: {exc}")
    analysis["therapy_response_scores"] = therapy_scores
    # #149: make the tissue-composition call available to
    # brief / actionable / summary renderers downstream.
    analysis["healthy_vs_tumor"] = healthy_vs_tumor
    for cls, score in therapy_scores.items():
        if score.state in ("up", "down"):
            tag = "[therapy-state]"
            print(f"{tag} {cls}: {score.state} — {score.message}")

    # Individual summary panels (replaces the crowded 4-panel composite, #97).
    # Figure-path names are defined here (the PDF manifest below references
    # them), but the RENDER is deferred until after purity is finalized —
    # see the render block further down, just before the purity figures.
    # Rendering the sample-summary panel here would capture the
    # pre-decomposition *candidate* purity and contradict every other figure
    # and the markdown (the 78%-vs-10% headline-purity bug): purity is not
    # adopted from decomposition / lineage-panel / interval-cap until the
    # `if decomp_results:` block below.
    summary_png = "%s-sample-summary.png" % prefix if prefix else "sample-summary.png"
    # Keep the composite for backward compatibility but also emit standalone PNGs
    hypotheses_png = "%s-cancer-hypotheses.png" % prefix
    tissues_png = "%s-background-tissues.png" % prefix
    mhc_png = "%s-mhc-expression.png" % prefix

    # #136: one-figure therapy-pathway state readout. Renders the
    # disease-state narrative visually — dumbbells for each AR / NE /
    # EMT / hypoxia / IFN axis, caption restating the synthesis
    # sentence. Emitted only when at least one axis has a measurable
    # up/down geomean; skipped for empty therapy-scores dicts.
    pathway_state_png = _render_therapy_pathway_state(
        enabled=plot_ctx.enabled,
        prefix=prefix,
        therapy_scores=therapy_scores,
        cancer_code=reference_cancer_code,
        disease_state_caption=compose_disease_state_narrative(analysis),
        output_dpi=output_dpi,
    )

    print("[analysis] Running broad-compartment decomposition...")
    decomp_png = None
    composition_png = None
    components_png = None
    candidates_png = None
    candidate_tsv = (
        "%s-cancer-candidates.tsv" % prefix if prefix else "cancer-candidates.tsv"
    )
    import pandas as pd

    pd.DataFrame(
        [
            {
                "rank": idx + 1,
                "cancer_type": row["code"],
            "signature_score": row["signature_score"],
            "purity_estimate": row["purity_estimate"],
            "lineage_purity": row.get("lineage_purity"),
            "lineage_concordance": row.get("lineage_concordance"),
            "lineage_detection_fraction": row.get("lineage_detection_fraction"),
                "lineage_support_factor": row.get("lineage_support_factor"),
                "family_label": row.get("family_label"),
                "family_score": row.get("family_score"),
                "family_factor": row.get("family_factor"),
                "signature_stability": row.get("signature_stability"),
                "support_score": row["support_score"],
                "support_geomean": row.get("support_geomean"),
                "support_raw_fraction_of_max": row.get("support_raw_fraction_of_max"),
                "support_rank_tier": row.get("support_rank_tier"),
                "support_rank_score": row.get("support_rank_score"),
                "support_fraction_of_top": row["support_fraction_of_top"],
                "centroid_correlation": row.get("centroid_correlation"),
                "range_plausibility": row.get("range_plausibility"),
                "compartment_in_set": row.get("compartment_in_set"),
                "centroid_coarse_lineage": row.get("centroid_coarse_lineage"),
                "centroid_compartment_restricted": row.get(
                    "centroid_compartment_restricted"
                ),
            }
            for idx, row in enumerate(analysis.get("candidate_trace", []))
        ]
    ).to_csv(candidate_tsv, sep="\t", index=False)

    params_json = (
        "%s-analysis-parameters.json" % prefix if prefix else "analysis-parameters.json"
    )
    write_json(
        params_json,
        build_analysis_parameters(
            config=config,
            resolution=resolution,
            template_overrides=template_overrides,
            selected_sample_mode=analysis["sample_mode"],
            quality=quality,
            tumor_purity_parameters=get_tumor_purity_parameters(),
            decomposition_parameters=get_decomposition_parameters(),
        ),
    )

    (
        complete_decomp_results,
        candidate_codes,
        _decomposition_context,
    ) = main_attr("_fit_report_scope_decompositions", _fit_report_scope_decompositions)(
        df_expr,
        analysis,
        report_code=cancer_code,
        reference_code=reference_cancer_code,
        sample_mode=analysis["sample_mode"],
        tumor_context=tumor_context,
        explicit_site_hint=site_hint,
        inferred_site_context=inferred_site_context,
        template_overrides=template_overrides,
        sample_context=sample_context,
    )
    cancer_type_decision = decide_cancer_type_from_decomposition(
        complete_decomp_results,
        candidate_codes=candidate_codes,
        current_code=cancer_code,
    ).for_sample_mode(analysis["sample_mode"])
    analysis["cancer_type_decision"] = cancer_type_decision.to_dict()
    if isinstance(cancer_type_evidence, dict):
        cancer_type_evidence["cancer_type_decision"] = (
            cancer_type_decision.to_dict()
        )
    if cancer_type_decision.supported_code:
        print(
            "[analysis] Background-separated tumor supports: "
            f"{cancer_type_decision.supported_code} "
            f"({cancer_type_decision.status}; "
            f"{cancer_type_decision.realizations_evaluated} "
            "decomposition realizations)"
        )
    elif cancer_type_decision.status == "ambiguous":
        print(
            "[analysis] Background-separated tumor type is ambiguous "
            "across decomposition models"
        )
    if (
        allow_auto_scope_refinement
        and cancer_type_decision.proposed_code
    ):
        previous_cancer_code = cancer_code
        previous_selected_scope = selected_scope
        previous_report_scope_cancer_type = report_scope_cancer_type
        previous_report_scope_parent_cancer_type = analysis.get(
            "report_scope_parent_cancer_type"
        )
        previous_rare_scope_inference = rare_scope_inference
        previous_fine_scope_inference = fine_scope_inference
        previous_cancer_type_evidence = cancer_type_evidence
        previous_primary_expression_context = analysis.get(
            "primary_expression_context"
        )
        previous_call_rescue_metadata = {
            key: analysis[key]
            for key in (
                "cancer_call_rescue",
                "retained_cancer_call_rescue",
            )
            if key in analysis
        }
        (
            post_decomposition_evidence,
            post_decomposition_scope,
            post_decomposition_report_code,
            rare_scope_inference,
            fine_scope_inference,
        ) = _apply_cancer_type_evidence(
            analysis,
            df_expr,
            rna_inferred_cancer_type=rna_inferred_cancer_type,
            fusion_scope_inference=fusion_scope_inference,
            report_scope_cancer_type=report_scope_cancer_type,
            rare_scope_inference=rare_scope_inference,
            fine_scope_inference=fine_scope_inference,
            cancer_type_decision=cancer_type_decision,
        )
        if post_decomposition_evidence is not None:
            cancer_type_evidence = post_decomposition_evidence
        if (
            post_decomposition_scope
            and post_decomposition_report_code
            and post_decomposition_report_code != previous_cancer_code
        ):
            selected_scope = post_decomposition_scope
            report_scope_cancer_type = post_decomposition_report_code
            main_attr("_propagate_report_scope_selection", _propagate_report_scope_selection)(
                analysis,
                df_expr,
                report_scope_cancer_type=report_scope_cancer_type,
                selected_scope=selected_scope,
                rna_inferred_cancer_type=rna_inferred_cancer_type,
                rna_inferred_cancer_name=rna_inferred_cancer_name,
                analysis_cancer_type=analysis_cancer_type,
                fusion_scope_inference=fusion_scope_inference,
                rare_scope_inference=rare_scope_inference,
                fine_scope_inference=fine_scope_inference,
            )
            # Scope propagation recomputes purity for the new entity. Reapply
            # the sample-level degradation uncertainty to that replacement
            # object; the helper is idempotent if recomputation failed and the
            # original widened object remains in place.
            apply_sample_context_to_purity(analysis, sample_context)
            purity = analysis["purity"]
            cancer_type_context = main_attr("_synchronize_cancer_type_context", _synchronize_cancer_type_context)(
                analysis,
                supplied_cancer_type=None,
            )
            cancer_code = cancer_type_context.code_for("report")
            reference_cancer_code = cancer_type_context.code_for("cohort")
            inferred_site_context = _infer_likely_met_site_context(
                analysis,
                explicit_site_hint=site_hint,
                explicit_met_site=met_site,
                tumor_context=tumor_context,
                decomposition_templates=template_overrides,
            )
            if inferred_site_context:
                analysis["inferred_site_context"] = inferred_site_context
            else:
                analysis.pop("inferred_site_context", None)
            # The first decomposition beam was fitted for the pre-adjudication
            # entity, purity, and site context. Once residual evidence changes
            # the report scope, rebuild the entire beam from the synchronized
            # final state before purity reconciliation or target attribution.
            (
                complete_decomp_results,
                candidate_codes,
                refit_context,
            ) = main_attr("_fit_report_scope_decompositions", _fit_report_scope_decompositions)(
                df_expr,
                analysis,
                report_code=cancer_code,
                reference_code=reference_cancer_code,
                sample_mode=analysis["sample_mode"],
                tumor_context=tumor_context,
                explicit_site_hint=site_hint,
                inferred_site_context=inferred_site_context,
                template_overrides=template_overrides,
                sample_context=sample_context,
            )
            analysis["cancer_type_decision_refit"] = {
                "previous_cancer_type": previous_cancer_code,
                "report_cancer_type": cancer_code,
                "reference_cancer_type": reference_cancer_code,
                "candidate_codes": list(candidate_codes),
                **refit_context,
            }
            # A decomposition decision may change the report scope only if a
            # decomposition rebuilt for that final scope reaches the same
            # conclusion. This makes adjudication transactional:
            # purity, site routing, and the candidate beam may all change after
            # selection, but stale evidence from the discarded model cannot
            # survive that change.
            refit_decision = decide_cancer_type_from_decomposition(
                complete_decomp_results,
                candidate_codes=candidate_codes,
                current_code=cancer_code,
            ).for_sample_mode(analysis["sample_mode"])
            consensus = (
                post_decomposition_scope.get("entity_evidence_consensus")
                or {}
            )
            require_background_separation = bool(
                consensus.get("decomposition_decision_was_decisive")
            )
            refit_confirms_scope = refit_decision.confirms(
                cancer_code,
                require_background_separation=require_background_separation,
            )
            if refit_confirms_scope:
                analysis["cancer_type_decision_refit"]["accepted"] = True
                cancer_type_decision = refit_decision
                analysis["cancer_type_decision"] = refit_decision.to_dict()
                if isinstance(cancer_type_evidence, dict):
                    cancer_type_evidence["cancer_type_decision"] = (
                        refit_decision.to_dict()
                    )
            else:
                analysis["cancer_type_decision_refit"]["accepted"] = False
                analysis["cancer_type_decision_rejected_after_refit"] = {
                    "proposed_cancer_type": cancer_code,
                    "previous_cancer_type": previous_cancer_code,
                    "initial_decision": cancer_type_decision.to_dict(),
                    "refit_decision": refit_decision.to_dict(),
                }
                cancer_type_decision = refit_decision.block_selection(
                    "the cancer-type decision did not reproduce after the "
                    "final report-scope decomposition refit"
                )
                analysis["cancer_type_decision"] = (
                    cancer_type_decision.to_dict()
                )
                cancer_type_evidence = previous_cancer_type_evidence
                analysis["cancer_type_evidence"] = previous_cancer_type_evidence
                if isinstance(cancer_type_evidence, dict):
                    cancer_type_evidence["cancer_type_decision"] = (
                        cancer_type_decision.to_dict()
                    )
                selected_scope = previous_selected_scope
                report_scope_cancer_type = previous_report_scope_cancer_type
                rare_scope_inference = previous_rare_scope_inference
                fine_scope_inference = previous_fine_scope_inference
                if previous_primary_expression_context is None:
                    analysis.pop("primary_expression_context", None)
                else:
                    analysis["primary_expression_context"] = (
                        previous_primary_expression_context
                    )
                main_attr("_propagate_report_scope_selection", _propagate_report_scope_selection)(
                    analysis,
                    df_expr,
                    report_scope_cancer_type=previous_cancer_code,
                    selected_scope=previous_selected_scope,
                    rna_inferred_cancer_type=rna_inferred_cancer_type,
                    rna_inferred_cancer_name=rna_inferred_cancer_name,
                    analysis_cancer_type=analysis_cancer_type,
                    fusion_scope_inference=fusion_scope_inference,
                    rare_scope_inference=rare_scope_inference,
                    fine_scope_inference=fine_scope_inference,
                )
                _restore_report_scope_metadata(
                    analysis,
                    report_scope_cancer_type=previous_report_scope_cancer_type,
                    report_scope_parent_cancer_type=(
                        previous_report_scope_parent_cancer_type
                    ),
                )
                # Scope propagation may move an incompatible rescue into the
                # retained audit field.  A rejected proposal must restore the
                # exact pre-adjudication rescue state along with the cancer
                # scope, rather than leaving metadata from the rolled-back
                # entity behind.
                for key in (
                    "cancer_call_rescue",
                    "retained_cancer_call_rescue",
                ):
                    analysis.pop(key, None)
                analysis.update(previous_call_rescue_metadata)
                apply_sample_context_to_purity(analysis, sample_context)
                purity = analysis["purity"]
                cancer_type_context = main_attr("_synchronize_cancer_type_context", _synchronize_cancer_type_context)(
                    analysis,
                    supplied_cancer_type=None,
                )
                cancer_code = cancer_type_context.code_for("report")
                reference_cancer_code = cancer_type_context.code_for("cohort")
                inferred_site_context = _infer_likely_met_site_context(
                    analysis,
                    explicit_site_hint=site_hint,
                    explicit_met_site=met_site,
                    tumor_context=tumor_context,
                    decomposition_templates=template_overrides,
                )
                if inferred_site_context:
                    analysis["inferred_site_context"] = inferred_site_context
                else:
                    analysis.pop("inferred_site_context", None)
                (
                    complete_decomp_results,
                    candidate_codes,
                    _reverted_refit_context,
                ) = main_attr("_fit_report_scope_decompositions", _fit_report_scope_decompositions)(
                    df_expr,
                    analysis,
                    report_code=cancer_code,
                    reference_code=reference_cancer_code,
                    sample_mode=analysis["sample_mode"],
                    tumor_context=tumor_context,
                    explicit_site_hint=site_hint,
                    inferred_site_context=inferred_site_context,
                    template_overrides=template_overrides,
                    sample_context=sample_context,
                )
                print(
                    "[analysis] Decomposition cancer-type decision did not "
                    "reproduce after "
                    f"final-scope refit; retained {cancer_code}"
                )
            if refit_confirms_scope and sample_tpm_by_symbol is not None:
                therapy_scores = score_therapy_signatures(
                    sample_tpm_by_symbol,
                    reference_cancer_code,
                )
                analysis["therapy_response_scores"] = therapy_scores
                try:
                    from ..tumor_type_ontology import tumor_type_sanity_check

                    analysis["tumor_type_sanity"] = tumor_type_sanity_check(
                        cancer_code,
                        sample_tpm_by_symbol,
                    )
                except (KeyError, TypeError, ValueError):
                    main_attr("_LOGGER", _LOGGER).warning(
                        "post-decomposition tumor-type sanity check failed",
                        exc_info=True,
                    )
                pathway_state_png = _render_therapy_pathway_state(
                    enabled=plot_ctx.enabled,
                    prefix=prefix,
                    therapy_scores=therapy_scores,
                    cancer_code=reference_cancer_code,
                    disease_state_caption=compose_disease_state_narrative(
                        analysis
                    ),
                    output_dpi=output_dpi,
                )
            if refit_confirms_scope:
                print(
                    _entity_consensus_refit_message(
                        previous_cancer_code,
                        cancer_code,
                        consensus,
                    )
                )
                run.note_step(
                    "decomposition_cancer_type_decision",
                    outputs={
                        "previous_cancer_type": previous_cancer_code,
                        "cancer_type": cancer_code,
                        "selected_by": (
                            selected_scope.get("selected_by")
                            if selected_scope is not None
                            else None
                        ),
                        "decomposition_supported_cancer_type": (
                            cancer_type_decision.supported_code
                        ),
                    },
                )
    # Exploratory references remain available to decomposition, but the final
    # report must not turn an unsupported muscle/stromal match into sarcoma.
    from ..cancer_type_policy import finalize_sarcoma_identity

    if finalize_sarcoma_identity(analysis):
        cancer_type_context = main_attr("_synchronize_cancer_type_context", _synchronize_cancer_type_context)(
            analysis, supplied_cancer_type=cancer_type,
        )
        cancer_code = cancer_type_context.code_for("report")
        reference_cancer_code = cancer_type_context.code_for("cohort")
        report_scope_cancer_type = cancer_code
        selected_scope = None
        rare_scope_inference = None
        fine_scope_inference = None
        print("[analysis] Cancer type unresolved: sarcoma-like RNA is context only")

    # ``cancer_call`` is first recorded before decomposition. The decomposition
    # decision may replace it, so refresh the canonical step
    # before any machine-readable artifacts are emitted while preserving the
    # original call as explicit audit metadata.
    cancer_call_step = run.steps.get("cancer_call")
    initial_call = (
        str(cancer_call_step.outputs.get("cancer_type") or "")
        if cancer_call_step is not None
        else ""
    )
    final_call_outputs = _final_cancer_call_outputs(
        analysis,
        cancer_code=cancer_code,
        reference_cancer_code=reference_cancer_code,
        inferred_site_context=inferred_site_context,
        initial_cancer_type=initial_call,
    )
    run.note_step("cancer_call", outputs=final_call_outputs)
    decomp_results = _prioritize_report_compatible_decomposition(
        complete_decomp_results,
        reference_code=reference_cancer_code,
        report_code=cancer_code,
        enabled=True,
        analysis=analysis,
    )[:24]
    call_summary = _summarize_sample_call(
        analysis,
        decomp_results,
        sample_mode=analysis["sample_mode"],
    )
    if report_scope_cancer_type and report_scope_cancer_type != reference_cancer_code:
        call_summary = dict(call_summary)
        call_summary["reference_label_options"] = call_summary.get(
            "label_options", []
        )
        call_summary["label_options"] = [report_scope_cancer_type]
        call_summary["label_display"] = _cancer_label(report_scope_cancer_type)
    analysis["call_summary"] = call_summary
    effective_cancer_type = reference_cancer_code
    report_cancer_type = cancer_code
    effective_purity = purity
    if decomp_results:
        analysis["decomposition_results"] = decomp_results
        best_decomp = decomp_results[0]
        _attach_lineage_panel_decomposition_attribution(
            analysis,
            decomp_results,
        )
        run.note_step(
            "decomposition",
            outputs={
                "n_hypotheses": len(decomp_results),
                "best_cancer_type": best_decomp.cancer_type,
                "best_template": best_decomp.template,
                "best_score": best_decomp.score,
            },
            warnings=list(best_decomp.warnings or []),
        )
        # #198: surface the decomposition top template into the analysis
        # dict so the degenerate-subtype resolver (invoked from brief.py)
        # can consult it as a tiebreaker context. ``best_template`` is
        # the top-ranked template name (e.g. ``met_bone``); full ranked
        # list available for future tiebreakers that need the runner-up.
        analysis["decomposition"] = {
            "best_template": best_decomp.template,
            "best_cancer_type": best_decomp.cancer_type,
            "supported_met_site": _supported_decomposition_met_site(analysis),
            "hypotheses": [
                {"template": d.template, "cancer_type": d.cancer_type, "score": d.score}
                for d in decomp_results[:5]
            ],
            # Instrumentation only (nothing consumes this yet): how fragile the selected
            # decomposition purity is across the plausible template hypotheses. See
            # analyze.flow.decomposition_purity_stability.
            "purity_stability": decomposition_purity_stability(decomp_results, best_decomp),
        }
        # The classifier's top call (``cancer_code``) is the authoritative
        # cancer-type identification across every downstream report; the
        # decomposer only fits *subtraction templates* to separate tumor
        # from TME. When the best-fit template belongs to a different
        # cancer type than the classifier's call that's a decomposition-
        # fit observation, not a re-classification — do NOT overwrite
        # effective_cancer_type here (prior behavior leaked the template
        # label into brief/actionable/targets and recommended BRCA agents
        # on a COAD sample).
        #
        # The decomp's purity is only safe to adopt when its cancer_type
        # matches the classifier AND its template has non-tumor
        # compartments. A template without TME compartments trivially
        # returns fraction=1.0 (everything maps to tumor by construction),
        # which is not a purity measurement — the canonical failure
        # case is a CRC sample whose classifier said 36% (COAD) but
        # whose best-fit decomposition template was BRCA / solid_primary
        # with "No non-tumor components in template"; fraction=100%
        # propagated as the headline purity.
        # Post-decomposition purity reconciliation (use decomposition purity ->
        # lineage-panel override -> interval cap), run once for the winner. Mutates
        # analysis["purity"] in place; refresh the local `purity`, which later
        # rendering still reads. See _reconcile_purity_after_decomposition.
        effective_purity = _reconcile_purity_after_decomposition(
            analysis,
            best_decomp,
            reference_cancer_code=reference_cancer_code,
            effective_purity=effective_purity,
            run=run,
        )
        purity = analysis["purity"]
        same_lineage_limit = _same_lineage_purity_limit(
            cancer_code,
            decomp_results,
            purity,
        )
        if same_lineage_limit:
            analysis["same_lineage_purity_limit"] = same_lineage_limit
            purity = dict(purity)
            purity["quantitative_status"] = "discordant_estimators"
            purity["quantitative_unresolved_reason"] = "same_lineage_not_identifiable"
            purity["same_lineage_limit"] = dict(same_lineage_limit)
            analysis["purity"] = purity
            effective_purity = purity
        else:
            analysis.pop("same_lineage_purity_limit", None)
        if call_summary.get("site_indeterminate"):
            print(
                f"[analysis] Retained label differential: {call_summary['label_display']}; "
                f"site/template indeterminate"
            )
        else:
            print(
                f"[analysis] Best decomposition: {best_decomp.cancer_type} / {best_decomp.template}, "
                f"{_decomposition_fraction_label(analysis['sample_mode'])}={best_decomp.purity:.0%}, "
                f"score={best_decomp.score:.3f}"
            )

        # Quality-informed caveats on decomposition
        if quality["degradation"]["level"] in ("moderate", "severe"):
            print(
                "[quality WARNING] RNA degradation detected — decomposition component "
                "fractions and purity estimate may be unreliable. Long-transcript "
                "genes (>7 kb) are systematically underrepresented."
            )
            best_decomp.warnings.append(
                f"RNA degradation detected (pair index="
                f"{quality['degradation']['long_short_ratio']})"
            )
        if quality["culture"]["level"] in ("likely_cell_line", "possible_cell_line"):
            print(
                "[quality WARNING] Sample appears to be a cell line — "
                "decomposition stromal/immune reference components are not meaningful."
            )

        # Prefer standalone decomposition plots over the crowded legacy
        # 4-panel composite so each figure reads cleanly on its own.
        # Keep ``plot_decomposition_summary`` available in the API, but
        # do not emit it by default from ``analyze``.
        # Standalone presentation-ready plots for the best hypothesis
        label_options = call_summary.get("label_options") or []
        if label_options:
            decomp_title_prefix = _cancer_label(label_options[0])
        else:
            decomp_title_prefix = call_summary.get("label_display") or _cancer_label(
                best_decomp.cancer_type
            )
        if call_summary.get("site_indeterminate"):
            decomp_context_suffix = "external tissue reference not resolved"
        elif call_summary.get("reported_site"):
            decomp_context_suffix = call_summary["reported_site"]
        else:
            decomp_context_suffix = _template_site_display(
                best_decomp.template,
                analysis=analysis,
                cancer_code=analysis.get("cancer_type"),
            )
        composition_title = f"Estimated RNA composition — {decomp_title_prefix}"
        component_title = (
            "Estimated stromal/immune reference contributions — "
            f"{decomp_title_prefix}"
        )
        if decomp_context_suffix:
            composition_title += f" ({decomp_context_suffix})"
            component_title += f" ({decomp_context_suffix})"
        composition_png = (
            "%s-decomposition-composition.png" % prefix
            if prefix
            else "decomposition-composition.png"
        )
        if plot_ctx.enabled:
            main_attr("plot_decomposition_composition", plot_decomposition_composition)(
                best_decomp,
                save_to_filename=composition_png,
                save_dpi=output_dpi,
                title=composition_title,
            )
        components_png = (
            "%s-decomposition-components.png" % prefix
            if prefix
            else "decomposition-components.png"
        )
        if plot_ctx.enabled:
            main_attr("plot_decomposition_component_breakdown", plot_decomposition_component_breakdown)(
                best_decomp,
                save_to_filename=components_png,
                save_dpi=output_dpi,
                title=component_title,
            )
        # Sample decomposition candidate bars — one row per (cancer × template)
        # candidate, showing the 3-segment composition (tumor / template-
        # specific / shared immune+stroma). Replaces the "extra=..." text
        # annotation on the composite summary with a structural picture.
        candidates_png = (
            "%s-decomposition-candidates.png" % prefix
            if prefix
            else "decomposition-candidates.png"
        )
        if plot_ctx.enabled:
            main_attr("plot_decomposition_candidates", plot_decomposition_candidates)(
                decomp_results,
                save_to_filename=candidates_png,
                save_dpi=output_dpi,
                labels=[
                    _hypothesis_display_label(
                        row,
                        primary_code=analysis.get("cancer_type"),
                        analysis=analysis,
                    )
                    for row in decomp_results[:6]
                ],
            )

        hypotheses_tsv = (
            "%s-decomposition-hypotheses.tsv" % prefix
            if prefix
            else "decomposition-hypotheses.tsv"
        )
        pd.DataFrame(
            [
                {
                    "rank": idx + 1,
                    "cancer_type": row.cancer_type,
                    "template": row.template,
                    "score": row.score,
                    "purity": row.purity,
                    "reconstruction_error": row.reconstruction_error,
                    "cancer_signature_score": row.cancer_signature_score,
                    "cancer_purity_score": row.cancer_purity_score,
                    "cancer_support_score": row.cancer_support_score,
                    "template_tissue_score": row.template_tissue_score,
                    "template_origin_tissue_score": row.template_origin_tissue_score,
                    "template_site_factor": row.template_site_factor,
                    "template_extra_fraction": row.template_extra_fraction,
                    "n_measured_in_fit": row.n_measured_in_fit,
                    "warnings": "; ".join(row.warnings),
                }
                for idx, row in enumerate(decomp_results)
            ]
        ).to_csv(hypotheses_tsv, sep="\t", index=False)

        if not best_decomp.component_trace.empty:
            best_decomp.component_trace.to_csv(
                "%s-decomposition-components.tsv" % prefix
                if prefix
                else "decomposition-components.tsv",
                sep="\t",
                index=False,
            )
        if not best_decomp.marker_trace.empty:
            best_decomp.marker_trace.to_csv(
                "%s-decomposition-markers.tsv" % prefix
                if prefix
                else "decomposition-markers.tsv",
                sep="\t",
                index=False,
            )
        if not best_decomp.gene_attribution.empty:
            best_decomp.gene_attribution.to_csv(
                "%s-decomposition-gene-attribution.tsv" % prefix
                if prefix
                else "decomposition-gene-attribution.tsv",
                sep="\t",
                index=False,
            )

    signal_png = (
        "%s-cancer-type-signal-matrix.png" % prefix
        if prefix
        else "cancer-type-signal-matrix.png"
    )
    try:
        signal_tsv, signal_md, signal_matrix = write_cancer_type_signal_artifacts(
            prefix,
            analysis,
            sample_id=sample_display_id or None,
            decomp_results=decomp_results,
        )
        analysis["cancer_type_signal_matrix"] = {
            "path": signal_tsv,
            "summary_path": signal_md,
            "rows": int(len(signal_matrix)),
        }
        run.note_step(
            "cancer_type_signal_matrix",
            outputs={
                "path": signal_tsv,
                "summary_path": signal_md,
                "rows": int(len(signal_matrix)),
            },
        )
        if plot_ctx.enabled:
            from ..cancer_type_signal_matrix import plot_cancer_type_signal_matrix

            plot_cancer_type_signal_matrix(
                signal_matrix,
                signal_png,
                dpi=output_dpi,
            )
    except Exception as exc:  # noqa: BLE001 - a diagnostic artifact must never abort a finished run
        # This is a warn-and-continue diagnostic sidecar: the whole analysis is
        # already done. A narrower catch (OSError/ValueError/TypeError) let a
        # KeyError/AttributeError from a shape drift abort the entire run just to
        # skip an optional artifact, so catch broadly and keep the report.
        print(f"[warn] Cancer-type signal matrix failed: {exc}")

    # Final purity pass: preserve the primary interval + anti-saturation guard, run
    # BEFORE the ReportView freeze so every headline read (figure, brief, markdown) sees
    # the same finalized number by construction. See ``_finalize_fused_purity``.
    _finalize_fused_purity(analysis)
    # Finalization may replace the interval after the earlier sample-context
    # pass. Reapply degradation uncertainty to the definitive interval before
    # freezing the report view. The helper detects an unchanged already-widened
    # interval and is therefore safe for samples whose purity was not replaced.
    if apply_sample_context_to_purity(analysis, sample_context):
        final_purity = analysis.get("purity") or {}
        decomp_cap = (
            (final_purity.get("components") or {}).get(
                "decomposition_interval_cap"
            )
            or {}
        ).get("constrained_upper")
        estimate, lower, upper = _clamp_interval_to_cap(
            final_purity["overall_estimate"],
            final_purity["overall_lower"],
            final_purity["overall_upper"],
            decomp_cap,
        )
        final_purity["overall_estimate"] = estimate
        final_purity["overall_lower"] = lower
        final_purity["overall_upper"] = upper
        degradation_caveat = final_purity.get("degradation_caveat")
        if isinstance(degradation_caveat, dict):
            degradation_caveat["widened_lower"] = round(float(lower), 4)
            degradation_caveat["widened_upper"] = round(float(upper), 4)

    from ..cancer_type_policy import mark_unresolved_identity_purity

    mark_unresolved_identity_purity(analysis)
    final_purity = analysis.get("purity") or {}
    final_purity_text = _format_purity_interval(
        final_purity.get("overall_estimate"),
        final_purity.get("overall_lower"),
        final_purity.get("overall_upper"),
    )
    final_purity_source = _purity_source_display(
        final_purity.get("purity_source")
    )
    source_suffix = f"; basis: {final_purity_source}" if final_purity_source else ""
    if final_purity.get("quantitative_status") == "discordant_estimators":
        reason = final_purity.get("quantitative_unresolved_reason")
        unresolved_label = (
            "same-lineage tumor/background separation is unresolved; operating model "
            if reason == "same_lineage_not_identifiable"
            else "quantitatively unresolved; operational model "
        )
        print(
            f"[analysis] Final {_purity_metric_label(analysis['sample_mode'])}: "
            f"{unresolved_label}"
            f"{final_purity_text}{source_suffix}"
        )
    else:
        print(
            f"[analysis] Final {_purity_metric_label(analysis['sample_mode'])}: "
            f"{final_purity_text}{source_suffix}"
        )

    # The cancer-call manifest step is created before decomposition so progress
    # reporting has an early call.  Purity is finalized later; refresh only that
    # nested payload now so machine consumers see the same number and interval
    # as the PDF/markdown rather than the saturated pre-fusion candidate value.
    cancer_call_step = run.steps.get("cancer_call")
    if cancer_call_step is not None:
        final_call_outputs = dict(cancer_call_step.outputs or {})
        final_purity = analysis.get("purity") or {}
        final_call_outputs["purity"] = {
            "overall_estimate": final_purity.get("overall_estimate"),
            "overall_lower": final_purity.get("overall_lower"),
            "overall_upper": final_purity.get("overall_upper"),
            "source": final_purity.get("purity_source"),
            "quantitative_status": final_purity.get(
                "quantitative_status", "resolved"
            ),
            "estimator_scenarios": final_purity.get("estimator_scenarios", []),
        }
        run.note_step("cancer_call", outputs=final_call_outputs)

    # Cross the report-finalization boundary exactly once. A missing or malformed
    # report conclusion is a pipeline bug: do not silently fall back to mutable
    # analysis state and let different artifacts disagree.
    from ..report_view import build_report_view

    report_view = build_report_view(analysis, sample_id=sample_display_id or None)

    # #97 sample-summary panels, rendered HERE — after purity finalization
    # (decomposition adoption + lineage-panel override + interval cap above) and
    # after the `if decomp_results:` block, so the composition/purity panel reads
    # the SAME adopted purity as purity-methods and the markdown. This ordering is
    # the fix for the 78%-vs-10% headline-purity contradiction; do not move the
    # render back above the purity-finalization block.
    if plot_ctx.enabled:
        plot_sample_summary = main_attr(
            "plot_sample_summary", _default_plot_sample_summary
        )
        plot_sample_summary(
            df_expr,
            cancer_type=reference_cancer_code,
            sample_mode=analysis["sample_mode"],
            save_to_filename=summary_png,
            save_dpi=output_dpi,
            analysis=analysis,
            report_view=report_view,
        )
        main_attr("plot_cancer_type_hypotheses", plot_cancer_type_hypotheses)(
            analysis, save_to_filename=hypotheses_png, save_dpi=output_dpi
        )
        main_attr("plot_background_tissues", plot_background_tissues)(
            analysis, save_to_filename=tissues_png, save_dpi=output_dpi
        )
        main_attr("plot_mhc_expression", plot_mhc_expression)(analysis, save_to_filename=mhc_png, save_dpi=output_dpi)

    purity_png = "%s-purity.png" % prefix if prefix else "purity.png"
    if plot_ctx.enabled:
        print("[plot] Generating tumor purity detail plot...")
        main_attr("plot_tumor_purity", plot_tumor_purity)(
            df_expr,
            cancer_type=effective_cancer_type,
            sample_mode=analysis["sample_mode"],
            save_to_filename=purity_png,
            save_dpi=output_dpi,
            # #86: render the harmonized purity (may be lineage-panel-
            # adopted) so the figure agrees with the rest of the report
            # instead of silently recomputing a signature-only estimate.
            purity_result=analysis["purity"],
        )
        _plt.close("all")

    # #124: side-by-side comparison of every purity estimation method
    # on a single purity axis. The existing plot_tumor_purity panel
    # mixes enrichment scales with purity % on the same row, which
    # hides how much the methods agree / disagree. This dedicated
    # figure renders signature / lineage / ESTIMATE stromal / ESTIMATE
    # immune / ESTIMATE combined / decomposition / adopted overall on
    # one purity axis with CI bars, plus TCGA cohort median reference.
    methods_png = "%s-purity-methods.png" % prefix if prefix else "purity-methods.png"
    if plot_ctx.enabled:
        print("[plot] Generating purity-method comparison plot...")
        main_attr("plot_purity_method_comparison", plot_purity_method_comparison)(
            analysis["purity"],
            save_to_filename=methods_png,
            save_dpi=output_dpi,
            report_view=report_view,
        )
        _plt.close("all")

    # Scatter plots: sample vs pan-cancer reference
    scatter_pdf = "%s-vs-cancer.pdf" % prefix if prefix else "vs-cancer.pdf"
    if plot_ctx.enabled:
        print("[plot] Generating sample vs cancer scatter plots...")
        main_attr("plot_sample_vs_cancer", plot_sample_vs_cancer)(
            df_expr,
            # #83: use the resolved (possibly auto-detected and decomp-
            # promoted) cancer type so the scatter agrees with the
            # summary/purity outputs. Previously fell back to the raw CLI
            # argument, which for the default auto-detect path meant the
            # pan-cancer mean instead of the inferred tumor type.
            cancer_type=effective_cancer_type,
            save_to_filename=scatter_pdf,
            save_dpi=output_dpi,
            always_label_genes=forced_labels,
        )
        _plt.close("all")

    # Therapy target tissue expression / safety
    tissue_pdf = "%s-target-tissues.pdf" % prefix if prefix else "target-tissues.pdf"
    curated_target_symbols = set(forced_labels or [])
    if plot_ctx.enabled:
        print("[plot] Generating therapy target tissue expression...")
        try:
            (
                panel_code_for_tissues,
                panel_subtype_for_tissues,
                target_panel_for_tissues,
            ) = cancer_therapy_panel_for_analysis(
                effective_cancer_type,
                analysis,
                therapy_targets_loader=main_attr("cancer_therapy_targets", cancer_therapy_targets),
            )
            if target_panel_for_tissues is not None and not target_panel_for_tissues.empty:
                curated_target_symbols.update(
                    str(sym).strip()
                    for sym in target_panel_for_tissues.get("symbol", [])
                    if str(sym).strip()
                )
            curated_target_symbols.update(
                cancer_biomarker_genes(
                    panel_code_for_tissues, subtype=panel_subtype_for_tissues
                )
                if panel_subtype_for_tissues
                else cancer_biomarker_genes(panel_code_for_tissues)
            )
        except Exception:
            pass
        main_attr("plot_therapy_target_tissues", plot_therapy_target_tissues)(
            df_expr,
            top_k=therapy_target_top_k,
            tpm_threshold=therapy_target_tpm_threshold,
            extra_symbols=curated_target_symbols,
            save_to_filename=tissue_pdf,
            save_dpi=output_dpi,
        )
    deprecated_figures_dir = Path(prefix).parent / "figures" / "deprecated"
    if plot_ctx.enabled and deprecated_figures:
        deprecated_figures_dir.mkdir(parents=True, exist_ok=True)
        deprecated_tissue_png = (
            deprecated_figures_dir / f"{Path(prefix).name}-target-tissues.png"
        )
        print(
            "[plot] Generating deprecated target-tissue PNG fan-out "
            f"under {deprecated_figures_dir}/"
        )
        main_attr("plot_therapy_target_tissues", plot_therapy_target_tissues)(
            df_expr,
            top_k=therapy_target_top_k,
            tpm_threshold=therapy_target_tpm_threshold,
            extra_symbols=curated_target_symbols,
            save_to_filename=str(deprecated_tissue_png),
            save_dpi=output_dpi,
        )
        try:
            from ..plot_therapy import plot_therapy_target_safety

            deprecated_safety_png = (
                deprecated_figures_dir / f"{Path(prefix).name}-target-safety.png"
            )
            plot_therapy_target_safety(
                df_expr,
                top_k=therapy_target_top_k,
                tpm_threshold=therapy_target_tpm_threshold,
                extra_symbols=curated_target_symbols,
                save_to_filename=str(deprecated_safety_png),
                save_dpi=output_dpi,
            )
        except Exception as exc:
            print(f"[plot] deprecated target-safety failed: {exc}")
    if plot_ctx.enabled:
        _plt.close("all")

    # Cancer-type signature gene grids (``plot_cancer_type_genes`` +
    # ``plot_cancer_type_disjoint_genes``) were removed from the default
    # plot set in 4.40.1 — they duplicated the candidate-ranking table
    # in analysis.md without adding interpretive value. The functions
    # remain in ``pirlygenes.plot_embedding`` for Python-API consumers.

    # Sample-among-reference context: emit a global normal-inclusive MDS plus
    # a ranked nearest-reference distance plot. These are audit/context views:
    # they intentionally bypass the fused evidence graph, so they are kept out
    # of the reader PDF and retained as individual technical figures.
    generated_pngs = []
    mds_png = "%s-reference-mds.png" % prefix
    neighborhood_png = "%s-reference-neighborhood.png" % prefix
    embedding_pngs = [mds_png, neighborhood_png]
    if plot_ctx.enabled:
        print("[plot] Generating pan-reference MDS embedding...")
        main_attr("plot_cancer_type_mds", plot_cancer_type_mds)(
            df_expr,
            method="panref",
            include_normals=True,
            include_subtypes=True,
            label_nearest_cancers=5,
            label_nearest_normals=5,
            label_all=False,
            save_to_filename=mds_png,
            save_dpi=output_dpi,
        )
        print("[plot] Generating nearest-reference distance ranking...")
        main_attr("plot_cancer_type_neighborhood", plot_cancer_type_neighborhood)(
            df_expr,
            method="panref",
            include_normals=True,
            include_subtypes=True,
            label_nearest_cancers=5,
            label_nearest_normals=5,
            label_all=False,
            focus_nearest_cancers=25,
            focus_nearest_normals=10,
            save_to_filename=neighborhood_png,
            save_dpi=output_dpi,
        )
        _plt.close("all")

    # Canonical target screen plus CTA/subtype drill-down plots.
    p_est = purity.get("overall_estimate")
    targets_deep_png = None
    cta_deep_png = None
    subtype_png = None
    if plot_ctx.enabled:
        from ..plot_target_deep_dive import (
            plot_actionable_targets,
            plot_cta_deep_dive,
        )
        from ..plot_subtype_signature import plot_subtype_signature

        try:
            targets_deep_png = "%s-actionable-targets.png" % prefix
            fig = plot_actionable_targets(
                df_expr,
                cancer_type=effective_cancer_type,
                purity_estimate=p_est,
                save_to_filename=targets_deep_png,
                save_dpi=output_dpi,
            )
            if fig is not None:
                print(f"[plot] Saved actionable targets to {targets_deep_png}")
            else:
                targets_deep_png = None
            _plt.close("all")
        except Exception as exc:
            print(f"[plot] actionable targets failed: {exc}")
            targets_deep_png = None

        try:
            cta_deep_png = "%s-cta-deep-dive.png" % prefix
            fig = plot_cta_deep_dive(
                df_expr,
                cancer_type=effective_cancer_type,
                purity_estimate=p_est,
                save_to_filename=cta_deep_png,
                save_dpi=output_dpi,
            )
            if fig is not None:
                print(f"[plot] Saved CTA deep dive to {cta_deep_png}")
            else:
                cta_deep_png = None
            _plt.close("all")
        except Exception as exc:
            print(f"[plot] CTA deep dive failed: {exc}")
            cta_deep_png = None

    # The pre-#108 ``plot_tumor_attribution`` (reference-based 2-color
    # tumor-vs-TME view) was removed from the default plot set in
    # v4.46.0 — ``plot_target_attribution`` (per-compartment stacked
    # bars keyed on the #108 attribution dict) is strictly more
    # informative and already emits per-category ``target-attribution-
    # *.png``. The older function remains in
    # ``pirlygenes.plot_target_deep_dive`` for Python-API consumers.
    attrib_targets_png = None
    attrib_cta_png = None

    if plot_ctx.enabled:
        try:
            subtype_png = "%s-subtype-signature.png" % prefix
            fig = plot_subtype_signature(
                df_expr,
                cancer_type=effective_cancer_type,
                save_to_filename=subtype_png,
                save_dpi=output_dpi,
                supplied_diagnosis=config.cancer_type,
                clinical_context=config.clinical_context.public_dict(),
                treatment_history=analysis.get("treatment_history"),
            )
            if fig is None:
                subtype_png = None
            else:
                print(f"[plot] Saved subtype signature to {subtype_png}")
            _plt.close("all")
        except Exception as exc:
            print(f"[plot] subtype signature failed: {exc}")
            subtype_png = None

    _plt.close("all")

    _embedding_meta = main_attr("get_embedding_feature_metadata", get_embedding_feature_metadata)(method="panref")

    # Cancer-type-specific gene set plot (only when --cancer-type specified
    # and backed by the pan-cancer expression reference).
    ct_png = None
    if plot_ctx.enabled and analysis_cancer_type:
        from ..plot import resolve_cancer_type

        code = resolve_cancer_type(analysis_cancer_type)
        ct_gene_sets = cancer_type_gene_sets(analysis_cancer_type)
        if ct_gene_sets:
            ct_png = (
                "%s-%s-genes.png" % (prefix, code.lower())
                if prefix
                else "%s-genes.png" % code.lower()
            )
            main_attr("plot_gene_expression", plot_gene_expression)(
                df_expr,
                gene_sets=ct_gene_sets,
                save_to_filename=ct_png,
                save_dpi=output_dpi,
                plot_height=plot_height,
                plot_aspect=plot_aspect,
                always_label_genes=forced_labels,
                source_file=input_path,
            )

    # Purity-adjusted tumor expression analysis (9-point ranges, one PNG per category)
    print("[analysis] Generating tumor expression range analysis...")
    purity_dict = effective_purity
    ranges_df = None
    expression_reference_cancer_code = (
        cancer_type_context.code_for("expression") or effective_cancer_type
    )
    _range_plot_categories = [
        ("CTA", "ctas"),
        ("surface", "surface"),
    ]
    _attribution_categories = [
        ("therapy_target", "targets"),
        ("CTA", "ctas"),
        ("surface", "surface"),
    ]
    try:
        ranges_df = main_attr("estimate_tumor_expression_ranges", estimate_tumor_expression_ranges)(
            df_expr,
            cancer_type=effective_cancer_type,
            purity_result=purity_dict,
            decomposition_results=decomp_results,
            met_site=_effective_met_site_for_background(analysis),
            expression_reference_type=expression_reference_cancer_code,
        )
        # Attach shared sample context before any table, plot or report consumes
        # these rows. A renderer must not mutate evidence for a later renderer.
        from ..confidence import sample_purity_is_low

        ranges_df["sample_low_purity"] = bool(
            sample_purity_is_low(report_view.purity.confidence)
        )
        ranges_tsv = (
            "%s-tumor-expression-ranges.tsv" % prefix
            if prefix
            else "tumor-expression-ranges.tsv"
        )
        ranges_df.to_csv(ranges_tsv, sep="\t", index=False)
        run.note_step(
            "tumor_expression_ranges",
            outputs={
                "rows": int(len(ranges_df)),
                "path": ranges_tsv,
            },
        )
        variant_effect_summary = _store_variant_effect_reasoning(
            analysis,
            fusion_records=fusion_records,
            variant_records=variant_records,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
            ranges_df=ranges_df,
            cancer_code=report_cancer_type,
        )
        run.note_step(
            "variant_effects",
            outputs=variant_effect_summary,
        )
        try:
            _, _, proxy_target_panel = cancer_therapy_panel_for_analysis(
                report_cancer_type,
                analysis,
                ranges_df=ranges_df,
                therapy_targets_loader=main_attr("cancer_therapy_targets", cancer_therapy_targets),
            )
            panel_records = (
                proxy_target_panel.to_dict("records")
                if proxy_target_panel is not None
                else []
            )
            requested_proxies: list[str] = []
            if any(target_row_uses_her2(row) for row in panel_records):
                requested_proxies.append("her2")
            if (
                resolve_msi_mmr_family(expression_reference_cancer_code) != "other_solid"
                or any(target_row_uses_msi_mmr(row) for row in panel_records)
            ):
                requested_proxies.append("msi_mmr")
            if (
                resolve_hrd_family(expression_reference_cancer_code) != "solid_other"
                or any(target_row_uses_hrd(row) for row in panel_records)
            ):
                requested_proxies.append("hrd")
            if (
                resolve_pten_pi3k_family(expression_reference_cancer_code) != "solid_other"
                or any(target_row_uses_pten_pi3k(row) for row in panel_records)
            ):
                requested_proxies.append("pten_pi3k")
            if (
                resolve_psma_folh1_family(expression_reference_cancer_code) != "solid_other"
                or any(target_row_uses_psma_folh1(row) for row in panel_records)
            ):
                requested_proxies.append("psma_folh1")
            analysis["rna_biomarker_proxies"] = (
                score_rna_biomarker_proxies(
                    sample_tpm_by_symbol,
                    expression_reference_cancer_code,
                    ranges_df=ranges_df,
                    purity=analysis.get("purity") or {},
                    analysis=analysis,
                    clinical_context=analysis.get("clinical_context"),
                    therapy_response_scores=analysis.get("therapy_response_scores"),
                    include_proxies=tuple(requested_proxies),
                )
                if requested_proxies
                else {}
            )
            proxy_statuses = {
                key: str(value.get("status") or "indeterminate")
                for key, value in analysis["rna_biomarker_proxies"].items()
            }
            run.note_step(
                "rna_biomarker_proxies",
                outputs={
                    "input_class": "single_bulk_rna_gene_tpm",
                    "clinical_claim": "context_only",
                    "statuses": proxy_statuses,
                    "proxies": analysis["rna_biomarker_proxies"],
                },
            )
            if proxy_statuses:
                print(
                    "[biomarker-proxy] RNA-only context: "
                    + ", ".join(
                        f"{key}={value}" for key, value in proxy_statuses.items()
                    )
                )
        except (KeyError, TypeError, ValueError) as proxy_error:
            analysis["rna_biomarker_proxies"] = {}
            run.note_step(
                "rna_biomarker_proxies",
                status="warning",
                outputs={
                    "input_class": "single_bulk_rna_gene_tpm",
                    "clinical_claim": "context_only",
                },
                warnings=[f"RNA biomarker proxy scoring skipped: {proxy_error}"],
            )
        if plot_ctx.enabled:
            for cat_key, cat_slug in _range_plot_categories:
                cat_png = (
                    "%s-purity-%s.png" % (prefix, cat_slug)
                    if prefix
                    else "purity-%s.png" % cat_slug
                )
                main_attr("plot_tumor_expression_ranges", plot_tumor_expression_ranges)(
                    ranges_df,
                    purity_result=purity_dict,
                    cancer_type=effective_cancer_type,
                    report_cancer_type=report_cancer_type,
                    top_n=15,
                    categories=[cat_key],
                    save_to_filename=cat_png,
                    save_dpi=output_dpi,
                )
                generated_pngs.append(cat_png)
                _plt.close("all")

        # Per-target compositional attribution (#108). One PNG per
        # category showing the per-gene tumor + compartment
        # breakdown. Emitted only when decomposition produced an
        # attribution; the function returns None otherwise and no file
        # is written, which the CLI respects by not appending to
        # generated_pngs.
        if (
            plot_ctx.enabled
            and "attribution" in ranges_df.columns
            and ranges_df["attribution"]
            .apply(lambda v: isinstance(v, dict) and len(v) > 0)
            .any()
        ):
            for cat_key, cat_slug in _attribution_categories:
                attr_png = (
                    "%s-target-attribution-%s.png" % (prefix, cat_slug)
                    if prefix
                    else "target-attribution-%s.png" % cat_slug
                )
                fig = main_attr("plot_target_attribution", plot_target_attribution)(
                    ranges_df,
                    cancer_type=effective_cancer_type,
                    category=cat_key,
                    top_n=15,
                    save_to_filename=attr_png,
                    save_dpi=output_dpi,
                    sample_tpm_by_symbol=sample_tpm_by_symbol,
                )
                if fig is not None:
                    generated_pngs.append(attr_png)
                _plt.close("all")

        # Per-gene subtype-reference correction audit (#56 / #58).
        # This is mainly provenance/debug material, so keep it out of
        # the reader PDF and retain the individual PNG for technical review.
        if (
            plot_ctx.enabled
            and "subtype_refined" in ranges_df.columns
            and ranges_df["subtype_refined"].astype(bool).any()
        ):
            from ..plot_tumor_expr import plot_subtype_attribution

            for cat_key, cat_slug in _attribution_categories:
                sub_png = (
                    "%s-subtype-attribution-%s.png" % (prefix, cat_slug)
                    if prefix
                    else "subtype-attribution-%s.png" % cat_slug
                )
                fig = plot_subtype_attribution(
                    ranges_df,
                    category=cat_key,
                    top_n=15,
                    save_to_filename=sub_png,
                    save_dpi=output_dpi,
                )
                if fig is not None:
                    generated_pngs.append(sub_png)
                _plt.close("all")

        # Per-gene matched-normal attribution (issue #55). One PNG per
        # category, only emitted when matched-normal subtraction was
        # active. Separate plots rather than a composite figure per the
        # project's crowding preference.
        if (
            plot_ctx.enabled
            and "matched_normal_tpm" in ranges_df.columns
            and (ranges_df["matched_normal_tpm"].astype(float) > 0).any()
        ):
            for cat_key, cat_slug in _attribution_categories:
                mn_png = (
                    "%s-matched-normal-%s.png" % (prefix, cat_slug)
                    if prefix
                    else "matched-normal-%s.png" % cat_slug
                )
                fig = main_attr("plot_matched_normal_attribution", plot_matched_normal_attribution)(
                    ranges_df,
                    cancer_type=effective_cancer_type,
                    category=cat_key,
                    top_n=15,
                    save_to_filename=mn_png,
                    save_dpi=output_dpi,
                    sample_tpm_by_symbol=sample_tpm_by_symbol,
                )
                if fig is not None:
                    generated_pngs.append(mn_png)
                _plt.close("all")

        target_report_md = main_attr("_build_target_report", _build_target_report)(
            ranges_df,
            analysis,
            cancer_type=report_cancer_type,
            purity_result=purity_dict,
            decomp_results=decomp_results,
        )

        priority_targets_png = None
        priority_target_context_png = None
        try:
            disease_state_for_priority = compose_disease_state_narrative(analysis)
            panel_code, panel_subtype, target_panel = cancer_therapy_panel_for_analysis(
                report_cancer_type,
                analysis,
                ranges_df=ranges_df,
                therapy_targets_loader=main_attr("cancer_therapy_targets", cancer_therapy_targets),
            )
            actionable_genes = None
            if target_panel is not None and not target_panel.empty:
                actionable_genes = _select_actionable_plot_genes(
                    ranges_df,
                    panel_code,
                    target_panel=target_panel,
                )
                if plot_ctx.enabled and targets_deep_png:
                    try:
                        fig = plot_actionable_targets(
                            df_expr,
                            cancer_type=effective_cancer_type,
                            purity_estimate=p_est,
                            custom_genes=actionable_genes,
                            ranges_df=ranges_df,
                            save_to_filename=targets_deep_png,
                            save_dpi=output_dpi,
                            title=f"Actionable expression screen — {panel_code}",
                        )
                        if fig is not None:
                            print(
                                f"[plot] Refreshed actionable targets to {targets_deep_png}"
                            )
                        _plt.close("all")
                    except Exception as action_plot_err:
                        print(
                            f"[plot] actionable targets refresh failed: {action_plot_err}"
                        )
            if plot_ctx.enabled:
                priority_targets_png = (
                    "%s-priority-targets.png" % prefix if prefix else "priority-targets.png"
                )
                fig = main_attr("plot_priority_targets", plot_priority_targets)(
                    ranges_df,
                    cancer_type=panel_code
                    if target_panel is not None
                    else effective_cancer_type,
                    target_panel=(
                        target_panel.reset_index(drop=True)
                        if target_panel is not None
                        else None
                    ),
                    df_gene_expr=df_expr,
                    target_symbols=actionable_genes,
                    top_n=len(actionable_genes) if actionable_genes else 12,
                    analysis=analysis,
                    disease_state=disease_state_for_priority,
                    save_to_filename=priority_targets_png,
                    save_dpi=output_dpi,
                )
                if fig is not None:
                    generated_pngs.append(priority_targets_png)
                    print(f"[plot] Saved priority targets to {priority_targets_png}")
                else:
                    priority_targets_png = None
                _plt.close("all")

                priority_target_context_png = (
                    "%s-priority-target-context.png" % prefix
                    if prefix
                    else "priority-target-context.png"
                )
                fig = main_attr("plot_priority_target_context", plot_priority_target_context)(
                    ranges_df,
                    cancer_type=panel_code
                    if target_panel is not None
                    else effective_cancer_type,
                    target_panel=(
                        target_panel.reset_index(drop=True)
                        if target_panel is not None
                        else None
                    ),
                    df_gene_expr=df_expr,
                    target_symbols=actionable_genes,
                    top_n=len(actionable_genes) if actionable_genes else 12,
                    analysis=analysis,
                    disease_state=disease_state_for_priority,
                    save_to_filename=priority_target_context_png,
                    save_dpi=output_dpi,
                )
                if fig is not None:
                    # Retain the technical plot; the report document selects
                    # figures that support the interpreted reader report.
                    generated_pngs.append(priority_target_context_png)
                    print(
                        f"[plot] Saved priority target context to {priority_target_context_png}"
                    )
                else:
                    priority_target_context_png = None
                _plt.close("all")

            if plot_ctx.enabled and deprecated_figures:
                deprecated_figures_dir.mkdir(parents=True, exist_ok=True)
                deprecated_purity_targets_png = (
                    deprecated_figures_dir / f"{Path(prefix).name}-purity-targets.png"
                )
                main_attr("plot_tumor_expression_ranges", plot_tumor_expression_ranges)(
                    ranges_df,
                    purity_result=purity_dict,
                    cancer_type=effective_cancer_type,
                    report_cancer_type=report_cancer_type,
                    top_n=15,
                    categories=["therapy_target"],
                    save_to_filename=str(deprecated_purity_targets_png),
                    save_dpi=output_dpi,
                )
                _plt.close("all")
                if target_panel is not None:
                    try:
                        from ..plot_target_deep_dive import plot_curated_target_evidence

                        deprecated_curated_png = (
                            deprecated_figures_dir
                            / f"{Path(prefix).name}-curated-target-evidence.png"
                        )
                        fig = plot_curated_target_evidence(
                            ranges_df,
                            target_panel.reset_index(drop=True),
                            cancer_type=panel_code,
                            df_gene_expr=df_expr,
                            save_to_filename=str(deprecated_curated_png),
                            save_dpi=output_dpi,
                        )
                        if fig is not None:
                            print(
                                "[plot] Saved deprecated curated target evidence "
                                f"to {deprecated_curated_png}"
                            )
                        _plt.close("all")
                    except Exception as exc:
                        print(f"[plot] deprecated curated target evidence failed: {exc}")

        except Exception as curated_err:
            print(f"[plot] priority target plots failed: {curated_err}")
            priority_targets_png = None
            priority_target_context_png = None

    except Exception as e:
        raise RuntimeError("Required tumor-expression evidence stage failed") from e

    # Author required reports once, after range estimation and before serialization.
    from ..report_content import build_report_content, render_report_summary

    disease_state_for_summary = compose_disease_state_narrative(analysis)
    sample_id = sample_display_id or None
    report_content = build_report_content(
        analysis,
        ranges_df,
        cancer_code=report_cancer_type,
        disease_state=disease_state_for_summary,
        sample_id=sample_id,
        report_view=report_view,
        prefix=Path(prefix).name,
    )
    main_attr("_generate_text_reports", _generate_text_reports)(
        analysis,
        report_view,
        _embedding_meta,
        prefix,
        decomp_results=decomp_results,
        input_path=input_path,
        ranges_df=ranges_df,
        sample_id=sample_id,
        df_expr=df_expr,
        report_content=report_content,
    )
    summary_md = render_report_summary(report_content)
    evidence_md = _build_evidence_report(
        analysis,
        report_view,
        ranges_df,
        decomp_results,
        cancer_code=report_cancer_type,
        sample_id=sample_id,
        target_report_md=target_report_md,
        report_content=report_content,
    )
    summary_path = "%s-summary.md" % prefix if prefix else "summary.md"
    evidence_path = "%s-evidence.md" % prefix if prefix else "evidence.md"
    with open(summary_path, "w") as f:
        f.write(summary_md.rstrip() + "\n")
    with open(evidence_path, "w") as f:
        f.write(evidence_md.rstrip() + "\n")
    print(f"[report] Saved {summary_path}")
    print(f"[report] Saved {evidence_path}")
    if plot_ctx.enabled:
        from ..provenance import plot_provenance_funnel

        prov_png = "%s-provenance.png" % prefix if prefix else "provenance.png"
        fig_out = plot_provenance_funnel(
            analysis,
            ranges_df,
            decomp_results,
            save_to_filename=prov_png,
            save_dpi=output_dpi,
            report_view=report_view,
        )
        if fig_out:
            print(f"[plot] Saved {prov_png}")

    if plot_ctx.enabled:
        # Keep one reader PDF, rendered from the finalized report document below.
        # Individual figure artifacts retain the full technical evidence.
        figure_paths = [
            context_png, concentration_top_png, concentration_curve_png,
            reference_mtdna_qc_png, burden_qc_png, degradation_png,
            summary_png, hypotheses_png, signal_png, tissues_png,
            decomp_png, composition_png, components_png, candidates_png,
            purity_png, methods_png, mhc_png, pathway_state_png, ct_png,
            targets_deep_png, cta_deep_png, attrib_targets_png, attrib_cta_png,
            subtype_png, f"{prefix}-provenance.png", f"{prefix}-treatments.png",
            *embedding_pngs, *generated_pngs,
        ]
        scatter_dir = Path(scatter_pdf).parent / Path(scatter_pdf).stem
        if scatter_dir.is_dir():
            figure_paths.extend(scatter_dir.glob("*.png"))
        figures_dir = Path(prefix).parent / "figures"
        figures_dir.mkdir(exist_ok=True)
        moved = 0
        for figure_path in dict.fromkeys(str(path) for path in figure_paths if path):
            path = Path(figure_path)
            destination = figures_dir / path.name
            if path.is_file() and path.suffix == ".png" and path != destination:
                path.rename(destination)
                vector = path.with_suffix(".pdf")
                if vector.is_file():
                    vector.rename(destination.with_suffix(".pdf"))
                moved += 1
        if scatter_dir.is_dir():
            try:
                scatter_dir.rmdir()
            except OSError:
                pass
        for extra in (scatter_pdf, tissue_pdf):
            if extra and Path(extra).is_file():
                path = Path(extra)
                path.rename(figures_dir / path.name)
                moved += 1
        if moved:
            print(f"[output] Moved {moved} figures to {figures_dir}/")

    # Write README explaining output files
    readme_path = Path(prefix).parent / "README.md"
    cancer_code = analysis["cancer_type"]
    cancer_name = analysis["cancer_name"]
    readme = f"""# Trufflepig Analysis Output

## Result

Sample analyzed as **{cancer_code}** ({cancer_name}). Treat an RNA-inferred
cancer type as a hypothesis until it is reconciled with pathology and clinical
context.

## Start here

| File | Description |
|------|-------------|
| `*-interpretive-report.pdf` | Clinical summary, complete treatment rationales and requirements, and figures supporting the final analysis |
| `*-summary.md` | Clinical summary — cancer call, purity, therapy rationale, missing eligibility evidence, and caveats |
| `*-analysis.md` | Main interpreted report — disease-state, tissue-composition evidence, candidate trace, purity components, decomposition, and therapy landscape |
| `*-evidence.md` | Stepwise/raw appendix — attribution chain plus full biomarker/target evidence tables |

Read `*-interpretive-report.pdf` or `*-summary.md` first, use `*-analysis.md` for the reasoning, and open
`*-evidence.md` and individual figures when validating a specific claim.

## Data and normalization

Raw QC figures use the original expression table. Downstream biology uses
technical-RNA-normalized TPM by default: mitochondrial transcripts, NUMT-like
mitochondrial pseudogenes, rRNA-like features, and rRNA-pseudogene rows are
zeroed and the remaining TPM is renormalized. Downstream reference comparisons
use the same normalized analysis view; raw sample/reference values remain
available for QC and provenance.

## Supporting artifacts

| File | Description |
|------|-------------|
| `*-analysis-parameters.json` | Free model parameters plus selected sample mode and embedding methods |
| `*-purity-evidence.json` | Specimen/aliquot-scoped RNA tumor purity evidence record (`openvax2.purity_evidence.v1`) |
| `*-cancer-candidates.tsv` | Candidate cancer-type support trace |
| `*-decomposition-hypotheses.tsv` | Ranked decomposition hypotheses |
| `*-decomposition-components.tsv` | Component-level fit for best decomposition |
| `*-decomposition-markers.tsv` | Marker-gene evidence for best decomposition |
| `*-decomposition-gene-attribution.tsv` | Per-gene TME/tumor attribution for best decomposition |
| `*-tumor-expression-ranges.tsv` | Purity-adjusted tumor-expression ranges with broad-reference context |

## Figures (in `figures/`)

Use `*-interpretive-report.pdf` for review and sharing. It includes the clinical rationale and figures supporting the finalized analysis. Individual PNGs retain preliminary cancer labels and alternative decomposition models for technical review.

| Figure | Reader role | Description |
|--------|-------------|-------------|
| `*-sample-context.png` | Reader | Compact library and expression QC |
| `*-degradation-index.png` | Reader | RNA degradation check used to qualify uncertainty |
| `*-background-tissues.png` | Audit only | Raw healthy-tissue correlation context; can be nonspecific and is not a final label |
| `*-decomposition-composition.png` | Reader | Estimated tumor attribution plus external stromal/immune reference components for the selected final-call model |
| `*-decomposition-components.png` | Reader | Estimated external stromal/immune reference-component breakdown for the selected final-call model |
| `*-purity-methods.png` | Reader | Purity estimate and estimator agreement |
| `*-mhc-expression.png` | Audit only | Antigen-presentation RNA context; not HLA typing or therapy eligibility |
| `*-therapy-pathway-state.png` | Reader | Therapy-relevant pathway context, when supported |
| `*-subtype-signature.png` | Reader | Final-call subtype analysis, when supported |
| `*-purity-ctas.png` | Audit only | Tumor-adjusted cancer-testis antigen discovery screen; not a clinical recommendation |
| `*-purity-surface.png` | Audit only | Tumor-adjusted surface-protein discovery screen; not a clinical recommendation |
| `*-priority-targets.png` | Patient | Follow-up priority across curated pathways and exploratory targets; not drug-response or eligibility scores |
| `*-sample-summary.png` | Audit only | Legacy composite that duplicates selected reader figures |
| `*-decomposition-candidates.png` | Audit only | Competing decomposition fits, including rejected preliminary labels |
| `*-cancer-hypotheses.png` | Audit only | Pre-adjudication bulk-RNA candidate ranking |
| `*-cancer-type-signal-matrix.png` | Audit only | Full evidence trace, including preliminary and conflicting signals |
| `*-purity.png` | Audit only | Detailed signature-gene purity panel, superseded by purity-methods in the reader PDF |
| `*-treatments.png` | Audit only | Raw target-expression survey retained for technical review |
| `*-actionable-targets.png` | Patient | Candidate-target expression with tumor and healthy-tissue context |
| `*-priority-target-context.png` | Patient | Estimated tumor/background target RNA and healthy-tissue overlap |
| `*-target-tissues.pdf` | Audit only | Detailed per-gene tissue-expression appendix for reviewed therapy targets |
| `*-reference-mds.png` | Audit only | Raw reference comparison; not the final fused selection |
| `*-reference-neighborhood.png` | Audit only | Raw reference distances; not the final fused selection |

Optional deprecated comparison figures are only emitted with
`--deprecated-figures` and are written under `figures/deprecated/`. They are
kept out of the main figure packet because the canonical target figures above
carry the integrated target, disease-context, estimated tumor attribution, eligibility, and
uncertainty story.
When curated agent-level `benefit_tier` / `toxicity_tier` fields are present,
priority ranking can use them; otherwise survival benefit and toxicity are not
inferred from expression alone.
"""
    readme_path.write_text(readme)
    print(f"[output] Wrote {readme_path}")

    purity_evidence_path = f"{prefix}-purity-evidence.json"
    specimen_id = (
        getattr(config.clinical_context, "specimen_id", "")
        or run.paths.sample_display_id
    )
    purity_record = build_purity_evidence_record(
        analysis.get("purity") or {},
        specimen_id=specimen_id,
        aliquot_id=run.paths.sample_display_id,
        sample_context=sample_context,
        clinical_context=config.clinical_context,
        source_uri=resolution.gene_input,
    )
    write_purity_evidence_record(purity_evidence_path, purity_record)
    print(f"[output] Wrote {purity_evidence_path}")

    output_records = write_analysis_output_records(run, report_view, content=report_content)
    print(f"[output] Wrote {output_records['report_document']}")
    print(f"[output] Wrote {output_records['manifest']}")


@named("plot-expression")
def plot_expression(
    input_path: str,
    output_image_prefix: Optional[str] = None,
    aggregate_gene_expression: bool = False,
    label_genes: Optional[str] = None,
    gene_name_col: Optional[str] = None,
    gene_id_col: Optional[str] = None,
    sample_id_col: Optional[str] = None,
    sample_id_value: Optional[str] = None,
    output_dpi: int = 300,
    plot_height: float = 14.0,
    plot_aspect: float = 1.4,
    cancer_type: Optional[str] = None,
    sample_mode: str = "auto",
    tumor_context: str = "auto",
    site_hint: Optional[str] = None,
    decomposition_templates: Optional[str] = None,
    hla_types: Optional[str] = None,
    variants: Optional[str] = None,
    variant_genome_build: Optional[str] = None,
    treatment_history: Optional[str] = None,
    alterations: Optional[str] = None,
    therapy_target_top_k: int = 10,
    therapy_target_tpm_threshold: float = 30.0,
    deprecated_figures: bool = False,
):
    """Deprecated: use 'analyze' instead."""
    import warnings

    warnings.warn(
        "plot-expression is deprecated, use 'analyze' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return main_attr("analyze", analyze)(
        input_path,
        output_image_prefix=output_image_prefix,
        aggregate_gene_expression=aggregate_gene_expression,
        label_genes=label_genes,
        gene_name_col=gene_name_col,
        gene_id_col=gene_id_col,
        sample_id_col=sample_id_col,
        sample_id_value=sample_id_value,
        output_dpi=output_dpi,
        plot_height=plot_height,
        plot_aspect=plot_aspect,
        cancer_type=cancer_type,
        sample_mode=sample_mode,
        tumor_context=tumor_context,
        site_hint=site_hint,
        decomposition_templates=decomposition_templates,
        hla_types=hla_types,
        variants=variants,
        variant_genome_build=variant_genome_build,
        treatment_history=treatment_history,
        alterations=alterations,
        therapy_target_top_k=therapy_target_top_k,
        therapy_target_tpm_threshold=therapy_target_tpm_threshold,
        deprecated_figures=deprecated_figures,
    )


@named("plot-cancer-cohorts")
def plot_cancer_cohorts(
    output_prefix: Optional[str] = None,
    output_dpi: int = 300,
):
    """Visualize curated gene sets across all 33 TCGA cancer types (no sample needed)."""
    from pathlib import Path

    prefix = output_prefix or "cohort"
    png_files = []

    # Plots without zscore parameter
    simple_plots = [
        ("disjoint-counts", main_attr("plot_cohort_disjoint_counts", plot_cohort_disjoint_counts)),
        ("pca", main_attr("plot_cohort_pca", plot_cohort_pca)),
    ]
    for name, fn in simple_plots:
        out = f"{prefix}-{name}.png"
        fn(save_to_filename=out, save_dpi=output_dpi)
        png_files.append(out)

    # Heatmaps: emit both cross-cancer z-score and absolute clean-TPM versions
    heatmap_plots = [
        ("heatmap", main_attr("plot_cohort_heatmap", plot_cohort_heatmap)),
        ("therapy-targets", main_attr("plot_cohort_therapy_targets", plot_cohort_therapy_targets)),
        ("surface-proteins", main_attr("plot_cohort_surface_proteins", plot_cohort_surface_proteins)),
        ("ctas", main_attr("plot_cohort_ctas", plot_cohort_ctas)),
    ]
    for name, fn in heatmap_plots:
        for suffix, zs in [("zscore", True), ("clean-tpm", False)]:
            out = f"{prefix}-{name}-{suffix}.png"
            fn(save_to_filename=out, save_dpi=output_dpi, zscore=zs)
            png_files.append(out)

    # Collect into PDF (native resolution)
    pdf_path = f"{prefix}-all.pdf"
    images = []
    for png_path in png_files:
        if Path(png_path).exists():
            images.append(main_attr("Image", Image).open(png_path).convert("RGB"))
    if images:
        images[0].save(
            pdf_path, save_all=True, append_images=images[1:], resolution=output_dpi
        )
        print(f"Saved {pdf_path} ({len(images)} pages)")


def main():  # pragma: no cover - intentional redirect to the canonical CLI
    """Redirect to :mod:`trufflepig.cli`.

    This module is the migrated body of the old pirlygenes CLI; it
    still defines :func:`analyze`, :func:`compare_analyze`, and the
    per-stage helpers as a Python API. The user-facing entry point is
    :mod:`trufflepig.cli`. Without this redirect, running
    ``python -m trufflepig.main`` would silently bypass the workspace
    metadata, ``analyze/`` output layout, and lock filename that the
    rest of the tool expects.
    """
    import sys

    sys.stderr.write(
        "trufflepig.main is the migrated analysis Python API; the CLI "
        "lives in trufflepig.cli. Use `trufflepig run ...` or "
        "`python -m trufflepig.cli run ...` instead.\n"
    )
    sys.exit(2)
