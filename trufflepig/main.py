# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Public facade for the Trufflepig analysis pipeline and CLI entrypoints.

Implementation lives in :mod:`trufflepig._analysis`; this module re-exports
all original top-level functions, constants, and imported symbols to preserve
100% API and monkeypatch compatibility.
"""

import logging as logging
import re as re
from functools import (
    lru_cache as lru_cache,
)
from pathlib import (
    Path as Path,
)
from typing import (
    Optional as Optional, Set as Set,
)
from .analyze import (
    AnalyzeConfig as AnalyzeConfig, AnalyzeRun as AnalyzeRun,
    apply_sample_context_to_purity as apply_sample_context_to_purity,
    build_analysis_parameters as build_analysis_parameters,
    build_analyze_paths as build_analyze_paths,
    cancer_type_context_from_analysis as cancer_type_context_from_analysis,
    cancer_type_tree_relationship as cancer_type_tree_relationship,
    decomposition_purity_stability as decomposition_purity_stability,
    reconcile_decomposition_purity as reconcile_decomposition_purity,
    resolve_analyze_inputs as resolve_analyze_inputs,
    should_adopt_decomposition_purity as should_adopt_decomposition_purity,
    write_analysis_output_records as write_analysis_output_records, write_json as write_json,
)
from .tumor_purity import (
    analyze_sample as analyze_sample, get_tumor_purity_parameters as get_tumor_purity_parameters,
    plot_sample_summary as plot_sample_summary, plot_tumor_purity as plot_tumor_purity,
    plot_purity_method_comparison as plot_purity_method_comparison,
    plot_cancer_type_hypotheses as plot_cancer_type_hypotheses,
    plot_background_tissues as plot_background_tissues,
    plot_mhc_expression as plot_mhc_expression,
)
from pirlygenes.gene_sets_cancer import (
    cancer_biomarker_genes as cancer_biomarker_genes,
    cancer_therapy_targets as cancer_therapy_targets,
    therapy_target_gene_id_to_name as therapy_target_gene_id_to_name,
    pMHC_TCE_target_gene_id_to_name as pMHC_TCE_target_gene_id_to_name,
    surface_TCE_target_gene_id_to_name as surface_TCE_target_gene_id_to_name,
    cancer_type_gene_sets as cancer_type_gene_sets,
)
from trufflepig.reference import (
    cancer_types as cancer_types,
)
from PIL import (
    Image as Image,
)
from .load_expression import (
    load_expression_data as load_expression_data,
    apply_expression_qc_rescue as apply_expression_qc_rescue,
)
from .clean_tpm import (
    assert_clean_tpm as assert_clean_tpm,
    normalize_to_reference_space as normalize_to_reference_space,
    resolve_gene_columns as resolve_gene_columns,
)
from trufflepig.expression_qc import (
    expression_qc_rescue_summary_line as expression_qc_rescue_summary_line,
    qc_category_levels_lines as qc_category_levels_lines,
    technical_rna_component_phrase as technical_rna_component_phrase,
)
from .plot import (
    plot_gene_expression as plot_gene_expression, plot_sample_vs_cancer as plot_sample_vs_cancer,
    plot_cancer_type_mds as plot_cancer_type_mds,
    plot_cancer_type_neighborhood as plot_cancer_type_neighborhood,
    plot_therapy_target_tissues as plot_therapy_target_tissues,
    plot_cohort_heatmap as plot_cohort_heatmap,
    plot_cohort_disjoint_counts as plot_cohort_disjoint_counts,
    plot_cohort_pca as plot_cohort_pca,
    plot_cohort_therapy_targets as plot_cohort_therapy_targets,
    plot_cohort_surface_proteins as plot_cohort_surface_proteins,
    plot_cohort_ctas as plot_cohort_ctas,
    plot_priority_target_context as plot_priority_target_context,
    plot_priority_targets as plot_priority_targets,
    get_embedding_feature_metadata as get_embedding_feature_metadata,
    estimate_tumor_expression_ranges as estimate_tumor_expression_ranges,
    plot_matched_normal_attribution as plot_matched_normal_attribution,
    plot_target_attribution as plot_target_attribution,
    plot_tumor_expression_ranges as plot_tumor_expression_ranges,
    CANCER_TYPE_ALIASES as CANCER_TYPE_ALIASES, CANCER_TYPE_NAMES as CANCER_TYPE_NAMES,
)
from .decomposition import (
    CancerTypeDecision as CancerTypeDecision,
    decide_cancer_type_from_decomposition as decide_cancer_type_from_decomposition,
    decompose_identity_backgrounds as decompose_identity_backgrounds,
    decompose_sample as decompose_sample,
    epithelial_matched_normal_component as epithelial_matched_normal_component,
    get_decomposition_parameters as get_decomposition_parameters,
    infer_sample_mode as infer_sample_mode,
    plot_decomposition_candidates as plot_decomposition_candidates,
    plot_decomposition_component_breakdown as plot_decomposition_component_breakdown,
    plot_decomposition_composition as plot_decomposition_composition,
)
from .cancer_ontology import (
    cancer_codes_entity_compatible as cancer_codes_entity_compatible,
)
from .sample_context import (
    heuristic_support_label as heuristic_support_label,
    infer_sample_context as infer_sample_context,
    length_pair_display_label as length_pair_display_label,
    length_pair_index_available as length_pair_index_available,
    library_prep_clause as library_prep_clause,
    library_prep_display_label as library_prep_display_label,
    mt_signal_limit_label as mt_signal_limit_label,
    plot_degradation_index as plot_degradation_index,
    plot_expression_concentration_curve_qc as plot_expression_concentration_curve_qc,
    plot_expression_concentration_top_features_qc as plot_expression_concentration_top_features_qc,
    plot_reference_mtdna_fraction_qc as plot_reference_mtdna_fraction_qc,
    plot_reference_technical_rna_burden_qc as plot_reference_technical_rna_burden_qc,
    plot_sample_context as plot_sample_context,
)
from .sample_quality import (
    assess_sample_quality as assess_sample_quality,
)
from .rna_qc import (
    collect_rna_quant_qc as collect_rna_quant_qc, rna_quant_qc_markdown as rna_quant_qc_markdown,
)
from .therapy_response import (
    infer_mapk_activity_sources as infer_mapk_activity_sources,
    score_therapy_signatures as score_therapy_signatures,
)
from .biomarker_proxies import (
    score_rna_biomarker_proxies as score_rna_biomarker_proxies,
    target_row_uses_her2 as target_row_uses_her2,
)
from .rna_biomarker_proxies import (
    resolve_hrd_family as resolve_hrd_family, resolve_msi_mmr_family as resolve_msi_mmr_family,
    resolve_psma_folh1_family as resolve_psma_folh1_family,
    resolve_pten_pi3k_family as resolve_pten_pi3k_family,
    rna_biomarker_proxy_summary_lines as rna_biomarker_proxy_summary_lines,
    rna_biomarker_proxy_therapy_context as rna_biomarker_proxy_therapy_context,
    target_row_uses_hrd as target_row_uses_hrd,
    target_row_uses_msi_mmr as target_row_uses_msi_mmr,
    target_row_uses_psma_folh1 as target_row_uses_psma_folh1,
    target_row_uses_pten_pi3k as target_row_uses_pten_pi3k,
)
from .cancer_type_signal_matrix import (
    write_cancer_type_signal_artifacts as write_cancer_type_signal_artifacts,
)
from .format import (
    render_fold as render_fold, render_fraction_no_decimal as render_fraction_no_decimal,
    render_tpm as render_tpm,
)
from .reporting import (
    cancer_code_display_name as cancer_code_display_name,
    canonical_target_symbol as canonical_target_symbol,
    component_display_label as component_display_label,
    cancer_therapy_panel_for_analysis as cancer_therapy_panel_for_analysis,
    context_expression_band_cell as context_expression_band_cell,
    expression_independent_indication as expression_independent_indication,
    expression_independent_interpretation as expression_independent_interpretation,
    expression_independent_rna_context as expression_independent_rna_context,
    filter_current_therapy_targets as filter_current_therapy_targets,
    format_missing_observation_cell as format_missing_observation_cell,
    format_missing_observation_interp as format_missing_observation_interp,
    normal_expression_context as normal_expression_context,
    report_disease_state_text as report_disease_state_text,
    resolved_subtype_code_for_analysis as resolved_subtype_code_for_analysis,
    select_mismatch_repair_channel_for_report as select_mismatch_repair_channel_for_report,
    subtype_curation_scope_note as subtype_curation_scope_note,
    target_observation_state as target_observation_state,
    join_report_clauses as join_report_clauses, therapy_path_context as therapy_path_context,
    therapy_path_rank as therapy_path_rank,
    therapy_rna_context_conflict as therapy_rna_context_conflict,
    therapy_row_rna_context_inactive as therapy_row_rna_context_inactive,
    therapy_state_caution as therapy_state_caution, tumor_band_cell as tumor_band_cell,
    target_interpretation_summary as target_interpretation_summary,
    target_reliability_reasons as target_reliability_reasons,
    target_reliability_status as target_reliability_status,
    tpm_semantics_note as tpm_semantics_note,
    tumor_attribution_band_text as tumor_attribution_band_text,
    tumor_attribution_context as tumor_attribution_context,
)

from ._analysis._constants import (
    _CHANNEL_DISPLAY_LABELS as _CHANNEL_DISPLAY_LABELS,
    _CLINICAL_GROUP_ORDER as _CLINICAL_GROUP_ORDER, _CORE_ISG_SURFACE as _CORE_ISG_SURFACE,
    _DATASET_SOURCES as _DATASET_SOURCES,
    _GENERIC_OUTPUT_NAME_PARTS as _GENERIC_OUTPUT_NAME_PARTS,
    _GENE_HEADER_TOKENS as _GENE_HEADER_TOKENS,
    _LINEAGE_EXPRESSED_TPM_FLOOR as _LINEAGE_EXPRESSED_TPM_FLOOR,
    _LOCKFILE_NAME as _LOCKFILE_NAME, _LOGGER as _LOGGER,
    _MET_SITE_TISSUE_TO_HINT as _MET_SITE_TISSUE_TO_HINT,
    _MET_TEMPLATE_TO_SITE_HINT as _MET_TEMPLATE_TO_SITE_HINT,
    _MT_EXPECTED_MISSING_PREPS as _MT_EXPECTED_MISSING_PREPS,
    _NOOP_PLOT_RESTORE_QUEUE as _NOOP_PLOT_RESTORE_QUEUE,
    _PREFERRED_SAMPLE_ID_PATTERNS as _PREFERRED_SAMPLE_ID_PATTERNS,
    _TEMPLATE_PRIMARY_COMPATIBILITY as _TEMPLATE_PRIMARY_COMPATIBILITY,
    _TX_HEADER_TOKENS as _TX_HEADER_TOKENS, _WEAK_MET_SITE_WARNING as _WEAK_MET_SITE_WARNING,
    named as named,
)
from ._analysis._registry_cli import (
    clinical_group_for_row as clinical_group_for_row,
    print_cancer_registry as print_cancer_registry, print_dataset_info as print_dataset_info,
)
from ._analysis._io_and_qc import (
    _acquire_output_dir_lock as _acquire_output_dir_lock,
    _ci_confidence_tier as _ci_confidence_tier, _clean_prefix_outputs as _clean_prefix_outputs,
    _default_output_dir as _default_output_dir,
    _derive_sample_display_id as _derive_sample_display_id,
    _entity_consensus_refit_message as _entity_consensus_refit_message,
    _filter_quality_flags_against_context as _filter_quality_flags_against_context,
    _final_cancer_call_outputs as _final_cancer_call_outputs,
    _format_attribution_cell as _format_attribution_cell,
    _has_operational_analysis_reference as _has_operational_analysis_reference,
    _has_pan_cancer_expression_cohort as _has_pan_cancer_expression_cohort,
    _is_defining_fusion_label as _is_defining_fusion_label,
    _is_registry_only_label as _is_registry_only_label,
    _metabolic_axes_rows as _metabolic_axes_rows,
    _pan_cancer_expression_cohort_codes as _pan_cancer_expression_cohort_codes,
    _parse_always_label_genes as _parse_always_label_genes, _pid_is_alive as _pid_is_alive,
    _registry_parent_analysis_scope as _registry_parent_analysis_scope,
    _render_therapy_pathway_state as _render_therapy_pathway_state,
    _render_vs_tcga_cell as _render_vs_tcga_cell,
    _restore_noop_plot_patches as _restore_noop_plot_patches,
    _sanitize_output_basename as _sanitize_output_basename,
    _select_actionable_plot_genes as _select_actionable_plot_genes,
    _sniff_input_level as _sniff_input_level,
    _store_variant_effect_reasoning as _store_variant_effect_reasoning,
    _technical_qc_quality_flags as _technical_qc_quality_flags,
    _tumor_tpm_by_symbol_from_ranges as _tumor_tpm_by_symbol_from_ranges,
    annotate_surface_targets_with_cross_signals as annotate_surface_targets_with_cross_signals,
    compose_disease_state_narrative as compose_disease_state_narrative,
)
from ._analysis._display import (
    _background_section_config as _background_section_config, _cancer_label as _cancer_label,
    _candidate_label_options as _candidate_label_options,
    _channel_display_label as _channel_display_label, _channel_role_label as _channel_role_label,
    _decomposition_fraction_label as _decomposition_fraction_label,
    _decomposition_section_title as _decomposition_section_title,
    _demote_markdown_headings as _demote_markdown_headings,
    _extract_markdown_section as _extract_markdown_section, _format_percent as _format_percent,
    _format_purity_interval as _format_purity_interval,
    _lineage_caveat_text as _lineage_caveat_text,
    _matched_normal_split_summary as _matched_normal_split_summary,
    _mhc1_status_text as _mhc1_status_text, _purity_ci_phrase as _purity_ci_phrase,
    _purity_metric_label as _purity_metric_label,
    _purity_source_display as _purity_source_display,
    _report_expression_source_label as _report_expression_source_label,
    _sample_mode_display as _sample_mode_display, _score_text as _score_text,
    _selected_report_scope_basis_label as _selected_report_scope_basis_label,
    _selected_report_scope_caveat as _selected_report_scope_caveat,
    _selected_report_scope_label as _selected_report_scope_label,
    _strip_markdown_wrapper as _strip_markdown_wrapper,
    _strip_terminal_punctuation as _strip_terminal_punctuation,
    _target_report_mode_intro as _target_report_mode_intro,
    _target_value_label as _target_value_label,
)
from ._analysis._decomposition_purity import (
    _analysis_primary_descriptor as _analysis_primary_descriptor,
    _attach_lineage_panel_decomposition_attribution as _attach_lineage_panel_decomposition_attribution,
    _canonical_met_site_hint as _canonical_met_site_hint,
    _clamp_interval_to_cap as _clamp_interval_to_cap,
    _constrain_purity_interval_with_decomposition as _constrain_purity_interval_with_decomposition,
    _decomposition_is_acceptable_background_model as _decomposition_is_acceptable_background_model,
    _decomposition_matches_report_reference as _decomposition_matches_report_reference,
    _decomposition_met_site_can_propagate as _decomposition_met_site_can_propagate,
    _decomposition_met_site_is_supported as _decomposition_met_site_is_supported,
    _effective_met_site_for_background as _effective_met_site_for_background,
    _finalize_fused_purity as _finalize_fused_purity,
    _finalize_purity_for_final_call as _finalize_purity_for_final_call,
    _fit_report_scope_decompositions as _fit_report_scope_decompositions,
    _hypothesis_display_label as _hypothesis_display_label,
    _hypothesis_label as _hypothesis_label,
    _infer_likely_met_site_context as _infer_likely_met_site_context,
    _primary_site_hints_for_analysis as _primary_site_hints_for_analysis,
    _primary_tissues_for_analysis as _primary_tissues_for_analysis,
    _prioritize_report_compatible_decomposition as _prioritize_report_compatible_decomposition,
    _reconcile_purity_after_decomposition as _reconcile_purity_after_decomposition,
    _report_scope_cancer_type as _report_scope_cancer_type,
    _set_analysis_purity as _set_analysis_purity,
    _site_evidence_supports_met_site as _site_evidence_supports_met_site,
    _supported_decomposition_met_site as _supported_decomposition_met_site,
    _template_primary_compatible as _template_primary_compatible,
    _template_site_display as _template_site_display,
)
from ._analysis._scope_context import (
    _analysis_constraints as _analysis_constraints,
    _analysis_input_cancer_type as _analysis_input_cancer_type,
    _apply_cancer_type_context_roles as _apply_cancer_type_context_roles,
    _apply_cancer_type_evidence as _apply_cancer_type_evidence,
    _infer_registry_report_scope_from_rna as _infer_registry_report_scope_from_rna,
    _propagate_report_scope_selection as _propagate_report_scope_selection,
    _restore_report_scope_metadata as _restore_report_scope_metadata,
    _synchronize_cancer_type_context as _synchronize_cancer_type_context,
    _veto_local_reference_lineage_flip as _veto_local_reference_lineage_flip,
)
from ._analysis._report_differential import (
    _cancer_type_context_line as _cancer_type_context_line,
    _cancer_type_vote_summary_markdown as _cancer_type_vote_summary_markdown,
    _candidate_trace_rank_and_row as _candidate_trace_rank_and_row,
    _composition_highlights as _composition_highlights,
    _decision_channel_detail_summary as _decision_channel_detail_summary,
    _format_candidate_trace_alternatives as _format_candidate_trace_alternatives,
    _format_decomposition_alternatives as _format_decomposition_alternatives,
    _format_tissue_driver_genes as _format_tissue_driver_genes,
    _integrated_evidence_bullets as _integrated_evidence_bullets,
    _next_best_support_gap as _next_best_support_gap, _report_label_code as _report_label_code,
    _retained_cancer_type_differential_markdown as _retained_cancer_type_differential_markdown,
    _same_lineage_purity_limit as _same_lineage_purity_limit,
    _same_lineage_target_rank_rows as _same_lineage_target_rank_rows,
    _summarize_sample_call as _summarize_sample_call,
    _target_reliability_series as _target_reliability_series,
    _tumor_type_sanity_markdown as _tumor_type_sanity_markdown,
)
from ._analysis._report_evidence import (
    _build_evidence_report as _build_evidence_report,
    _cancer_type_decision_trace_markdown as _cancer_type_decision_trace_markdown,
    _fusion_evidence_markdown as _fusion_evidence_markdown,
    _rare_marker_hypotheses_markdown as _rare_marker_hypotheses_markdown,
    _variant_effect_markdown as _variant_effect_markdown,
)
from ._analysis._report_text import (
    _classify_lineage_calibration_genes as _classify_lineage_calibration_genes,
    _generate_text_reports as _generate_text_reports,
)
from ._analysis._report_targets import (
    _build_target_report as _build_target_report,
)
from ._analysis._pipeline import (
    _analyze_body as _analyze_body, analyze as analyze, compare_analyze as compare_analyze,
    main as main, plot_cancer_cohorts as plot_cancer_cohorts, plot_expression as plot_expression,
)

if __name__ == "__main__":
    main()
