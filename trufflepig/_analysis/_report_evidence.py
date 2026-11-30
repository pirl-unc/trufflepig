"""Fusion, rare-marker, variant, decision-trace, and evidence report builders."""

from trufflepig.expression_qc import expression_qc_rescue_summary_line
from ..rna_qc import rna_quant_qc_markdown

from ._display import (
    _cancer_label,
    _demote_markdown_headings,
    _report_expression_source_label,
    _strip_markdown_wrapper,
)
from ._report_differential import _decision_channel_detail_summary


def _fusion_evidence_markdown(analysis, *, heading: str = "## Fusion evidence") -> str:
    records = analysis.get("fusion_records") or []
    findings = analysis.get("fusion_findings") or []
    rare_inference = analysis.get("rare_report_scope_inference") or {}
    fusion_effects = analysis.get("fusion_expression_effects") or []
    from ..cancer_type_policy import reportable_fusion_expression_hypotheses

    fusion_hypotheses = reportable_fusion_expression_hypotheses(analysis)
    fusion_inputs_supplied = bool(analysis.get("fusion_inputs_supplied"))
    if (
        not records
        and not findings
        and not rare_inference
        and not fusion_effects
        and not fusion_hypotheses
        and not fusion_inputs_supplied
    ):
        return ""

    lines = [heading, ""]
    if findings:
        lines.append(
            "Fusion calls were matched against the curated direct-fusion rule table. "
            "Rule columns are oriented as gene_a = expected 5-prime partner and "
            "gene_b = expected 3-prime partner; matching tolerates reversed or "
            "unoriented caller output when the rule allows it.\n"
        )
        lines.append(
            "| Reported fusion | Expected 5-prime/3-prime rule | Finding | Report scope? | Confirmatory step | Caveat |"
        )
        lines.append("|---|---|---|---|---|---|")
        for finding in findings[:10]:
            fusion = finding.get("fusion") or {}
            reported = str(fusion.get("pair") or "").strip() or "—"
            expected = str(finding.get("expected_pair") or "").strip() or "—"
            label = str(finding.get("label") or finding.get("cancer_type") or "—")
            scope = (
                str(finding.get("cancer_type") or "yes")
                if finding.get("promote_report_scope")
                else "no"
            )
            confirm = str(finding.get("confirmatory_tests") or "—")
            caveat = str(finding.get("caveat") or finding.get("orientation_note") or "—")
            lines.append(
                f"| {reported} | {expected} | {label} | {scope} | {confirm} | {caveat} |"
            )
        lines.append("")
    elif records:
        lines.append(
            f"{len(records)} fusion call(s) were parsed, but none matched a curated "
            "rare-cancer report-scope rule.\n"
        )
    elif fusion_inputs_supplied:
        paths = analysis.get("fusion_input_paths") or []
        count_text = f"{len(paths)} file(s)" if paths else "file(s)"
        lines.append(
            f"Fusion input {count_text} were supplied, but no usable fusion calls "
            "were parsed. Treat direct-fusion evidence as unavailable until the "
            "file format/content is reviewed.\n"
        )
        if rare_inference:
            surrogate = str(rare_inference.get("surrogate") or "RNA marker").strip()
            confirm = str(
                rare_inference.get("confirmatory_tests") or "fusion testing"
            ).strip()
            lines.append(
                f"Because {surrogate} RNA supports a rare-cancer hypothesis, "
                f"confirm with {confirm} or a usable fusion/cytogenetic callset.\n"
            )
    elif rare_inference:
        surrogate = str(rare_inference.get("surrogate") or "RNA marker").strip()
        confirm = str(
            rare_inference.get("confirmatory_tests") or "fusion testing"
        ).strip()
        lines.append(
            f"No fusion input file was supplied. Because {surrogate} RNA supports a "
            f"rare-cancer hypothesis, ask whether {confirm} data are available.\n"
        )
    if fusion_effects:
        lines.append("### Fusion downstream-expression check\n")
        lines.append(
            "| Fusion | Expected program | Status | Expression source | Supporting genes | Caveat |"
        )
        lines.append("|---|---|---|---|---|---|")
        for finding in fusion_effects[:8]:
            fusion = finding.get("fusion") or {}
            genes = ", ".join(finding.get("observed_genes") or []) or "—"
            lines.append(
                f"| {fusion.get('pair') or '—'} | {finding.get('label') or '—'} | "
                f"{finding.get('status') or '—'} | {_report_expression_source_label(finding.get('expression_source'))} | "
                f"{genes} | {finding.get('caveat') or '—'} |"
            )
        lines.append("")
    if fusion_hypotheses:
        lines.append("### RNA-only fusion-effect hypotheses\n")
        lines.append(
            "These are testing prompts from downstream expression, not fusion calls.\n"
        )
        lines.append(
            "| Candidate program | Expected fusion class | Expression source | Supporting genes | Caveat |"
        )
        lines.append("|---|---|---|---|---|")
        for finding in fusion_hypotheses[:8]:
            genes = ", ".join(finding.get("observed_genes") or []) or "—"
            lines.append(
                f"| {finding.get('label') or '—'} | {finding.get('expected_pair') or '—'} | "
                f"{_report_expression_source_label(finding.get('expression_source'))} | {genes} | {finding.get('caveat') or '—'} |"
            )
        lines.append("")
    return "\n".join(lines)


def _rare_marker_hypotheses_markdown(
    analysis,
    *,
    heading: str = "## Rare-marker hypotheses",
) -> str:
    from ..cancer_type_policy import reportable_rare_marker_hypotheses

    current_code = str(analysis.get("cancer_type") or "").strip()
    hypotheses = [
        finding
        for finding in reportable_rare_marker_hypotheses(analysis)
        if str(finding.get("cancer_type") or "").strip() != current_code
    ]
    if not hypotheses:
        return ""
    lines = [heading, ""]
    lines.append(
        "These are RNA-marker testing prompts. A primary marker can add a rare "
        "cancer to the hypothesis set, but support co-markers, expected absences, "
        "expression-reference context, and pathology/fusion/IHC evidence determine whether it "
        "should constrain the report scope.\n"
    )
    lines.append(
        "| Candidate | Primary marker | Supporting co-markers | Missing/low expected co-markers | Expected absent genes seen absent | Confirmatory step | Caveat |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for finding in hypotheses[:10]:
        marker = str(finding.get("surrogate") or "marker")
        tpm = finding.get("surrogate_tpm")
        marker_cell = (
            f"{marker} {tpm:g} TPM" if isinstance(tpm, (int, float)) else marker
        )
        lines.append(
            f"| {finding.get('cancer_type') or 'rare cancer'} | {marker_cell} | "
            f"{', '.join(finding.get('support_genes') or []) or '—'} | "
            f"{', '.join(finding.get('missing_support_genes') or []) or '—'} | "
            f"{', '.join(finding.get('absent_genes_confirmed') or []) or '—'} | "
            f"{finding.get('confirmatory_tests') or 'orthogonal testing'} | "
            f"{finding.get('caveat') or 'Hypothesis only'} |"
        )
    lines.append("")
    return "\n".join(lines)


def _variant_effect_markdown(
    analysis,
    *,
    heading: str = "## Variant-expression hypotheses",
) -> str:
    hypotheses = analysis.get("variant_expression_hypotheses") or []
    supplied_records = analysis.get("variant_records") or []
    from ..variants import variant_record_genes

    records = [record for record in supplied_records if variant_record_genes(record)]
    if (
        not hypotheses
        and not supplied_records
        and not analysis.get("variant_inputs_supplied")
    ):
        return ""
    lines = [heading, ""]
    if records:
        lines.append(
            "Supplied variant calls are carried forward as orthogonal driver or "
            "eligibility evidence. They are not inferred from RNA and should still "
            "be verified against the source molecular report.\n"
        )
        lines.append("| Gene | Supplied variant | Type | Source |")
        lines.append("|---|---|---|---|")
        for record in records[:12]:
            if not hasattr(record, "get"):
                continue
            source = str(record.get("source_path") or "inline/user input")
            lines.append(
                f"| {record.get('gene') or '—'} | {record.get('variant') or '—'} | "
                f"{record.get('variant_type') or '—'} | {source} |"
            )
        if len(records) > 12:
            lines.append(f"| ... | {len(records) - 12} additional supplied calls | ... | ... |")
        lines.append("")
    elif supplied_records or analysis.get("variant_inputs_supplied"):
        lines.append(
            "Variant input was supplied, but no usable positive variant call was "
            "available. Review the source result before using therapies that require "
            "variant evidence.\n"
        )
    if not hypotheses:
        return "\n".join(lines)
    lines.append(
        "Curated mutation/CNV expression-effect rules are interpreted as uncertain "
        "biology hypotheses. They use estimated tumor attribution and RNA-model context TPM "
        "when available, and bulk TPM otherwise; they should prompt confirmatory "
        "DNA/RNA testing rather than replace it.\n"
    )
    lines.append(
        "| Compatible biology | Variant class to test | Expression source | Supporting high/low genes | Suggested assay | Caveat |"
    )
    lines.append("|---|---|---|---|---|---|")
    for finding in hypotheses[:10]:
        high = ", ".join(finding.get("observed_up_genes") or [])
        low = ", ".join(finding.get("observed_low_genes") or [])
        support = "; ".join(part for part in [f"high {high}" if high else "", f"low {low}" if low else ""] if part) or "—"
        lines.append(
            f"| {finding.get('label') or '—'} | {finding.get('variant_class') or '—'} | "
            f"{_report_expression_source_label(finding.get('expression_source'))} | {support} | "
            f"{finding.get('suggested_assay') or '—'} | {finding.get('caveat') or '—'} |"
        )
    return "\n".join(lines)


def _cancer_type_decision_trace_markdown(analysis):
    evidence = analysis.get("cancer_type_evidence") or {}
    graph = evidence.get("staged_evidence_graph") or {}
    channels = graph.get("channels") or []
    if not channels:
        return ""
    selected = evidence.get("selected") or {}
    graph_selected = graph.get("selected") or {}
    veto = analysis.get("cancer_type_evidence_vetoed") or {}
    lines = ["## Cancer-type decision evidence trace\n"]
    if veto:
        kept = veto.get("kept_call") or analysis.get("inferred_cancer_type") or ""
        vetoed = veto.get("vetoed_call") or (
            graph.get("vetoed_selected") or {}
        ).get("code")
        lines.append(
            f"Evidence selection vetoed: **{_cancer_label(vetoed)}** was not "
            f"used as the report label; report scope reverted to "
            f"**{_cancer_label(kept)}**. Rows below preserve the selected, "
            "vetoed, blocked, and context-only signals used by the cancer-type "
            "decision process.\n"
        )
    elif selected:
        selected_code = selected.get("cancer_type") or selected.get("code") or ""
        selected_by = selected.get("selected_by") or "primary_expression_context"
        if not selected.get("can_select_report_label", True):
            lines.append(
                f"Fallback RNA context: **{_cancer_label(selected_code)}** via "
                f"`{selected_by}`. This row did not independently select the "
                "report label; rows below include selectable, blocked, and "
                "context-only signals used by the cancer-type decision process.\n"
            )
        else:
            lines.append(
                f"Selected report label: **{_cancer_label(selected_code)}**. "
                f"Selection driver: `{selected_by}`. Rows below include selected, blocked, and "
                "context-only signals used by the cancer-type decision process.\n"
            )
    elif graph_selected:
        selected = graph_selected
        selected_code = selected.get("code") or ""
        selected_by = selected.get("selected_by") or "primary_expression_context"
        if not selected.get("selects_report_label"):
            lines.append(
                f"Fallback RNA context: **{_cancer_label(selected_code)}** via "
                f"`{selected_by}`. This row did not independently select the "
                "report label; rows below include selectable, blocked, and "
                "context-only signals used by the cancer-type decision process.\n"
            )
        else:
            lines.append(
                f"Selected report label: **{_cancer_label(selected_code)}**. "
                f"Selection driver: `{selected_by}`. Rows below include selected, blocked, and "
                "context-only signals used by the cancer-type decision process.\n"
            )
    lines.append("| Stage | Candidate | Channel | Role | Status | Support | Details |")
    lines.append("|---|---|---|---|---|---:|---|")
    ordered = sorted(
        channels,
        key=lambda row: (
            str(row.get("stage") or ""),
            str(row.get("candidate_code") or row.get("code") or ""),
            str(row.get("channel") or ""),
            str(row.get("role") or ""),
        ),
    )
    # A channel detail carries free-text rationale that can contain a literal
    # `|` (splits the row into a stray column) or a newline (breaks the table).
    # Escape it via the shared public reporting helper before interpolation.
    from ..reporting import md_table_cell

    for row in ordered[:80]:
        support = row.get("support")
        support_text = (
            f"{float(support):.3f}" if isinstance(support, (int, float)) else ""
        )
        candidate = row.get("candidate_code") or row.get("code") or ""
        detail = md_table_cell(_decision_channel_detail_summary(row.get("details") or {}))
        lines.append(
            f"| {row.get('stage') or ''} | {_cancer_label(candidate)} | "
            f"`{row.get('channel') or ''}` | {row.get('role') or ''} | "
            f"{row.get('status') or ''} | {support_text} | {detail or '—'} |"
        )
    if len(ordered) > 80:
        lines.append(
            f"\nAdditional low-priority/context rows omitted from this table: {len(ordered) - 80}."
        )
    return "\n".join(lines)


def _build_evidence_report(
    analysis,
    report_view,
    ranges_df,
    decomp_results,
    cancer_code,
    sample_id,
    target_report_md,
    report_content=None,
):
    from ..provenance import build_provenance_md

    from ..report_language import report_literal

    display_title = report_content.identity.get("title") if report_content else sample_id
    header_id = f": {report_literal(display_title)}" if display_title else ""
    provenance_md = build_provenance_md(
        analysis,
        ranges_df,
        decomp_results,
        cancer_code=cancer_code,
        sample_id=sample_id,
        report_view=report_view,
    )
    provenance_body = _demote_markdown_headings(
        _strip_markdown_wrapper(provenance_md),
        levels=1,
    )
    target_body = _demote_markdown_headings(
        _strip_markdown_wrapper(target_report_md),
        levels=1,
    )

    lines = [f"# Evidence{header_id}\n"]
    if report_content:
        lines.extend(block["text"] + "\n" for block in report_content.specimen_blocks)
    lines.append(
        "This appendix keeps the stepwise and table-heavy support behind the "
        "distilled reports. Use it to audit how the call was assembled, inspect "
        "uncertainty, or review the full target evidence tables."
    )
    lines.append("")
    lines.append("## Stepwise attribution chain\n")
    lines.append(provenance_body)
    lines.append("")
    rna_qc_body = rna_quant_qc_markdown(
        analysis.get("rna_quant_qc"),
        heading="## RNA quantification QC",
    )
    if rna_qc_body:
        lines.append(rna_qc_body)
        lines.append("")
    rescue_line = expression_qc_rescue_summary_line(
        analysis.get("expression_qc_rescue")
    )
    if rescue_line:
        lines.append("## Expression-table QC rescue\n")
        lines.append(rescue_line)
        top_removed = (
            analysis.get("expression_qc_rescue", {}).get("top_removed_genes") or []
        )
        if top_removed:
            lines.append("")
            lines.append("| Feature | Raw TPM | Raw share | QC class |")
            lines.append("|---|---:|---:|---|")
            for row in top_removed[:10]:
                # A few-thousand-TPM technical feature can be ~0.1-0.4% of raw
                # mass, which "{:.0%}" rounds to a misleading "0%" next to a
                # large Raw TPM. Render "<1%" for a nonzero sub-0.5% share,
                # mirroring the QC-summary idiom (#85 minor).
                share_val = float(row.get("share") or 0.0)
                share_label = "<1%" if 0.0 < share_val < 0.005 else f"{share_val:.0%}"
                lines.append(
                    f"| {row.get('gene') or '—'} | {float(row.get('tpm') or 0.0):.1f} | "
                    f"{share_label} | {row.get('qc_class') or '—'} |"
                )
        lines.append("")
    fusion_body = _fusion_evidence_markdown(analysis)
    if fusion_body:
        lines.append(fusion_body)
        lines.append("")
    rare_marker_body = _rare_marker_hypotheses_markdown(analysis)
    if rare_marker_body:
        lines.append(rare_marker_body)
        lines.append("")
    variant_body = _variant_effect_markdown(analysis)
    if variant_body:
        lines.append(variant_body)
        lines.append("")
    decision_trace_body = _cancer_type_decision_trace_markdown(analysis)
    if decision_trace_body:
        lines.append(decision_trace_body)
        lines.append("")
    lines.append("## Full target evidence\n")
    lines.append(target_body)
    return "\n".join(lines)
