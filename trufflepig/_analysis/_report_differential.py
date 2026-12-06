"""Call summaries, vote tables, retained differentials, and integrated bullets."""

from typing import Any

from ..analyze import (
    cancer_type_context_from_analysis,
    cancer_type_tree_relationship,
)
from ..decomposition import CancerTypeDecision
from ..rna_biomarker_proxies import rna_biomarker_proxy_summary_lines
from ..format import render_tpm
from ..reporting import (
    component_display_label,
    select_mismatch_repair_channel_for_report,
    target_reliability_status,
)

from ._display import (
    _cancer_label,
    _candidate_label_options,
    _channel_display_label,
    _channel_role_label,
    _report_expression_source_label,
    _score_text,
    _selected_report_scope_basis_label,
    _selected_report_scope_label,
    _strip_terminal_punctuation,
)
from ._decomposition_purity import (
    _decomposition_met_site_is_supported,
    _hypothesis_display_label,
    _hypothesis_label,
    _template_primary_compatible,
    _template_site_display,
)


def _summarize_sample_call(analysis, decomp_results, sample_mode):
    fit_quality = analysis.get("fit_quality", {})
    label_options = _candidate_label_options(analysis)
    best = decomp_results[0] if decomp_results else None
    hypothesis_options = []
    if decomp_results:
        hypothesis_options.append(decomp_results[0])
        if len(decomp_results) >= 2:
            second = decomp_results[1]
            score_ratio = (
                float(decomp_results[0].score / second.score)
                if second.score not in (0, None)
                else None
            )
            if fit_quality.get("label") in {"weak", "ambiguous"} or (
                score_ratio is not None and score_ratio < 1.2
            ):
                hypothesis_options.append(second)

    site_indeterminate = False
    context_indeterminate = False
    reported_context = None
    reported_site = None
    site_note = None
    site_primary_compatible = False

    if best is not None:
        if sample_mode == "pure":
            reported_context = "pure"
        elif sample_mode == "heme":
            reported_context = "heme"
        elif best.template == "solid_primary":
            reported_context = "primary"
        elif best.template.startswith("met_"):
            reported_context = "met"
        site_primary_compatible = _template_primary_compatible(
            best.template,
            analysis=analysis,
            cancer_code=analysis.get("cancer_type"),
        )

        if fit_quality.get("label") == "weak" and best.template.startswith("met_"):
            site_indeterminate = True
            context_indeterminate = True
            site_note = "Weak subtype fit prevents a reliable site-context call."
        elif best.template.startswith("met_"):
            if not _decomposition_met_site_is_supported(best, analysis=analysis):
                site_indeterminate = True
                context_indeterminate = True
                site_evidence = getattr(best, "site_evidence", None)
                if (
                    isinstance(site_evidence, dict)
                    and site_evidence.get("status") == "fit_only"
                ):
                    site_note = (
                        "Template fit is useful for decomposition, but metastatic-site "
                        "evidence is not strong enough to call a specific host site."
                    )
                else:
                    site_note = "Background evidence is not strong enough to support a specific background/site model."

        if not site_indeterminate:
            reported_site = _template_site_display(
                best.template,
                analysis=analysis,
                cancer_code=analysis.get("cancer_type"),
            )
            if site_primary_compatible and best.template.startswith("met_"):
                reported_context = "primary"
                site_note = (
                    "This background/site match is compatible with the cancer's native primary tissue, "
                    "so it is not treated as evidence of metastasis."
                )

    label_display = (
        " or ".join(label_options) if label_options else analysis.get("cancer_type")
    )
    hypothesis_display = [
        _hypothesis_display_label(
            row,
            primary_code=analysis.get("cancer_type"),
            analysis=analysis,
        )
        for row in hypothesis_options[:2]
    ]
    return {
        "label_options": label_options,
        "label_display": label_display,
        "reported_context": None if context_indeterminate else reported_context,
        "reported_site": reported_site,
        "site_indeterminate": site_indeterminate,
        "site_note": site_note,
        "site_primary_compatible": site_primary_compatible,
        "hypothesis_display": hypothesis_display,
    }


def _next_best_support_gap(candidate_trace):
    """Return (next_best_code, support_ratio) — ratio of top support_fraction_of_top
    over the second candidate's support_fraction_of_top, or None when unavailable.
    """
    if not candidate_trace or len(candidate_trace) < 2:
        return None, None
    top = candidate_trace[0]
    runner = candidate_trace[1]
    top_n = float(top.get("support_fraction_of_top", 0.0) or 0.0)
    runner_n = float(runner.get("support_fraction_of_top", 0.0) or 0.0)
    if runner_n <= 0:
        return runner.get("code"), None
    return runner.get("code"), top_n / runner_n


def _cancer_type_context_line(cancer_type_context):
    report = cancer_type_context.label_for("report")
    reference = cancer_type_context.label_for("reference")
    expression = cancer_type_context.label_for("expression")
    if not report:
        return ""
    if cancer_type_context.report_code == "UNRESOLVED":
        return (
            "- **Cancer label roles**: tumor identity is unresolved. "
            f"{reference} supplies an exploratory RNA reference only; shared muscle "
            "or stromal expression cannot establish malignancy or sarcoma identity."
        )
    source_kind = str(
        getattr(cancer_type_context, "best_expression_source_kind", "") or ""
    )
    if source_kind == "deconvolved_tumor_reference":
        same_reference_label = "direct deconvolved tumor expression reference"
    elif source_kind == "observed_bulk_reference":
        same_reference_label = "direct observed expression reference"
    else:
        same_reference_label = "broad expression reference"
    if not cancer_type_context.uses_distinct_reference:
        line = (
            f"- **Cancer label roles**: diagnosis/report node is {report}; the "
            f"same node supplies the {same_reference_label}."
        )
        if cancer_type_context.excluded_sibling_codes:
            excluded = ", ".join(
                _cancer_label(code)
                for code in cancer_type_context.excluded_sibling_codes
            )
            line += (
                f" Competing sibling context {excluded} is not used anywhere "
                "downstream in this report."
            )
        else:
            line += " No different active subtype node is carried downstream."
        return line
    if cancer_type_context.reference_relationship == "ancestor":
        line = (
            f"- **Cancer label roles**: diagnosis/report node is {report}; "
            f"{reference} is the ancestor analysis context only and is not an "
            "alternative diagnosis"
        )
    else:
        line = (
            f"- **Cancer label roles**: diagnosis/report node is {report}; "
            f"{reference} is an independent fallback analysis context. It "
            "remains an audited competing RNA hypothesis but does not set the "
            "diagnosis/report node"
        )
    if expression and expression != reference:
        expression_relation = cancer_type_context.expression_relationship
        expression_role = {
            "same": "the diagnosis-matched expression reference",
            "ancestor": "an ancestor expression fallback",
            "descendant": "a descendant expression reference only",
            "independent": "an independent expression fallback",
        }.get(expression_relation, "the expression reference")
        line += (
            f"; {expression} is {expression_role}"
        )
    elif expression:
        line += f"; expression-context stages use that same {expression} node"
    if cancer_type_context.excluded_sibling_codes:
        excluded = ", ".join(
            _cancer_label(code)
            for code in cancer_type_context.excluded_sibling_codes
        )
        line += f"; competing sibling {excluded} is explicitly excluded"
    elif cancer_type_context.reference_relationship == "ancestor":
        line += f"; interpretation remains on the {report} branch"
    line += "."
    return line


def _candidate_trace_rank_and_row(candidate_trace, code):
    target = str(code or "").strip()
    if not target:
        return None, None
    for rank, row in enumerate(candidate_trace or [], start=1):
        if str(row.get("code") or "").strip() == target:
            return rank, row
    return None, None


def _report_label_code(analysis, call_summary=None):
    call_summary = call_summary or {}
    labels = call_summary.get("label_options") or []
    if labels:
        return str(labels[0] or "").strip()
    selected = (analysis.get("cancer_type_evidence") or {}).get("selected") or {}
    if isinstance(selected, dict):
        code = str(selected.get("cancer_type") or selected.get("code") or "").strip()
        if code:
            return code
    scope = _selected_report_scope_label(analysis)
    if scope:
        return scope
    return str(analysis.get("cancer_type") or "").strip()


def _cancer_type_vote_summary_markdown(analysis, call_summary=None, *, max_rows=8):
    evidence = analysis.get("cancer_type_evidence") or {}
    selected = evidence.get("selected") if isinstance(evidence, dict) else {}
    if not isinstance(selected, dict):
        selected = {}
    selected_code = _report_label_code(analysis, call_summary)
    if not selected_code:
        return ""

    selected_by = str(selected.get("selected_by") or "").strip()
    basis_label = _selected_report_scope_basis_label(analysis)
    lines = ["### Cancer-Type Evidence Votes\n"]
    if selected_by:
        lines.append(
            f"- **Selection driver**: {basis_label} (`{selected_by}`). This is "
            "provenance for the strongest selecting path, not the complete evidence model."
        )
    else:
        lines.append(
            "- **Selection driver**: no single selecting channel was recorded; "
            "the table below summarizes available support for the active report label."
        )

    candidate_trace = analysis.get("candidate_trace") or []
    rank, trace_row = _candidate_trace_rank_and_row(candidate_trace, selected_code)
    if trace_row:
        rank_clause = f"rank {rank}" if rank else "rank unavailable"
        lines.append(
            f"- **Pan-cancer ranker position for report label**: {rank_clause}; "
            f"normalized support {_score_text(trace_row.get('support_fraction_of_top'))}, "
            f"signature {_score_text(trace_row.get('signature_score'))}, "
            f"lineage concordance {_score_text(trace_row.get('lineage_concordance'))}."
        )

    rows_by_key = {}
    for row in selected.get("evidence_channels") or []:
        if not isinstance(row, dict):
            continue
        role = str(row.get("role") or "").strip()
        channel = str(row.get("channel") or "").strip()
        if not channel:
            continue
        channel_code = str(row.get("code") or row.get("candidate_code") or "").strip()
        if role.startswith("hierarchical_") and channel_code != selected_code:
            continue
        try:
            support_value = float(row.get("support"))
        except (TypeError, ValueError):
            continue
        if support_value <= 0:
            continue
        key = (channel, role)
        previous = rows_by_key.get(key)
        if previous is None or support_value > float(previous.get("support") or 0.0):
            rows_by_key[key] = row

    rows = sorted(
        rows_by_key.values(),
        key=lambda row: (
            not bool(row.get("selects_report_label")),
            -float(row.get("support") or 0.0),
            str(row.get("channel") or ""),
            str(row.get("role") or ""),
        ),
    )
    if rows:
        from ..reporting import md_table_cell

        lines.append("")
        lines.append("| Signal | Role for active label | Status | Score | Details |")
        lines.append("|---|---|---|---:|---|")
        for row in rows[:max_rows]:
            status = str(row.get("status") or "").replace("_", " ")
            if row.get("selects_report_label"):
                status = "selected report-label vote"
            # Escape the same way the decision-trace table does: a free-text
            # channel rationale can carry `|`/newlines that would break the row.
            details = md_table_cell(_decision_channel_detail_summary(row.get("details") or {}))
            lines.append(
                f"| {_channel_display_label(row.get('channel'))} | "
                f"{_channel_role_label(row.get('role'))} | "
                f"{status or 'supporting/context'} | "
                f"{_score_text(row.get('support'))} | {details or '—'} |"
            )
    lines.append("")
    lines.append(
        "Retained alternatives are isolated in the differential section below; "
        "subsequent interpretation uses the active report label unless explicitly noted."
    )
    return "\n".join(lines)


def _format_candidate_trace_alternatives(candidate_trace, selected_code, *, limit=3):
    selected_code = str(selected_code or "").strip()
    if not candidate_trace:
        return ""
    ranked = sorted(
        candidate_trace,
        key=lambda row: (
            float(row.get("support_fraction_of_top") or 0.0),
            float(row.get("support_geomean") or 0.0),
        ),
        reverse=True,
    )
    top_support = float(ranked[0].get("support_fraction_of_top") or 0.0)
    chunks = []
    for rank, row in enumerate(ranked, start=1):
        code = str(row.get("code") or "").strip()
        if not code or code == selected_code:
            continue
        norm = row.get("support_fraction_of_top")
        if isinstance(norm, (int, float)) and float(norm) < 0.75 and len(chunks) >= 1:
            continue
        ratio_clause = ""
        if isinstance(norm, (int, float)) and top_support > 0:
            ratio_clause = f", {float(norm) / top_support:.2f}x top support"
        signature = row.get("signature_score")
        signature_clause = (
            f", signature {float(signature):.2f}"
            if isinstance(signature, (int, float))
            else ""
        )
        chunks.append(
            f"{_cancer_label(code)} (rank {rank}{ratio_clause}{signature_clause})"
        )
        if len(chunks) >= limit:
            break
    return "; ".join(chunks)


def _format_decomposition_alternatives(decomp_results, selected_code, *, limit=3):
    if not decomp_results:
        return ""
    selected_code = str(selected_code or "").strip()
    best = decomp_results[0]
    chunks = []
    for row in decomp_results[1 : limit + 1]:
        same_hypothesis = (
            str(getattr(row, "cancer_type", "") or "").strip()
            == str(getattr(best, "cancer_type", "") or "").strip()
            and str(getattr(row, "template", "") or "").strip()
            == str(getattr(best, "template", "") or "").strip()
        )
        if same_hypothesis:
            continue
        label = _hypothesis_display_label(
            row,
            primary_code=selected_code,
            analysis={"cancer_type": selected_code},
        )
        score = getattr(row, "score", None)
        score_clause = (
            f", fit score {float(score):.3f}" if isinstance(score, (int, float)) else ""
        )
        chunks.append(
            f"{_hypothesis_label(label, primary_code=selected_code)}{score_clause}"
        )
        if len(chunks) >= limit:
            break
    return "; ".join(chunks)


def _retained_cancer_type_differential_markdown(
    analysis,
    call_summary=None,
    decomp_results=None,
):
    if analysis.get("cancer_type_abstention"):
        return ""
    call_summary = call_summary or {}
    decomp_results = decomp_results or []
    selected_code = _report_label_code(analysis, call_summary)
    if not selected_code:
        return ""

    label_options = [
        str(label or "").strip()
        for label in (call_summary.get("label_options") or [])
        if str(label or "").strip()
    ]
    from ..cancer_type_policy import requires_independent_sarcoma_identity, sarcoma_identity_is_supplied

    def reportable(code):
        return not requires_independent_sarcoma_identity(code) or sarcoma_identity_is_supplied(analysis, code)

    retained_labels = [label for label in label_options[1:] if label != selected_code and reportable(label)]
    candidate_trace = analysis.get("candidate_trace") or []
    candidate_trace = [row for row in candidate_trace if reportable(row.get("code"))]
    candidate_alts = _format_candidate_trace_alternatives(
        candidate_trace,
        selected_code,
    )
    decomp_alts = _format_decomposition_alternatives(
        decomp_results,
        selected_code,
    )
    from ..cancer_type_policy import reportable_rare_marker_hypotheses

    rare_marker_hypotheses = [
        finding
        for finding in reportable_rare_marker_hypotheses(analysis)
        if str(finding.get("cancer_type") or "").strip() != selected_code
    ]
    if not (retained_labels or candidate_alts or decomp_alts or rare_marker_hypotheses):
        return ""

    lines = ["### Cancer-Type Differential / Retained Alternatives\n"]
    lines.append(
        f"The active report label is **{_cancer_label(selected_code)}**. "
        "The entries below are retained for audit and differential diagnosis; "
        "they do not control downstream expression references, decomposition, "
        "biomarker panels, or therapy curation unless a later section explicitly "
        "promotes them."
    )
    if retained_labels:
        lines.append(
            "- **Retained report-label differential**: "
            + "; ".join(_cancer_label(label) for label in retained_labels)
            + "."
        )
    if candidate_alts:
        rank, selected_row = _candidate_trace_rank_and_row(
            candidate_trace,
            selected_code,
        )
        selected_clause = ""
        if selected_row and rank:
            selected_clause = (
                f" Active label rank {rank}, normalized support "
                f"{_score_text(selected_row.get('support_fraction_of_top'))}."
            )
        lines.append(
            f"- **Pan-cancer ranker differential**: {candidate_alts}."
            + selected_clause
        )
    if decomp_alts:
        best_label = (
            _hypothesis_display_label(
                decomp_results[0],
                primary_code=selected_code,
                analysis=analysis,
            )
            if decomp_results
            else _cancer_label(selected_code)
        )
        lines.append(
            "- **Decomposition differential**: selected report-compatible fit is "
            f"{_hypothesis_label(best_label, primary_code=selected_code, analysis=analysis)}; "
            f"retained raw/nearby fits include {decomp_alts}."
        )
    if rare_marker_hypotheses:
        chunks = []
        for finding in rare_marker_hypotheses[:3]:
            label = _cancer_label(str(finding.get("cancer_type") or "rare cancer"))
            surrogate = str(finding.get("surrogate") or "marker").strip()
            tpm = finding.get("surrogate_tpm")
            tpm_clause = f" {tpm:g} TPM" if isinstance(tpm, (int, float)) else ""
            chunks.append(f"{label} ({surrogate}{tpm_clause})")
        lines.append(
            "- **Rare-marker differential prompts**: "
            + "; ".join(chunks)
            + "."
        )
    return "\n".join(lines)


def _tumor_type_sanity_markdown(analysis, *, max_rows: int = 6) -> str:
    abstention = analysis.get("cancer_type_abstention") or {}
    if abstention:
        return "### Tumor identity remains unresolved\n\n" + str(abstention["reason"]) + "\n"
    sanity = analysis.get("tumor_type_sanity") or {}
    if not sanity:
        return ""
    code = str(sanity.get("code") or "").strip()
    name = str(sanity.get("name") or "").strip()
    family = str(sanity.get("family") or "").strip()
    parent = str(sanity.get("parent_code") or "").strip()
    expression_ref = sanity.get("expression_reference") or {}
    high_rows = sanity.get("expected_high") or []
    high_detected = sanity.get("expected_high_detected") or []
    low_rows = sanity.get("expected_low") or []
    low_present = sanity.get("expected_low_present") or []
    high_floor = float(sanity.get("high_tpm_floor") or 0.0)
    low_ceiling = float(sanity.get("low_tpm_ceiling") or 0.0)

    status_label = {
        "consistent": "consistent",
        "partial": "partial",
        "weak": "weak",
        "mixed": "mixed lineage/background signal",
        "not_evaluable": "not evaluable",
    }.get(str(sanity.get("status") or ""), str(sanity.get("status") or ""))

    label = _cancer_label(code) if code else "selected cancer type"
    placement_bits = [label]
    if parent:
        placement_bits.append(f"parent {parent}")
    if family:
        placement_bits.append(f"family {family}")

    lines = ["### Tumor-Type Marker Sanity Check\n"]
    lines.append(f"- **Ontology placement**: {'; '.join(placement_bits)}.")
    ref_code = str(expression_ref.get("code") or "").strip()
    ref_source = str(expression_ref.get("source") or "").strip()
    ref_kind = str(expression_ref.get("kind") or "").strip().replace("_", " ")
    ref_direct = bool(expression_ref.get("direct"))
    ref_reason = str(expression_ref.get("reason") or "").strip()
    if ref_code:
        reason = f"; fallback reason: {ref_reason}" if ref_reason else ""
        direct_word = "direct" if ref_direct else "compatible fallback"
        source_clause = f" from {ref_source}" if ref_source else ""
        lines.append(
            f"- **Expression reference**: {ref_code}{source_clause} "
            f"({direct_word}; {ref_kind or 'expression reference'}{reason})."
        )
    if name and code and name.lower() != code.lower():
        lines.append(f"- **Report label name**: {name}.")
    lines.append(
        f"- **Marker summary**: {len(high_detected)}/{len(high_rows)} expected high "
        f"markers are at least {high_floor:g} TPM; {len(low_present)}/{len(low_rows)} "
        f"expected low markers are above {low_ceiling:g} TPM. Status: {status_label}."
    )
    selected_scope = (analysis.get("cancer_type_evidence") or {}).get("selected") or {}
    selected_by = str(selected_scope.get("selected_by") or "").strip()
    if (
        selected_by == "coarse_composition_reference"
        and str(sanity.get("status") or "") in {"weak", "partial"}
    ):
        rho = selected_scope.get("coarse_reference_rho")
        hits = selected_scope.get("coarse_reference_type_specific_hit_count")
        evidence_bits = []
        if isinstance(rho, (int, float)):
            evidence_bits.append(f"top cancer-reference rho {float(rho):.2f}")
        if isinstance(hits, int) and hits > 0:
            evidence_bits.append(f"{hits} type-specific tumor-up hits")
        if selected_scope.get("coarse_reference_tissue_tiebreak_applied"):
            tissue = str(selected_scope.get("coarse_reference_primary_tissue") or "").strip()
            tissue_score = selected_scope.get("coarse_reference_primary_tissue_score")
            if tissue and isinstance(tissue_score, (int, float)):
                tissue_label = tissue.replace("_", " ")
                evidence_bits.append(
                    f"{tissue_label} external healthy-tissue reference tie-break "
                    f"rho {float(tissue_score):.2f}"
                )
        evidence_clause = "; ".join(evidence_bits)
        if evidence_clause:
            evidence_clause = f" ({evidence_clause})"
        lines.append(
            "- **Interpretation**: this curated marker panel is a sanity check, "
            "not the selecting evidence. The report label came from independent "
            f"composition/reference evidence{evidence_clause}, so low conventional "
            "lineage markers should be read as subtype/differentiation caveat."
        )

    if high_rows:
        lines.append("")
        lines.append("| Expected high marker | TPM | Source |")
        lines.append("|---|---:|---|")
        for row in high_rows[:max_rows]:
            gene = str(row.get("gene") or "").strip()
            source = str(row.get("source") or "").strip()
            inherited = str(row.get("inherited_from") or "").strip()
            if inherited:
                source = f"{source}; inherited from {inherited}"
            lines.append(
                f"| {gene} | {render_tpm(row.get('tpm'))} | {source or 'marker panel'} |"
            )
    if low_present:
        lines.append("")
        lines.append(
            "Expected-low genes are not treated as diagnostic by themselves; high values "
            "can reflect immune, stromal, or mixed-lineage background that should be checked."
        )
        lines.append("")
        lines.append("| Expected low marker above threshold | TPM | Source |")
        lines.append("|---|---:|---|")
        for row in low_present[:max_rows]:
            gene = str(row.get("gene") or "").strip()
            source = str(row.get("source") or "").strip()
            lines.append(
                f"| {gene} | {render_tpm(row.get('tpm'))} | {source or 'contrast panel'} |"
            )
    return "\n".join(lines)


def _format_tissue_driver_genes(driver_rows, *, top_n=5):
    drivers = list(driver_rows or [])[:top_n]
    if not drivers:
        return "—"
    parts = []
    for row in drivers:
        gene = str(row.get("gene") or "").strip()
        if not gene:
            continue
        try:
            tpm = float(row.get("sample_tpm") or 0.0)
        except Exception:
            tpm = 0.0
        tpm_text = f"{tpm:.0f}" if tpm >= 10 else f"{tpm:.1f}"
        parts.append(f"{gene} ({tpm_text} TPM)")
    return ", ".join(parts) if parts else "—"


def _target_reliability_series(df, *, category=None):
    import pandas as pd

    if df is None:
        return pd.Series(dtype=object)
    if len(df) == 0:
        return pd.Series(dtype=object, index=df.index)
    from ..common import ranges_records

    return pd.Series(
        [target_reliability_status(row, category=category) for row in ranges_records(df)],
        index=df.index,
    )


def _composition_highlights(decomp_result, *, top_n=3):
    if decomp_result is None:
        return []
    fractions = dict(getattr(decomp_result, "fractions", {}) or {})
    non_tumor = sorted(
        (
            (comp, float(frac))
            for comp, frac in fractions.items()
            if comp != "tumor" and float(frac) >= 0.03
        ),
        key=lambda kv: -kv[1],
    )
    highlights = []
    for comp, frac in non_tumor[:top_n]:
        label = component_display_label(comp, include_model_role=True)
        highlights.append(f"{label} {frac:.0%}")
    return highlights


def _same_lineage_purity_limit(cancer_code, decomp_results, purity_result=None):
    """Identify bulk-RNA purity fits dominated by a shared tumor/normal lineage.

    Osteosarcoma is the first explicit case: osteoblastic tumor cells and benign
    fibroblast/bone stromal references share collagen and osteogenic programs.
    A large fitted reference weight therefore cannot be interpreted as a clean
    malignant-versus-benign cell split from one bulk sample.
    """
    if str(cancer_code or "") != "SARC_OS" or not decomp_results:
        return None
    purity_result = purity_result or {}
    reference_code = str(purity_result.get("reference_cancer_type") or "")
    if reference_code and reference_code != "SARC":
        return None
    best = decomp_results[0]
    fractions = dict(getattr(best, "fractions", {}) or {})
    components = {
        "fibroblast": float(fractions.get("fibroblast", 0.0) or 0.0),
        "bone_lineage_stroma": float(
            fractions.get("bone_lineage_stroma", 0.0) or 0.0
        ),
    }
    # Backward compatibility for stored results made with the old duplicate
    # osteoblast/marrow columns.
    components["bone_lineage_stroma"] += float(
        fractions.get("osteoblast", 0.0) or 0.0
    ) + float(fractions.get("marrow_stroma", 0.0) or 0.0)
    material = {name: value for name, value in components.items() if value >= 0.10}
    shared_fraction = sum(material.values())
    if shared_fraction < 0.30:
        return None
    result = {
        "kind": "osteosarcoma_mesenchymal_lineage_overlap",
        "shared_reference_fraction": shared_fraction,
        "components": material,
        "basis": (
            "osteosarcoma and benign mesenchymal/bone references share collagen "
            "and osteogenic RNA programs"
        ),
    }
    operating = float(purity_result.get("overall_estimate") or fractions.get("tumor", 0.0))
    model_lower = float(purity_result.get("overall_lower") or operating)
    model_upper = float(purity_result.get("overall_upper") or operating)
    result["scenario_lower"] = max(0.0, min(model_lower, operating))
    result["scenario_upper"] = min(1.0, max(model_upper, operating) + shared_fraction)
    result["scenario_estimates"] = [
        {"label": "selected subtraction", "fraction": round(operating, 4), "reallocated": 0.0},
        {"label": "half shared lineage assigned to tumor", "fraction": round(min(1.0, operating + shared_fraction / 2), 4), "reallocated": 0.5},
        {"label": "all shared lineage assigned to tumor", "fraction": round(min(1.0, operating + shared_fraction), 4), "reallocated": 1.0},
    ]
    return result


def _same_lineage_target_rank_rows(symbols, row_lookup):
    """Rank curated target RNA source under each shared-lineage allocation.

    These are source-signal ranks among the supplied targets, not treatment
    recommendations. Clinical eligibility and maturity retain their own order.
    """
    rows: list[dict[str, Any]] = []
    for symbol in sorted(set(symbols)):
        evidence = row_lookup.get(symbol)
        values = evidence.get("same_lineage_scenario_tpm") if evidence is not None else None
        if not isinstance(values, list) or len(values) != 3:
            continue
        rows.append({
            "symbol": symbol,
            "tpm": tuple(float(value) for value in values),
            "status": str(evidence.get("same_lineage_scenario_status") or ""),
        })
    for scenario in range(3):
        ranked = sorted(rows, key=lambda row: (-row["tpm"][scenario], row["symbol"]))
        for rank, row in enumerate(ranked, 1):
            row.setdefault("ranks", [0, 0, 0])[scenario] = rank
    return sorted(rows, key=lambda row: row["ranks"][0])


def _integrated_evidence_bullets(analysis, decomp_results=None):
    candidate_trace = analysis.get("candidate_trace", [])
    fit_quality = analysis.get("fit_quality", {})
    cancer_code = analysis.get("cancer_type")
    cancer_type_context = cancer_type_context_from_analysis(analysis)
    reference_cancer_code = cancer_type_context.code_for("reference") or cancer_code
    purity = analysis.get("purity") or {}
    sample_context = analysis.get("sample_context")
    hvt = analysis.get("healthy_vs_tumor")
    call_summary = analysis.get("call_summary") or _summarize_sample_call(
        analysis,
        decomp_results or [],
        sample_mode=analysis.get("sample_mode", "auto"),
    )
    best_decomp = decomp_results[0] if decomp_results else None
    bullets = []
    inferred_site = analysis.get("inferred_site_context") or {}
    if inferred_site:
        tissue = str(inferred_site.get("tissue") or inferred_site.get("site") or "")
        primary = str(inferred_site.get("primary_tissue") or "")
        primary_clause = (
            f", above the expected primary-tissue program {primary.replace('_', ' ')} "
            f"({float(inferred_site.get('primary_tissue_score') or 0.0):.2f})"
            if primary
            else ""
        )
        bullets.append(
            "- **RNA background context**: the external reference comparison "
            f"most closely matched {tissue.replace('_', ' ')} "
            f"({float(inferred_site.get('score') or 0.0):.2f}){primary_clause}. "
            f"The RNA model uses a {str(inferred_site.get('site') or '').replace('_', ' ')} "
            "background for decomposition and target attribution; this does not "
            "establish the biopsy site or a metastatic site."
        )
    call_rescue = analysis.get("cancer_call_rescue") or {}
    if call_rescue:
        rescue_kind = str(call_rescue.get("kind") or "")
        label = (
            "QC/call pitfall"
            if rescue_kind == "low_purity_prad_stromal_context"
            else "Cancer-call rescue"
        )
        marker_clause = ""
        if rescue_kind == "low_purity_prad_stromal_context":
            markers = call_rescue.get("prostate_marker_tpm") or {}
            if markers:
                top_markers = sorted(
                    markers.items(),
                    key=lambda item: (-float(item[1]), item[0]),
                )[:5]
                marker_clause = "; prostate markers " + ", ".join(
                    f"{gene} {value:g} TPM" for gene, value in top_markers
                )
        bullets.append(
            f"- **{label}**: "
            + str(call_rescue.get("message") or "").rstrip(".")
            + marker_clause
            + ". "
            + str(call_rescue.get("interpretation") or "")
        )

    mmr_channels = [
        channel
        for channel in (
            ((analysis.get("cancer_type_evidence") or {}).get("staged_evidence_graph") or {}).get(
                "channels"
            )
            or []
        )
        if isinstance(channel, dict)
        and channel.get("role") == "hierarchical_mismatch_repair_vote"
    ]
    selected_mmr = select_mismatch_repair_channel_for_report(
        mmr_channels,
        cancer_code,
    )
    if selected_mmr:
        from ..brief import mismatch_repair_summary_line
        mmr_line = mismatch_repair_summary_line(analysis)
        if mmr_line:
            bullets.append(f"- {mmr_line}")

    for proxy_line in rna_biomarker_proxy_summary_lines(analysis):
        bullets.append(f"- {proxy_line}")

    if candidate_trace:
        best = candidate_trace[0]
        best_code = str(best.get("code") or "").strip()
        runner = candidate_trace[1] if len(candidate_trace) > 1 else None
        decomposition_decision = CancerTypeDecision.from_analysis(
            analysis,
            cancer_code,
        )
        decomposition_selected_scope = decomposition_decision.is_selection_basis
        identity_abstention = analysis.get("cancer_type_abstention") or {}
        ranker_detail_applicable = not decomposition_selected_scope and not identity_abstention
        distinct_reference_used = cancer_type_context.uses_distinct_reference
        supplied_discordant = (
            analysis.get("cancer_type_source") == "user-specified"
            and best_code != str(cancer_code).strip()
        )
        evidence_selected_discordant = (
            analysis.get("cancer_type_source") == "auto-detected"
            and best_code != str(cancer_code).strip()
            and _selected_report_scope_label(analysis) == str(cancer_code or "").strip()
        )
        if identity_abstention:
            sentence = "- **Cancer identity**: unresolved. " + str(identity_abstention["reason"]).rstrip(".")
        elif evidence_selected_discordant and decomposition_selected_scope:
            bulk_pattern = (
                "a sarcoma-like pattern"
                if best_code.startswith("SARC")
                else f"a {_cancer_label(best_code)}-like pattern"
            )
            sentence = (
                "- **RNA signal attribution**: the bulk pan-cancer "
                f"signature ranker initially showed {bulk_pattern}, retained "
                "as background/differential context; the RNA background models "
                "consistently nominated the marker and ontology programs for "
                f"{_cancer_label(decomposition_decision.supported_code)} "
                "across the usable models, and the final-scope decomposition "
                "refit agreed"
            )
        elif evidence_selected_discordant:
            sentence = (
                "- **RNA classifier line**: the pan-cancer signature ranker "
                "does not independently set the report label; integrated evidence selected "
                f"{_cancer_label(cancer_code)} as the active report label"
            )
            if (
                decomposition_decision.refit_confirmed
                and decomposition_decision.relationship != "same"
            ):
                sentence += (
                    "; candidate-independent background decomposition "
                    "supported "
                )
                sentence += (
                    f"{_cancer_label(decomposition_decision.supported_code)}"
                )
                if decomposition_decision.relationship == "ancestor":
                    sentence += (
                        ", which establishes the broader branch but not the more "
                        f"specific {_cancer_label(cancer_code)} label"
                    )
                else:
                    sentence += (
                        "; that result is context rather than the selection basis "
                        f"for {_cancer_label(cancer_code)}"
                    )
        elif distinct_reference_used and best_code == str(reference_cancer_code).strip():
            sentence = (
                f"- **RNA reference line**: {_cancer_label(best['code'])} is the "
                "active fallback expression/reference context for cohort-normalized "
                f"downstream analyses; {_cancer_label(cancer_code)} remains the report label"
            )
        elif distinct_reference_used:
            sentence = (
                f"- **RNA classifier line**: {_cancer_label(best['code'])} is the "
                "leading pan-cancer signature-ranker candidate, but "
                f"{_cancer_label(reference_cancer_code)} is the active fallback "
                "expression/reference context; "
                f"{_cancer_label(cancer_code)} remains the report label"
            )
        elif supplied_discordant:
            sentence = (
                f"- **RNA classifier line**: {_cancer_label(best['code'])} is the "
                "leading pan-cancer signature-ranker candidate, but the supplied "
                f"{_cancer_label(cancer_code)} label remains the report label"
            )
        else:
            if best.get("support_override"):
                sentence = (
                    f"- **Classifier line**: {_cancer_label(best['code'])} is the "
                    "leading label after pitfall-aware rescue"
                )
            else:
                sentence = (
                    f"- **Classifier line**: {_cancer_label(best['code'])} is the leading label"
                )
        if ranker_detail_applicable and supplied_discordant and runner is not None:
            runner_norm = float(runner.get("support_fraction_of_top", 0.0) or 0.0)
            if str(runner.get("code") or "").strip() == str(cancer_code).strip():
                if runner_norm > 0:
                    sentence += (
                        f"; supplied label is RNA rank 2 "
                        f"({_cancer_label(best['code'])}:{_cancer_label(cancer_code)} "
                        f"support ratio {1.0 / runner_norm:.1f}x)"
                    )
                else:
                    sentence += "; supplied label is the next RNA candidate"
            elif runner_norm > 0:
                sentence += (
                    f", with {_cancer_label(runner['code'])} next by "
                    f"{1.0 / runner_norm:.1f}x normalized support"
                )
            else:
                sentence += f", with {_cancer_label(runner['code'])} the next candidate"
        elif ranker_detail_applicable and runner is not None:
            runner_norm = float(runner.get("support_fraction_of_top", 0.0) or 0.0)
            runner_code = str(runner.get("code") or "").strip()
            if (
                evidence_selected_discordant
                and runner_code == str(cancer_code or "").strip()
            ):
                if runner_norm > 0:
                    sentence += (
                        f"; active report label is RNA rank 2 "
                        f"({runner_norm:.2f}x of top ranker support)"
                    )
                else:
                    sentence += "; selected report label is the next RNA candidate"
            elif runner_norm > 0:
                sentence += (
                    f", ahead of {_cancer_label(runner['code'])} "
                    f"by {1.0 / runner_norm:.1f}x on normalized support"
                )
            else:
                sentence += f", with {_cancer_label(runner['code'])} the next candidate"
        if ranker_detail_applicable and best.get("signature_score") is not None:
            sentence += f"; signature {best['signature_score']:.2f}"
        if ranker_detail_applicable and best.get("lineage_concordance") is not None:
            sentence += f", lineage concordance {best['lineage_concordance']:.2f}"
        sentence += "."
        bullets.append(sentence)

        same_lineage_limit = analysis.get(
            "same_lineage_purity_limit"
        ) or _same_lineage_purity_limit(cancer_code, decomp_results or [])
        if same_lineage_limit:
            shared_fraction = float(
                same_lineage_limit.get("shared_reference_fraction", 0.0) or 0.0
            )
            component_names = set(
                (same_lineage_limit.get("components") or {}).keys()
            )
            if "fibroblast" in component_names:
                reference_phrase = "fibroblast/mesenchymal reference"
            else:
                reference_phrase = "bone and marrow stroma proxy"
            bullets.append(
                "- **Mesenchymal-lineage attribution limit**: the external "
                f"{reference_phrase} accounts for {shared_fraction:.0%} of the "
                "selected RNA fit. Osteosarcoma cells can express the same collagen, "
                "osteoid, and osteoblast programs, so bulk RNA cannot cleanly divide "
                "this shared signal into benign stroma/bone versus tumor. Treat the "
                "reported tumor fraction as an operating estimate and prioritize "
                "targets that remain material across the same-lineage stress-test range "
                f"{same_lineage_limit['scenario_lower']:.0%}–"
                f"{same_lineage_limit['scenario_upper']:.0%}. This is an assumption "
                "range, not a confidence interval or a separate normal sample."
            )

    if hvt is not None and getattr(hvt, "top_tcga_cohorts", None):
        coarse = str(hvt.top_tcga_cohorts[0][0]).removesuffix("_TPM")
        coarse_label = _cancer_label(coarse)
        distinct_reference_used = cancer_type_context.uses_distinct_reference
        if distinct_reference_used and coarse == reference_cancer_code:
            basis_label = _selected_report_scope_basis_label(analysis)
            bullets.append(
                f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}` and its top "
                f"cancer-reference match, {coarse_label}, agrees with the broad "
                f"reference context; {_cancer_label(cancer_code)} remains the "
                f"report label from {basis_label}."
            )
        elif coarse == cancer_code:
            bullets.append(
                f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}` and its top cancer-reference match, "
                f"{coarse_label}, agrees with the working call."
            )
        elif coarse in call_summary.get("label_options", []):
            bullets.append(
                f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}` and keeps {coarse_label} alive "
                "as one of the same competing labels carried downstream."
            )
        else:
            rare_inference = analysis.get("rare_report_scope_inference") or {}
            fusion_inference = analysis.get("fusion_report_scope_inference") or {}
            if rare_inference:
                bullets.append(
                    f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}`, and its top cancer-reference match "
                    f"is {coarse_label}; the {_cancer_label(cancer_code)} label is an RNA-surrogate "
                    "rare-cancer hypothesis, so expression references are context rather than diagnosis."
                )
            elif fusion_inference:
                bullets.append(
                    f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}`, and its top cancer-reference match "
                    f"is {coarse_label}; the {_cancer_label(cancer_code)} label is fusion-supported, "
                    "so expression references are context rather than diagnosis."
                )
            elif distinct_reference_used:
                bullets.append(
                    f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}`, and its top cancer-reference match "
                    f"is {coarse_label}; this is broad expression context only. "
                    f"Keep {_cancer_label(cancer_code)} as the report label unless "
                    "orthogonal clinical/pathology evidence changes it."
                )
            else:
                bullets.append(
                    f"- **Coarse prior**: tissue composition screen is `{hvt.cancer_hint}`, but its top cancer-reference match "
                    f"is {coarse_label}; the final {_cancer_label(cancer_code)} call depends on the "
                    "later classifier/decomposition evidence rather than the coarse screen alone."
                )

    if best_decomp is not None:
        comp_bits = _composition_highlights(best_decomp)
        decomp_relationship = cancer_type_tree_relationship(
            cancer_code,
            best_decomp.cancer_type,
        )
        sentence = (
            f"- **Decomposition line**: best fit is "
            f"{_hypothesis_display_label(best_decomp, primary_code=cancer_code, analysis=analysis)}"
        )
        if decomp_relationship == "same":
            sentence += ", consistent with the active report label"
        elif decomp_relationship == "descendant":
            sentence += (
                f"; {_cancer_label(best_decomp.cancer_type)} is a descendant "
                f"background model within the {_cancer_label(cancer_code)} branch "
                "and does not refine the report label"
            )
        elif decomp_relationship == "ancestor":
            sentence += (
                f"; {_cancer_label(best_decomp.cancer_type)} is the broader "
                f"ancestor context for the {_cancer_label(cancer_code)} report label"
            )
        elif (
            cancer_type_context.uses_distinct_reference
            and best_decomp.cancer_type == reference_cancer_code
        ):
            sentence += (
                ", consistent with the broad reference context rather than a "
                "separate refined subtype call"
            )
        else:
            sentence += (
                f", diverging from the report-label {_cancer_label(cancer_code)} call"
            )
        if call_summary.get("site_primary_compatible"):
            sentence += "; this host context is compatible with the tumor's native primary tissue and is not specific for metastasis"
        if comp_bits:
            sentence += (
                "; dominant fitted external reference components are "
                + ", ".join(comp_bits)
            )
        if getattr(best_decomp, "warnings", None):
            warning = next(
                (
                    str(item)
                    for item in best_decomp.warnings
                    if "raw best fit" not in str(item).lower()
                ),
                "",
            )
            if warning:
                sentence += f"; key warning: {_strip_terminal_punctuation(warning)}"
            elif any(
                "raw best fit" in str(item).lower()
                for item in best_decomp.warnings
            ):
                sentence += (
                    "; retained raw decomposition alternatives are summarized "
                    "in the cancer-type differential"
                )
        sentence += "."
        bullets.append(sentence)

    panel_attribution = (
        (analysis.get("lineage_panel_evidence") or {}).get(
            "decomposition_attribution"
        )
        or {}
    )
    evaluated_markers = int(panel_attribution.get("evaluated_marker_count") or 0)
    tumor_markers = int(panel_attribution.get("tumor_dominant_count") or 0)
    if evaluated_markers:
        panel_name = str(panel_attribution.get("panel") or "lineage panel")
        status = str(panel_attribution.get("status") or "")
        if status == "tumor_residual":
            interpretation = (
                "the identity program remains after subtracting estimated "
                "stromal, immune, and tissue reference signals"
            )
        elif status == "background_attributed":
            interpretation = (
                "the apparent identity program is attributable to estimated "
                "external stromal, immune, and tissue reference components rather than "
                "the estimated tumor residual"
            )
        else:
            interpretation = (
                "the identity program is split between the estimated tumor "
                "residual and external stromal, immune, and tissue "
                "reference components"
            )
        bullets.append(
            f"- **Lineage signal attribution**: {panel_name} has "
            f"{tumor_markers}/{evaluated_markers} positive markers primarily "
            f"assigned to tumor; {interpretation}. This is decomposition "
            "corroboration, not an additional classifier vote."
        )

    active_biology = []
    for finding in (analysis.get("pathway_activity_inferences") or [])[:3]:
        label = str(finding.get("label") or finding.get("axis") or "Pathway").strip()
        fold = finding.get("up_geomean_fold")
        score_name = str(finding.get("score_name") or "RNA score").strip()
        support = ", ".join(finding.get("support_genes") or [])
        source_labels = [
            str(source.get("label") or "").strip()
            for source in (finding.get("candidate_sources") or [])[:3]
            if str(source.get("label") or "").strip()
        ]
        unresolved = ", ".join(finding.get("unresolved_sources") or [])
        parts = []
        if isinstance(fold, (int, float)):
            parts.append(f"{score_name} {fold:.2f}x context")
        if support:
            parts.append(f"support genes {support}")
        if source_labels:
            parts.append("candidate sources " + "; ".join(source_labels))
        elif unresolved:
            parts.append("possible sources to test: " + unresolved)
        active_biology.append(f"{label}: active ({'; '.join(parts)})")
    for finding in (analysis.get("fusion_expression_effects") or [])[:3]:
        status = str(finding.get("status") or "")
        if status not in {"active", "partial", "not_evident"}:
            continue
        genes = ", ".join(finding.get("observed_genes") or [])
        if not genes:
            genes = "expected downstream markers not clearly active"
        source = _report_expression_source_label(finding.get("expression_source"))
        active_biology.append(
            f"{finding.get('label')}: {status} downstream program ({genes}; {source})"
        )
    from ..cancer_type_policy import reportable_fusion_expression_hypotheses

    for finding in reportable_fusion_expression_hypotheses(analysis)[:2]:
        genes = ", ".join(finding.get("observed_genes") or [])
        source = _report_expression_source_label(finding.get("expression_source"))
        active_biology.append(
            f"{finding.get('label')}: RNA-only fusion-effect testing prompt "
            f"({genes}; {source})"
        )
    for finding in (analysis.get("variant_expression_hypotheses") or [])[:3]:
        high = ", ".join(finding.get("observed_up_genes") or [])
        low = ", ".join(finding.get("observed_low_genes") or [])
        support = "; ".join(
            part
            for part in [
                f"high {high}" if high else "",
                f"low {low}" if low else "",
            ]
            if part
        )
        source = _report_expression_source_label(finding.get("expression_source"))
        active_biology.append(
            f"{finding.get('label')}: compatible with {finding.get('variant_class')} "
            f"({support}; {source})"
        )
    if active_biology:
        bullets.append(
            "- **Active biology / variant-effect checks**: "
            + "; ".join(dict.fromkeys(active_biology))
            + ". These widen the hypothesis set and should be confirmed with orthogonal assays."
        )

    uncertainty = []
    fit_label = fit_quality.get("label")
    fit_message = _strip_terminal_punctuation(fit_quality.get("message"))
    if fit_label in {"weak", "ambiguous"} and fit_message:
        uncertainty.append(fit_message)
    try:
        overall_raw = purity.get("overall_estimate")
        lower_raw = purity.get("overall_lower")
        upper_raw = purity.get("overall_upper")
        if overall_raw is not None and lower_raw is not None and upper_raw is not None:
            overall = float(overall_raw)
            lower = float(lower_raw)
            upper = float(upper_raw)
            if overall < 0.20:
                uncertainty.append("low purity amplifies residual host/background signal")
            if upper - lower >= 0.25:
                uncertainty.append(f"purity remains broad at {lower:.0%}-{upper:.0%}")
    except (TypeError, ValueError):
        pass
    integration = purity.get("components", {}).get("integration", {})
    if integration.get("signature_deprioritized"):
        uncertainty.append(
            "tumor-specific signature evidence was downweighted relative to lineage/background evidence"
        )
    if sample_context is not None and getattr(sample_context, "is_degraded", False):
        uncertainty.append(
            "RNA degradation lowers confidence for long-transcript negatives"
        )
    if call_summary.get("site_indeterminate"):
        note = _strip_terminal_punctuation(
            call_summary.get("site_note")
            or "site/template assignment remains indeterminate"
        )
        if note:
            uncertainty.append(note)
    if (
        best_decomp is not None
        and getattr(best_decomp, "matched_normal_fraction", 0.0) >= 0.15
    ):
        uncertainty.append(
            f"benign parent-tissue admixture is large ({best_decomp.matched_normal_fraction:.0%})"
        )
    if uncertainty:
        bullets.append(
            "- **Main uncertainties**: " + "; ".join(dict.fromkeys(uncertainty)) + "."
        )

    return bullets


def _decision_channel_detail_summary(details):
    if not isinstance(details, dict) or not details:
        return ""
    parts = []
    mmr = details.get("mismatch_repair") or {}
    if isinstance(mmr, dict) and mmr:
        p_msi = mmr.get("msi_probability")
        if isinstance(p_msi, (int, float)):
            parts.append(f"MSI RNA probability={p_msi:.3f}")
        context = mmr.get("context_group")
        if context:
            parts.append(f"context {context}")
        members = []
        for row in mmr.get("member_probabilities") or []:
            if not isinstance(row, dict):
                continue
            probability = row.get("msi_probability")
            member = row.get("member")
            if member and isinstance(probability, (int, float)):
                members.append(f"{member} {probability:.2f}")
        if members:
            parts.append("members " + ", ".join(members[:3]))
        validation = mmr.get("validation") or {}
        if isinstance(validation, dict):
            lto = validation.get("leave_tissue_out_accuracy")
            if isinstance(lto, (int, float)):
                parts.append(f"LTO accuracy={lto:.3f}")
    if details.get("learned_stage"):
        parts.append(f"learned stage {details.get('learned_stage')}")
    if details.get("label_space"):
        parts.append(f"space {details.get('label_space')}")
    if details.get("training_split_policy"):
        parts.append(f"training {details.get('training_split_policy')}")
    if details.get("panel"):
        parts.append(f"panel {details.get('panel')}")
    if details.get("out_of_beam_rescue"):
        parts.append("out-of-beam rescue")
    for key, label in (
        ("probability", "p"),
        ("margin", "margin"),
        ("context_support", "context"),
        ("holdout_top1_accuracy", "held-out top1"),
        ("holdout_medoid_top1_accuracy", "medoid top1"),
        ("oof_top3_recovery", "top3 recovery"),
        ("rho", "rho"),
    ):
        value = details.get(key)
        if isinstance(value, (int, float)):
            parts.append(f"{label}={value:.3f}")
    top = details.get("top_predictions") or []
    if top:
        formatted = []
        for row in top[:3]:
            if not isinstance(row, dict):
                continue
            code = row.get("code") or row.get("label")
            probability = row.get("probability")
            if code and isinstance(probability, (int, float)):
                formatted.append(f"{code} {probability:.2f}")
            elif code:
                formatted.append(str(code))
        if formatted:
            parts.append("top " + ", ".join(formatted))
    rationale = details.get("rationale")
    if rationale:
        parts.append(str(rationale)[:140])
    return "; ".join(parts)
