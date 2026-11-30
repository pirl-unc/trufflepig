"""Display formatting and label helpers for reports and CLI summaries."""

from ..plot import CANCER_TYPE_NAMES
from ..decomposition import epithelial_matched_normal_component
from ..reporting import cancer_code_display_name

from ._constants import _CHANNEL_DISPLAY_LABELS
from ._io_and_qc import _ci_confidence_tier


def _sample_mode_display(sample_mode):
    labels = {
        "solid": "solid tumor bulk",
        "heme": "hematologic / lymphoid bulk",
        "pure": "pure population / cell culture",
        "auto": "auto",
    }
    return labels.get(sample_mode, sample_mode)


def _purity_metric_label(sample_mode):
    if sample_mode == "heme":
        return "malignant-lineage fraction proxy"
    if sample_mode == "pure":
        return "population purity consistency"
    return "estimated tumor fraction"


def _purity_source_display(source):
    """Return a concise user-facing name for the final purity basis."""
    labels = {
        "background_residual": "background residual",
        "method_consensus": "quantitative method consensus",
        "lineage_panel": "lineage-calibrated expression",
    }
    normalized = str(source or "").strip()
    return labels.get(normalized, normalized.replace("_", " "))


def _format_percent(value) -> str:
    try:
        if value is None:
            return ""
        return f"{float(value):.0%}"
    except (TypeError, ValueError):
        return ""


def _format_purity_interval(estimate, lower, upper) -> str:
    estimate_text = _format_percent(estimate)
    if not estimate_text:
        return "not estimated"
    lower_text = _format_percent(lower)
    upper_text = _format_percent(upper)
    if lower_text and upper_text:
        return f"{estimate_text} [{lower_text}-{upper_text}]"
    return estimate_text


def _purity_ci_phrase(estimate, lower, upper):
    """Render the purity estimate and heuristic range with an explicit low-confidence
    tag when the interval is so wide it provides almost no constraint
    (issue #79). A 19%-100% range should NOT look the same to a reader as
    a 58%-70% range.
    """
    if estimate is None or lower is None or upper is None:
        return "**not estimated**"
    tier = _ci_confidence_tier(lower, upper)
    core = (
        f"**{estimate:.0%}** (model interval {lower:.0%}–{upper:.0%})"
    )
    if tier == "degenerate":
        core += (
            " — **degenerate range**: input had no per-gene variation so "
            "uncertainty could not be estimated from the data (typical of synthetic "
            "/ cohort-median inputs)"
        )
    elif tier == "low":
        core += (
            " — **low confidence**: the range spans "
            f"{(upper - lower):.0%}, so per-gene tumor-expression estimates "
            "derived from this purity carry wide error bars"
        )
    elif tier == "moderate":
        core += " (moderate-width range)"
    return core


def _background_section_config(sample_mode):
    if sample_mode == "pure":
        return (
            "Residual Background Signatures",
            "In pure-population mode these scores are mostly a contamination check. "
            "Small residual matches do not imply a real anatomical site.\n",
        )
    if sample_mode == "heme":
        return (
            "Lineage / Background Context",
            "These scores summarize hematopoietic or tissue-related programs that remain in the sample. "
            "For heme specimens they should be read as lineage/background context rather than metastatic site calls.\n",
        )
    return (
        "Residual Tissue-like Programs",
        "These scores are normalized similarity to reference nTPM profiles. "
        "They summarize residual tissue-like programs left in the sample after normalization, "
        "which can reflect host background, ectopic lineage programs, developmental/neuronal programs, "
        "or CTA-like/testis-like signal. They are not literal composition percentages. "
        "Strong off-primary organ signal is surfaced as inferred host-site context in the decomposition section. "
        "Not every anatomic site exists as its own reference row here "
        "(for example, the panel has bone marrow but not a standalone bone/osteoblast tissue row). "
        "The `N genes` column is the size of the retained tissue-specific panel, and "
        "`Top matching genes` shows the strongest sample genes from that panel.\n",
    )


def _decomposition_section_title(sample_mode):
    if sample_mode == "pure":
        return "Pure-Population Fit"
    if sample_mode == "heme":
        return "Heme Context Decomposition"
    return "Broad Decomposition"


def _decomposition_fraction_label(sample_mode):
    if sample_mode == "pure":
        return "population purity"
    if sample_mode == "heme":
        return "malignant-lineage fraction"
    return "estimated tumor fraction"


def _target_report_mode_intro(sample_mode, cancer_code, p_lo, p_mid, p_hi):
    if p_lo is None or p_mid is None or p_hi is None:
        if sample_mode == "pure":
            return (
                "Population-expression range using purity-like consistency "
                "**not estimated**. In pure mode these values are close to direct "
                "observed cellular expression rather than a bulk tumor-vs-background "
                f"deconvolution against {cancer_code} TCGA.\n"
            )
        if sample_mode == "heme":
            return (
                "Malignant-lineage expression range using fraction proxy "
                "**not estimated**. In heme mode these values reflect "
                "malignant-lineage-enriched expression under hematopoietic "
                "background assumptions rather than a strict epithelial "
                "tumor-vs-immune subtraction.\n"
            )
        return (
            "Purity-adjusted tumor expression range using purity "
            "**not estimated** (low / estimate / high).\n"
        )
    if sample_mode == "pure":
        return (
            f"Population-expression range using purity-like consistency **{p_lo:.0%} / {p_mid:.0%} / {p_hi:.0%}** "
            f"(low / estimate / high). In pure mode these values are close to direct observed cellular expression rather "
            f"than a bulk tumor-vs-background deconvolution against {cancer_code} TCGA.\n"
        )
    if sample_mode == "heme":
        return (
            f"Malignant-lineage expression range using fraction proxy **{p_lo:.0%} / {p_mid:.0%} / {p_hi:.0%}** "
            f"(low / estimate / high). In heme mode these values reflect malignant-lineage-enriched expression under "
            f"hematopoietic background assumptions rather than a strict epithelial tumor-vs-immune subtraction.\n"
        )
    return (
        f"Purity-adjusted tumor expression range using purity **{p_lo:.0%} / {p_mid:.0%} / {p_hi:.0%}** "
        f"(low / estimate / high).\n"
    )


def _target_value_label(sample_mode):
    return "Patient context TPM (RNA model estimate)"


def _mhc1_status_text(mhc1):
    mhc1 = mhc1 or {}
    b2m = float(mhc1.get("B2M", 0) or 0)
    hla_mean = sum(float(mhc1.get(g, 0) or 0) for g in ("HLA-A", "HLA-B", "HLA-C")) / 3
    if hla_mean > 50 and b2m > 100:
        return (
            "adequate",
            f"strong antigen-presentation RNA signal (HLA mean={hla_mean:.0f}, "
            f"B2M={b2m:.0f} TPM). This can prioritize HLA typing and "
            "peptide-specific review, but does not show that a particular peptide "
            "is presented or establish treatment eligibility.",
        )
    if hla_mean > 10:
        return (
            "reduced",
            f"moderate antigen-presentation RNA signal (HLA mean={hla_mean:.0f}, "
            f"B2M={b2m:.0f} TPM). Confirm HLA type and peptide presentation before "
            "prioritizing a peptide-specific therapy.",
        )
    return (
        "low/absent",
        f"weak antigen-presentation RNA signal (HLA mean={hla_mean:.0f}, "
        f"B2M={b2m:.0f} TPM). This lowers the priority of peptide-specific "
        "follow-up but does not establish absent peptide presentation.",
    )


def _lineage_caveat_text(sample_mode, cancer_code):
    if sample_mode == "pure":
        return (
            "these are lineage-identity genes. In pure-population mode they suggest "
            "that the population still resembles the expected lineage, but they do "
            "not identify every expressing cell as malignant."
        )
    if sample_mode == "heme":
        return (
            "these are lineage-identity genes. They help separate the malignant "
            "program from unrelated hematopoietic background, but reactive cells of "
            "the same lineage can express them too, so they do not by themselves "
            "distinguish malignant from benign same-lineage cells."
        )
    if epithelial_matched_normal_component(cancer_code) is not None:
        return (
            "these are lineage-identity genes. They help confirm tissue-of-origin "
            "against unrelated stromal/immune background, but epithelial primaries can share "
            "them with admixed benign parent tissue. They do NOT by themselves "
            "distinguish tumor cells from benign cells of the same lineage."
        )
    return (
        "these are lineage-identity genes. They help confirm tissue-of-origin "
        "against unrelated host background, but benign cells of the same lineage "
        "can also express them. They do NOT by themselves distinguish malignant "
        "from benign cells when both share the same program."
    )


def _matched_normal_split_summary(ranges_df):
    if "matched_normal_tissue" not in ranges_df.columns:
        return None
    import pandas as pd

    mn_values = ranges_df["matched_normal_tissue"].dropna().astype(str)
    mn_nonempty = [v for v in mn_values.unique() if v]
    if not mn_nonempty:
        return None
    mn_tissue = mn_nonempty[0]
    mn_frac_series = ranges_df.get(
        "matched_normal_fraction", pd.Series(dtype=float)
    ).dropna()
    mn_frac = float(mn_frac_series.iloc[0]) if len(mn_frac_series) else 0.0
    if mn_frac < 0.01:
        return None
    tissue_label = mn_tissue.replace("_", " ")
    return (
        f"the RNA model estimates that a {tissue_label} healthy-tissue reference accounts for **{mn_frac:.0%}** of the sample; no separate matched normal sample was analyzed. "
        "Per-gene estimates subtract external stromal, immune, and healthy-tissue "
        "reference signals before dividing by the estimated tumor fraction."
    )


def _selected_report_scope_label(analysis):
    code = str(analysis.get("report_scope_cancer_type") or "").strip()
    if code:
        return code
    evidence = analysis.get("cancer_type_evidence") or {}
    selected = evidence.get("selected") if isinstance(evidence, dict) else {}
    if not isinstance(selected, dict):
        return ""
    code = str(selected.get("cancer_type") or "").strip()
    selected_by = str(selected.get("selected_by") or "").strip()
    if code and selected_by not in {
        "primary_expression_match",
        "pan_cancer_signature_ranker",
    }:
        return code
    return ""


def _selected_report_scope_basis_label(analysis):
    evidence = analysis.get("cancer_type_evidence") or {}
    selected = evidence.get("selected") if isinstance(evidence, dict) else {}
    selected_by = ""
    if isinstance(selected, dict):
        selected_by = str(selected.get("selected_by") or "").strip()
    if not selected_by and analysis.get("fusion_report_scope_inference"):
        selected_by = "direct_fusion"
    if not selected_by and analysis.get("rare_report_scope_inference"):
        selected_by = "rare_marker"
    if not selected_by and analysis.get("cancer_type_source") == "user-specified":
        return "the supplied cancer label"
    return {
        "direct_fusion": "direct fusion evidence",
        "rare_marker": "rare RNA-marker and expression-context evidence",
        "local_expression_reference": "exact local expression-reference evidence",
        "fine_reference": "fine-grained expression-reference evidence",
        "learned_expression_classifier": "learned full-profile expression classifier evidence",
        "broad_rna_subtype": "pan-cancer signature-ranker subtype context",
        "pan_cancer_signature_subtype": "pan-cancer signature-ranker subtype context",
        "lineage_panel": "lineage-panel evidence",
        "tumor_label_refinement": "tumor-label refinement evidence",
        "coarse_composition_reference": "coarse composition-reference evidence",
        "pan_cancer_signature_ranker": "pan-cancer signature-ranker context",
        "primary_expression_match": "legacy leading RNA expression-reference context",
    }.get(selected_by, "integrated classifier evidence")


def _selected_report_scope_caveat(analysis):
    evidence = analysis.get("cancer_type_evidence") or {}
    selected = evidence.get("selected") if isinstance(evidence, dict) else {}
    if not isinstance(selected, dict):
        return ""
    return str(selected.get("caveat") or "").strip()


def _candidate_label_options(analysis):
    candidate_trace = analysis.get("candidate_trace", [])
    fit_quality = analysis.get("fit_quality", {})
    constraints = analysis.get("analysis_constraints") or {}
    constrained_code = str(constraints.get("cancer_type") or "").strip()
    if constrained_code:
        return [constrained_code]
    if not candidate_trace:
        return []
    labels = [candidate_trace[0]["code"]]
    if len(candidate_trace) >= 2 and fit_quality.get("label") in {"weak", "ambiguous"}:
        labels.append(candidate_trace[1]["code"])
    selected_report_scope = _selected_report_scope_label(analysis)
    if selected_report_scope:
        if selected_report_scope not in labels:
            return [selected_report_scope]
        if labels and labels[0] != selected_report_scope:
            reordered = [selected_report_scope]
            reordered.extend(label for label in labels if label != selected_report_scope)
            return reordered[:2]
    return labels[:2]


def _cancer_label(code, *, include_code=True):
    code_text = str(code or "").strip()
    if not code_text:
        return "this cancer type"
    display_name = cancer_code_display_name(
        code_text,
        fallback=CANCER_TYPE_NAMES.get(code_text, code_text),
    )
    if not display_name or display_name.lower() == code_text.lower():
        return code_text
    if include_code:
        return f"{code_text} ({display_name})"
    return display_name


def _score_text(value, *, digits=3):
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "—"


def _channel_display_label(channel):
    return _CHANNEL_DISPLAY_LABELS.get(
        str(channel or "").strip(),
        str(channel or "evidence").replace("_", " ").title(),
    )


def _channel_role_label(role):
    return str(role or "").replace("_", " ")


def _strip_terminal_punctuation(text):
    if text is None:
        return ""
    return str(text).strip().rstrip(".;:! ")


def _report_expression_source_label(value):
    source = str(value or "expression").strip().lower().replace("-", "_")
    labels = {
        "tumor_inferred": "estimated tumor or context expression (RNA model)",
        "tumor_source": "estimated tumor expression (RNA model)",
        "tumor_attributed": "estimated tumor expression (RNA model)",
        "bulk": "sample bulk TPM (measured)",
        "mixed": "mixed estimated source",
        "unavailable": "unavailable",
        "expression": "expression",
    }
    return labels.get(source, source.replace("_", " "))


def _strip_markdown_wrapper(md: str) -> str:
    """Drop top-level title/comment wrappers and trailing cross-links."""
    lines = md.splitlines()
    while lines and (
        not lines[0].strip() or lines[0].startswith("# ") or lines[0].startswith("<!--")
    ):
        lines.pop(0)
    while lines and (
        not lines[-1].strip()
        or lines[-1].startswith("*See also:")
        or lines[-1].startswith("*Full detail:")
    ):
        lines.pop()
    return "\n".join(lines).strip()


def _demote_markdown_headings(md: str, levels: int = 1) -> str:
    if levels <= 0:
        return md
    prefix = "#" * levels
    out = []
    for line in md.splitlines():
        if line.startswith("#"):
            out.append(prefix + line)
        else:
            out.append(line)
    return "\n".join(out)


def _extract_markdown_section(md: str, heading: str) -> str:
    """Return one H2 section from ``md`` including its heading."""
    lines = md.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == heading:
            start = i
            break
    if start is None:
        return ""
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            end = i
            break
    return "\n".join(lines[start:end]).strip()
