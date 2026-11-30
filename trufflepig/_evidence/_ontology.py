"""Coercion, registry lookup, and lineage/orthogonal-axis ontology helpers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

from ._facade import evidence_attr
from ._constants import _LOGGER


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    if result != result:
        return float(default)
    return result


def _learned_hierarchy_support(details: Mapping[str, Any]) -> float:
    """Return the strongest candidate-wide learned hierarchy support.

    Older learned-expression rows store the flat classifier's hierarchy context
    as ``learned_expression_hierarchical_context_support``. The candidate-wide
    hierarchy pass stores the same decision signal under the shorter
    ``learned_expression_hierarchy_support`` key. Fused arbitration should see
    either source without caring which stage attached it.
    """

    return max(
        _safe_float(details.get("learned_expression_hierarchical_context_support")),
        _safe_float(details.get("learned_expression_hierarchy_support")),
    )


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def _safe_bool(value: object, default: bool = False) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if not text or text == "nan":
        return bool(default)
    return text in {"1", "true", "yes", "y"}


def _broad_lineage_for_code(code: str) -> str:
    code = _clean(code)
    if not code:
        return ""
    try:
        from ..cancer_type_ontology import broad_lineage
    except ImportError:
        return ""
    try:
        return _clean(broad_lineage(code))
    except Exception:  # noqa: BLE001
        return ""


def _split_semicolon(value: object) -> list[str]:
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _selection_method_label(selected_by: str) -> str:
    # One distinct display label per selector — debugging from the JSON
    # output should not require cross-referencing ``evidence_sources`` to
    # tell which of ``local_expression_reference`` vs ``fine_reference``
    # actually fired (both previously rendered as ``exact_expression_reference``).
    return {
        "primary_expression_match": "primary_expression_match",
        "pan_cancer_signature_ranker": "pan_cancer_signature_ranker",
        "fused_evidence": "fused_evidence",
        "tumor_label_refinement": "tumor_label_refinement",
        "coarse_composition_reference": "coarse_composition_reference",
        "local_expression_reference": "local_expression_reference",
        "fine_reference": "fine_reference",
        "broad_rna_subtype": "pan_cancer_signature_subtype",
        "pan_cancer_signature_subtype": "pan_cancer_signature_subtype",
        "learned_expression_classifier": "learned_expression_classifier",
        "entity_evidence_consensus": "entity_evidence_consensus",
        "contrast_discriminator": "contrast_discriminator",
        "rare_marker": "rna_marker_with_expression_context",
        "direct_fusion": "direct_fusion",
    }.get(selected_by, selected_by)


def _registry_family_for_code(code: str) -> str:
    row = evidence_attr("_registry_by_code", _registry_by_code)().get(_clean(code), {})
    family = _clean(row.get("family")).lower()
    if family:
        return family
    return _broad_lineage_for_code(code).lower()


def _decision_stage_for_selector(selected_by: str) -> str:
    # Selector stages are part of the staged_evidence_graph output contract.
    # Add new selectors here when they first call consider_for_report_label.
    if selected_by in {
        "direct_fusion",
        "fused_evidence",
        "fine_reference",
        "local_expression_reference",
        "lineage_panel",
        "broad_rna_subtype",
        "pan_cancer_signature_subtype",
        "learned_expression_classifier",
        "entity_evidence_consensus",
        "rare_marker",
        "contrast_discriminator",
    }:
        return "exact_subtype"
    if selected_by in {
        "coarse_composition_reference",
        "pan_cancer_signature_ranker",
        "primary_expression_match",
        "tumor_label_refinement",
    }:
        return "coarse_type"
    return "unselected"


def _primary_tissue_for_code(code: str) -> str:
    try:
        from ..tumor_purity import CANCER_TO_TISSUE
    except ImportError:
        return ""
    return str(CANCER_TO_TISSUE.get(_clean(code)) or "").strip()


def _primary_tissue_key_for_code(code: str) -> str:
    tissue = _primary_tissue_for_code(code)
    return _clean(tissue).lower().replace(" ", "_")


def _row_bool(row: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key not in row:
        return bool(default)
    value = row.get(key)
    if isinstance(value, bool):
        return value
    return _safe_bool(value, default=default)


def _is_molecular_status_expression_source(value: object) -> bool:
    cleaned = _clean(value)
    registry_row = evidence_attr("_registry_by_code", _registry_by_code)().get(cleaned, {})
    if (
        _clean(registry_row.get("ontology_kind")).lower()
        == "molecular_status_subtype"
    ):
        return True
    text = cleaned.lower()
    if not text:
        return False
    normalized = text.replace(";", "/").replace(",", "/").replace("_", "/")
    tokens = {token.strip() for token in normalized.split("/") if token.strip()}
    status_terms = {
        "mut",
        "mutation",
        "hpv",
        "pam50",
        "msi",
        "cyto",
        "cytogenetic",
        "cytogenetics",
        "apl",
    }
    return bool((tokens & status_terms) or any(token.startswith("eln") for token in tokens))


def _registry_row_for_code(code: str) -> dict[str, Any]:
    return dict(evidence_attr("_registry_by_code", _registry_by_code)().get(_clean(code), {}))


def _registry_parent_chain(code: str) -> tuple[str, ...]:
    registry = evidence_attr("_registry_by_code", _registry_by_code)()
    current = _clean(code)
    seen: set[str] = set()
    out: list[str] = []
    while current and current not in seen:
        seen.add(current)
        parent = _clean(registry.get(current, {}).get("parent_code"))
        if not parent:
            break
        out.append(parent)
        current = parent
    return tuple(out)


def _code_has_registry_ancestor(code: str, ancestor: str) -> bool:
    code_text = _clean(code)
    ancestor_text = _clean(ancestor)
    return bool(
        code_text
        and ancestor_text
        and (
            code_text == ancestor_text
            or ancestor_text in _registry_parent_chain(code_text)
        )
    )


def _lineage_token(value: Any) -> str:
    text = _clean(value).lower().replace("-", "_").replace(" ", "_")
    return {
        "epithelial": "epithelial",
        "carcinoma": "epithelial",
        "sarcoma": "mesenchymal",
        "mesenchymal": "mesenchymal",
        "hematolymphoid": "hematolymphoid",
        "heme": "hematolymphoid",
        "melanoma": "melanocytic",
        "melanocytic": "melanocytic",
        "neuroendocrine": "neuroendocrine",
        "neural": "neural",
        "cns": "neural",
        "embryonal": "embryonal",
        "germ": "germ",
        "germ_cell": "germ",
    }.get(text, text)


def _code_lineage_token(code: str) -> str:
    return _lineage_token(_broad_lineage_for_code(code))


def _code_suffix_for_parent(code: str, parent_code: str = "") -> str:
    code_text = _clean(code)
    parent_text = _clean(parent_code)
    if parent_text and code_text.startswith(parent_text + "_"):
        return code_text[len(parent_text) + 1 :]
    if "_" in code_text:
        return code_text.rsplit("_", 1)[-1]
    return ""


def _humanize_status_token(token: str) -> str:
    token = _clean(token)
    if not token:
        return ""
    acronyms = {
        "MSI": "MSI-H / dMMR",
        "MSS": "MSS / MMR-proficient",
        "POLE": "POLE-ultramutated",
        "CNH": "copy-number-high / p53-abnormal",
        "CNL": "copy-number-low / NSMP",
        "HPVpos": "HPV-positive",
        "HPVneg": "HPV-negative",
        "HER2": "HER2-enriched",
        "LumA": "luminal A",
        "LumB": "luminal B",
        "MYCNamp": "MYCN-amplified",
        "MYCNnonamp": "MYCN-non-amplified",
        "ELNfav": "ELN favorable",
        "ELNint": "ELN intermediate",
        "ELNadv": "ELN adverse",
    }
    if token in acronyms:
        return acronyms[token]
    return token.replace("_", " ").replace("-", " ").strip()


def _orthogonal_axes_for_code(
    code: str,
    *,
    support: float = 0.0,
    status: str = "informative",
    evidence_source: str = "registry",
    selects_report_label: bool = False,
) -> list[dict[str, Any]]:
    """Return molecular/status axes encoded by a registry child code.

    Registry parent/ancestor links describe the diagnosis lineage. Some children
    instead encode an orthogonal state (MSI/MSS, POLE, HPV, PAM50, mutation,
    fusion, cytogenetic/risk group). Those states should annotate the lineage
    call rather than force every cancer to model its own bespoke subtype tree.
    """
    code_text = _clean(code)
    row = _registry_row_for_code(code_text)
    if not code_text or not row:
        return []

    parent_code = _clean(row.get("parent_code"))
    suffix = _code_suffix_for_parent(code_text, parent_code)
    suffix_upper = suffix.upper()
    expression_source = _clean(row.get("expression_source"))
    source_cohort = _clean(row.get("source_cohort"))
    ontology_kind = _clean(row.get("ontology_kind")).lower()
    name = _clean(row.get("name"))
    notes = _clean(row.get("notes"))
    viral_agent = _clean(row.get("viral_agent"))
    viral_etiology = _clean(row.get("viral_etiology")).lower()
    fusion_driver = _clean(row.get("fusion_driver"))
    text = " ".join(
        part.lower()
        for part in (
            code_text,
            suffix,
            expression_source,
            source_cohort,
            name,
            notes,
            viral_agent,
            fusion_driver,
        )
        if part
    )

    axes: list[dict[str, Any]] = []

    def add_axis(
        axis: str,
        state: str,
        *,
        system: str = "",
        state_code: str = "",
        confidence: str = "registry",
    ) -> None:
        state_text = _clean(state) or _humanize_status_token(suffix)
        if not axis or not state_text:
            return
        key = (axis, state_text)
        if any((row["axis"], row["state"]) == key for row in axes):
            return
        axis_row: dict[str, Any] = {
            "axis": axis,
            "state": state_text,
            "code": code_text,
            "base_code": parent_code or code_text,
            "parent_code": parent_code,
            "ancestors": list(_registry_parent_chain(code_text)),
            "evidence_source": evidence_source,
            "status": status,
            "selects_report_label": bool(selects_report_label),
            "confidence": confidence,
        }
        if state_code:
            axis_row["state_code"] = state_code
        if system:
            axis_row["system"] = system
        if support > 0:
            axis_row["support"] = round(float(support), 4)
        axes.append(axis_row)

    mmr_state_by_suffix = {
        "MSI": "MSI-H / dMMR",
        "MSIH": "MSI-H / dMMR",
        "DMMR": "MSI-H / dMMR",
        "MMRD": "MSI-H / dMMR",
        "MSS": "MSS / MMR-proficient",
        "PMMR": "MSS / MMR-proficient",
        "MMRP": "MSS / MMR-proficient",
    }
    if suffix_upper in mmr_state_by_suffix:
        state = mmr_state_by_suffix[suffix_upper]
        add_axis("mismatch_repair", state, system="MSI/MMR", state_code=suffix_upper)
    if suffix_upper == "POLE":
        add_axis("polymerase_epsilon", "POLE-ultramutated", system="TCGA molecular class")
    if suffix_upper in {"CNH", "CNL"}:
        add_axis(
            "copy_number_p53",
            _humanize_status_token(suffix) or "copy-number state",
            system="TCGA molecular class",
            state_code=suffix_upper,
        )
    if suffix_upper.startswith("HPV"):
        state = (
            "HPV-negative"
            if suffix_upper.endswith("NEG") or "hpv-negative" in text
            else "HPV-positive"
        )
        add_axis("viral_status", state, system="viral etiology", state_code=suffix)
    elif viral_agent.upper() == "HPV" and viral_etiology == "defining":
        add_axis("viral_status", "HPV-positive", system="viral etiology")
    elif viral_agent and (
        viral_etiology == "defining" or parent_code and viral_etiology == "subtype"
    ):
        add_axis("viral_status", viral_agent, system="viral etiology")
    if (
        "pam50" in expression_source.lower()
        or (
            code_text.startswith("BRCA_")
            and suffix in {"Basal", "HER2", "LumA", "LumB", "Normal"}
        )
    ):
        add_axis(
            "expression_subtype",
            _humanize_status_token(suffix),
            system="PAM50",
            state_code=suffix,
        )
    if "/mut" in expression_source.lower() or "mutation" in expression_source.lower():
        add_axis(
            "driver_mutation",
            _humanize_status_token(suffix),
            system=expression_source or "mutation-defined cohort",
            state_code=suffix,
        )
    if suffix_upper.startswith("ELN") or suffix_upper == "APL":
        add_axis(
            "hematologic_risk_status",
            _humanize_status_token(suffix),
            system="hematologic molecular/risk group",
            state_code=suffix,
        )
    if "MYCN" in suffix_upper:
        add_axis(
            "amplification_status",
            _humanize_status_token(suffix),
            system="copy-number/amplification",
            state_code=suffix,
        )
    if suffix_upper in {"ASCL1", "NEUROD1", "POU2F3", "YAP1"}:
        add_axis(
            "transcriptional_state",
            suffix,
            system="transcription-factor dominance",
            state_code=suffix,
        )
    if (
        not axes
        and parent_code
        and (
            ontology_kind == "molecular_status_subtype"
            or _is_molecular_status_expression_source(expression_source)
            or _is_molecular_status_expression_source(source_cohort)
            or _is_molecular_status_expression_source(code_text)
        )
    ):
        add_axis(
            "molecular_status",
            _humanize_status_token(suffix),
            system=expression_source or source_cohort or "registry status child",
            state_code=suffix,
            confidence="inferred_from_registry_source",
        )

    return axes


def _lineage_path_for_code(code: str) -> list[dict[str, Any]]:
    code_text = _clean(code)
    row = _registry_row_for_code(code_text)
    if not code_text or not row:
        return []
    axes = _orthogonal_axes_for_code(code_text)
    base_code = (
        _clean(row.get("parent_code"))
        if axes and _clean(row.get("parent_code"))
        else code_text
    )
    base_row = _registry_row_for_code(base_code) or row
    ancestors = list(_registry_parent_chain(base_code))
    path: list[dict[str, Any]] = []
    family = _clean(base_row.get("family") or row.get("family"))
    if family:
        path.append({"stage": "family", "family": family})
    for idx, ancestor in enumerate(reversed(ancestors)):
        path.append(
            {
                "stage": "coarse_type" if idx == 0 else "intermediate_type",
                "code": ancestor,
            }
        )
    if base_code:
        stage = "exact_subtype" if ancestors else "coarse_type"
        if not path or path[-1].get("code") != base_code:
            path.append({"stage": stage, "code": base_code})
    return path


@lru_cache(maxsize=1)
def _rare_rules_by_id() -> dict[str, dict[str, Any]]:
    try:
        from ..rare_inference import rare_cancer_rna_surrogate_rules_df
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "rare_cancer_rna_surrogate_rules_df is unavailable; rare-marker "
            "evidence will be empty",
            exc_info=True,
        )
        return {}
    try:
        df = rare_cancer_rna_surrogate_rules_df().fillna("")
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "rare_cancer_rna_surrogate_rules_df failed to load; rare-marker "
            "evidence will be empty",
            exc_info=True,
        )
        return {}
    return {
        _clean(row.get("rule_id")): dict(row)
        for _, row in df.iterrows()
        if _clean(row.get("rule_id"))
    }


@lru_cache(maxsize=1)
def _registry_by_code() -> dict[str, dict[str, Any]]:
    try:
        from trufflepig.cancer_ontology import cancer_type_registry
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "pirlygenes.gene_sets_cancer.cancer_type_registry is unavailable; "
            "registry lookups will be empty",
            exc_info=True,
        )
        return {}
    try:
        df = cancer_type_registry().fillna("")
    except (FileNotFoundError, KeyError, ValueError):
        evidence_attr("_LOGGER", _LOGGER).warning(
            "cancer_type_registry failed to load; registry lookups will be empty",
            exc_info=True,
        )
        return {}
    return {
        _clean(row.get("code")): dict(row)
        for _, row in df.iterrows()
        if _clean(row.get("code"))
    }


def _same_registry_branch(left: str, right: str) -> bool:
    """Whether two codes have an ancestor/descendant relationship."""

    left_code = _clean(left)
    right_code = _clean(right)
    return bool(
        left_code
        and right_code
        and (
            left_code == right_code
            or _code_has_registry_ancestor(left_code, right_code)
            or _code_has_registry_ancestor(right_code, left_code)
        )
    )


def _lowest_common_registry_ancestor(left: str, right: str) -> str:
    """Deepest shared registry parent, excluding the two input leaves."""

    left_code = _clean(left)
    right_code = _clean(right)
    if not left_code or not right_code or left_code == right_code:
        return ""
    right_path = {right_code, *_registry_parent_chain(right_code)}
    for code in (left_code, *_registry_parent_chain(left_code)):
        if code in right_path and code not in {left_code, right_code}:
            row = _registry_row_for_code(code)
            if _safe_bool(row.get("is_classification_target"), default=True):
                return code
    return ""


def _same_lineage_subtype_pair(left: str, right: str) -> bool:
    """Return true for sibling/same-lineage labels that need marker support to swap."""

    left = str(left or "").strip()
    right = str(right or "").strip()
    if not left or not right or left == right:
        return False
    try:
        from ..tumor_type_ontology import is_sarcoma_code, tumor_type_ontology_entry

        if is_sarcoma_code(left) and is_sarcoma_code(right):
            return True
        left_entry = tumor_type_ontology_entry(left)
        right_entry = tumor_type_ontology_entry(right)
    except Exception:  # noqa: BLE001
        return False
    if left_entry is None or right_entry is None:
        return False
    if left_entry.parent_code and left_entry.parent_code == right_entry.parent_code:
        return True
    if left in right_entry.ancestors or right in left_entry.ancestors:
        return True
    return False


def _primary_context_root_for_code(code: str) -> str:
    """Return the diagnosis root used to compare primary-context hypotheses."""

    code_text = _clean(code)
    if not code_text:
        return ""
    chain = _registry_parent_chain(code_text)
    return chain[-1] if chain else code_text
