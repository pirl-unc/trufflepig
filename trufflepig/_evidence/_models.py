"""Core dataclasses, fine-reference specs, and rare-cancer RNA policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ._constants import (
    _OS_AMPLICON_MARKERS,
    _OS_MATRIX_MARKERS,
    _OS_OSTEOGENIC_MARKERS,
    _SALIVARY_CODES,
    _SELECTED_BY_TIEBREAK_RANK,
)
from ._ontology import (
    _broad_lineage_for_code,
    _clean,
    _decision_stage_for_selector,
    _lineage_path_for_code,
    _orthogonal_axes_for_code,
    _registry_parent_chain,
    _selection_method_label,
)


@dataclass
class CancerTypeEvidence:
    """Accumulated evidence for one cancer type."""

    cancer_type: str
    expression_reference_cancer_type: str = ""
    reference_cancer_type: str = ""
    broad_rna_support: float = 0.0
    broad_rna_rank: int | None = None
    related_context_code: str = ""
    related_context_support: float = 0.0
    related_context_is_top: bool = False
    rna_marker_support: float = 0.0
    fine_reference_support: float = 0.0
    direct_fusion_support: float = 0.0
    family_marker_support: float = 0.0
    background_label_support: float = 0.0
    coarse_composition_support: float = 0.0
    contrast_discriminator_support: float = 0.0
    learned_expression_support: float = 0.0
    report_label_candidate: bool = False
    can_select_report_label: bool = False
    blocking_reasons: tuple[str, ...] = ()
    selected_by: str = ""
    label_status: str = "not_considered"
    label_basis: str = ""
    evidence_sources: tuple[str, ...] = ()
    basis: str = ""
    confirmatory_tests: str = ""
    caveat: str = ""
    source: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    adjudication_support: dict[str, dict[str, float]] = field(
        default_factory=dict,
        repr=False,
    )
    adjudication_exclusions: dict[str, dict[str, tuple[str, ...]]] = field(
        default_factory=dict,
        repr=False,
    )
    selection_offers: dict[str, tuple[int, float, int]] = field(
        default_factory=dict,
        repr=False,
    )
    selection_priority: tuple[int, float, int] = field(
        default=(0, 0.0, 0), repr=False
    )

    def add_source(self, source: str) -> None:
        if source and source not in self.evidence_sources:
            self.evidence_sources = self.evidence_sources + (source,)

    def admit_adjudication_support(
        self,
        axis: str,
        support: float,
        *,
        selector: str,
        blocking_reasons: list[str] | tuple[str, ...] = (),
    ) -> None:
        """Record selector evidence only when that selector admitted it.

        Raw strengths remain on their ordinary fields for reporting and
        diagnostics.  This separate positive ledger prevents a later
        adjudicator from turning a blocked score back into a vote.
        """

        selector = _clean(selector) or "unspecified"
        reasons = tuple(dict.fromkeys(reason for reason in blocking_reasons if reason))
        if reasons:
            exclusions = self.adjudication_exclusions.setdefault(axis, {})
            existing = exclusions.get(selector, ())
            exclusions[selector] = tuple(
                dict.fromkeys((*existing, *reasons))
            )
            return
        supports = self.adjudication_support.setdefault(axis, {})
        supports[selector] = max(
            float(supports.get(selector, 0.0)),
            float(support),
        )

    def exclude_adjudication_support(
        self,
        axis: str,
        *,
        selector: str,
        blocking_reasons: list[str] | tuple[str, ...],
    ) -> None:
        """Invalidate an axis when a cross-panel conflict is found later."""

        selector = _clean(selector) or "unspecified"
        supports = self.adjudication_support.get(axis, {})
        supports.pop(selector, None)
        if not supports:
            self.adjudication_support.pop(axis, None)
        reasons = tuple(dict.fromkeys(reason for reason in blocking_reasons if reason))
        exclusions = self.adjudication_exclusions.setdefault(axis, {})
        existing = exclusions.get(selector, ())
        exclusions[selector] = tuple(
            dict.fromkeys((*existing, *reasons))
        )

    def adjudication_axis_support(self, axis: str) -> float:
        """Strongest independently admitted selector on one evidence axis."""

        return max(self.adjudication_support.get(axis, {}).values(), default=0.0)

    def withdraw_report_label_selector(
        self,
        selector: str,
        *,
        blocking_reasons: list[str] | tuple[str, ...],
    ) -> None:
        """Withdraw one selector without discarding independent selectors."""

        self.selection_offers.pop(selector, None)
        if self.selection_offers:
            selected_by, priority = max(
                self.selection_offers.items(),
                key=lambda item: item[1],
            )
            self.can_select_report_label = True
            self.blocking_reasons = ()
            self.selected_by = selected_by
            self.label_status = "selected"
            self.label_basis = selected_by
            self.selection_priority = priority
            return
        self.can_select_report_label = False
        self.label_status = "blocked"
        self.label_basis = selector
        self.blocking_reasons = tuple(
            dict.fromkeys((*self.blocking_reasons, *blocking_reasons))
        )
        self.selection_priority = (0, 0.0, 0)

    def consider_for_report_label(
        self,
        *,
        selected_by: str,
        can_select: bool,
        blocking_reasons: list[str] | tuple[str, ...],
        priority: tuple[int, float],
    ) -> None:
        self.report_label_candidate = True
        # Append a stable tie-break rank so two evidence kinds that compute
        # identical (class_rank, strength) resolve in a documented order
        # instead of falling back to dict-insertion order.
        tiebreak = _SELECTED_BY_TIEBREAK_RANK.get(selected_by, 0)
        full_priority = (priority[0], priority[1], tiebreak)
        if can_select:
            if (
                self.can_select_report_label
                and self.selected_by
                and self.selected_by not in self.selection_offers
            ):
                self.selection_offers[self.selected_by] = self.selection_priority
            self.selection_offers[selected_by] = max(
                self.selection_offers.get(selected_by, (0, 0.0, 0)),
                full_priority,
            )
            selected_by, full_priority = max(
                self.selection_offers.items(),
                key=lambda item: item[1],
            )
            self.can_select_report_label = True
            self.blocking_reasons = ()
            self.selected_by = selected_by
            self.label_status = "selected"
            self.label_basis = selected_by
            self.selection_priority = full_priority
        elif not self.can_select_report_label and blocking_reasons:
            self.selected_by = self.selected_by or selected_by
            self.label_status = "blocked"
            self.label_basis = selected_by
            self.blocking_reasons = tuple(blocking_reasons)

    def public_dict(self) -> dict[str, Any]:
        from ._channels import (
            _hypothesis_decision_features,
            _hypothesis_evidence_channels,
        )

        expression_reference = (
            self.expression_reference_cancer_type
            or self.reference_cancer_type
            or self.cancer_type
        )
        coarse_context = self.reference_cancer_type or expression_reference
        metrics = {
            "pan_cancer_signature_support": round(float(self.broad_rna_support), 4),
            "broad_rna_support": round(float(self.broad_rna_support), 4),
            "related_context_support": round(float(self.related_context_support), 4),
            "related_context_is_top": bool(self.related_context_is_top),
            "rna_marker_support": round(float(self.rna_marker_support), 4),
            "fine_reference_support": round(float(self.fine_reference_support), 4),
            "direct_fusion_support": round(float(self.direct_fusion_support), 4),
            "family_marker_support": round(float(self.family_marker_support), 4),
            "background_label_support": round(float(self.background_label_support), 4),
            "coarse_composition_support": round(
                float(self.coarse_composition_support),
                4,
            ),
            "contrast_discriminator_support": round(
                float(self.contrast_discriminator_support),
                4,
            ),
            "learned_expression_support": round(
                float(self.learned_expression_support),
                4,
            ),
        }
        row = {
            "cancer_type": self.cancer_type,
            "inferred_cancer_type": self.cancer_type,
            "expression_reference_cancer_type": expression_reference,
            # Back-compat alias for existing report/therapy code.
            "reference_cancer_type": coarse_context,
            "coarse_expression_context_cancer_type": coarse_context,
            "evidence_sources": list(self.evidence_sources),
            "selected_by": self.selected_by,
            "selection_method": _selection_method_label(self.selected_by),
            "label_decision": {
                "status": self.label_status,
                "basis": _selection_method_label(self.selected_by or self.label_basis),
                "reasons": list(self.blocking_reasons),
            },
            "decision_features": _hypothesis_decision_features(self),
            "report_label_candidate": bool(self.report_label_candidate),
            "can_select_report_label": bool(self.can_select_report_label),
            "blocking_reasons": list(self.blocking_reasons),
            "adjudication_admissible_support": {
                axis: round(float(self.adjudication_axis_support(axis)), 4)
                for axis in sorted(self.adjudication_support)
            },
            "adjudication_admissible_support_by_selector": {
                axis: {
                    selector: round(float(support), 4)
                    for selector, support in sorted(supports.items())
                }
                for axis, supports in sorted(self.adjudication_support.items())
            },
            "adjudication_exclusions": {
                axis: {
                    selector: list(reasons)
                    for selector, reasons in sorted(exclusions.items())
                }
                for axis, exclusions in sorted(self.adjudication_exclusions.items())
            },
            "metrics": metrics,
            "lineage_path": _lineage_path_for_code(self.cancer_type),
            "orthogonal_axes": _orthogonal_axes_for_hypothesis(self),
            "evidence_channels": _hypothesis_evidence_channels(self),
            "basis": self.basis,
            "confirmatory_tests": self.confirmatory_tests,
            "caveat": self.caveat,
            "source": self.source,
        }
        if self.broad_rna_rank is not None:
            row["broad_rna_rank"] = self.broad_rna_rank
            row["pan_cancer_signature_rank"] = self.broad_rna_rank
        if self.related_context_code:
            row["related_context_code"] = self.related_context_code
        row.update(self.details)
        return row


@dataclass(frozen=True)
class FineReferenceSpec:
    cancer_type: str
    reference_cancer_type: str
    reference_code: str
    marker_groups: Mapping[str, tuple[str, ...]]
    selection_terms: tuple[tuple[str, float], ...]
    minimum_metrics: Mapping[str, float]
    min_fine_reference_support: float
    basis: str


@dataclass(frozen=True)
class RareRnaPolicy:
    """Per-cancer-type policy for the rare-RNA-marker selector.

    The ``effective_context`` quantity consumed by the marker/context
    score is ``context_support`` unless ``top_is_context`` and
    ``top_context_promotes_to_full`` are both True, in which case it
    saturates to 1.0. Saturation makes "the broad classifier's top
    pick is one of my compatible contexts" enough on its own — this
    is the load-bearing semantic for NUTM (squamous-top fully
    supports the NUT-carcinoma promotion) and for salivary entities
    (their compatible contexts are HNSC, which the broad classifier
    is expected to pick on these samples). It is also the reason the
    *default* policy can promote on top-context alone: marker support
    contributes ``marker_weight * marker_support`` and the saturated
    context contributes ``context_weight``, summing past
    ``min_marker_context_support = 0.75`` when both are strong.
    Flip ``top_context_promotes_to_full=False`` to require real
    context support (i.e. the broad classifier must have spread
    support across the cohort, not just put it at rank 1).
    """

    marker_weight: float = 0.40
    context_weight: float = 0.45
    top_context_weight: float = 0.0
    min_marker_context_support: float = 0.75
    min_related_context_support: float = 0.60
    require_top_context: bool = False
    required_top_context_codes: frozenset[str] = frozenset()
    required_top_lineages: frozenset[str] = frozenset()
    top_context_promotes_to_full: bool = True

    def effective_context_support(
        self,
        *,
        top_is_context: bool,
        related_context_support: float,
    ) -> float:
        """Return the context-support value consumed by the marker score."""
        if top_is_context and self.top_context_promotes_to_full:
            return max(related_context_support, 1.0)
        return related_context_support

    def context_passes(
        self,
        *,
        top_code: str,
        top_is_context: bool,
        related_context_support: float,
    ) -> bool:
        if self.required_top_context_codes:
            return top_code in self.required_top_context_codes
        if self.require_top_context:
            return top_is_context
        return top_is_context or related_context_support >= self.min_related_context_support

    def top_lineage_passes(self, *, top_code: str) -> bool:
        if not self.required_top_lineages:
            return True
        return _broad_lineage_for_code(top_code) in self.required_top_lineages


_FINE_REFERENCE_SPECS = (
    FineReferenceSpec(
        cancer_type="SARC_OS",
        reference_cancer_type="SARC",
        reference_code="SARC_OS",
        marker_groups={
            "osteogenic": _OS_OSTEOGENIC_MARKERS,
            "matrix": _OS_MATRIX_MARKERS,
            "amplicon": _OS_AMPLICON_MARKERS,
            "all_markers": tuple(
                dict.fromkeys(
                    _OS_OSTEOGENIC_MARKERS
                    + _OS_MATRIX_MARKERS
                    + _OS_AMPLICON_MARKERS
                )
            ),
        },
        selection_terms=(
            ("related_context_support", 0.25),
            ("all_marker_fraction", 0.25),
            ("osteogenic_burden_ratio", 0.30),
            ("osteogenic_marker_fraction", 0.15),
            ("amplicon_marker_fraction", 0.05),
        ),
        minimum_metrics={
            "related_context_support": 0.50,
            "osteogenic_burden_ratio": 0.75,
            "osteogenic_marker_fraction": 0.45,
        },
        min_fine_reference_support=0.70,
        basis=(
            "pan-cancer signature-ranker context is sarcoma-like and TARGET "
            "osteosarcoma reference markers show an osteogenic tumor program"
        ),
    ),
)


_SPECIAL_FINE_REFERENCE_CODES = frozenset(
    spec.cancer_type for spec in _FINE_REFERENCE_SPECS
)


_RARE_RNA_POLICIES = {
    "NUTM": RareRnaPolicy(
        marker_weight=0.55,
        context_weight=0.40,
        min_related_context_support=0.70,
        required_top_lineages=frozenset({"epithelial"}),
    ),
    **{
        code: RareRnaPolicy(
            marker_weight=0.45,
            context_weight=0.45,
            top_context_weight=0.10,
            min_marker_context_support=0.80,
            min_related_context_support=0.80,
            required_top_lineages=frozenset({"epithelial"}),
            top_context_promotes_to_full=False,
        )
        for code in _SALIVARY_CODES
    },
}


_DEFAULT_RARE_RNA_POLICY = RareRnaPolicy()


@dataclass(frozen=True)
class CancerTypeEvidenceChannel:
    """One interpretable signal feeding the staged cancer-type decision."""

    channel: str
    stage: str
    role: str
    code: str = ""
    context_code: str = ""
    support: float = 0.0
    status: str = "informative"
    selects_report_label: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "channel": self.channel,
            "stage": self.stage,
            "role": self.role,
            "status": self.status,
            "selects_report_label": bool(self.selects_report_label),
        }
        if self.code:
            row["code"] = self.code
        if self.context_code:
            row["context_code"] = self.context_code
        if self.support > 0:
            row["support"] = round(float(self.support), 4)
        if self.details:
            row["details"] = dict(self.details)
        return row


def _decision_stage_for_hypothesis(
    hypothesis: CancerTypeEvidence | None,
) -> str:
    if hypothesis is None:
        return "unselected"
    if hypothesis.details.get("local_reference_status_child_code"):
        return "coarse_type"
    if (
        hypothesis.details.get("entity_consensus_adjudication_mode")
        == "common_ancestor_abstention"
    ):
        return "coarse_type"
    return _decision_stage_for_selector(hypothesis.selected_by)


def _orthogonal_axes_for_hypothesis(
    hypothesis: CancerTypeEvidence | None,
) -> list[dict[str, Any]]:
    if hypothesis is None:
        return []
    axes = _orthogonal_axes_for_code(
        hypothesis.cancer_type,
        support=max(
            hypothesis.fine_reference_support,
            hypothesis.rna_marker_support,
            hypothesis.direct_fusion_support,
        ),
        status=(
            "selected_report_label"
            if hypothesis.can_select_report_label
            else hypothesis.label_status or "informative"
        ),
        evidence_source=hypothesis.selected_by or "registry",
        selects_report_label=hypothesis.can_select_report_label,
    )
    observed_fusion = _clean(hypothesis.details.get("fusion"))
    if hypothesis.direct_fusion_support > 0 and observed_fusion:
        axes.append(
            {
                "axis": "fusion_driver",
                "state": observed_fusion,
                "code": hypothesis.cancer_type,
                "base_code": hypothesis.cancer_type,
                "parent_code": "",
                "ancestors": list(_registry_parent_chain(hypothesis.cancer_type)),
                "evidence_source": "direct_fusion",
                "status": "selected_report_label"
                if hypothesis.can_select_report_label
                else "informative",
                "selects_report_label": bool(hypothesis.can_select_report_label),
                "confidence": "observed_fusion",
                "support": round(float(hypothesis.direct_fusion_support), 4),
                "system": "fusion",
            }
        )
    child_code = _clean(hypothesis.details.get("local_reference_status_child_code"))
    if child_code and child_code != hypothesis.cancer_type:
        axes.extend(
            _orthogonal_axes_for_code(
                child_code,
                support=hypothesis.fine_reference_support,
                status="supports_parent_label",
                evidence_source="local_expression_reference",
                selects_report_label=False,
            )
        )
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for axis in axes:
        key = (
            str(axis.get("axis") or ""),
            str(axis.get("state") or ""),
            str(axis.get("code") or ""),
        )
        unique[key] = axis
    return list(unique.values())


def _hypothesis(
    hypotheses: dict[str, CancerTypeEvidence],
    code: str,
) -> CancerTypeEvidence:
    code = _clean(code)
    if code not in hypotheses:
        hypotheses[code] = CancerTypeEvidence(cancer_type=code)
    return hypotheses[code]


def _rare_rna_policy(code: str) -> RareRnaPolicy:
    return _RARE_RNA_POLICIES.get(code, _DEFAULT_RARE_RNA_POLICY)
