"""Shared therapy requirements for ranking, explanations and information requests.

A requirement describes the evidence actually available to this run. A known
exclusion is retained as a blocker and cannot become a request for missing data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import re
from typing import Any

from .reporting import (
    canonical_target_symbol,
    direct_eligibility_evidence_supported,
    hla_eligibility_context,
    indication_biomarker,
    indication_biomarker_label,
    required_protein_changes_for_therapy,
    supplied_variant_context,
    supplied_variant_supports_target_row,
    target_hla_eligibility,
    therapy_row_requires_confirmed_eligibility,
)
from .therapeutic_agents import protein_change_requirement_for_therapy
from .treatment_history import assess_treatment_history, treatment_history_match_context


@dataclass(frozen=True)
class EvidenceRequirement:
    """A specific requirement and its current evidence state."""

    key: str
    kind: str
    status: str  # satisfied, missing, unresolved, blocked
    description: str
    question: str = ""
    accepted_inputs: tuple[str, ...] = ()
    source: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    priority: str = "routine"
    label: str = ""  # Reader heading, such as "KRAS G12C" or "HLA typing".

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TherapyEligibility:
    """One gate result, reused wherever a therapy is selected or described."""

    requirements: tuple[EvidenceRequirement, ...]
    history_supported: bool
    supplied_variant_supported: bool
    direct_evidence_supported: bool

    @property
    def permits_review(self) -> bool:
        for requirement in self.requirements:
            if requirement.status == "blocked":
                return False
            if requirement.status in {"missing", "unresolved"}:
                # Prior benefit supports review without inventing a confirmed
                # assay. Conflicting evidence, HLA and disease scope retain hard gates.
                if (
                    requirement.status == "unresolved"
                    or not self.history_supported
                    or requirement.kind in {"hla", "scope"}
                ):
                    return False
        return True

    @property
    def has_known_blocker(self) -> bool:
        return any(r.status == "blocked" for r in self.requirements)

    def public_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["permits_review"] = self.permits_review
        return result


def therapy_row_in_scope(target_row, analysis, panel_subtype=None) -> bool:
    """Require subtype context for subtype-only rows in an unresolved SARC panel."""
    if analysis and analysis.get("cancer_type_abstention"):
        # A reference cohort cannot provide the disease scope of an indication.
        # Keep target and variant observations available without selecting a
        # disease-specific treatment from an unresolved diagnosis.
        indication = clean_therapy_value(target_row.get("indication"))
        return bool(re.search(r"tumou?r[- ]agnostic|\bsolid tumou?rs?\b", indication, re.I))
    if not analysis or str(analysis.get("cancer_type") or "").strip() != "SARC":
        return True
    subtype = clean_therapy_value(target_row.get("subtype"))
    if not subtype or subtype == clean_therapy_value(panel_subtype):
        return True
    indication = clean_therapy_value(target_row.get("indication"))
    if re.search(r"\bSTS\b|\bsoft[- ]tissue sarcomas?\b", indication, re.I):
        return True
    # A matching drug-target alteration cannot establish GIST, liposarcoma or
    # another histologic subtype. Curated tumor-agnostic and kinase-driven
    # sarcoma paths can instead be supported by their molecular requirement.
    molecular_scope = (
        re.search(r"tumou?r[- ]agnostic|\bsolid tumou?rs?\b", indication, re.I)
        or subtype == "kinase_driven_sarcoma"
    )
    return bool(molecular_scope and supplied_variant_supports_target_row(target_row, analysis))


def clean_therapy_value(value) -> str:
    """Treat pandas missing cells as absent values at the evidence boundary."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "<na>", "nat"} else text


UNMET_REQUIREMENT_STATUSES = frozenset({"blocked", "missing", "unresolved"})
_EVIDENCE_KIND_LABELS = {
    "history": "Treatment history",
    "scope": "Disease subtype",
    "hla": "HLA typing",
    "msi_high": "MSI/MMR",
    "diagnosis": "Diagnosis",
    "clinical_setting": "Clinical setting",
}


def evidence_kind_label(kind: str) -> str:
    """Reader heading for an evidence kind when a requirement has no own label."""
    if kind in _EVIDENCE_KIND_LABELS:
        return _EVIDENCE_KIND_LABELS[kind]
    label = indication_biomarker_label({"indication_biomarker": kind})
    return label[:1].upper() + label[1:]


def requirement_descriptions(
    eligibility: TherapyEligibility, *, stated: str = "", unmet_only: bool = False
) -> list[str]:
    """Distinct requirement explanations not already present in ``stated``.

    Table cells combine these with treatment-path text that already carries the
    history and HLA sentences, so those are never repeated. A satisfied decision
    the cell does not otherwise state, such as a clinical MSI result, is kept.
    """
    already = stated.casefold()
    return [
        description
        for description in dict.fromkeys(
            r.description
            for r in eligibility.requirements
            if not unmet_only or r.status in UNMET_REQUIREMENT_STATUSES
        )
        if description and description.rstrip(" .").casefold() not in already
    ]


def msi_mmr_requirement(analysis, *, rna_triage: bool = False) -> EvidenceRequirement:
    """One clinical-assay decision shared by therapy gates and report requests."""
    from .clinical_context import clinical_context_for_analysis, evaluate_msi_mmr
    from .report_language import render_report_paragraph

    decision = evaluate_msi_mmr(clinical_context_for_analysis(analysis))
    status = {"positive": "satisfied", "negative": "blocked", "conflicting": "unresolved",
              "unresolved": "unresolved", "missing": "missing"}[decision.status]
    question = (
        "Supply the existing clinical MSI-PCR, MMR IHC or validated clinical sequencing result, with assay validity, reportability, source and specimen identity."
        if decision.status == "missing" else
        "Reconcile the supplied MSI/MMR reports and their result, validity, reportability and specimen limitations."
    )
    if decision.specimen_id:
        question += f" Required specimen: {decision.specimen_id}."
    return EvidenceRequirement(
        "msi_high", "msi_high", status,
        render_report_paragraph("clinical_assay_decision", decision=decision.public_dict()),
        question,
        ("--clinical-context JSON: assays", "MSI-PCR result", "MMR IHC report", "validated clinical sequencing result"),
        evidence=decision.public_dict(),
        priority="high" if rna_triage or decision.status == "conflicting" else "routine",
        label="MSI/MMR",
    )


def tmb_criterion_for_therapy(target_row):
    """Resolve a supplied criterion or the sourced pembrolizumab TMB criterion.

    This does not assign the pembrolizumab threshold to other agents, regimens
    or biomarker paths. Uncurated TMB criteria remain unresolved.
    """
    from .clinical_context import TmbCriterion, validated_fields
    from .therapeutic_agents import resolve_therapy_identity

    if indication_biomarker(target_row) != "tmb_high":
        return None
    supplied = target_row.get("tmb_criterion")
    if isinstance(supplied, TmbCriterion):
        return supplied
    if clean_therapy_value(supplied):
        return TmbCriterion(**validated_fields(TmbCriterion, supplied))
    identity = resolve_therapy_identity(target_row.get("agent"))
    if identity.registered and identity.canonical_name.casefold() == "pembrolizumab":
        return TmbCriterion(
            minimum=10, unit="mut/Mb", specimen_type="tissue",
            accepted_test_ids=("FDA:P170019",),
            source="https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpma/pma.cfm?id=P170019S016",
        )
    return None


def tmb_requirement(target_row, analysis=None) -> EvidenceRequirement:
    """One absolute-assay decision for TMB selection, rationale and requests."""
    from .clinical_context import clinical_context_for_analysis, evaluate_tmb
    from .report_language import render_report_paragraph

    criterion = tmb_criterion_for_therapy(target_row)
    decision = evaluate_tmb(clinical_context_for_analysis(analysis), criterion=criterion)
    status = {"positive": "satisfied", "negative": "blocked", "conflicting": "unresolved",
              "unresolved": "unresolved", "missing": "missing"}[decision.status]
    evidence = {**decision.public_dict(), "criterion": criterion.public_dict() if criterion else None}
    question = (
        "Supply the clinical TMB result with its absolute value in mutations/Mb, test identifier, specimen material, validity, reportability and source."
        if decision.status == "missing" else
        "Reconcile the clinical TMB measurement, source, assay validity and reportability with the required test, specimen and threshold."
    )
    if criterion:
        question += f" Required criterion: at least {criterion.minimum:g} {criterion.unit}; {criterion.specimen_type}; accepted test IDs: {', '.join(criterion.accepted_test_ids)}."
    else:
        question += " Supply a sourced treatment-specific TMB criterion; no threshold is assumed."
    if decision.specimen_id:
        question += f" Required specimen: {decision.specimen_id}."
    # The requested fact is one TMB report. Per-path thresholds remain in the
    # deduplicated request's evidence and affected-treatment details.
    return EvidenceRequirement(
        "tmb_high", "tmb_high", status,
        render_report_paragraph("clinical_assay_decision", decision=evidence), question,
        ("--clinical-context JSON: assays[kind=tmb]", "clinical TMB assay report with absolute value and units"),
        source=criterion.source if criterion else "",
        evidence=evidence, priority="high" if decision.status == "conflicting" else "routine",
    )


def clinical_assay_requirements(target_row, analysis=None) -> tuple[EvidenceRequirement, ...]:
    """Evaluate the qualitative companion criteria declared on the therapy row.

    The analyte and clinical result are independent of the drug-target symbol.
    Every declared criterion remains a separate requirement, so one assay cannot
    establish another assay or a combined wild-type molecular requirement.
    """
    from .clinical_context import (
        ClinicalAssayCriterion, clinical_context_for_analysis, evaluate_clinical_assay, validated_fields,
    )
    from .report_language import render_report_paragraph

    declared = target_row.get("clinical_assay_criteria") if target_row is not None else None
    if declared is None or (not isinstance(declared, (list, tuple)) and not clean_therapy_value(declared)):
        return ()
    if not isinstance(declared, (list, tuple)):
        raise ValueError("Therapy clinical_assay_criteria must be an array")
    context = clinical_context_for_analysis(analysis)
    requirements = []
    for item in declared:
        criterion = item if isinstance(item, ClinicalAssayCriterion) else ClinicalAssayCriterion(
            **validated_fields(ClinicalAssayCriterion, item)
        )
        decision = evaluate_clinical_assay(context, criterion=criterion)
        status = {"positive": "satisfied", "negative": "blocked", "conflicting": "unresolved",
                  "unresolved": "unresolved", "missing": "missing"}[decision.status]
        evidence = {**decision.public_dict(), "criterion": criterion.public_dict()}
        question = render_report_paragraph(
            "clinical_assay_request", decision=evidence,
            pending=bool(decision.assays) and all(a["result"] == "pending" for a in decision.assays),
        )
        requirements.append(EvidenceRequirement(
            f"{criterion.kind}:{criterion.analyte}", "clinical_target_assay", status,
            render_report_paragraph("clinical_assay_decision", decision=evidence), question,
            (f"--clinical-context JSON: assays[kind={criterion.kind}, analyte={criterion.analyte}]",
             "clinical companion-assay report"), criterion.source, evidence,
            priority="high" if decision.status == "conflicting" else "routine",
        ))
    return tuple(requirements)


def evaluate_therapy_eligibility(
    target_row, analysis=None, *, panel_subtype=None
) -> TherapyEligibility:
    """Evaluate supplied history, disease scope, HLA and molecular requirements.

    This is a report eligibility contract, not a complete treatment-fitness
    assessment. Organ function, disease setting and protocol criteria still need
    clinical review when they have not been supplied.
    """
    requirements = []
    history = assess_treatment_history(target_row, analysis)
    supported_history = history.supports_review
    matched_variants = supplied_variant_supports_target_row(target_row, analysis)
    variant_match = bool(matched_variants)
    biomarker = indication_biomarker(target_row)
    assay_requirements = clinical_assay_requirements(target_row, analysis)
    direct_match = (
        all(r.status == "satisfied" for r in assay_requirements)
        if assay_requirements and biomarker in {"clinical_target_assay", "target_expression"}
        else direct_eligibility_evidence_supported(analysis, biomarker, target_row=target_row)
    )
    requirements.extend(assay_requirements)
    history_text = treatment_history_match_context(history.best_match)
    if history.blocks_row or history.marks_current:
        requirements.append(EvidenceRequirement(
            "history", "history", "blocked", history_text, label="Treatment history"
        ))
    elif history_text:
        requirements.append(
            EvidenceRequirement("history", "history", "satisfied", history_text, label="Treatment history")
        )
    if not therapy_row_in_scope(target_row, analysis, panel_subtype):
        # An unestablished subtype is missing information, not a known exclusion:
        # the therapy stays gated and the report asks for the subtype.
        subtype = clean_therapy_value(target_row.get("subtype")).replace("_", " ")
        requirements.append(
            EvidenceRequirement(
                "disease_scope",
                "scope",
                "missing",
                f"This therapy is curated for the {subtype} subtype, which has not been established for this report."
                if subtype
                else "The required disease subtype has not been established for this report.",
                "Establish the disease subtype with pathology or a disease-defining molecular result before considering subtype-specific therapies.",
                ("pathology report", "confirmed cancer subtype", "disease-defining molecular result"),
                label="Disease subtype",
            )
        )

    hla = target_hla_eligibility(target_row, analysis=analysis)
    if hla["status"] != "not_hla_restricted":
        status = {
            "matched": "satisfied",
            "mismatched": "blocked",
            "excluded": "blocked",
            "insufficient_resolution": "unresolved",
            "conflicting": "unresolved",
            "unresolved": "unresolved",
            "unknown": "missing",
        }[hla["status"]]
        requirements.append(
            EvidenceRequirement(
                "hla_typing",
                "hla",
                status,
                hla_eligibility_context(target_row, analysis=analysis),
                hla["reason"] + " Supply the clinical HLA typing report with alleles, complete loci, source, specimen and assay quality."
                if hla["status"] in {"conflicting", "unresolved", "insufficient_resolution"} else
                "Supply the clinical HLA typing report, including all allele fields and annotations, complete loci, source, specimen and assay quality.",
                ("--clinical-context JSON: assays[kind=hla]", "clinical HLA typing report"),
                hla.get("source", ""),
                evidence=hla,
                priority="high" if hla["status"] == "conflicting" else "routine",
                label="HLA typing",
            )
        )

    if biomarker == "msi_high":
        requirements.append(msi_mmr_requirement(analysis))
    elif biomarker == "tmb_high":
        requirements.append(tmb_requirement(target_row, analysis))
    elif therapy_row_requires_confirmed_eligibility(target_row) and not (
        assay_requirements and biomarker in {"clinical_target_assay", "target_expression"}
    ):
        gene = canonical_target_symbol(target_row.get("symbol"))
        label = indication_biomarker_label(target_row)
        alleles = required_protein_changes_for_therapy(target_row)
        if alleles:
            label = gene + " " + " or ".join(alleles)
        elif gene and biomarker == "mutation":
            label = gene + " " + label
        # A drug's expression target is not necessarily its eligibility marker:
        # anti-EGFR therapy needs RAS wild-type status, and a TROP2-directed ADC
        # can require clinical ER/HER2 context without a TROP2 companion assay.
        note = clean_therapy_value(target_row.get("eligibility_note"))
        accepted = {
            "mutation": ("clinical variant report", "normalized variant table", "--variants"),
            "wildtype": ("clinical molecular report with assay coverage and negative results",),
            "clinical_target_assay": ("validated protein or companion-assay report",),
            "imaging": ("required target-imaging report",),
            "histology_only": ("pathology report", "confirmed disease and treatment setting"),
        }.get(biomarker, ("indication-specific clinical report",))
        key = f"{biomarker}:{gene}"
        from .variants import variant_evidence_records

        supplied_gene_records = [
            record
            for record in variant_evidence_records(analysis)
            if record.get("gene") == gene or gene in (record.get("genes") or [])
        ]
        explicit_alleles = target_row.get("required_protein_changes")
        allele_source = ""
        if alleles and not (
            explicit_alleles
            if isinstance(explicit_alleles, (tuple, list))
            else clean_therapy_value(explicit_alleles)
        ):
            curated = protein_change_requirement_for_therapy(
                target_row.get("agent"), gene, target_row.get("cancer_code")
            )
            allele_source = curated.source if curated else ""
        if variant_match:
            description = supplied_variant_context(matched_variants)
        elif direct_match:
            description = f"Supplied evidence supports the {label} requirement; verify indication-specific criteria."
        elif alleles and supplied_gene_records:
            supplied = "; ".join(
                str(record.get("variant") or "unspecified alteration")
                for record in supplied_gene_records
            )
            description = f"Supplied {gene} evidence ({supplied}) does not establish the required {label} result. The call may be incompatible, imprecise or unsuitable for eligibility; reconcile the clinical assay."
        elif supported_history:
            description = "Prior patient benefit supports review; current eligibility still needs reconciliation."
        else:
            description = (
                f"{label[:1].upper() + label[1:]} evidence has not been confirmed for this therapy."
            )
        requirements.append(
            EvidenceRequirement(
                key,
                biomarker,
                "satisfied"
                if variant_match or direct_match
                else "unresolved"
                if alleles and supplied_gene_records
                else "missing",
                description,
                note or f"Supply the required {label} result.",
                accepted,
                allele_source,
                evidence={
                    "required_protein_changes": list(alleles),
                    "supplied_variants": supplied_gene_records,
                    "matched_variants": matched_variants,
                },
                label=label[:1].upper() + label[1:],
            )
        )
    return TherapyEligibility(tuple(requirements), supported_history, variant_match, direct_match)


@dataclass(frozen=True)
class TherapyReviewDecision:
    """Clinical and RNA review outcome before ranking or shortlist truncation.

    ``status`` and ``reason`` identify the first unmet selection criterion.
    Complete clinical requirements and the independent RNA observation remain
    available even when that criterion prevents review.
    """

    status: str
    reason: str
    eligibility: TherapyEligibility
    observation: dict[str, Any]
    reliability_status: str

    @property
    def permits_review(self) -> bool:
        return self.status == "reviewable"


def evaluate_therapy_review(
    target_row, expression=None, *, analysis=None, panel_subtype=None,
    ranges_df=None, disease_state=None, eligibility=None,
) -> TherapyReviewDecision:
    """Apply the shortlist's clinical, disease-state and RNA criteria once.

    Ranking and authored reports consume this same decision. RNA-independent
    indications and supplied prior benefit retain the established RNA exceptions;
    neither exception overrides a clinical exclusion or conflicting evidence.
    """
    from .reporting import (
        expression_independent_indication,
        interval_material_target_candidate,
        same_lineage_material_target_candidate,
        target_reliability_status,
        target_rna_observation,
        therapy_row_rna_context_inactive,
    )

    if eligibility is None:
        eligibility = evaluate_therapy_eligibility(target_row, analysis, panel_subtype=panel_subtype)
    observation = target_rna_observation(
        expression, symbol=canonical_target_symbol(target_row.get("symbol")), ranges_df=ranges_df
    )
    evidence = expression if expression is not None else {}
    reliability = target_reliability_status(evidence, target_row=target_row)
    independent = expression_independent_indication(target_row)
    history = eligibility.history_supported
    status, reason = "reviewable", "The row meets the criteria for ranked clinical review."
    if not eligibility.permits_review:
        status = "clinical_blocker" if eligibility.has_known_blocker else "eligibility_pending"
        unmet = [r for r in eligibility.requirements if r.status == "blocked"]
        if not unmet:
            unmet = [r for r in eligibility.requirements if r.status in {"missing", "unresolved"}]
        reason = " ".join(dict.fromkeys(r.description for r in unmet))
    elif therapy_row_rna_context_inactive(
        target_row, analysis=analysis, disease_state=disease_state
    ) and not history:
        status, reason = "inactive_disease_context", "The RNA disease-state context does not support this pathway."
    elif not (independent or history):
        if observation["state"] in {"invalid", "unknown", "not_in_input"}:
            status, reason = "rna_unavailable", "Usable target RNA evidence is unavailable for this RNA-dependent pathway."
        elif (observation["observed_tpm"] or 0.0) < 1.0:
            status, reason = "rna_below_threshold", "Target RNA is below the 1 TPM discovery threshold; this is not a clinical contraindication."
        else:
            try:
                fraction = float(evidence.get("attr_tumor_fraction", 0.0))
            except (TypeError, ValueError):
                fraction = 0.0
            if not math.isfinite(fraction):
                fraction = 0.0
            lineage = same_lineage_material_target_candidate(evidence, target_row=target_row)
            interval = interval_material_target_candidate(evidence, target_row=target_row)
            if (fraction < 0.30 and not lineage and not interval) or (
                reliability == "unsupported" and not interval
            ):
                status, reason = "rna_source_unsupported", "Target RNA does not meet the shortlist's tumor-source support criteria."
    return TherapyReviewDecision(status, reason, eligibility, observation, reliability)


def collect_evidence_requests(assessments: list[dict]) -> list[dict]:
    """Combine shared evidence requests, including transitive key/question matches.

    Already blocked treatments retain requirements in their audit assessment
    without generating testing tasks. Merging retains every affected treatment,
    distinct assay specification and reason.
    """
    groups: list[dict[str, Any]] = []
    list_fields = ("keys", "accepted_inputs", "affects", "reasons", "requirements", "details", "evidence")
    for assessment in assessments:
        requirements = assessment.get("eligibility", {}).get("requirements", [])
        if any(r["status"] == "blocked" for r in requirements):
            continue
        for requirement in requirements:
            if requirement["status"] not in {"missing", "unresolved"}:
                continue
            key = requirement["key"]
            signature = (
                requirement["kind"],
                requirement["question"].strip().casefold(),
                tuple(requirement["accepted_inputs"]),
            )
            matches = [
                group
                for group in groups
                if key in group["keys"] or signature in group["question_signatures"]
            ]
            request: dict[str, Any]
            if matches:
                request = matches[0]
                for other in matches[1:]:
                    for field_name in list_fields:
                        request[field_name].extend(
                            value
                            for value in other[field_name]
                            if value not in request[field_name]
                        )
                    request["question_signatures"].update(other["question_signatures"])
                    if other["status"] == "unresolved":
                        request["status"] = "unresolved"
                    if other["priority"] == "high":
                        request["priority"] = "high"
                    groups.remove(other)
            else:
                request = {
                    "id": "request-" + hashlib.sha256(key.encode()).hexdigest()[:10],
                    "key": key,
                    "kind": requirement["kind"],
                    "label": requirement.get("label") or evidence_kind_label(requirement["kind"]),
                    "status": requirement["status"],
                    "question": requirement["question"],
                    "priority": requirement.get("priority", "routine"),
                    "question_signatures": set(),
                    **{field: [] for field in list_fields},
                }
                groups.append(request)
            request["question_signatures"].add(signature)
            values = {
                "keys": [key],
                "accepted_inputs": requirement["accepted_inputs"],
                "affects": [assessment["agent"]],
                "reasons": [requirement["description"]],
                "requirements": [requirement["question"]],
                "details": [{"question": requirement["question"], "agent": assessment["agent"]}],
                "evidence": [requirement["evidence"]] if requirement.get("evidence") else [],
            }
            for field_name in list_fields:
                request[field_name].extend(
                    value
                    for value in values[field_name]
                    if value and value not in request[field_name]
                )
            if requirement["status"] == "unresolved":
                request["status"] = "unresolved"
            if requirement.get("priority") == "high":
                request["priority"] = "high"
    for request in groups:
        del request["question_signatures"]
        labels = list(dict.fromkeys(
            e["criterion"]["label"] for e in request["evidence"]
            if e.get("criterion") and e["criterion"].get("label")
        ))
        if labels:
            request["label"] = " / ".join(labels)
        details = request["details"]
        request["details"] = [
            {
                "question": question,
                "affects": list(dict.fromkeys(
                    detail["agent"] for detail in details if detail["question"] == question
                )),
            }
            for question in request["requirements"]
        ]
    return sorted(groups, key=lambda request: request["priority"] != "high")
