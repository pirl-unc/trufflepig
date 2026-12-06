"""Shared report-facing helpers for evidence and attribution reliability.

These helpers are intentionally narrow: they do not change the raw
attribution math, only how downstream markdown decides whether a row is
safe to summarize as credible tumor-linked signal. The goal is to keep
the headline markdown blocks aligned with the caveats already present in
the tables and TSVs.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import logging
import re
from typing import Any

from .cancer_ontology import cancer_codes_context_compatible
from .hla import (
    extract_hla_types_from_text,
    parse_hla_types,
)
from .therapeutic_agents import canonical_target_symbol, hla_requirements_for_agent

logger = logging.getLogger(__name__)


def _truthy(value) -> bool:
    if value is None:
        return False
    try:
        if value != value:
            return False
    except Exception:
        pass
    try:
        return bool(value)
    except Exception:
        return False


def _clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "<na>", "none", "null"}:
        return ""
    return text


def join_report_clauses(parts) -> str:
    """Join reader-facing clauses with semicolons.

    Parts may be complete template sentences; their closing period is dropped
    so a join never produces ".;".
    """
    clauses = (str(part).strip().rstrip(" .;") for part in parts if part)
    return "; ".join(clause for clause in clauses if clause)


def md_table_cell(value) -> str:
    """Escape a value for safe interpolation into a single Markdown table cell.

    A free-text rationale can carry a literal ``|`` (which splits the row into a
    stray extra column) or a newline (which breaks the table entirely). Clean the
    value (blank / ``nan`` / ``none`` / ``null`` -> ``""``), escape backslashes and
    pipes, and flatten any CR/LF run to a single space, so one cell's prose can never
    corrupt the table structure. Public shared helper — used by the cancer-type
    signal-matrix summary and the cancer-type decision-trace table.
    """
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def component_display_label(value, *, include_model_role: bool = False) -> str:
    """Reader label for a modeled attribution component.

    In particular, internal ``matched_normal_*`` identifiers are external
    normal reference templates, not a normal specimen collected from this
    patient.
    """

    text = _clean_text(value).replace("_", " ")
    if not text:
        return "—"
    lowered = text.lower()
    if lowered == "tumor":
        return (
            "estimated tumor component (RNA model)"
            if include_model_role
            else "estimated tumor component"
        )
    if lowered.startswith("matched normal "):
        tissue = text[len("matched normal ") :].strip()
        suffix = (
            " reference (external panel; RNA model; not patient-matched)"
            if include_model_role
            else " reference (external panel)"
        )
        return f"{tissue} lineage{suffix}"
    if lowered == "bone lineage stroma":
        return (
            "bone and marrow stroma proxy (external panel; RNA model)"
            if include_model_role
            else "bone and marrow stroma proxy (external panel)"
        )
    suffix = (
        " reference component (RNA model)"
        if include_model_role
        else " reference component"
    )
    return f"{text}{suffix}"


def _safe_float(value, default=0.0) -> float:
    try:
        result = float(value)
    except Exception:
        return float(default)
    if result != result:
        return float(default)
    return result


def _safe_int(value, default=0) -> int:
    try:
        return int(float(value))
    except Exception:
        return int(default)


_THERAPY_FILTER_RULES: tuple[dict[str, Any], ...] = (
    {
        "cancer_code": "PRAD",
        "symbol": "FAP",
        "agent_contains": "[68ga]fapi-46",
        "indication_contains": ("mcrpc", "prostate"),
        # https://www.cancer.gov/publications/dictionaries/cancer-drug/def/gallium-ga-68-fapi-46
        "note": "diagnostic PET tracer; not a therapeutic radioligand",
    },
    {
        "cancer_code": "BLCA",
        "symbol": "TACSTD2",
        "agent_contains": "sacituzumab govitecan",
        "indication_contains": ("urothelial", "bladder"),
        "note": (
            "withdrawn urothelial carcinoma indication; do not shortlist as a "
            "current BLCA option"
        ),
    },
    {
        "cancer_code": "BLCA",
        "symbol": "CD274",
        "agent_contains": "atezolizumab",
        "indication_contains": ("urothelial", "bladder"),
        "note": (
            "withdrawn U.S. urothelial carcinoma indication (2022); do not "
            "shortlist as a current BLCA option"
        ),
    },
    {
        "cancer_code": "SARC_OS",
        "symbol": "IGF1R",
        "agent_contains": "ganitumab",
        "indication_contains": ("os", "osteosarcoma"),
        "note": (
            "suppressed osteosarcoma row; cited ganitumab evidence is not a "
            "current osteosarcoma-specific recommendation"
        ),
    },
    {
        "cancer_code": "SARC_OS",
        "symbol": "B4GALNT1",
        "agent_contains": "dinutuximab",
        "indication_contains": ("osteosarcoma", "advanced", "metastatic"),
        "note": (
            "completed negative historical study; a later combination study "
            "was terminated and no current recruiting U.S. osteosarcoma "
            "program was verified"
        ),
    },
    {
        "cancer_code": "SARC_OS",
        "symbol": "VEGFA",
        "agent_contains": "cabozantinib",
        "indication_contains": ("osteosarcoma", "r/r os"),
        "note": (
            "osteosarcoma studies are active-not-recruiting, suspended, or "
            "terminated as of the audit; do not present this as a current "
            "recruiting RNA-selected option"
        ),
    },
    {
        "cancer_code": "COAD",
        "symbol": "CEACAM5",
        "agent_contains": "labetuzumab govitecan",
        "indication_contains": ("mcrc", "colorectal"),
        "note": (
            "terminated historical colorectal study; no current recruiting "
            "labetuzumab-govitecan program was verified"
        ),
    },
    {
        "cancer_code": "PRAD",
        "symbol": "CEACAM5",
        "agent_contains": "labetuzumab govitecan",
        "indication_contains": ("mcrpc", "prostate", "nepc"),
        "note": (
            "historical transfer rationale without a current prostate "
            "labetuzumab-govitecan study"
        ),
    },
    {
        "cancer_code": "BRCA",
        "symbol": "FOLR1",
        "agent_contains": "mirvetuximab soravtansine",
        "indication_contains": ("tnbc", "breast"),
        "note": (
            "completed small breast study with no current recruiting breast "
            "program verified; the phase 3/approved program is ovarian, not TNBC"
        ),
    },
    {
        "cancer_code": "PRAD",
        "symbol": "CD276",
        "agent_contains": "vobramitamab duocarmazine",
        "indication_contains": ("mcrpc", "prostate"),
        "note": "TAMARACK was terminated in 2026; not a current prostate option",
    },
    {
        "cancer_code": "PRAD",
        "symbol": "CEACAM5",
        "agent_contains": "tusamitamab ravtansine",
        "indication_contains": ("mcrpc", "prostate"),
        "note": (
            "development program was discontinued and relevant studies were "
            "terminated; not a current prostate option"
        ),
    },
    {
        "cancer_code": "PRAD",
        "symbol": "TACSTD2",
        "agent_contains": "sacituzumab govitecan",
        "indication_contains": ("mcrpc", "prostate"),
        "note": (
            "prostate studies are completed or active-not-recruiting; do not "
            "present as a current recruiting prostate option"
        ),
    },
    {
        "cancer_code": "PRAD",
        "symbol": "KLK2",
        "agent_contains": "jnj-69086420",
        "indication_contains": ("mcrpc", "prostate"),
        "note": (
            "phase 1 study is active-not-recruiting; not a current recruiting "
            "option"
        ),
    },
    {
        "cancer_code": "NUTM",
        "symbol": "",
        "agent_contains": "molibresib",
        "indication_contains": ("nut carcinoma",),
        "note": "withdrawn NUT-carcinoma study; retain only as historical evidence",
    },
    {
        "cancer_code": "NUTM",
        "symbol": "",
        "agent_contains": "birabresib",
        "indication_contains": ("nut carcinoma",),
        "note": "terminated NUT-carcinoma program; retain only as historical evidence",
    },
    {
        "cancer_code": "NUTM",
        "symbol": "",
        "agent_contains": "bms-986158",
        "indication_contains": ("nut carcinoma",),
        "note": "completed early-phase study; not a current recruiting option",
    },
    {
        "cancer_code": "NUTM",
        "symbol": "",
        "agent_contains": "nuv-868",
        "indication_contains": ("nut carcinoma",),
        "note": "terminated development study; not a current recruiting option",
    },
)


def _current_therapy_row_overrides(target_row) -> dict:
    """Return report-layer corrections for known fast-moving clinical rows.

    Pirlygenes remains the upstream disease-curation source, but approval and
    trial status changes faster than its release cadence.  Keep the small set
    of verified corrections here beside the withdrawal filters so reports do
    not preserve a stale phase, omit a required combination partner, or imply
    that RNA expression is the label biomarker.
    """
    cancer_code = _clean_text(target_row.get("cancer_code")).upper()
    agent = _clean_text(target_row.get("agent")).lower()

    if cancer_code in {"SARC", "SARC_SYN"} and canonical_target_symbol(target_row.get("symbol")) == "MAGEA4":
        from .therapeutic_agents import resolve_therapy_identity

        if resolve_therapy_identity(agent).canonical_name == "afamitresgene autoleucel":
            return {
                "indication_biomarker": "clinical_target_assay",
                "eligibility_basis": "clinical_assay",
                "clinical_assay_criteria": [{
                    "kind": "ihc", "analyte": "MAGEA4", "label": "MAGE-A4 IHC",
                    "positive_results": ["positive"], "negative_results": ["negative"],
                    "accepted_test_ids": ["FDA:P230016"], "specimen_type": "tissue",
                    "source": "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpma/pma.cfm?id=P230016",
                }],
                "eligibility_note": "requires MAGE-A4 positivity by the approved tissue companion assay, compatible clinical HLA typing, and the labeled synovial-sarcoma setting after prior chemotherapy",
                "clinical_setting_note": (
                    "confirm the labeled age and unresectable or metastatic "
                    "synovial-sarcoma setting, prior chemotherapy, and fitness "
                    "for lymphodepletion and cell therapy"
                ),
            }

    if cancer_code == "COAD" and agent == "sotorasib":
        return {
            "agent": "sotorasib + panitumumab",
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires FDA-authorized KRAS G12C testing and prior "
                "fluoropyrimidine-, oxaliplatin-, and irinotecan-based therapy"
            ),
        }
    if cancer_code == "COAD" and agent == "adagrasib":
        return {
            "agent": "adagrasib + cetuximab",
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires FDA-authorized KRAS G12C testing and prior "
                "fluoropyrimidine-, oxaliplatin-, and irinotecan-based therapy"
            ),
        }
    if cancer_code in {"COAD", "READ"} and "encorafenib" in agent:
        return {
            "agent": (
                "encorafenib + cetuximab + fluorouracil-based chemotherapy"
            ),
            "phase": "approved",
            "treatment_path_tier": "approved_standard",
            "line_of_therapy": "first_line",
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires BRAF V600E by an FDA-authorized test; current label "
                "combines encorafenib and cetuximab with mFOLFOX6 or FOLFIRI"
            ),
        }
    if cancer_code in {"COAD", "READ"} and any(
        name in agent for name in ("tucatinib", "trastuzumab")
    ):
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires HER2-positive disease by the indication-specific "
                "clinical assay, RAS wild-type status, and the approved "
                "treatment-line setting"
            ),
        }
    if cancer_code in {"COAD", "READ"} and any(
        name in agent for name in ("cetuximab", "panitumumab")
    ):
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires validated extended-RAS wild-type status and the "
                "indication-specific BRAF, tumor-sidedness, and treatment-line "
                "context; target RNA is not the assay"
            ),
        }
    if cancer_code in {"COAD", "READ"} and agent == "pembrolizumab":
        return {
            "requires_verified_alteration": True,
            "clinical_setting_note": (
                "Confirm unresectable or metastatic colorectal cancer and "
                "reconcile prior checkpoint therapy and immune toxicity."
            ),
            "eligibility_note": (
                "requires validated MSI-H/dMMR status and unresectable or "
                "metastatic colorectal cancer; reconcile prior checkpoint "
                "therapy and immune toxicity; RNA is not the MSI/MMR assay"
            ),
        }
    if cancer_code in {"COAD", "READ"} and any(
        name in agent
        for name in (
            "encorafenib",
            "tucatinib",
            "trastuzumab",
            "cetuximab",
            "panitumumab",
            "pembrolizumab",
        )
    ):
        return {"requires_verified_alteration": True}
    if cancer_code == "BLCA" and "erdafitinib" in agent:
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires a susceptible FGFR3 genetic alteration by an "
                "FDA-approved companion diagnostic and the label-specific "
                "prior-treatment setting"
            ),
        }
    if cancer_code == "BLCA" and "enfortumab vedotin" in agent:
        return {
            "agent": "enfortumab vedotin + pembrolizumab",
            "phase": "approved",
            "treatment_path_tier": "approved_standard",
            "line_of_therapy": "first_line",
            "indication": "locally advanced or metastatic urothelial carcinoma",
            "rationale": (
                "FDA-approved combination for locally advanced or metastatic "
                "urothelial carcinoma; NECTIN4 RNA is not an eligibility test"
            ),
            "eligibility_note": (
                "histology- and disease-setting-based approval; confirm clinical "
                "fitness and treatment context, not NECTIN4 RNA"
            ),
            "benefit_tier": "major_survival",
            "benefit_endpoint": (
                "EV-302 median OS 31.5 vs 16.1 months with platinum chemotherapy "
                "in previously untreated advanced urothelial cancer (886 patients)"
            ),
            "major_toxicities": "rash; peripheral neuropathy; hyperglycemia; immune-mediated adverse effects",
            "therapy_evidence_source": "FDA EV-302 approval review",
            "therapy_evidence_url": "https://www.fda.gov/drugs/resources-information-approved-drugs/fda-approves-enfortumab-vedotin-ejfv-pembrolizumab-locally-advanced-or-metastatic-urothelial-cancer",
            "therapy_evidence_note": "Trial-population result; not an individual survival prediction",
        }
    if cancer_code == "BLCA" and "trastuzumab deruxtecan" in agent:
        return {
            "phase": "approved",
            "treatment_path_tier": "approved_later_line",
            "line_of_therapy": "later_line_approved",
            "requires_verified_alteration": True,
            "indication": (
                "HER2-positive (IHC 3+) unresectable/metastatic solid tumor "
                "after prior systemic therapy"
            ),
            "eligibility_note": (
                "requires HER2 IHC 3+ by an authorized assay, prior systemic "
                "therapy, and no satisfactory alternative options"
            ),
        }
    if cancer_code == "BLCA" and agent == "avelumab":
        return {
            "line_of_therapy": "maintenance_after_first_line_platinum",
            "eligibility_note": (
                "for this maintenance pathway, confirm locally advanced/metastatic "
                "urothelial disease without progression after first-line platinum "
                "chemotherapy; reconcile prior checkpoint exposure and immune toxicity"
            ),
        }
    if cancer_code == "BLCA" and agent == "pembrolizumab":
        # FDA label section 1.7: these advanced-UC monotherapy settings do
        # not require a PD-L1 companion assay.
        return {
            "indication": "advanced urothelial carcinoma after platinum or when no platinum chemotherapy is suitable",
            "indication_biomarker": "histology_only",
            "treatment_path_tier": "approved_indication_matched",
            "requires_verified_alteration": False,
            "eligibility_note": (
                "confirm progression during/after platinum, recurrence within "
                "12 months of perioperative platinum, or ineligibility for any "
                "platinum chemotherapy; reconcile prior checkpoint therapy and "
                "immune toxicity; PD-L1 RNA or IHC is not required for these settings"
            ),
        }
    if cancer_code == "BRCA" and any(
        token in agent for token in ("olaparib", "talazoparib", "pembrolizumab")
    ):
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires clinically confirmed triple-negative disease; "
                "distinguish the high-risk early-stage perioperative regimen "
                "from unresectable recurrent/metastatic disease requiring "
                "PD-L1 CPS at least 10; confirm the chemotherapy combination "
                "and prior checkpoint therapy"
                if "pembrolizumab" in agent else
                "requires a qualifying germline BRCA1/2 variant and HER2-negative "
                "disease; confirm this agent's indication-specific disease stage "
                "and prior-treatment criteria"
            ),
        }
    if cancer_code == "BRCA" and agent:
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires the indication-specific clinical ER/PR/HER2, genomic, "
                "or companion-diagnostic result and treatment-line context; "
                "tumor RNA alone is not the eligibility assay"
            ),
        }
    if cancer_code == "PRAD" and agent == "enzalutamide":
        return {
            "eligibility_note": (
                "for this mCRPC pathway, confirm metastatic castration-resistant "
                "disease, continued medical/surgical castration, and prior "
                "AR-pathway therapy and response; review seizure/fall risk, "
                "cardiovascular risk, and drug interactions; AR RNA does not "
                "establish progression or castration resistance"
            ),
        }
    if cancer_code == "PRAD" and "ifinatamab deruxtecan" in agent:
        return {
            "phase": "phase_3",
            "therapy_evidence_source": "IDeate-Prostate01 (NCT06925737)",
            "therapy_evidence_url": "https://clinicaltrials.gov/study/NCT06925737",
            "treatment_path_tier": "late_clinical",
            "eligibility_note": (
                "active phase 3 mCRPC program; trial eligibility, prior therapy, "
                "and current recruiting site must be verified"
            ),
        }
    if cancer_code == "PRAD" and "xaluritamig" in agent:
        return {
            "phase": "phase_3",
            "therapy_evidence_source": "XALute (NCT06691984)",
            "therapy_evidence_url": "https://clinicaltrials.gov/study/NCT06691984",
            "treatment_path_tier": "late_clinical",
            "eligibility_note": (
                "phase 3 XALute (NCT06691984) was active but not recruiting "
                "when checked on 2026-10-06; this is a development-program "
                "direction, not an available enrollment slot; verify other "
                "cohorts, prior therapy, and current site availability"
            ),
        }
    if cancer_code == "PRAD" and "bpx-601" in agent:
        return {
            "phase": "phase_1",
            "treatment_path_tier": "trial_follow_up",
            "rationale": (
                "PSCA-directed CAR-T in the planned 2026 mCRPC study "
                "NCT07543055; the registry listed it as not yet recruiting at "
                "last curation, and the earlier NCT02744287 study was terminated"
            ),
            "eligibility_note": (
                "phase 1 trial follow-up; verify whether recruitment has opened "
                "and whether a site is available; requires protocol-specific "
                "mCRPC, prior-treatment, organ-function, and site eligibility; "
                "RNA can nominate follow-up but does not establish eligibility"
            ),
        }
    if cancer_code == "SARC_OS" and "trastuzumab deruxtecan" in agent:
        return {
            "requires_verified_alteration": True,
            "rationale": (
                "NCT04616560 was listed as suspended after its first stage "
                "completed accrual at last curation; do not treat it as an "
                "open osteosarcoma cohort"
            ),
            "eligibility_note": (
                "osteosarcoma use remains investigational; use clinical tissue "
                "HER2 assessment rather than RNA and check for an open successor "
                "study before considering trial follow-up"
            ),
        }
    if cancer_code == "PRAD" and any(
        token in agent for token in ("psma-617", "fapi-46")
    ):
        return {
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires protocol/label-specific molecular imaging and the "
                "appropriate disease and prior-treatment setting; RNA is not "
                "the eligibility assay"
            ),
        }
    return {}


def _current_therapy_supplement_rows(cancer_code: object) -> list[dict]:
    """Small current-study additions missing from the upstream disease table."""
    cancer_code = _clean_text(cancer_code).upper()
    if cancer_code == "SARC_OS":
        common = {
            "cancer_code": cancer_code,
            "symbol": "",
            "agent_class": "multikinase inhibitor",
            "phase": "off_label",
            "treatment_path_tier": "off_label",
            "line_of_therapy": "relapsed_refractory",
            "requires_verified_alteration": False,
            "indication": "recurrent, progressive metastatic osteosarcoma after chemotherapy",
            "eligibility_note": (
                "sarcoma specialist review only if recurrent/progressive disease "
                "after chemotherapy is confirmed; assess resectability, prior "
                "treatments, organ function, blood pressure, and toxicity; "
                "not a replacement for surgery and initial multiagent chemotherapy"
            ),
            "benefit_tier": "modest",
            "toxicity_tier": "high",
            "therapy_evidence_transfer": "disease_matched",
        }
        return [
            {
                **common,
                "agent": "regorafenib",
                "benefit_tier": "meaningful_pfs",
                "rationale": "randomized phase 2 evidence in recurrent osteosarcoma",
                "benefit_endpoint": "SARC024 median PFS 3.6 vs 1.7 months with placebo (42 patients)",
                "major_toxicities": "grade 3-4 treatment-related events in 64% of 22 treated patients; hypertension; hand-foot toxicity; gastrointestinal perforation",
                "therapy_evidence_source": "SARC024",
                "therapy_evidence_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7799443/",
                "therapy_evidence_note": "PFS benefit; an overall-survival benefit was not established",
            },
            {
                **common,
                "agent": "cabozantinib",
                "rationale": "single-arm phase 2 CABONE evidence in advanced osteosarcoma",
                "benefit_endpoint": "CABONE 6-month response 12% and non-progression 33% (42 evaluable osteosarcoma patients)",
                "major_toxicities": "hypophosphatemia; liver enzyme elevation; hand-foot toxicity; neutropenia; pneumothorax",
                "therapy_evidence_source": "CABONE",
                "therapy_evidence_url": "https://pubmed.ncbi.nlm.nih.gov/32078813/",
                "therapy_evidence_note": "Single-arm study; no randomized survival comparison",
            },
        ]
    if cancer_code == "NUTM":
        return [
            {
                "cancer_code": "NUTM",
                "symbol": "",
                "agent": "ZEN003694 + abemaciclib",
                "phase": "phase_1",
                "source": "NCT05372640",
                "indication": "metastatic or unresectable NUT carcinoma",
                "rationale": (
                    "recruiting NUT-carcinoma cohort in NCT05372640; dual BET "
                    "and CDK4/6 strategy"
                ),
                "treatment_path_tier": "trial_follow_up",
                "requires_verified_alteration": False,
                "eligibility_note": (
                    "requires confirmed NUT carcinoma plus protocol-specific "
                    "age, disease-setting, prior-treatment, organ-function, and "
                    "site eligibility; verify live recruiting status"
                ),
            }
        ]
    if cancer_code == "BRCA":
        parp_common = {
            "phase": "approved",
            "indication": (
                "germline BRCA-mutated, HER2-negative breast cancer in the "
                "label-specific disease setting"
            ),
            "rationale": (
                "approved PARP-inhibitor pathway omitted from the upstream "
                "expression-target panel"
            ),
            "treatment_path_tier": "approved_indication_matched",
            "requires_verified_alteration": True,
            "eligibility_note": (
                "requires a deleterious or suspected deleterious germline BRCA "
                "result from an authorized clinical assay plus HER2 and "
                "disease-setting eligibility; tumor RNA is not the assay"
            ),
        }
        return [
            {
                "cancer_code": "BRCA",
                "symbol": gene,
                "agent": "olaparib / talazoparib",
                **parp_common,
            }
            for gene in ("BRCA1", "BRCA2")
        ] + [
            {
                "cancer_code": "BRCA",
                "symbol": "CD274",
                "agent": "pembrolizumab + chemotherapy",
                "phase": "approved",
                "indication": (
                    "locally recurrent unresectable or metastatic TNBC with "
                    "PD-L1 CPS >=10"
                ),
                "rationale": (
                    "approved TNBC immunotherapy pathway; PD-L1 RNA does not "
                    "replace the companion IHC assay"
                ),
                "treatment_path_tier": "approved_indication_matched",
                "requires_verified_alteration": True,
                "eligibility_note": (
                    "requires clinically confirmed TNBC and PD-L1 CPS >=10 by "
                    "an FDA-approved test in this metastatic setting; separate "
                    "early-stage TNBC eligibility is treatment-context based"
                ),
            }
        ]
    if cancer_code == "PRAD":
        return [
            {
                "cancer_code": "PRAD",
                "symbol": "PTEN",
                "agent": "capivasertib + abiraterone + prednisone",
                "indication_biomarker": "clinical_target_assay",
                "clinical_assay_criteria": [{
                    "kind": "ihc", "analyte": "PTEN", "label": "PTEN deficiency by IHC",
                    "positive_results": ["lost", "deficient"],
                    "negative_results": ["retained", "not_deficient"],
                    "accepted_test_ids": ["FDA:P250031"], "specimen_type": "tissue",
                    "source": "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpma/pma.cfm?id=P250031",
                }],
                "phase": "approved",
                "indication": (
                    "PTEN-deficient metastatic androgen-pathway-modulation-"
                    "naive or -sensitive prostate cancer"
                ),
                "rationale": (
                    "FDA-approved 2026 pathway for clinically PTEN-deficient "
                    "metastatic hormone-sensitive disease"
                ),
                "treatment_path_tier": "approved_indication_matched",
                "requires_verified_alteration": True,
                "eligibility_note": (
                    "requires PTEN deficiency by the authorized VENTANA PTEN "
                    "SP218 tissue IHC assay plus the label-specific metastatic "
                    "hormone-sensitive setting; PTEN RNA is not the assay"
                ),
                "clinical_setting_note": (
                    "confirm the label-specific metastatic hormone-sensitive "
                    "setting, prior androgen-pathway treatment and response, "
                    "and fitness for the capivasertib combination"
                ),
            },
            {
                "cancer_code": "PRAD",
                "symbol": "BRCA2",
                "agent": "niraparib + abiraterone + prednisone",
                "phase": "approved",
                "indication": "BRCA2-mutated metastatic castration-sensitive prostate cancer",
                "rationale": (
                    "FDA-approved 2025 BRCA2-directed pathway in mCSPC"
                ),
                "treatment_path_tier": "approved_indication_matched",
                "requires_verified_alteration": True,
                "eligibility_note": (
                    "requires deleterious or suspected deleterious BRCA2 by an "
                    "FDA-approved test plus the label-specific mCSPC setting"
                ),
            },
            *[
                {
                    "cancer_code": "PRAD",
                    "symbol": gene,
                    "agent": "olaparib + abiraterone + prednisone",
                    "phase": "approved",
                    "indication": "BRCA-mutated metastatic castration-resistant prostate cancer",
                    "rationale": (
                        "approved BRCA-directed PARP plus androgen-pathway "
                        "combination in mCRPC"
                    ),
                    "treatment_path_tier": "approved_indication_matched",
                    "requires_verified_alteration": True,
                    "eligibility_note": (
                        "requires deleterious or suspected deleterious BRCA by "
                        "an FDA-approved companion diagnostic plus the "
                        "label-specific mCRPC setting"
                    ),
                }
                for gene in ("BRCA1", "BRCA2")
            ],
        ]
    return []


def therapy_filter_note(target_row) -> str:
    """Return why an inapplicable therapy row should be hidden from reports.

    This is deliberately report-layer filtering. Pirlygenes owns the source
    curation table, but trufflepig should not present known-withdrawn or
    miscited disease-specific rows or diagnostic tracers as active therapies
    while the upstream release catches up.
    """
    if target_row is None or not hasattr(target_row, "get"):
        return ""
    cancer_code = _clean_text(target_row.get("cancer_code")).upper()
    symbol = _clean_text(target_row.get("symbol")).upper()
    agent = _clean_text(target_row.get("agent")).lower()
    indication = _clean_text(target_row.get("indication")).lower()
    for rule in _THERAPY_FILTER_RULES:
        if cancer_code != rule["cancer_code"]:
            continue
        if symbol != rule["symbol"]:
            continue
        if rule["agent_contains"] not in agent:
            continue
        if not any(term in indication for term in rule["indication_contains"]):
            continue
        return rule["note"]
    return ""


def therapy_withdrawal_note(target_row) -> str:
    """Return only current-market withdrawal notes for stale therapy rows."""
    note = therapy_filter_note(target_row)
    return note if "withdrawn" in note else ""


def filter_current_therapy_targets(targets_df):
    """Apply current clinical curation; invalid corrections must fail visibly."""
    if targets_df is None:
        return None
    import pandas as pd

    keep = [
        not therapy_filter_note(row)
        for row in targets_df.to_dict("records")
    ]
    # Curation can replace text placeholders with booleans or assay records.
    current = targets_df.loc[keep].astype(object).reset_index(drop=True)
    for index, row in current.iterrows():
        for column, value in _current_therapy_row_overrides(row).items():
            if column not in current.columns:
                # These public metadata fields use an empty string for rows
                # without an override. Keep object dtype for structured assay
                # records and boolean gates under pandas string inference.
                default = "" if column in {
                    "clinical_assay_criteria", "requires_verified_alteration"
                } else None
                current[column] = pd.Series(default, index=current.index, dtype=object)
            elif not pd.api.types.is_object_dtype(current[column].dtype):
                current[column] = current[column].astype(object)
            current.at[index, column] = value
    return current


@lru_cache(maxsize=1)
def _cancer_registry_display_names():
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        df = cancer_type_registry()
    except Exception:
        return {}

    mapping = {}
    for _, row in df.iterrows():
        code = _clean_text(row.get("code"))
        if not code:
            continue
        name = _clean_text(row.get("name"))
        subtype_key = _clean_text(row.get("subtype_key"))
        if name:
            mapping[code] = name.split("(")[0].strip()
        elif subtype_key:
            mapping[code] = subtype_key.replace("_", " ").strip()
    return mapping


@lru_cache(maxsize=1)
def _cancer_registry_parent_codes():
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        df = cancer_type_registry()
    except Exception:
        return {}
    return {
        _clean_text(row.get("code")): _clean_text(row.get("parent_code"))
        for _, row in df.iterrows()
        if _clean_text(row.get("code"))
    }


def cancer_code_display_name(code, fallback=None):
    text = _clean_text(code)
    if not text:
        return _clean_text(fallback) or "this cancer type"
    reg_name = _cancer_registry_display_names().get(text)
    if reg_name:
        return reg_name
    fallback_text = _clean_text(fallback)
    if fallback_text:
        return fallback_text
    return text.replace("_", " ").strip()


def mismatch_repair_rna_model_state(mmr: dict) -> str:
    """Expose disagreement hidden by the ensemble mean; never a clinical call."""
    import math

    def valid(value):
        return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1

    probability = mmr.get("msi_probability")
    threshold = mmr.get("decision_threshold", 0.5)
    if not valid(probability) or not valid(threshold):
        return ""
    members = [row.get("msi_probability") for row in mmr.get("member_probabilities", [])]
    if members and (not all(valid(p) for p in members) or len({p >= threshold for p in members}) > 1):
        return "Discordant"
    return "MSI-like" if probability >= threshold else "MSS-like"


def mismatch_repair_channel_matches_report(channel, active_code) -> bool:
    """Whether an MMR evidence channel belongs to the active report scope.

    MMR votes are orthogonal molecular-state context, not cancer-type calls.
    A retained CRC/UCEC/STAD alternative must not leak an MSI/MMR statement into
    a report for an unrelated final diagnosis. Sibling entities are only allowed
    when the channel itself declares that broader context, e.g. CRC for COAD/READ.
    """

    if not isinstance(channel, dict):
        return False
    active = _clean_text(active_code)
    candidate = _clean_text(channel.get("candidate_code"))
    if not active or not candidate:
        return False
    details = channel.get("details") or {}
    if not isinstance(details, dict):
        details = {}
    mmr = details.get("mismatch_repair") or {}
    if not isinstance(mmr, dict):
        mmr = {}
    context_group = _clean_text(mmr.get("context_group"))
    return cancer_codes_context_compatible(
        active,
        candidate,
        context_code=context_group,
    )


def _mismatch_repair_channel_priority(channel, active_code) -> int | None:
    if not isinstance(channel, dict):
        return None
    if channel.get("role") != "hierarchical_mismatch_repair_vote":
        return None
    details = channel.get("details") or {}
    if not isinstance(details, dict):
        return None
    mmr = details.get("mismatch_repair") or {}
    if not isinstance(mmr, dict):
        return None
    p_msi = mmr.get("msi_probability")
    if not isinstance(p_msi, (int, float)):
        return None
    if not mismatch_repair_channel_matches_report(channel, active_code):
        return None

    active = _clean_text(active_code)
    candidate = _clean_text(channel.get("candidate_code"))
    label_space = _clean_text(details.get("label_space"))
    priority = 8 if candidate == active else 2
    if label_space == "learned_mismatch_repair_release_ensemble":
        priority += 4
    if channel.get("status") in {"admission_context", "informative"}:
        priority += 1
    return priority


def select_mismatch_repair_channel_for_report(channels, active_code) -> dict:
    """Pick the MMR channel that belongs to the active report scope."""

    best: tuple[int, dict] | None = None
    for channel in channels or []:
        priority = _mismatch_repair_channel_priority(channel, active_code)
        if priority is None:
            continue
        if best is None or priority > best[0]:
            best = (priority, channel)
    return dict(best[1]) if best else {}


def subtype_curation_scope_note(
    panel_code,
    *,
    panel_subtype=None,
    base_code=None,
    base_name=None,
    noun="therapy evidence",
):
    panel_name = cancer_code_display_name(panel_code).lower()
    base_label = cancer_code_display_name(base_code, fallback=base_name).lower()
    subtype_label = _clean_text(panel_subtype).replace("_", " ").lower()
    if subtype_label:
        focus = (
            subtype_label
            if subtype_label.endswith(panel_name)
            else f"{subtype_label} {panel_name}".strip()
        )
    else:
        focus = panel_name
    if not base_label or focus == base_label:
        return f"Using {focus}-specific {noun}."
    parents = _cancer_registry_parent_codes()
    panel_text = _clean_text(panel_code)
    base_text = _clean_text(base_code)
    if (
        not subtype_label
        and panel_text
        and base_text
        and parents.get(base_text) == panel_text
    ):
        return (
            f"Using parent {panel_name} {noun}; no separate {base_label} "
            "curation list is available."
        )
    return f"Using {focus}-specific {noun} rather than the broader {base_label} list."


def tumor_attribution_context(row):
    """Summarize how securely a row stays tumor-attributed."""
    observed = _safe_float(row.get("observed_tpm"), 0.0)
    mid_tpm = _safe_float(row.get("attr_tumor_tpm"), 0.0)
    low_tpm = _safe_float(row.get("attr_tumor_tpm_low"), mid_tpm)
    high_tpm = _safe_float(row.get("attr_tumor_tpm_high"), mid_tpm)
    mid_frac = _safe_float(row.get("attr_tumor_fraction"), 0.0)
    low_frac = _safe_float(row.get("attr_tumor_fraction_low"), mid_frac)
    high_frac = _safe_float(row.get("attr_tumor_fraction_high"), mid_frac)
    support_fraction = _safe_float(
        row.get("attr_support_fraction"),
        1.0 if (mid_tpm >= 1.0 and mid_frac >= 0.30) else 0.0,
    )
    low_tpm, mid_tpm, high_tpm = sorted(
        [max(0.0, low_tpm), max(0.0, mid_tpm), max(0.0, high_tpm)]
    )
    low_frac, mid_frac, high_frac = sorted(
        [
            max(0.0, min(1.0, low_frac)),
            max(0.0, min(1.0, mid_frac)),
            max(0.0, min(1.0, high_frac)),
        ]
    )
    support_fraction = max(0.0, min(1.0, support_fraction))

    # Old saved analyses may still contain the retired numerical ceiling.
    # Never interpret that ceiling as evidence for either RNA source.
    legacy_cap = _truthy(row.get("low_purity_cap_applied"))
    low_purity = (
        _truthy(row.get("attribution_low_purity"))
        or _truthy(row.get("sample_low_purity"))
    )
    source_uncertain = (
        legacy_cap or low_purity or _truthy(row.get("matched_normal_over_predicted"))
    )
    lineage_status = _clean_text(row.get("same_lineage_scenario_status"))
    if lineage_status:
        source_uncertain = True
    notes = []
    if lineage_status == "scenario_dependent":
        notes.append("tumor source becomes material only under some same-lineage allocations")
    elif lineage_status == "stable_material":
        notes.append("tumor signal remains material across the modeled same-lineage allocations")
    elif lineage_status == "not_material":
        notes.append("tumor signal is not material across the modeled same-lineage allocations")
    if _truthy(row.get("matched_normal_over_predicted")):
        notes.append(
            "the external tissue reference predicts more RNA than was measured"
        )
    if low_purity or legacy_cap:
        notes.append(
            "low estimated tumor fraction — the tumor expression estimate is less certain "
            "(small tumor fraction amplifies attribution noise)"
        )
    source_marker = _truthy(row.get("source_marker_non_tumor_prior"))
    source_marker_compartment = _clean_text(row.get("source_marker_compartment"))
    if source_marker:
        notes.append(
            f"{source_marker_compartment or 'non-tumor lineage'} prior is active"
        )
    if _truthy(row.get("tme_explainable")) and support_fraction < 1.0:
        notes.append("non-tumor tissue explanations remain plausible")
    if _truthy(row.get("tme_dominant")) and not legacy_cap:
        notes.append("most fitted signal remains non-tumor")

    if legacy_cap:
        tier = "mixed_source"
        label = "tumor source uncertain"
        summary = "RNA does not reliably distinguish tumor from non-tumor sources"
    elif lineage_status == "scenario_dependent":
        tier = "mixed_source"
        label = "scenario-dependent source"
        summary = "tumor attribution changes across same-lineage allocations"
    elif high_tpm < 1.0 or high_frac < 0.30 or _truthy(row.get("tme_dominant")):
        tier = "background_dominant"
        label = "mostly background"
        summary = "non-tumor compartments remain the simpler explanation"
    elif (
        low_tpm >= 1.0
        and low_frac >= 0.30
        and support_fraction >= 0.67
        and not _truthy(row.get("matched_normal_over_predicted"))
        and not source_marker
        and not source_uncertain
    ):
        tier = "tumor_supported"
        label = "mostly tumor"
        summary = "estimated tumor signal stays material across the range"
    else:
        tier = "mixed_source"
        label = "mixed tumor and background"
        summary = "both tumor and benign/background sources remain plausible"

    quantifiable = not source_uncertain and mid_tpm > 0 and mid_frac > 0
    if lineage_status:
        band = (
            f"operating {mid_tpm:.0f} estimated tumor TPM; same-lineage stress "
            f"range {low_tpm:.0f}-{high_tpm:.0f}"
        )
    elif source_uncertain:
        band = "tumor contribution uncertain"
    elif observed > 0:
        band = (
            f"{mid_tpm:.0f} estimated tumor TPM (RNA model; "
            f"model interval {low_tpm:.0f}-{high_tpm:.0f}; "
            f"{mid_frac:.0%} tumor, {low_frac:.0%}-{high_frac:.0%} interval)"
        )
    else:
        band = f"{mid_tpm:.0f} estimated tumor TPM (RNA model)"

    return {
        "tier": tier,
        "label": label,
        "summary": summary,
        "notes": notes,
        "band": band,
        "observed_tpm": observed,
        "attr_tumor_tpm": mid_tpm,
        "attr_tumor_tpm_low": low_tpm,
        "attr_tumor_tpm_high": high_tpm,
        "attr_tumor_fraction": mid_frac,
        "attr_tumor_fraction_low": low_frac,
        "attr_tumor_fraction_high": high_frac,
        "attr_support_fraction": support_fraction,
        "source_uncertain": source_uncertain,
        "same_lineage_scenario_status": lineage_status,
        "quantifiable": quantifiable,
    }


def context_expression_context(row):
    """Return the broader tumor-context expression range.

    This is intentionally separate from ``tumor_attribution_context``:
    ``tumor_cell_tpm`` / ``median_est`` can remain useful for cohort-context
    and pathway reasoning, but it does not identify the expressing cells as
    tumor when the source attribution says background-dominant.
    """
    mid_tpm = _safe_float(
        row.get("tumor_cell_tpm"),
        _safe_float(row.get("median_est"), _safe_float(row.get("observed_tpm"), 0.0)),
    )
    low_tpm = _safe_float(
        row.get("tumor_cell_tpm_low"),
        _safe_float(row.get("est_1"), mid_tpm),
    )
    high_tpm = _safe_float(
        row.get("tumor_cell_tpm_high"),
        _safe_float(row.get("est_9"), mid_tpm),
    )
    low_tpm, mid_tpm, high_tpm = sorted(
        [max(0.0, low_tpm), max(0.0, mid_tpm), max(0.0, high_tpm)]
    )
    return {
        "context_tpm": mid_tpm,
        "context_tpm_low": low_tpm,
        "context_tpm_high": high_tpm,
    }


def context_expression_band_cell(row):
    ctx = context_expression_context(row)
    if abs(ctx["context_tpm_low"] - ctx["context_tpm_high"]) < 0.5:
        return f"{ctx['context_tpm']:.0f}"
    return (
        f"{ctx['context_tpm']:.0f} "
        f"({ctx['context_tpm_low']:.0f}-{ctx['context_tpm_high']:.0f})"
    )


def tpm_semantics_note(purpose: str = "unknown") -> str:
    """Shared reader-facing key for measurements, model outputs, and references."""
    if purpose == "research":
        return (
            "**Expression provenance key:** Sample bulk TPM (measured) is RNA abundance "
            "in the analyzed specimen. Sample tumor-attributed TPM (estimated by RNA model), "
            "Sample context TPM (RNA model estimate), and Estimated tumor fraction "
            "are estimates from bulk-RNA decomposition, not measurements of purified "
            "tumor cells. Cancer-cohort percentile (external reference panel) and "
            "Healthy-tissue expression (external reference panel) compare the sample "
            "with external reference cohorts. Expected lineage-normal contribution (external "
            "reference panel; estimated by RNA model; not specimen-matched) is a modeled "
            "component, not a separately measured matched normal sample. "
            "Context TPM supports pathway comparisons but does not establish tumor "
            "origin; RNA alone does not establish clinical assay eligibility."
        )
    return (
        "**Expression provenance key:** Patient bulk TPM (measured) is RNA abundance "
        "in the mixed specimen. Patient tumor-attributed TPM (estimated by RNA model), "
        "Patient context TPM (RNA model estimate), and Estimated tumor fraction "
        "are estimates from bulk-RNA decomposition, not measurements of purified "
        "tumor cells. Cancer-cohort percentile (external reference panel) and "
        "Healthy-tissue expression (external reference panel) compare the sample "
        "with other specimens. Expected lineage-normal contribution (external "
        "reference panel; estimated by RNA model; not patient-matched) is a modeled "
        "component, not a separately measured normal sample from this patient. "
        "Context TPM supports pathway comparisons but does not establish tumor "
        "origin; RNA alone does not establish clinical assay eligibility."
    )


_IMMUNE_CHECKPOINT_AGENTS = re.compile(
    r"\b("
    r"pembrolizumab|nivolumab|ipilimumab|dostarlimab|relatlimab|"
    r"atezolizumab|avelumab|durvalumab"
    r")\b",
    re.IGNORECASE,
)
_TARGET_EXPRESSION_INDICATION = re.compile(
    r"\b(pd[- ]?l1|pd[- ]?1|cps|tps|ihc|overexpress|expression|expressing)\b",
    re.IGNORECASE,
)
_CLINICAL_TARGET_ASSAY_INDICATION = re.compile(
    r"(?:\b(?:ihc|fish|companion\s+diagnostic|protein\s+expression|"
    r"(?<!co-)expression|overexpress(?:ion|ing)?|(?<!co-)expressing|"
    r"positive|cps|tps)\b|"
    r"\b(?:her2|er|hr|pd[- ]?l1|mage[- ]?a4|prame|psca|ceacam5|"
    r"b7[- ]?h3)\s*[+-](?![a-z]))",
    re.IGNORECASE,
)
_MUTATION_INDICATION = re.compile(
    r"(?:\b("
    r"mutation|mutated|mutant|alteration|altered|v600|[a-z]\d{2,4}[a-z]|"
    r"exon\s*\d+|fusion|rearrangement|amplification|amplified|amp|kdd|"
    r"kinase\s+domain\s+duplication|internal\s+tandem\s+duplication|itd|"
    r"brca[- ]?(?:mut|mutation)"
    r")\b)",
    re.IGNORECASE,
)
_WILDTYPE_INDICATION = re.compile(
    r"\b(?:wild[- ]?type|ras[- ]?wt|ras\s+wt)\b",
    re.IGNORECASE,
)
# Supplied alteration classes a molecular therapy requirement can accept.
_SEQUENCE_VARIANT_TYPES = frozenset({"mutation", "loss", "kdd", "internal_tandem_duplication"})
_MOLECULAR_VARIANT_TYPES = _SEQUENCE_VARIANT_TYPES | {"fusion", "amplification"}
_STRUCTURAL_VARIANT_TYPES = _MOLECULAR_VARIANT_TYPES - {"mutation"}
# An indication naming a mutation rather than any alteration of the gene.
_MUTATION_SPECIFIC_ROW_TEXT = re.compile(
    r"\bmut(?:ant|ated|ation|ations)?\b|\bexon\s*\d+\b|\b[a-z]\d{2,4}[a-z]\b|\bv600[a-z]?\b",
    re.IGNORECASE,
)
_NAMED_EXON_EVENT = re.compile(r"\bexon\s*(\d+)\b", re.IGNORECASE)
_NAMED_PROTEIN_CHANGE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Z][a-z]{2}|[A-Za-z])[1-9]\d+"
    r"(?:[A-Z][a-z]{2}|[A-Za-z*])(?![A-Za-z0-9])"
)
_NAMED_EXON_QUALIFIERS = {
    "skipping": re.compile(r"\bskip(?:ping|ped)?\b", re.IGNORECASE),
    "insertion": re.compile(r"\bins(?:ert(?:ion|ed)?)?\b", re.IGNORECASE),
    "deletion": re.compile(r"\bdel(?:et(?:ion|ed)?)?\b", re.IGNORECASE),
}
_BROAD_ALTERATION_TEXT = re.compile(r"\b(?:alteration|altered)\b", re.IGNORECASE)
_MSI_HIGH_INDICATION = re.compile(
    r"\b(msi[- ]?h|msi[- ]?high|dmmr|deficient\s+mmr|mismatch\s+repair\s+deficien)",
    re.IGNORECASE,
)
_MMR_PROFICIENT = re.compile(
    r"\b(pmmr|mmr[- ]?proficient|mismatch\s+repair\s+proficient|mss|msi[- ]?stable)\b",
    re.IGNORECASE,
)
_HISTOLOGY_ONLY_THERAPY_CONTEXT = re.compile(
    r"\b("
    r"chemo(?:therapy)?\s+backbone|"
    r"standard[^.;,]*chemo|"
    r"risk[- ]?stratified\s+intensity"
    r")\b",
    re.IGNORECASE,
)
_HISTOLOGY_ONLY_AGENTS = re.compile(
    r"\b("
    r"enfortumab\s+vedotin|sacituzumab\s+govitecan|enzalutamide|apalutamide|"
    r"cabozantinib"
    r")\b",
    re.IGNORECASE,
)
_IMAGING_GATED_AGENTS = re.compile(
    r"\b(?:177lu|225ac|lutetium|actinium)[- ]?(?:psma|fapi)|"
    r"\[(?:177lu|225ac)\].*(?:psma|fapi)",
    re.IGNORECASE,
)


def indication_biomarker(target_row) -> str:
    """Return the typed biomarker that gates a curated therapy row.

    The CSV may eventually carry an explicit ``indication_biomarker`` column.
    Until then this central inference prevents report renderers from treating
    histology/MSI/TMB/mutation-gated therapies as if target RNA expression were
    the approval criterion.
    """
    explicit = _clean_text(
        target_row.get("indication_biomarker") if hasattr(target_row, "get") else None
    ).lower()
    if explicit:
        return explicit

    text = " ".join(
        _clean_text(target_row.get(key))
        for key in ("indication", "rationale", "agent", "agent_class")
        if hasattr(target_row, "get")
    )
    low = text.lower()
    cancer_code = _clean_text(
        target_row.get("cancer_code") if hasattr(target_row, "get") else ""
    ).upper()
    agent_class = _agent_class_text(target_row)
    agent = _clean_text(target_row.get("agent") if hasattr(target_row, "get") else "")
    agent_low = agent.lower()
    symbol = canonical_target_symbol(
        target_row.get("symbol") if hasattr(target_row, "get") else ""
    )
    if cancer_code == "PRAD" and "ifinatamab deruxtecan" in agent_low:
        # The current mCRPC phase 3 program is selected by disease and treatment
        # history, not by a B7-H3 companion assay.  CD276 RNA can prioritize the
        # row biologically, but it is not an eligibility biomarker.
        return "histology_only"
    if cancer_code == "NUTM" and "small_molecule" in agent_class:
        # BET/EP300/HDAC studies are scoped to an established NUT carcinoma
        # diagnosis, not to an arbitrary alteration in the row's drug-target
        # gene. In particular, a BRD4 fusion with a non-NUTM1 partner must not
        # masquerade as the defining NUTM1 rearrangement.
        return "histology_only"
    if cancer_code == "ADCC" and "lenvatinib" in agent_low:
        return "histology_only"
    if _IMAGING_GATED_AGENTS.search(agent):
        return "imaging"
    if _MSI_HIGH_INDICATION.search(low) and not _MMR_PROFICIENT.search(low):
        return "msi_high"
    if "tmb" in low or "tumor mutational burden" in low:
        return "tmb_high"
    if _WILDTYPE_INDICATION.search(text):
        return "wildtype"
    if _MUTATION_INDICATION.search(text):
        return "mutation"
    if _CLINICAL_TARGET_ASSAY_INDICATION.search(text):
        return "clinical_target_assay"
    if _HISTOLOGY_ONLY_AGENTS.search(agent):
        return "histology_only"
    if _TARGET_EXPRESSION_INDICATION.search(text):
        return "target_expression"
    if _HISTOLOGY_ONLY_THERAPY_CONTEXT.search(
        low
    ) and not _TARGET_EXPRESSION_INDICATION.search(low):
        return "histology_only"

    if _IMMUNE_CHECKPOINT_AGENTS.search(
        agent
    ) and not _TARGET_EXPRESSION_INDICATION.search(text):
        return "histology_only"
    if not symbol and agent:
        return "histology_only"

    return "target_expression"


def indication_biomarker_label(target_row) -> str:
    biomarker = indication_biomarker(target_row)
    return {
        "target_expression": "target expression",
        "msi_high": "MSI-H / dMMR",
        "tmb_high": "TMB-high",
        "mutation": "mutation / fusion / amplification",
        "wildtype": "required wild-type molecular status",
        "clinical_target_assay": "validated protein / companion-assay",
        "imaging": "required imaging",
        "histology_only": "histology indication",
    }.get(biomarker, biomarker.replace("_", " "))


def expression_independent_indication(target_row) -> bool:
    return indication_biomarker(target_row) != "target_expression"


def expression_independent_interpretation(target_row) -> str:
    label = indication_biomarker_label(target_row)
    if indication_biomarker(target_row) == "histology_only":
        return "target expression is not the eligibility criterion — confirm clinical eligibility"
    status_suffix = "" if label.endswith("status") else " status"
    return (
        "target expression is not the eligibility criterion — "
        f"confirm {label}{status_suffix}"
    )


def expression_independent_rna_context(expression_row, *, observation_state="unknown") -> str:
    """Explain RNA values when eligibility does not depend on target expression."""
    from .report_language import render_report_paragraph

    observation = target_rna_observation(expression_row)
    if expression_row is None:
        observation["state"] = observation_state
    return render_report_paragraph("rna_observation", **observation, context_only=True)


def target_observation_state(sym, ranges_df) -> str:
    """Three-state observation classifier for a target symbol.

    Returns one of:
      ``"below_detection"`` — symbol is in the input file but produced no
          row in ``ranges_df`` (TPM below the ``< 0.01`` filter in
          ``estimate_tumor_expression_ranges``). This is an RNA observation,
          not a validated clinical negative or evidence of absent protein.
      ``"not_in_input"``   — symbol is *not* in the input file at all.
          Clinically: a coverage gap, not biology.
      ``"unknown"``        — input-symbol set was not attached to
          ``ranges_df`` (legacy callers, malformed DataFrame). Conservative
          fall-through that preserves the historical "not measured" label.
    """
    sym = canonical_target_symbol(sym)
    if not isinstance(sym, str) or sym in ("", "—"):
        return "unknown"
    input_syms = getattr(ranges_df, "attrs", {}).get("sample_input_symbols")
    if input_syms is None:
        return "unknown"
    # Test membership instead of canonicalizing the whole input on every call;
    # an input file may label the target by its curated alias (MAGE-A4).
    aliases = {"MAGEA4": ("MAGE-A4",), "ERBB2": ("HER2",)}
    present = sym in input_syms or any(alias in input_syms for alias in aliases.get(sym, ()))
    return "below_detection" if present else "not_in_input"


def target_rna_observation(expression_row=None, *, symbol="", ranges_df=None) -> dict:
    """Return RNA observation state and a finite nonnegative bulk TPM, if available.

    An absent row uses input coverage. Invalid supplied values are unresolved,
    never converted to measured zero or accepted as RNA support.
    """
    import math

    if expression_row is None:
        return {"state": target_observation_state(symbol, ranges_df), "observed_tpm": None}
    raw = expression_row.get("observed_tpm")
    if raw is None:
        return {"state": "unknown", "observed_tpm": None}
    try:
        observed = float(raw)
    except (TypeError, ValueError):
        return {"state": "invalid", "observed_tpm": None}
    if not math.isfinite(observed) or observed < 0:
        return {"state": "invalid", "observed_tpm": None}
    return {"state": "below_detection" if observed < 0.01 else "measured", "observed_tpm": observed}


def format_missing_observation_cell(state: str) -> str:
    """Render the bulk-TPM cell for a target with no ``ranges_df`` row.

    Mirrors the three states from :func:`target_observation_state`.
    """
    if state == "below_detection":
        return "0.0 (below detection)"
    if state == "not_in_input":
        return "*not in input*"
    return "*not measured*"


def format_missing_observation_interp(state: str) -> str:
    """Render the interpretation-cell phrase for a target with no row."""
    if state == "below_detection":
        return "below detection (bulk TPM ≈ 0)"
    if state == "not_in_input":
        return "gene symbol not present in input file (coverage gap)"
    return "not measured"


def supplied_variants_for_gene(analysis, gene: str) -> list[dict]:
    """Return supplied variant records matching a target gene symbol."""
    from .variants import variant_evidence_for_gene

    if not isinstance(analysis, dict):
        return []
    wanted = _clean_text(gene).upper()
    if not wanted:
        return []
    return variant_evidence_for_gene(analysis, wanted)


def required_protein_changes_for_therapy(target_row) -> tuple[str, ...]:
    """Exact protein requirements for a curated drug, target and disease scope.

    A structured ``required_protein_changes`` row value takes precedence over the
    packaged drug table (``therapy-protein-change-requirements.csv``). Curated
    spellings are normalized. A token that is not a protein substitution is kept
    verbatim, so the requirement stays visible and no supplied variant can
    satisfy it, instead of failing the whole report.
    """
    from .variants import normalize_protein_substitution
    from .therapeutic_agents import protein_change_requirement_for_therapy

    if not hasattr(target_row, "get"):
        return ()
    gene = canonical_target_symbol(target_row.get("symbol"))
    explicit = target_row.get("required_protein_changes")
    raw = explicit if isinstance(explicit, (tuple, list)) else _clean_text(explicit).split(";")
    tokens = [token for token in (_clean_text(value) for value in raw) if token]
    if tokens:
        alleles = []
        for token in tokens:
            allele = normalize_protein_substitution(token, gene=gene)
            if not allele:
                _warn_unparsed_protein_change(token)
            alleles.append(allele or token)
        return tuple(dict.fromkeys(alleles))
    requirement = protein_change_requirement_for_therapy(
        target_row.get("agent"), gene, target_row.get("cancer_code")
    )
    return requirement.alleles if requirement else ()


@lru_cache(maxsize=None)
def _warn_unparsed_protein_change(token: str) -> None:
    logger.warning(
        "Curated required_protein_changes value %r is not a protein substitution; "
        "the requirement is kept and no supplied variant can satisfy it.",
        token,
    )


def _protein_changes_in_text(text: str, gene: str) -> set[str]:
    """Exact protein substitutions named in curated or observed event text."""
    from .variants import normalize_protein_substitution

    return {
        normalized
        for match in _NAMED_PROTEIN_CHANGE.finditer(text)
        if (normalized := normalize_protein_substitution(match.group(0), gene=gene))
    }


def _matching_named_mutation_events(
    requirement_text: str, records: list[dict], gene: str
) -> list[dict] | None:
    """Match a named exon/protein event, or return ``None`` when none is named.

    A same-gene coarse variant class cannot establish a specifically named
    event. Exact genomic splice variants that do not state the resulting exon
    event therefore remain unresolved, which is safer than inferring it here.
    """
    required_exons = set(_NAMED_EXON_EVENT.findall(requirement_text))
    required_proteins = _protein_changes_in_text(requirement_text, gene)
    if not required_exons and not required_proteins:
        return None
    required_qualifiers = {
        name
        for name, pattern in _NAMED_EXON_QUALIFIERS.items()
        if pattern.search(requirement_text)
    }
    matched = []
    for record in records:
        observed = " ".join(
            _clean_text(record.get(key))
            for key in ("variant", "raw_name")
        )
        if required_exons and not required_exons.intersection(
            _NAMED_EXON_EVENT.findall(observed)
        ):
            continue
        if required_qualifiers and not all(
            _NAMED_EXON_QUALIFIERS[name].search(observed)
            for name in required_qualifiers
        ):
            continue
        if required_proteins and not required_proteins.intersection(
            _protein_changes_in_text(observed, gene)
        ):
            continue
        matched.append(record)
    return matched


def supplied_variant_supports_target_row(target_row, analysis) -> list[dict]:
    """Return supplied variants compatible with a therapy row.

    This is intentionally conservative: a row that requires EGFR KDD is not
    supported by generic EGFR expression or a vague EGFR variant. For broader
    mutation/fusion/amplification rows, same-gene evidence must have the required alteration class. Allele-specific
    treatments additionally require the exact protein substitution.
    """
    from .variants import classify_variant_type, normalize_protein_substitution

    biomarker = indication_biomarker(target_row)
    if biomarker in {"msi_high", "tmb_high"} or (
        biomarker in {"clinical_target_assay", "target_expression"}
        and isinstance(target_row.get("clinical_assay_criteria"), (list, tuple))
        and target_row.get("clinical_assay_criteria")
    ):
        return []

    sym = _clean_text(target_row.get("symbol") if hasattr(target_row, "get") else "")
    records = supplied_variants_for_gene(analysis, sym)
    if not records:
        return []
    required_alleles = required_protein_changes_for_therapy(target_row)
    if required_alleles:
        # The exact protein change is the requirement. A record naming it is a
        # sequence-level call unless it was typed as a structural event.
        return [
            record for record in records
            if _clean_text(record.get("variant_type")).lower() not in _STRUCTURAL_VARIANT_TYPES
            and normalize_protein_substitution(record.get("variant"), gene=sym) in required_alleles
        ]
    text = " ".join(
        _clean_text(target_row.get(key))
        for key in ("indication", "rationale", "eligibility_note")
        if hasattr(target_row, "get")
    ).lower()
    eligibility_basis = _clean_text(target_row.get("eligibility_basis")).lower()
    required_types: set[str] = set()
    if "alk_positive" in eligibility_basis:
        # This ALK-positive row has no curated companion-assay criterion.
        # An activating rearrangement supplies its molecular support here.
        required_types.add("fusion")
    elif re.search(r"\b(kdd|kinase\s+domain\s+duplication)\b", text):
        required_types.update({"kdd", "internal_tandem_duplication"})
    elif re.search(r"\b(itd|internal\s+tandem\s+duplication)\b", text):
        required_types.add("internal_tandem_duplication")
    elif classify_variant_type(text) == "fusion":
        required_types.add("fusion")
    elif re.search(r"\b(amplification|amplified|\bamp\b|copy\s*number\s*gain)\b", text):
        required_types.add("amplification")
    elif indication_biomarker(target_row) == "mutation":
        named_matches = _matching_named_mutation_events(text, records, sym)
        if named_matches is not None:
            return [record for record in named_matches
                    if (_clean_text(record.get("variant_type")).lower() == "mutation"
                        or classify_variant_type(record.get("variant")) == "mutation"
                        and _clean_text(record.get("variant_type")).lower() in {"", "unknown"})]
        # Generic "mutated" indications accept mutations only. A deliberately
        # broad "altered" indication can accept any positive molecular class.
        required_types.update(
            _MOLECULAR_VARIANT_TYPES
            if _BROAD_ALTERATION_TEXT.search(text)
            else {"mutation"}
        )
    if not required_types:
        return []
    supported: list[dict] = []
    for record in records:
        observed_type = _clean_text(record.get("variant_type")).lower()
        observed_text = " ".join(
            _clean_text(record.get(key))
            for key in ("variant", "raw_name", "variant_type")
        ).lower()
        if observed_type in required_types:
            supported.append(record)
            continue
        if "kdd" in required_types and "kinase domain duplication" in observed_text:
            supported.append(record)
            continue
        if "amplification" in required_types and "amplif" in observed_text:
            supported.append(record)
    return supported


def therapy_row_requires_confirmed_eligibility(target_row) -> bool:
    """Whether a therapy row needs non-expression eligibility evidence.

    Pirlygenes 5.23.51 distinguishes histology-only rows from molecular or
    otherwise biomarker-qualified rows. Unknown future structured bases fail
    closed; plain histology remains eligible from the established report entity.
    """
    if not hasattr(target_row, "get"):
        return False
    if required_protein_changes_for_therapy(target_row):
        return True
    indication = _clean_text(target_row.get("indication"))
    if indication_biomarker(target_row) == "mutation" and (
        _MUTATION_INDICATION.search(indication) or _MUTATION_SPECIFIC_ROW_TEXT.search(indication)
    ):
        # An indication that names an alteration (BRCA-mut, MET exon 14, RET fusion)
        # needs that alteration whatever the upstream basis column says. Agent-class
        # or rationale wording alone ("fusion protein", "BRCA-wt") does not gate.
        return True
    if _truthy(target_row.get("requires_supplied_variant")) or _truthy(
        # Pirlygenes therapy tables retain this legacy column.
        target_row.get("requires_supplied_alteration")
    ) or _truthy(
        target_row.get("requires_verified_alteration")
    ):
        return True
    eligibility_basis = _clean_text(target_row.get("eligibility_basis")).lower()
    return bool(eligibility_basis and eligibility_basis != "histology")


def direct_eligibility_evidence_supported(analysis, biomarker: str, *, target_row=None) -> bool:
    """Whether supplied evidence satisfies a typed clinical eligibility gate."""
    if not isinstance(analysis, dict):
        return False
    constraints = analysis.get("analysis_constraints") or {}
    if biomarker == "mutation":
        # A file can contain an unrelated or negative result. Only the row's
        # target-specific variant matcher can satisfy a molecular requirement.
        return False
    if biomarker == "msi_high":
        from .clinical_context import clinical_context_for_analysis, evaluate_msi_mmr

        return evaluate_msi_mmr(clinical_context_for_analysis(analysis)).satisfied
    if biomarker == "tmb_high":
        from .clinical_context import clinical_context_for_analysis, evaluate_tmb
        from .therapy_eligibility import tmb_criterion_for_therapy

        criterion = tmb_criterion_for_therapy(target_row) if target_row is not None else None
        return evaluate_tmb(clinical_context_for_analysis(analysis), criterion=criterion).satisfied
    if biomarker == "histology_only":
        return bool(constraints.get("cancer_type")) or str(
            analysis.get("cancer_type_source") or ""
        ).strip() == "user-specified"
    if biomarker in {"clinical_target_assay", "target_expression"} and target_row is not None:
        from .therapy_eligibility import clinical_assay_requirements

        requirements = clinical_assay_requirements(target_row, analysis)
        return bool(requirements) and all(r.status == "satisfied" for r in requirements)
    return False


def supplied_variant_context_for_target_row(target_row, analysis) -> str:
    """Reader-facing summary of supplied variant evidence for a target row."""
    return supplied_variant_context(supplied_variant_supports_target_row(target_row, analysis))


def supplied_variant_context(supported: list[dict]) -> str:
    """Reader-facing summary of supplied variant records that match a requirement."""
    if not supported:
        return ""
    labels: list[str] = []
    for record in supported[:3]:
        gene = _clean_text(record.get("gene"))
        variant = _clean_text(record.get("variant")) or _clean_text(
            record.get("variant_type")
        )
        if gene and variant.upper().startswith(gene.upper()):
            labels.append(variant)
        else:
            labels.append(f"{gene} {variant}".strip())
    suffix = "" if len(supported) <= 3 else f" (+{len(supported) - 3} more)"
    return (
        "The supplied variant evidence matches this therapy requirement: "
        + ", ".join(labels)
        + suffix
    )


# Compatibility names for downstream callers of the pre-1.24 reporting API.
supplied_alterations_for_gene = supplied_variants_for_gene
supplied_alteration_supports_target_row = supplied_variant_supports_target_row
supplied_alteration_context_for_target_row = supplied_variant_context_for_target_row


def pathway_state_figure_axes(therapy_response_scores) -> list:
    """Therapy-response axes the pathway-state figure would plot.

    ``plot_therapy.plot_therapy_pathway_state`` renders one row per axis that has
    a measurable up- OR down-panel geomean fold, and skips the figure entirely
    when none qualify. This is the SINGLE source for "does the therapy-pathway-
    state figure have content": the figure filters its rows through it, and
    :func:`report_disease_state_text` consults it so the disease-state text can
    never deny a pattern the figure visibly shows (belief-consistency; the
    figure and the threshold logic share one source — plan §2.4/§2.5).

    Returns the qualifying axis keys in input order (empty ⇒ no figure renders).
    """
    axes = []
    for cls, score in (therapy_response_scores or {}).items():
        up_fold = getattr(score, "up_geomean_fold", None)
        down_fold = getattr(score, "down_geomean_fold", None)
        if up_fold is None and down_fold is None:
            continue
        axes.append(cls)
    return axes


def report_disease_state_text(disease_state: str | None, analysis=None) -> str:
    """Consistent disease-state sentence for Markdown reports.

    ``compose_disease_state_narrative`` intentionally returns an empty
    string when no positive state rule fires. In clinician-facing
    Markdown, silence reads like missing propagation rather than a
    negative finding, so reports render a bounded no-pattern statement
    when therapy-state panels were actually evaluated.

    The negative statement is scoped to the SYNTHESIZED (curated multi-axis)
    pattern, never to the per-axis states: when the therapy-pathway-state figure
    renders (``pathway_state_figure_axes`` non-empty) the text points at it
    instead of asserting nothing exists, so text and figure agree.
    """
    text = _clean_text(disease_state)
    if text:
        return text
    scores = (
        analysis.get("therapy_response_scores") if isinstance(analysis, dict) else None
    )
    if not scores:
        return ""
    has_inferences = bool(
        isinstance(analysis, dict) and analysis.get("pathway_activity_inferences")
    )
    if pathway_state_figure_axes(scores):
        # The figure visibly shows these per-axis states — do NOT deny a pattern.
        # Scope the negative to the curated multi-axis synthesis and point at the
        # figure so the reader can reconcile the two.
        base = (
            "No curated multi-axis disease-state pattern matched the profile, but "
            "individual therapy-axis states are shown in the therapy-pathway-state "
            "figure."
        )
        if has_inferences:
            return base + " Active pathway evidence is summarized separately."
        return base
    # No axis has a measurable fold → the figure does not render either, so the
    # bounded "nothing passed" statement is truthful.
    if has_inferences:
        return (
            "No strong RNA-defined therapy-exposure pattern passed reporting "
            "thresholds; active pathway evidence is summarized separately."
        )
    return "No strong RNA-defined therapy-exposure or pathway-state pattern passed reporting thresholds."


def tumor_attribution_band_text(row):
    return tumor_attribution_context(row)["band"]


def tumor_band_available(row):
    """Whether a row carries a usable tumor-attributed range."""
    for key in (
        "attr_tumor_tpm",
        "attr_tumor_tpm_low",
        "attr_tumor_tpm_high",
        "attr_tumor_fraction",
        "attr_tumor_fraction_high",
    ):
        value = row.get(key)
        if value is None:
            continue
        text = _clean_text(value)
        if text:
            return True
    return False


def tumor_band_cell(row):
    """Compact source-attributed ``mid (low-high)`` cell for markdown tables."""
    if not tumor_band_available(row):
        return "—"
    ctx = tumor_attribution_context(row)
    if ctx["same_lineage_scenario_status"]:
        return (
            f"operating {ctx['attr_tumor_tpm']:.0f} "
            f"(stress {ctx['attr_tumor_tpm_low']:.0f}-{ctx['attr_tumor_tpm_high']:.0f})"
        )
    if ctx["source_uncertain"]:
        return "Uncertain"
    return (
        f"{ctx['attr_tumor_tpm']:.0f} "
        f"({ctx['attr_tumor_tpm_low']:.0f}-{ctx['attr_tumor_tpm_high']:.0f})"
    )


def target_reliability_reasons(row, *, category=None):
    """Return ordered reader-facing caveats for a target/expression row."""
    source = tumor_attribution_context(row)
    reasons = []
    if source["tier"] == "background_dominant":
        reasons.append("mostly background")
    elif source["tier"] == "mixed_source":
        reasons.append("mixed tumor and background")
    if _truthy(row.get("matched_normal_over_predicted")):
        reasons.append("external tissue reference predicts more RNA than measured")
    if _truthy(row.get("smooth_muscle_stromal_leakage")):
        reasons.append("possible smooth-muscle stromal leakage")
    if _truthy(row.get("tme_explainable")) and source["tier"] != "tumor_supported":
        reasons.append("could come from healthy tissue")
    if _truthy(row.get("source_marker_non_tumor_prior")):
        reasons.append("non-tumor lineage marker")
    if source["source_uncertain"]:
        reasons.append("tumor contribution uncertain")
    return reasons


def same_lineage_material_target_candidate(
    row,
    target_row=None,
    *,
    min_tumor_tpm=10.0,
) -> bool:
    """Whether a same-lineage clinical target should remain reviewable.

    Matched-normal attribution for a lineage marker is different from
    unrelated immune/stromal attribution: it is a source and specificity
    caveat, not automatic evidence that the target is clinically irrelevant.
    Keep such rows provisional when there is a named clinical agent and a
    material tumor-inferred signal.
    """
    if target_row is None:
        return False
    phase = _clean_text(target_row.get("phase"))
    if phase not in {"approved", "phase_3", "phase_2", "phase_1"}:
        return False
    if not _clean_text(target_row.get("agent")):
        return False
    if _truthy(row.get("tme_dominant")) and not _truthy(
        row.get("matched_normal_over_predicted")
    ):
        return False
    if _safe_float(row.get("attr_tumor_tpm"), 0.0) < float(min_tumor_tpm):
        return False
    normal = normal_expression_context(row)
    if normal.get("tier") != "same_lineage_expected":
        return False
    top_compartment = _clean_text(row.get("attr_top_compartment")).replace("_", " ")
    return (
        top_compartment.startswith("matched normal ")
        or _truthy(row.get("matched_normal_over_predicted"))
        or _safe_float(row.get("matched_normal_tpm"), 0.0) > 0.0
    )


def target_reliability_status(row, *, category=None, target_row=None):
    """Classify a row as ``supported``, ``provisional``, or ``unsupported``."""
    if target_row is not None and expression_independent_indication(target_row):
        return "provisional"
    lineage_status = _clean_text(row.get("same_lineage_scenario_status"))
    if lineage_status in {"stable_material", "scenario_dependent"}:
        return "provisional"
    if lineage_status == "not_material":
        return "unsupported"
    source = tumor_attribution_context(row)
    if source["tier"] == "background_dominant":
        if same_lineage_material_target_candidate(row, target_row=target_row):
            return "provisional"
        return "unsupported"
    if _truthy(row.get("matched_normal_over_predicted")):
        return "provisional"
    if _truthy(row.get("smooth_muscle_stromal_leakage")):
        return "provisional"
    if source["tier"] == "mixed_source":
        return "provisional"
    return "supported"


_ESSENTIAL_TISSUE_COLS = {
    "brain": [
        "cerebral_cortex_nTPM",
        "cerebellum_nTPM",
        "basal_ganglia_nTPM",
        "hippocampal_formation_nTPM",
        "amygdala_nTPM",
        "midbrain_nTPM",
        "hypothalamus_nTPM",
        "spinal_cord_nTPM",
        "choroid_plexus_nTPM",
    ],
    "heart": ["heart_muscle_nTPM"],
    "liver": ["liver_nTPM"],
    "lung": ["lung_nTPM"],
    "kidney": ["kidney_nTPM"],
    "bone_marrow": ["bone_marrow_nTPM"],
    "spleen": ["spleen_nTPM"],
    "pancreas": ["pancreas_nTPM"],
    "colon": ["colon_nTPM", "rectum_nTPM", "duodenum_nTPM", "small_intestine_nTPM"],
    "stomach": ["stomach_nTPM"],
}


@lru_cache(maxsize=1)
def _pan_cancer_normal_expression_index():
    try:
        from trufflepig.reference import pan_cancer_expression
        df = pan_cancer_expression(technical_rna_normalize=True).copy()
        if "Ensembl_Gene_ID" not in df.columns:
            return None
        df["Ensembl_Gene_ID"] = (
            df["Ensembl_Gene_ID"].astype(str).str.split(".", n=1).str[0]
        )
        df = df.drop_duplicates(subset="Ensembl_Gene_ID").set_index("Ensembl_Gene_ID")
        return df
    except Exception:
        return None


def _healthy_expression_profile(gene_id):
    gene_id = _clean_text(gene_id).split(".", 1)[0]
    if not gene_id:
        return {}
    ref = _pan_cancer_normal_expression_index()
    if ref is None or gene_id not in ref.index:
        return {}
    row = ref.loc[gene_id]
    profile = {}
    for tissue, columns in _ESSENTIAL_TISSUE_COLS.items():
        values = []
        for column in columns:
            if column not in row.index:
                continue
            try:
                value = float(row[column])
            except Exception:
                continue
            if value == value:
                values.append(value)
        if values:
            profile[tissue] = max(values)
    return profile


def normal_expression_context(row):
    """Return a coarse reader-facing normal-expression context label."""
    category_label = str(row.get("category") or "").upper()
    if _truthy(row.get("is_cta")) or category_label == "CTA":
        return {
            "tier": "cta_restricted",
            "label": "normally restricted mainly to testis or placenta references",
            "summary": "restricted normal-reference expression pattern",
            "details": [],
        }

    matched_tissue = _clean_text(row.get("matched_normal_tissue")).replace("_", " ")
    matched_normal_tpm = _safe_float(row.get("matched_normal_tpm"), 0.0)
    tumor_tpm = _safe_float(row.get("attr_tumor_tpm"), 0.0)
    attr_top = _clean_text(row.get("attr_top_compartment")).replace("_", " ")
    if not matched_tissue and attr_top.startswith("matched normal "):
        matched_tissue = attr_top.replace("matched normal ", "", 1)
    details = []
    same_lineage = False
    if matched_tissue:
        same_lineage = (
            attr_top == f"matched normal {matched_tissue}"
            or _truthy(row.get("matched_normal_over_predicted"))
            or matched_normal_tpm >= max(1.0, tumor_tpm * 0.5)
        )

    healthy_profile = _healthy_expression_profile(row.get("gene_id"))
    vital_detail = ""
    if healthy_profile:
        top_tissue, top_value = max(healthy_profile.items(), key=lambda item: item[1])
        if top_value >= 10.0:
            vital_detail = f"{top_tissue.replace('_', ' ')} expression is appreciable"

    if (
        _truthy(row.get("broadly_expressed"))
        or _safe_int(row.get("n_healthy_tissues_expressed"), 0) >= 15
    ):
        details.append(
            "broader healthy-tissue signal is present outside the likely tissue of origin"
        )
    if vital_detail:
        details.append(vital_detail)

    if same_lineage:
        return {
            "tier": "same_lineage_expected",
            "label": "also expected in healthy tissue",
            "summary": f"benign {matched_tissue} lineage expression is expected",
            "details": details,
        }

    if vital_detail:
        return {
            "tier": "vital_tissue_concern",
            "label": "important healthy tissue expression",
            "summary": vital_detail,
            "details": details[1:] if details else [],
        }

    if details:
        return {
            "tier": "broad_healthy_expression",
            "label": "broad healthy tissue expression",
            "summary": details[0],
            "details": details[1:],
        }

    return {
        "tier": "restricted_outside_lineage",
        "label": "restricted outside likely tissue of origin",
        "summary": "limited healthy-tissue signal outside the likely tissue of origin",
        "details": [],
    }


def clinical_maturity_info(target_row, target_panel=None):
    """Summarize maturity from the current row and its curated siblings."""

    def _display_agent_class(value):
        text = _clean_text(value).replace("_", " ")
        if not text:
            return ""
        acronym_map = {
            "adc": "ADC",
            "tce": "TCE",
            "car t": "CAR-T",
            "cart": "CAR-T",
            "tcr t": "TCR-T",
            "tcrt": "TCR-T",
            "pmhc": "pMHC",
            "mhc": "MHC",
        }
        lowered = text.lower()
        if lowered in acronym_map:
            return acronym_map[lowered]
        return re.sub(
            r"\b(adc|tce|car-t|tcr-t|pmhc|mhc)\b",
            lambda match: acronym_map.get(
                match.group(1).lower(), match.group(1).upper()
            ),
            text,
            flags=re.IGNORECASE,
        )

    phase = _clean_text(target_row.get("phase"))
    if phase == "patient_history":
        return {
            "tier": "patient history",
            "summary": "",
            "n_agents": 0,
            "n_modalities": 0,
        }
    phase_label = {
        "approved": "approved",
        "phase_3": "late clinical",
        "phase_2": "mid-clinical",
        "phase_1": "early clinical",
        "preclinical": "preclinical",
        "off_label": "off-label / transfer rationale",
    }.get(phase, phase or "curated")
    agent_class = _display_agent_class(target_row.get("agent_class"))
    summary = phase_label
    if agent_class:
        summary += f" {agent_class}"

    if target_panel is None or len(target_panel) == 0:
        return {
            "tier": phase_label,
            "summary": summary,
            "n_agents": 0,
            "n_modalities": 0,
        }

    symbol = _clean_text(target_row.get("symbol"))
    if not symbol or "symbol" not in target_panel.columns:
        return {
            "tier": phase_label,
            "summary": summary,
            "n_agents": 0,
            "n_modalities": 0,
        }

    try:
        sub = target_panel[target_panel["symbol"].astype(str) == symbol]
    except Exception:
        sub = None

    if sub is None or len(sub) <= 1:
        return {
            "tier": phase_label,
            "summary": summary,
            "n_agents": 1 if sub is not None and len(sub) == 1 else 0,
            "n_modalities": 1 if sub is not None and len(sub) == 1 else 0,
        }

    n_agents = (
        sub["agent"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("nan", "")
        .loc[lambda s: s.ne("")]
        .nunique()
        if "agent" in sub.columns
        else 0
    )
    n_modalities = (
        sub["agent_class"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("nan", "")
        .loc[lambda s: s.ne("")]
        .nunique()
        if "agent_class" in sub.columns
        else 0
    )
    extras = []
    if n_agents > 1:
        extras.append(f"{n_agents} agents")
    if n_modalities > 1:
        extras.append(f"{n_modalities} modalities")
    if extras:
        summary += f" ({', '.join(extras)})"
    return {
        "tier": phase_label,
        "summary": summary,
        "n_agents": int(n_agents),
        "n_modalities": int(n_modalities),
    }


def clinical_maturity_summary(target_row, target_panel=None):
    return clinical_maturity_info(target_row, target_panel=target_panel)["summary"]


# Controlled-vocab display labels for the leveled-up agent ``modality`` column
# (issue #47). Permissive: any value not listed passes through verbatim so a new
# pirlygenes modality renders sensibly without a trufflepig change.
_AGENT_MODALITY_LABELS = {
    "adc": "ADC",
    "rlt": "radioligand (RLT)",
    "radioligand": "radioligand (RLT)",
    "tce": "T-cell engager",
    "bispecific": "T-cell engager",
    "car_t": "CAR-T",
    "car-t": "CAR-T",
    "car_nk": "CAR-NK",
    "tcr_t": "TCR-T",
    "tcr-t": "TCR-T",
    "vaccine": "cancer vaccine",
    "mab": "mAb",
    "small_molecule": "small molecule",
    "macrocycle": "macrocycle",
    "degrader": "degrader",
    "immunotoxin": "immunotoxin",
    "oncolytic": "oncolytic virus",
    "peptide": "peptide",
}


def _agent_field(target_row, *keys):
    """First non-blank value among ``keys`` in a dict/Series-like target row."""
    getter = getattr(target_row, "get", None)
    for key in keys:
        value = getter(key, "") if getter else (
            target_row[key] if key in target_row else ""
        )
        if value is None:
            continue
        text = str(value).strip()
        if text and text.lower() not in {"nan", "none"}:
            return text
    return ""


def _is_truthy_flag(value):
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def agent_metadata_clause(target_row) -> str:
    """Render the leveled-up therapeutic-agent metadata into one compact clause.

    Covers modality (+ payload/isotope/effector detail), route, approval
    status/year/body, efficacy, key toxicities / boxed warning, and combination
    use — the enriched ``therapeutic-agents`` schema planned in #47.

    Every field is optional. Before pirlygenes ships those columns the curated
    rows carry none of them, so this returns ``""`` and every caller's output is
    byte-for-byte unchanged; the metadata surfaces automatically once the
    columns exist.
    """
    bits: list[str] = []

    modality = _AGENT_MODALITY_LABELS.get(
        _agent_field(target_row, "modality", "modality_type").lower(),
        _agent_field(target_row, "modality", "modality_type"),
    )
    detail = _agent_field(
        target_row, "modality_detail", "payload", "isotope", "engaged_effector"
    )
    if modality:
        bits.append(f"{modality} ({detail})" if detail else modality)
    elif detail:
        bits.append(detail)

    route = _agent_field(target_row, "route", "route_of_administration")
    if route:
        bits.append(route)

    status = _agent_field(target_row, "approval_status")
    if status:
        approval = status.replace("_", " ")
        year = _agent_field(target_row, "approval_year")
        body = _agent_field(target_row, "approving_body")
        if year:
            approval += f" {year}"
        if body:
            approval += f", {body}"
        bits.append(approval)

    efficacy = _agent_field(target_row, "efficacy", "response_rate", "orr")
    if efficacy:
        bits.append(f"efficacy {efficacy}")

    toxicity = _agent_field(target_row, "key_toxicities", "toxicity")
    if toxicity:
        bits.append(f"key toxicities: {toxicity}")
    if _is_truthy_flag(_agent_field(target_row, "boxed_warning")):
        bits.append("boxed warning")

    partners = _agent_field(target_row, "combination_partners", "combination")
    if _is_truthy_flag(_agent_field(target_row, "combination_only")):
        bits.append(
            f"combination-only (with {partners})" if partners else "combination-only"
        )
    elif partners:
        bits.append(f"combination with {partners}")

    return "; ".join(bits)


@lru_cache(maxsize=1)
def cross_cancer_target_index() -> dict[str, tuple[dict, ...]]:
    """Map ``symbol -> curated target rows across *all* cancer codes`` (#47).

    The per-sample recommendation only pulls the sample cancer's curated panel,
    so a gene that is a known, drugged target *in another indication* is invisible
    when it lights up in a different tumor. This index unions two sources so an
    off-context binder is surfaced rather than dropped:

    1. pirlygenes ``cancer-key-genes`` ``role=target`` rows — carry the specific
       cancer_code an agent is curated against.
    2. the trufflepig-owned therapeutic-agent registry (#52) — the full binder
       universe (modality / approval / phase), including targets pirlygenes does
       not curate against any cancer code (the Tier-D "invisible" genes from #47).
    """
    from pirlygenes import get_data
    from .therapeutic_agents import agents_for_target, druggable_target_genes

    rows = get_data("cancer-key-genes")
    rows = rows[rows["role"].astype(str) == "target"]
    out: dict[str, list[dict]] = {}
    seen: dict[str, set[str]] = {}
    for _, row in rows.iterrows():
        symbol = str(row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        agent = str(row.get("agent") or "").strip()
        out.setdefault(symbol, []).append(
            {
                "cancer_code": str(row.get("cancer_code") or "").strip(),
                "agent": agent,
                "agent_class": str(row.get("agent_class") or "").strip(),
                "phase": str(row.get("phase") or "").strip(),
                "indication": str(row.get("indication") or "").strip(),
                "modality": "",
                "approval": "",
                "source": "key_genes",
            }
        )
        seen.setdefault(symbol, set()).add(agent.lower())

    # Union in the trufflepig therapeutic-agent registry. Each registry agent
    # is keyed on its target gene symbol (cancer-agnostic), so it surfaces
    # wherever the gene is expressed; dedupe against agents already named by
    # the cancer-key-genes rows.
    for gene in druggable_target_genes():
        symbol = gene.strip().upper()
        for agent in agents_for_target(gene):
            if agent.agent.lower() in seen.get(symbol, set()):
                continue
            out.setdefault(symbol, []).append(
                {
                    "cancer_code": "",
                    "agent": agent.agent,
                    "agent_class": agent.modality_label,
                    "phase": agent.highest_phase,
                    "indication": agent.approved_indication or agent.indications,
                    "modality": agent.modality,
                    "approval": agent.approval_clause(),
                    "source": "registry",
                }
            )
            seen.setdefault(symbol, set()).add(agent.agent.lower())
    # Alias each target onto its proteoform key so it matches the conformed
    # sample's expression rows, which are folded (NY-ESO-1 target "CTAG1B" must
    # find the sample's "CTAG1A/B" row). See common.collapse_proteoform_loci.
    from .common import fold_panel_symbols

    for sym in list(out.keys()):
        folded = fold_panel_symbols([sym])[0]
        if folded != sym:
            out.setdefault(folded, []).extend(out[sym])
    return {sym: tuple(entries) for sym, entries in out.items()}


def _row_tumor_tpm(record) -> float:
    getter = getattr(record, "get", None)

    def field(key):
        return getter(key) if getter else record[key] if key in record else None

    for key in ("attr_tumor_tpm", "observed_tpm"):
        value = field(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def offcontext_known_targets(
    ranges_df,
    panel_symbols,
    *,
    index=None,
    min_tumor_tpm: float = 10.0,
):
    """Highly-expressed genes that are drugged targets in *another* indication
    but absent from this sample's curated panel (#47 "surface when high").

    Returns a list of ``{symbol, tumor_tpm, indications}`` sorted by tumor TPM,
    where ``indications`` is the cross-cancer curated rows (agent / phase /
    indication / cancer_code). ``panel_symbols`` are the symbols already on the
    sample's curated panel (excluded). ``index`` defaults to
    :func:`cross_cancer_target_index` and is injectable for testing.
    """
    if index is None:
        index = cross_cancer_target_index()
    panel = {str(s).strip().upper() for s in (panel_symbols or [])}

    if hasattr(ranges_df, "to_numpy"):
        from .common import ranges_records

        records = ranges_records(ranges_df)
    else:
        records = list(ranges_df or [])

    hits = []
    seen: set[str] = set()
    for record in records:
        getter = getattr(record, "get", None)
        symbol = str(
            (getter("symbol") if getter else record.get("symbol")) or ""
        ).strip().upper()
        if not symbol or symbol in panel or symbol in seen:
            continue
        entries = index.get(symbol)
        if not entries:
            continue
        tumor_tpm = _row_tumor_tpm(record)
        if tumor_tpm < min_tumor_tpm:
            continue
        seen.add(symbol)
        hits.append(
            {"symbol": symbol, "tumor_tpm": tumor_tpm, "indications": entries}
        )
    hits.sort(key=lambda hit: hit["tumor_tpm"], reverse=True)
    return hits


_STANDARD_PATH_TEXT = re.compile(
    r"\b("
    r"standard(?:\s+of\s+care)?|standard\s+backbone|backbone|"
    r"first[- ]line|frontline|newly\s+diagnosed|1l\b|"
    r"adjuvant|neoadjuvant|maintenance|combined\s+with\s+chemo"
    r")\b",
    re.IGNORECASE,
)
_LATER_LINE_TEXT = re.compile(
    r"\b("
    r"pretreated|previously\s+treated|relapsed[/ -]?refractory|"
    r"refractory|post[- ]|after\s+.+\btherapy|after\s+.+\btreatment|"
    r"second[- ]line|third[- ]line|subsequent\s+lines?|"
    r"2l\b|3l\b|r/r|resistance\s+setting|prior\s+(?:line|lines|therapy|"
    r"therapies|arpi|taxane)|at\s+least\s+one\s+prior|>=\s*2|≥\s*2"
    r")\b",
    re.IGNORECASE,
)
_AR_PATHWAY_AGENTS = re.compile(
    r"\b(enzalutamide|apalutamide|darolutamide|abiraterone)\b",
    re.IGNORECASE,
)
_ER_ENDOCRINE_AGENTS = re.compile(
    r"\b("
    r"elacestrant|fulvestrant|tamoxifen|letrozole|anastrozole|exemestane|"
    r"palbociclib|ribociclib|abemaciclib|aromatase\s+inhibitor|serd|"
    r"endocrine\s+therapy"
    r")\b",
    re.IGNORECASE,
)
_HER2_DIRECTED_AGENTS = re.compile(
    r"\b("
    r"trastuzumab|pertuzumab|tucatinib|lapatinib|neratinib|margetuximab|"
    r"trastuzumab\s+deruxtecan|t-dxd"
    r")\b",
    re.IGNORECASE,
)
_MAPK_RTK_AGENTS = re.compile(
    r"\b("
    r"osimertinib|erlotinib|gefitinib|afatinib|dacomitinib|amivantamab|"
    r"alectinib|brigatinib|ceritinib|crizotinib|lorlatinib|entrectinib|"
    r"larotrectinib|selpercatinib|pralsetinib|capmatinib|tepotinib|"
    r"sotorasib|adagrasib|dabrafenib|trametinib|encorafenib|binimetinib|"
    r"vemurafenib|cetuximab|panitumumab|erdafitinib"
    r")\b",
    re.IGNORECASE,
)
THERAPY_PATH_TIERS = frozenset(
    {
        "approved_standard",
        "approved_indication_matched",
        "approved_later_line",
        "late_clinical",
        "investigational_biomarker_matched",
        "trial_follow_up",
        "preclinical",
        "off_label",
        "patient_history",
    }
)

# Therapy rows from the upstream pirlygenes ``cancer-key-genes`` table that ship
# tier/phase values outside trufflepig's controlled vocabulary. trufflepig owns
# the therapy-path clinical layer, so it quarantines these rather than hard-
# failing on data it does not produce: the report renderer already degrades an
# unknown tier to *inferred* ranking (see ``_therapy_path_info`` —
# unknown tiers fall back to phase/agent-class inference), and the curation
# contract tests exempt exactly these rows. Keyed by ``(cancer_code,
# target_gene)``. The quarantine is pinned in the tests: a NEW non-conformance
# still fails, and a row that becomes conforming upstream also fails (forcing
# the stale entry to be removed). Drop an entry once the corresponding
# pirlygenes release conforms.
KNOWN_UPSTREAM_NONCONFORMING_THERAPY_ROWS = frozenset()
# (MENINGIOMA SSTR2 / 177Lu-DOTATATE shipped phase=emerging with an empty tier —
# pirlygenes#401 — and conformed upstream in 5.22.54 (phase_2 /
# investigational_biomarker_matched); the pinned staleness test retired the entry.)
# (Was the two ALCL rows shipping ad-hoc tier/phase enums; conformed upstream in
# pirlygenes "Refine ALCL therapy-status enums in cancer-key-genes.csv", so the
# quarantine is retired — the pinned test flagged it stale automatically. The
# empty set + machinery stay for the next upstream drift.)
_THERAPY_PATH_RANK = {
    "approved_standard": 0,
    "approved_indication_matched": 1,
    "approved_later_line": 2,
    "late_clinical": 3,
    # Biomarker-matched investigational (e.g. HER2+ gallbladder trastuzumab,
    # BRAF V600E craniopharyngioma): a phase-2 trial selected by a molecular
    # match — preferred over a generic trial follow-up but still investigational.
    "investigational_biomarker_matched": 4,
    "trial_follow_up": 5,
    "preclinical": 6,
    "off_label": 7,
    "patient_history": 8,
}
_THERAPY_EXPOSURE_RULES = (
    {
        "axis": "AR_signaling",
        "state": "down",
        "symbols": {"AR"},
        "agent_re": _AR_PATHWAY_AGENTS,
        "class_re": re.compile(r"\bandrogen\b", re.IGNORECASE),
        "disease_re": re.compile(
            r"\b(ar[- ]?axis\s+suppressed|ar\s+signaling\s+suppressed|"
            r"adt\s+exposure|androgen\s+deprivation|arpi)\b",
            re.IGNORECASE,
        ),
        "axis_label": "AR-axis",
        "exposure_label": "ADT or ARPI",
    },
    {
        "axis": "ER_signaling",
        "state": "down",
        "symbols": {"ESR1", "PGR"},
        "agent_re": _ER_ENDOCRINE_AGENTS,
        "class_re": re.compile(r"\bhormone\b", re.IGNORECASE),
        "disease_re": re.compile(
            r"\b(er[- ]?axis\s+suppressed|endocrine[- ]?exposed|"
            r"endocrine\s+therapy|aromatase\s+inhibitor|serd)\b",
            re.IGNORECASE,
        ),
        "axis_label": "ER-axis",
        "exposure_label": "endocrine therapy",
        "suppressed_explanation": "ER-low biology or current/prior endocrine therapy signal",
    },
    {
        "axis": "HER2_signaling",
        "state": "down",
        "symbols": {"ERBB2", "HER2"},
        "agent_re": _HER2_DIRECTED_AGENTS,
        "class_re": re.compile(r"\bher2\b", re.IGNORECASE),
        "disease_re": re.compile(
            r"\b(her2[- ]?axis\s+suppressed|anti[- ]?her2|"
            r"her2[- ]?directed)\b",
            re.IGNORECASE,
        ),
        "axis_label": "HER2-axis",
        "exposure_label": "HER2-directed therapy",
    },
    {
        "axis": "MAPK_EGFR_signaling",
        "state": "down",
        "symbols": {
            "EGFR",
            "BRAF",
            "KRAS",
            "NRAS",
            "MAP2K1",
            "MAP2K2",
            "MEK1",
            "MEK2",
            "ALK",
            "ROS1",
            "RET",
            "MET",
            "NTRK1",
            "NTRK2",
            "NTRK3",
            "FGFR1",
            "FGFR2",
            "FGFR3",
        },
        "agent_re": _MAPK_RTK_AGENTS,
        "class_re": re.compile(r"\b(tki|kinase)\b", re.IGNORECASE),
        "disease_re": re.compile(
            r"\b(egfr[- ]?tki|mapk[-/ ]?pathway\s+suppressed|"
            r"targeted\s+kinase\s+inhibitor)\b",
            re.IGNORECASE,
        ),
        "axis_label": "MAPK/RTK pathway",
        "exposure_label": "targeted kinase inhibitor",
    },
)


def _target_symbol(target_row) -> str:
    return _clean_text(
        target_row.get("symbol") if hasattr(target_row, "get") else ""
    ).upper()


def _agent_class_text(target_row) -> str:
    return _clean_text(
        target_row.get("agent_class") if hasattr(target_row, "get") else ""
    ).lower()


def _phase_text(target_row) -> str:
    return _clean_text(
        target_row.get("phase") if hasattr(target_row, "get") else ""
    ).lower()


def _therapy_row_text(target_row) -> str:
    if not hasattr(target_row, "get"):
        return ""
    return " ".join(
        _clean_text(target_row.get(key))
        for key in ("agent", "agent_class", "indication", "rationale")
    )


def _therapy_row_matches_exposure_rule(target_row, rule: dict) -> bool:
    symbol = _target_symbol(target_row)
    if symbol and symbol in rule.get("symbols", set()):
        return True
    text = _therapy_row_text(target_row)
    agent_re = rule.get("agent_re")
    if agent_re is not None and agent_re.search(text):
        return True
    class_re = rule.get("class_re")
    if class_re is not None and class_re.search(_agent_class_text(target_row)):
        return True
    return False


def _therapy_path_info(target_row) -> dict:
    """Resolve the curated treatment tier, with the established phase fallback."""
    target_row = target_row if hasattr(target_row, "get") else {}
    tier = _clean_text(target_row.get("treatment_path_tier")).lower()
    if tier in THERAPY_PATH_TIERS:
        return {"tier": tier, "rank": _THERAPY_PATH_RANK.get(tier, 99), "source": "curated"}
    phase = _phase_text(target_row)
    if phase == "approved":
        text = _therapy_row_text(target_row)
        if "radioligand" in _agent_class_text(target_row):
            tier = "approved_later_line"
        elif _STANDARD_PATH_TEXT.search(text):
            tier = "approved_standard"
        elif _LATER_LINE_TEXT.search(text):
            tier = "approved_later_line"
        else:
            tier = "approved_indication_matched"
        return {"tier": tier, "rank": _THERAPY_PATH_RANK[tier], "source": "inferred"}
    tier, rank = {
        "phase_3": ("late_clinical", 3),
        "phase_2": ("trial_follow_up", 4),
        "phase_1": ("trial_follow_up", 5),
        "preclinical": ("preclinical", 6),
        "off_label": ("off_label", 7),
    }.get(phase, ("unknown", 99))
    return {"tier": tier, "rank": rank, "source": "inferred"}


def therapy_path_tier(target_row) -> str:
    """Data-driven treatment-path tier used by report sorting/wording."""
    return _therapy_path_info(target_row)["tier"]


def _exposure_rule_active(rule: dict, *, analysis=None, disease_state=None) -> bool:
    axis_down = (
        _therapy_axis_state(analysis, str(rule.get("axis") or ""))
        == str(rule.get("state") or "").lower()
    )
    disease_re = rule.get("disease_re")
    disease_match = (
        disease_re.search(_clean_text(disease_state)) is not None
        if disease_re is not None
        else False
    )
    return bool(axis_down or disease_match)


def _therapy_axis_state(analysis, axis: str) -> str:
    if not isinstance(analysis, dict):
        return ""
    scores = analysis.get("therapy_response_scores") or {}
    score = scores.get(axis) if hasattr(scores, "get") else None
    if score is None:
        return ""
    if hasattr(score, "get"):
        return _clean_text(score.get("state")).lower()
    return _clean_text(getattr(score, "state", "")).lower()


def therapy_state_caution(target_row, *, analysis=None, disease_state=None) -> str:
    """Warn when a candidate therapy matches an exposure pattern already seen.

    This is intentionally phrased as a medication-reconciliation prompt, not
    a clinical contraindication. Single-sample RNA can suggest exposure but
    cannot determine whether the drug is current, prior, tolerated, or failed.
    """
    for rule in _THERAPY_EXPOSURE_RULES:
        if not _therapy_row_matches_exposure_rule(target_row, rule):
            continue
        if not _exposure_rule_active(
            rule, analysis=analysis, disease_state=disease_state
        ):
            continue
        suppressed_explanation = rule.get(
            "suppressed_explanation",
            f"current/prior {rule['exposure_label']} signal",
        )
        return (
            f"{rule['axis_label']} RNA/signaling is already suppressed "
            f"({suppressed_explanation}); verify the medication list before "
            "treating this as new-start therapy"
        )
    return ""


def _therapy_rna_context_inactive_rule(target_row, *, analysis=None) -> dict | None:
    """Return the exposure rule that makes a therapy row out-of-context.

    ``therapy_state_caution`` is deliberately broad: it flags possible prior or
    current therapy exposure. This helper is narrower. It only fires when the
    sample's own RNA state argues against using a pathway-dependent row as a
    priority recommendation, and it backs off when supplied molecular evidence
    directly supports the row's eligibility.
    """
    if not isinstance(analysis, dict) or not hasattr(target_row, "get"):
        return None
    if supplied_variant_supports_target_row(target_row, analysis):
        return None
    for rule in _THERAPY_EXPOSURE_RULES:
        axis = str(rule.get("axis") or "")
        if axis not in {"ER_signaling", "HER2_signaling"}:
            continue
        if _therapy_axis_state(analysis, axis) != str(rule.get("state") or "").lower():
            continue
        if _therapy_row_matches_exposure_rule(target_row, rule):
            return rule
    return None


def therapy_rna_context_conflict(target_row, *, analysis=None, disease_state=None) -> str:
    """Reader-facing reason when RNA context argues against a therapy row.

    This is stronger than the medication-reconciliation caution: the row can
    remain visible in full context tables, but should be deprioritized unless
    clinical HER2/ER status or a compatible supplied variant confirms
    eligibility.
    """
    rule = _therapy_rna_context_inactive_rule(target_row, analysis=analysis)
    if rule is None:
        return ""
    axis = str(rule.get("axis") or "")
    if axis == "ER_signaling":
        return (
            "RNA-context conflict: ER axis is suppressed/ER-low; verify "
            "ER-positive disease and indication-specific eligibility before acting"
        )
    if axis == "HER2_signaling":
        return (
            "RNA-context conflict: HER2 axis is suppressed by RNA context; verify "
            "HER2-positive/HER2-low protein or amplification status and "
            "indication-specific eligibility before acting"
        )
    return ""


def therapy_row_rna_context_inactive(
    target_row, *, analysis=None, disease_state=None
) -> bool:
    """Whether a therapy row should be deprioritized by sample RNA context."""
    return bool(
        therapy_rna_context_conflict(
            target_row,
            analysis=analysis,
            disease_state=disease_state,
        )
    )


def hla_restrictions_for_target_row(target_row) -> list[str]:
    """Return class-I HLA restrictions encoded in a therapy row."""
    if not hasattr(target_row, "get"):
        return []
    policy = hla_requirements_for_agent(target_row.get("agent"))
    if policy:
        return policy["required"]
    explicit = []
    for key in ("hla_restriction", "HLA_Restriction", "hla", "HLA"):
        value = target_row.get(key)
        if _clean_text(value):
            # Curated restrictions are alternatives, unlike a supplied genotype.
            explicit.extend(parse_hla_types(str(value).replace("/", ",")))
    if explicit:
        return sorted(set(explicit))

    text = " ".join(
        _clean_text(target_row.get(key))
        for key in ("indication", "rationale", "eligibility_note")
    )
    return extract_hla_types_from_text(text)


def target_hla_eligibility(target_row, *, analysis=None) -> dict:
    """Reconcile clinical typing and apply a row's sourced HLA restriction."""
    from .clinical_context import clinical_context_for_analysis, evaluate_clinical_hla

    restrictions = hla_restrictions_for_target_row(target_row)
    policy = hla_requirements_for_agent(target_row.get("agent")) if hasattr(target_row, "get") else {}
    result = evaluate_clinical_hla(
        clinical_context_for_analysis(analysis), required=restrictions, excluded=policy.get("excluded", ()),
    ).public_dict()
    result["source"] = policy.get("source", "")
    result["reviewed_at"] = policy.get("reviewed_at", "")
    return result


def hla_eligibility_context(target_row, *, analysis=None) -> str:
    """Reader-facing HLA note for TCR/pMHC-gated rows."""
    from .report_language import render_report_paragraph

    eligibility = target_hla_eligibility(target_row, analysis=analysis)
    if eligibility["status"] == "not_hla_restricted":
        return ""
    return render_report_paragraph(
        "hla_eligibility", eligibility=eligibility,
        agent=_clean_text(target_row.get("agent")),
    )


def hla_restricted_target_supported(target_row, *, analysis=None) -> bool:
    """Whether an HLA-restricted therapy can be shortlisted."""
    return target_hla_eligibility(target_row, analysis=analysis)["status"] in {
        "not_hla_restricted", "matched",
    }


def therapy_rationale_paragraphs(target_row, *, analysis=None) -> list[str]:
    """Author separate patient, population, treatment-path and HLA explanations."""
    from .treatment_history import population_therapy_evidence_context, treatment_history_context

    if not hasattr(target_row, "get"):
        return []
    history = treatment_history_context(target_row, analysis)
    from .report_language import render_report_paragraph

    path = render_report_paragraph(
        "treatment_path", tier=therapy_path_tier(target_row),
        setting=_clean_text(target_row.get("line_of_therapy")).replace("_", " "),
    )
    if _phase_text(target_row) == "patient_history" and history:
        path = ""
    return [text.rstrip(". ") + "." for text in (
        history, population_therapy_evidence_context(target_row), path,
        hla_eligibility_context(target_row, analysis=analysis),
    ) if text]


def therapy_path_context(target_row, *, analysis=None, disease_state=None) -> str:
    """Treatment rationale in one cell for the detailed therapy landscape.

    A landscape row is read on its own, so unlike the summary, which gathers
    curated criteria under Information needed, it carries the row's curated
    eligibility note.
    """
    if not hasattr(target_row, "get"):
        return ""
    from .report_language import render_report_paragraph

    paragraphs = therapy_rationale_paragraphs(target_row, analysis=analysis)
    note = _note_beyond_stated_text(
        _clean_text(target_row.get("eligibility_note")), " ".join(paragraphs)
    )
    if note and _phase_text(target_row) != "patient_history":
        paragraphs.append(render_report_paragraph("eligibility_note", note=note))
    return " ".join(paragraphs)


def _note_beyond_stated_text(note: str, stated: str) -> str:
    """The rest of a curated note after leading clauses the text already states.

    Curated notes often open by restating the pathway tier, as in
    "clinical-trial follow-up; not default standard". The remainder is kept verbatim.
    """
    already = stated.casefold()
    remainder = note.strip()
    while remainder:
        match = re.match(r"([^;,]*)(?:[;,]\s*|$)", remainder)
        if match is None:
            break
        clause = match.group(1).strip(" .")
        if clause and clause.casefold() not in already:
            break
        remainder = remainder[match.end():]
    return remainder.strip()


def therapy_path_rank(target_row, *, analysis=None, disease_state=None) -> int:
    """Sort standard paths ahead of exploratory rows in concise reports."""
    from .treatment_history import assess_treatment_history

    history = assess_treatment_history(target_row, analysis)
    if history.blocks_row:
        return 99
    if history.supports_review:
        return -10 + history.rank
    return int(_therapy_path_info(target_row)["rank"])


def interval_material_target_candidate(
    row,
    target_row=None,
    *,
    min_high_tumor_tpm=10.0,
    min_support_fraction=0.25,
    min_observed_tpm=10.0,
) -> bool:
    """Whether uncertainty still leaves a mature target row clinically reviewable.

    This is not a clean tumor-source call. It keeps mature, disease-scoped
    therapy rows visible in concise reports when the median attribution is
    background-heavy, but the modeled interval still includes material
    tumor-source signal. That is the right reading for broadly epithelial
    targets such as TROP2 in basal breast cancer: RNA specificity is limited,
    yet the clinical row should not disappear when the biology and indication
    otherwise fit.
    """
    if target_row is None:
        return False
    if not _clean_text(target_row.get("agent") if hasattr(target_row, "get") else ""):
        return False
    if _phase_text(target_row) not in {"approved", "phase_3", "phase_2"}:
        return False
    if therapy_path_rank(target_row) > 3:
        return False
    if _truthy(row.get("source_marker_non_tumor_prior")):
        return False
    if _truthy(row.get("matched_normal_over_predicted")):
        return False
    source = tumor_attribution_context(row)
    if source["observed_tpm"] < float(min_observed_tpm):
        return False
    if source["attr_tumor_tpm_high"] < float(min_high_tumor_tpm):
        return False
    if source["attr_tumor_fraction_high"] < 0.30:
        return False
    return source["attr_support_fraction"] >= float(min_support_fraction)


def target_interpretation_summary(
    target_row,
    expression_row,
    target_panel=None,
    *,
    analysis=None,
    disease_state=None,
):
    """Return a compact integrated summary for a curated target row."""
    source = tumor_attribution_context(expression_row)
    normal = normal_expression_context(expression_row)
    maturity = (
        clinical_maturity_summary(target_row, target_panel=target_panel)
        if target_row is not None
        else ""
    )
    expr_independent = target_row is not None and expression_independent_indication(
        target_row
    )
    path_context = (
        therapy_path_context(target_row, analysis=analysis, disease_state=disease_state)
        if target_row is not None
        else ""
    )
    if expr_independent:
        parts = [
            path_context,
            expression_independent_interpretation(target_row),
            expression_independent_rna_context(expression_row),
        ]
    else:
        parts = [path_context, source["label"], source["band"]]
        parts.append(normal["label"])
    details = list(normal.get("details") or [])
    if details and not expr_independent:
        parts.append(details[0])
    conflict = (
        therapy_rna_context_conflict(
            target_row, analysis=analysis, disease_state=disease_state
        )
        if target_row is not None
        else ""
    )
    if conflict:
        parts.append(conflict)
    caution = (
        therapy_state_caution(
            target_row, analysis=analysis, disease_state=disease_state
        )
        if target_row is not None
        else ""
    )
    if caution:
        parts.append(f"current-therapy check: {caution}")
    if maturity:
        parts.append(maturity)
    return join_report_clauses(parts)


def partition_tumor_core_rows(ranges_df, min_tumor_tpm=1.0):
    """Split expression rows by report-facing tumor-inferred reliability."""
    if (
        ranges_df is None
        or len(ranges_df) == 0
        or "attr_tumor_tpm" not in ranges_df.columns
    ):
        empty = ranges_df.iloc[0:0] if ranges_df is not None else None
        return empty, empty, empty

    eligible = ranges_df[
        ranges_df["attr_tumor_tpm"].astype(float) >= float(min_tumor_tpm)
    ].copy()
    if eligible.empty:
        empty = eligible.iloc[0:0]
        return empty, empty, empty

    from .common import ranges_records

    statuses = [target_reliability_status(row) for row in ranges_records(eligible)]
    eligible["_report_reliability"] = statuses
    supported = eligible[eligible["_report_reliability"] == "supported"].copy()
    provisional = eligible[eligible["_report_reliability"] == "provisional"].copy()
    unsupported = eligible[eligible["_report_reliability"] == "unsupported"].copy()
    return supported, provisional, unsupported


def summarize_reliability_reasons(rows, top_n=3):
    """Summarize the most common reliability caveats in a row set."""
    if rows is None or len(rows) == 0:
        return ""
    from .common import ranges_records

    counter = Counter()
    for row in ranges_records(rows):
        counter.update(target_reliability_reasons(row))
    if not counter:
        return ""
    return ", ".join(reason for reason, _ in counter.most_common(top_n))


def subtype_resolution_for_analysis(analysis, ranges_df=None):
    """Return the subtype decision and its provenance for report consumers.

    A raw expression winner and a subtype established by an independent
    site/marker tiebreaker are not interchangeable.  Callers that can change
    clinical scope (notably therapy lookup) must inspect ``status`` rather than
    treating every ``final_subtype`` as established.
    """
    if analysis.get("cancer_type_abstention"):
        return {"final_subtype": None, "status": "unresolved",
                "reason": analysis["cancer_type_abstention"]["reason"]}
    try:
        from .analyze import cancer_type_context_from_analysis

        cancer_type_context = cancer_type_context_from_analysis(analysis)
        if cancer_type_context.uses_distinct_reference and cancer_type_context.report_code:
            return {
                "final_subtype": cancer_type_context.report_code,
                "status": "report_scope",
                "reason": "active report scope",
            }
    except Exception:
        pass

    winning_subtype = candidate_winning_subtype_for_analysis(analysis)
    if not winning_subtype:
        return {}

    tumor_tpm_by_symbol = analysis.get("tumor_tpm_by_symbol")
    if not tumor_tpm_by_symbol and ranges_df is not None:
        try:
            from .common import ranges_records
            tumor_tpm_by_symbol = {
                str(row["symbol"]): float(row.get("attr_tumor_tpm") or 0.0)
                for row in ranges_records(ranges_df)
                if str(row.get("symbol") or "")
            }
        except Exception:
            tumor_tpm_by_symbol = None

    try:
        from .degenerate_subtype import resolve_degenerate_subtype

        resolution = resolve_degenerate_subtype(
            winning_subtype,
            site_template=analysis_site_template_for_subtype(analysis),
            tumor_tpm_by_symbol=tumor_tpm_by_symbol,
        )
    except Exception:
        return {
            "final_subtype": winning_subtype,
            "status": "unresolved",
            "reason": "subtype resolver unavailable",
        }
    return dict(resolution)


def resolved_subtype_code_for_analysis(analysis, ranges_df=None):
    """Return the final subtype/cancer code implied by the analysis."""
    resolution = subtype_resolution_for_analysis(analysis, ranges_df=ranges_df)
    return _clean_text(resolution.get("final_subtype")) or None


def analysis_site_template_for_subtype(analysis):
    """Return the site template available to subtype disambiguation.

    Decomposition is the strongest source because it fits the sample
    expression against template panels. When that stage has no usable
    best template, fall back to explicit constraints such as
    ``--site-hint bone`` or ``--met-site bone`` so subtype labels can
    still use supplied site context.
    """
    decomposition = analysis.get("decomposition") or {}
    best_template = _clean_text(decomposition.get("best_template"))
    if best_template:
        return best_template

    constraints = analysis.get("analysis_constraints") or {}
    templates = constraints.get("decomposition_templates") or []
    if isinstance(templates, str):
        templates = [templates]
    templates = [_clean_text(item) for item in templates if _clean_text(item)]
    if len(templates) == 1:
        return templates[0]

    site_hint = _clean_text(constraints.get("site_hint")) or _clean_text(
        constraints.get("met_site")
    )
    if not site_hint:
        return None

    norm = site_hint.lower().replace("-", "_").replace(" ", "_")
    tumor_context = _clean_text(constraints.get("tumor_context")).lower()
    if tumor_context == "primary":
        primary_map = {
            "bone": "primary_bone",
            "bone_marrow": "primary_bone",
            "retroperitoneal": "primary_retroperitoneum",
            "retroperitoneum": "primary_retroperitoneum",
            "abdomen": "primary_abdomen",
            "abdominal": "primary_abdomen",
            "lung": "primary_lung",
            "pancreas": "primary_pancreas",
            "head_neck": "primary_head_neck",
            "head_and_neck": "primary_head_neck",
        }
        if norm in primary_map:
            return primary_map[norm]

    try:
        from .decomposition.engine import DECOMPOSITION_PARAMETERS

        return DECOMPOSITION_PARAMETERS["sample_mode"]["site_hint_templates"].get(norm)
    except Exception:
        fallback_map = {
            "adrenal": "met_adrenal",
            "bone": "met_bone",
            "bone_marrow": "met_bone",
            "brain": "met_brain",
            "liver": "met_liver",
            "lung": "met_lung",
            "lymph": "met_lymph_node",
            "lymph_node": "met_lymph_node",
            "peritoneal": "met_peritoneal",
            "peritoneum": "met_peritoneal",
            "retroperitoneal": "met_soft_tissue",
            "skin": "met_skin",
            "soft_tissue": "met_soft_tissue",
        }
        return fallback_map.get(norm)


def candidate_winning_subtype_for_analysis(analysis):
    """Return the raw winning subtype for the analysis' active cancer code.

    ``candidate_trace[0]`` is the unconstrained expression classifier pick.
    When the user supplied ``--cancer-type``, the final report is explicitly
    scoped to ``analysis["cancer_type"]`` and must not inherit a subtype from
    an unrelated top classifier row (for example COAD report text adopting a
    SARC subtype).  If the active cancer code is present in the trace, use that
    row's subtype; otherwise leave the report un-subtyped.
    """
    candidate_trace = analysis.get("candidate_trace") or []
    if not candidate_trace:
        return None

    active_code = _clean_text(analysis.get("cancer_type"))
    selected_scope = (
        (analysis.get("cancer_type_evidence") or {}).get("selected") or {}
    )
    selected_features = selected_scope.get("decision_features") or {}
    row = None
    if active_code:
        for candidate in candidate_trace:
            if _clean_text(candidate.get("code")) == active_code:
                row = candidate
                break
        if row is None:
            return None
    else:
        row = candidate_trace[0]

    if (
        _clean_text(selected_scope.get("cancer_type")) == active_code
        and _clean_text(selected_scope.get("selected_by")) == "fused_evidence"
        and selected_features.get(
            "learned_compartment_anchored_pan_cancer_context"
        )
    ):
        return None
    if (
        _clean_text(selected_scope.get("cancer_type")) == active_code
        and _clean_text(selected_scope.get("selected_by"))
        == "entity_evidence_consensus"
    ):
        # The integrative layer either selected an entity from independent
        # evidence or intentionally withheld a child because those channels
        # disagreed. Re-applying the ranker's raw ``winning_subtype`` here
        # would silently undo that decision in the headline, therapy scope,
        # and evaluation harness. A later integrative subtype layer may refine
        # it; the pre-consensus ranker may not.
        return None
    if (
        _clean_text(selected_scope.get("cancer_type")) == active_code
        and bool(selected_scope.get("learned_hierarchy_adjudicated"))
    ):
        # The calibrated hierarchy is also a post-ranker decision. Preserve it
        # for the same reason: a stale subtype attached to the earlier broad
        # candidate cannot get a second, unaudited chance to change the entity.
        return None

    winning_subtype = _clean_text(row.get("winning_subtype"))
    if not winning_subtype:
        return None
    from .cancer_type_policy import (
        requires_independent_sarcoma_identity,
        sarcoma_identity_is_supplied,
    )

    if (
        requires_independent_sarcoma_identity(winning_subtype)
        and not sarcoma_identity_is_supplied(analysis, winning_subtype)
    ):
        return None
    subtype_evidence = next(
        (
            evidence_row
            for evidence_row in (
                (analysis.get("cancer_type_evidence") or {}).get("evidence") or []
            )
            if _clean_text(evidence_row.get("cancer_type")) == winning_subtype
        ),
        None,
    )
    if (
        subtype_evidence is not None
        and subtype_evidence.get("can_select_report_label") is False
        and subtype_evidence.get("blocking_reasons")
    ):
        # The integrated evidence layer explicitly rejected this child. It may
        # remain in the differential, but reusing the pre-adjudication ranker's
        # subtype would incorrectly restore it in the summary, reference
        # medians, therapy scope, and decomposition routing.
        return None
    if active_code:
        try:
            from .analyze import cancer_type_tree_relationship

            relationship = cancer_type_tree_relationship(
                active_code,
                winning_subtype,
            )
        except Exception:
            relationship = "unknown"
        if relationship not in {"same", "descendant", "unknown"}:
            # A subtype may refine its active parent, but it may not broaden to
            # an ancestor or jump sideways to a sibling branch. Those codes can
            # remain in the differential; they are not this report's subtype.
            return None
    return winning_subtype


def _match_curated_subtype(parent_code, *candidates):
    """Return the exact curated subtype string matching any candidate."""
    if not parent_code:
        return None
    try:
        from pirlygenes.gene_sets_cancer import cancer_key_genes_subtypes

        curated_subtypes = [
            _clean_text(item) for item in cancer_key_genes_subtypes(parent_code)
        ]
    except Exception:
        return None

    curated_subtypes = [item for item in curated_subtypes if item]
    if not curated_subtypes:
        return None

    exact_lookup = {item: item for item in curated_subtypes}
    lower_lookup = {item.lower(): item for item in curated_subtypes}

    for candidate in candidates:
        raw = _clean_text(candidate)
        if not raw:
            continue
        normalized = raw.replace("-", "_")
        variants = (
            raw,
            normalized,
            raw.lower(),
            normalized.lower(),
            raw.upper(),
            normalized.upper(),
        )
        for variant in variants:
            if variant in exact_lookup:
                return exact_lookup[variant]
        for variant in variants:
            match = lower_lookup.get(str(variant).lower())
            if match:
                return match
    return None


def cancer_key_genes_lookup_for_analysis(cancer_code, analysis, ranges_df=None):
    """Return ``(panel_code, panel_subtype)`` for curated report lookups.

    Most samples use their top-level cancer code directly. Some need a
    subtype-filtered panel (for example ``SARC`` + ``leiomyosarcoma``),
    while others resolve onto a different curated code entirely (for
    example a ``SARC`` umbrella call that degeneracy-resolution upgrades
    to ``OS``).
    """
    default_code = _clean_text(cancer_code)
    resolved_code = resolved_subtype_code_for_analysis(
        analysis,
        ranges_df=ranges_df,
    )

    try:
        from trufflepig.cancer_ontology import cancer_type_registry
        from pirlygenes.gene_sets_cancer import (
            cancer_key_genes_cancer_types,
        )

        curated_codes = {_clean_text(code) for code in cancer_key_genes_cancer_types()}
        reg = cancer_type_registry()
        default_match = reg[reg["code"] == default_code]
        default_is_grouping = bool(
            not default_match.empty
            and _clean_text(default_match.iloc[0].get("ontology_level"))
            == "grouping"
        )
        # A concrete report entity is authoritative.  Subtype resolution may
        # legitimately narrow a grouping, but it must not replace an exact
        # entity with stale sibling context carried for expression comparison.
        lookup_code = (
            resolved_code
            if default_is_grouping and resolved_code
            else default_code or resolved_code
        )
        if lookup_code and lookup_code in curated_codes:
            return lookup_code, None

        if lookup_code:
            match = reg[reg["code"] == lookup_code]
            if not match.empty:
                row = match.iloc[0]
                parent_code = _clean_text(row.get("parent_code"))
                subtype_key = _clean_text(row.get("subtype_key"))
                suffix = ""
                if parent_code and lookup_code.startswith(parent_code + "_"):
                    suffix = lookup_code[len(parent_code) + 1 :]
                matched_subtype = _match_curated_subtype(
                    parent_code,
                    subtype_key,
                    suffix,
                )
                if parent_code and matched_subtype:
                    return parent_code, matched_subtype

        if default_code and default_code in curated_codes:
            return default_code, None
    except Exception:
        pass

    return default_code or resolved_code, None


def cancer_therapy_panel_for_analysis(
    cancer_code,
    analysis,
    ranges_df=None,
    *,
    therapy_targets_loader=None,
):
    """Return the complete curated therapy panel for the active report scope.

    Pirlygenes is the primary disease-curation source. Trufflepig adds a small
    variant-gated layer for infantile spindle tumors whose upstream panel is
    empty. Exact molecular panels take precedence over a generic parent
    fallback; other uncurated descendants retain the historical parent-panel
    behavior.
    """
    import pandas as pd
    if therapy_targets_loader is None:
        from pirlygenes.gene_sets_cancer import cancer_therapy_targets

        therapy_targets_loader = cancer_therapy_targets

    from .infantile_spindle import infantile_spindle_therapy_targets

    active_cancer_code = _clean_text(cancer_code)
    if isinstance(analysis, dict):
        active_cancer_code = (
            _clean_text(analysis.get("report_scope_cancer_type"))
            or _clean_text(analysis.get("cancer_type"))
            or active_cancer_code
        )

    if analysis and analysis.get("cancer_type_abstention"):
        # Do not fall back from an unresolved diagnosis to its exploratory
        # sarcoma reference, even when a loader has parent-panel defaults.
        return active_cancer_code, None, pd.DataFrame()

    # Histology-specific treatment evidence follows the report entity, not an
    # expression-only child carried for reference/marker interpretation.  A
    # broad SARC report with a PEComa-like expression pattern must not inherit
    # the PEComa indication. An independently confirmed/corrected child (for
    # example an MDM2-amplified sarcoma resolved to osteosarcoma by bone-site
    # context) can supply the narrower panel.
    panel_code, panel_subtype = active_cancer_code, None
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        registry = cancer_type_registry()
        match = registry[registry["code"] == active_cancer_code]
        is_grouping = bool(
            not match.empty
            and str(match.iloc[0].get("ontology_level") or "").strip()
            == "grouping"
        )
    except Exception:
        is_grouping = False

    if is_grouping:
        resolution = subtype_resolution_for_analysis(analysis, ranges_df=ranges_df)
        if resolution.get("status") in {"confirmed", "corrected"}:
            panel_code, panel_subtype = cancer_key_genes_lookup_for_analysis(
                active_cancer_code,
                analysis,
                ranges_df=ranges_df,
            )

    targets_df = (
        therapy_targets_loader(panel_code, subtype=panel_subtype)
        if panel_subtype
        else therapy_targets_loader(panel_code)
    )
    # CRC is a computed COAD+READ grouping in the cancer ontology.  The
    # upstream therapy registry is intentionally stored on the anatomic child
    # codes, so a decomposition-supported parent CRC call would otherwise lose
    # the entire colorectal treatment/testing panel.  Use the union here while
    # retaining CRC as the report scope; duplicated mCRC rows are collapsed
    # below with the normal therapy-panel dedupe.
    if (
        is_grouping
        and active_cancer_code == "CRC"
        and (targets_df is None or targets_df.empty)
    ):
        child_panels = []
        for child_code in ("COAD", "READ"):
            child = therapy_targets_loader(child_code)
            if child is not None and not child.empty:
                child = filter_current_therapy_targets(child).copy()
                if "cancer_code" in child.columns:
                    child["cancer_code"] = active_cancer_code
                child_panels.append(child)
        if child_panels:
            targets_df = pd.concat(child_panels, ignore_index=True, sort=False)
            if "agent" in targets_df.columns:
                targets_df = targets_df.drop_duplicates(
                    subset=["agent"], keep="first"
                ).reset_index(drop=True)
    if not is_grouping and (targets_df is None or targets_df.empty):
        mapped_code, mapped_subtype = cancer_key_genes_lookup_for_analysis(
            active_cancer_code,
            analysis,
            ranges_df=ranges_df,
        )
        if mapped_subtype or mapped_code != active_cancer_code:
            mapped_targets = (
                therapy_targets_loader(mapped_code, subtype=mapped_subtype)
                if mapped_subtype
                else therapy_targets_loader(mapped_code)
            )
            if mapped_targets is not None and not mapped_targets.empty:
                panel_code, panel_subtype, targets_df = (
                    mapped_code,
                    mapped_subtype,
                    mapped_targets,
                )
    if (
        is_grouping
        and panel_code == active_cancer_code
        and not panel_subtype
        and targets_df is not None
        and "subtype" in targets_df.columns
    ):
        subtype = targets_df["subtype"].fillna("").astype(str).str.strip()
        molecular_match = targets_df.apply(
            lambda row: bool(supplied_variant_supports_target_row(row, analysis)),
            axis=1,
        )
        # Parent-wide rows are valid for the broad report. A child-specific
        # row may cross that boundary only when the sample itself supplies the
        # molecular eligibility event; expression resemblance is insufficient.
        targets_df = targets_df.loc[~subtype.astype(bool) | molecular_match]

    # The loader resolves direct child codes to their curated table tile (e.g.
    # SARC_GIST -> SARC/gist). Carry that scope through the evidence join. An
    # unresolved grouping must never acquire a subtype from its therapy rows.
    if (
        targets_df is not None
        and not targets_df.empty
        and (not is_grouping or panel_subtype)
        and {"cancer_code", "subtype"}.issubset(targets_df.columns)
    ):
        scopes = {
            (_clean_text(row["cancer_code"]), _clean_text(row["subtype"]))
            for row in targets_df.to_dict("records")
        }
        if len(scopes) == 1:
            resolved_code, resolved_subtype = scopes.pop()
            if resolved_code:
                panel_code, panel_subtype = resolved_code, resolved_subtype or None

    molecular_df = infantile_spindle_therapy_targets(active_cancer_code, analysis)
    has_molecular_panel = molecular_df is not None and not molecular_df.empty

    if (targets_df is None or targets_df.empty) and not has_molecular_panel:
        parent_code = _cancer_registry_parent_codes().get(_clean_text(panel_code), "")
        if parent_code and parent_code != panel_code:
            parent_targets = therapy_targets_loader(parent_code)
            if parent_targets is not None and not parent_targets.empty:
                # A parent can contain mutually exclusive subtype panels.  An
                # unmapped child may inherit only genuinely parent-wide rows,
                # never every sibling's therapies (for example IMT inheriting
                # GIST, liposarcoma, and MPNST drugs from the SARC table).
                if "subtype" in parent_targets.columns:
                    subtype = parent_targets["subtype"].fillna("").astype(str).str.strip()
                    parent_targets = parent_targets.loc[~subtype.astype(bool)]
                if not parent_targets.empty:
                    panel_code, panel_subtype, targets_df = (
                        parent_code,
                        None,
                        parent_targets,
                    )

    supplement_df = pd.DataFrame(
        _current_therapy_supplement_rows(active_cancer_code)
    )
    base_parts = [
        frame
        for frame in (targets_df, molecular_df, supplement_df)
        if frame is not None and not frame.empty
    ]
    from .treatment_history import (
        add_population_therapy_evidence,
        treatment_history_supplement_rows,
    )

    existing_rows = (
        pd.concat(base_parts, ignore_index=True, sort=False)
        if base_parts
        else pd.DataFrame()
    )
    history_df = pd.DataFrame(
        treatment_history_supplement_rows(
            analysis,
            cancer_code=active_cancer_code,
            existing_rows=existing_rows,
        )
    )
    parts = [*base_parts, *([history_df] if not history_df.empty else [])]
    if not parts:
        if targets_df is not None:
            return panel_code, panel_subtype, targets_df.reset_index(drop=True)
        return panel_code, panel_subtype, pd.DataFrame()
    targets_df = pd.concat(parts, ignore_index=True, sort=False)
    dedupe_columns = [
        col
        for col in ("cancer_code", "subtype", "symbol", "agent", "indication")
        if col in targets_df.columns
    ]
    if dedupe_columns:
        targets_df = targets_df.drop_duplicates(subset=dedupe_columns, keep="last")
    targets_df = filter_current_therapy_targets(targets_df)
    targets_df = add_population_therapy_evidence(
        targets_df,
        cancer_code=panel_code,
        subtype=panel_subtype or "",
    )
    return panel_code, panel_subtype, targets_df


def subtype_key_for_analysis(analysis, ranges_df=None):
    """Return the curated subtype key implied by the current analysis."""
    winning_subtype = resolved_subtype_code_for_analysis(
        analysis,
        ranges_df=ranges_df,
    )
    if not winning_subtype:
        return None

    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        match = reg[reg["code"] == winning_subtype]
        if match.empty:
            return None
        row = match.iloc[0]
        subtype_key = str(row.get("subtype_key") or "").strip()
        if subtype_key and subtype_key.lower() != "nan":
            return subtype_key
        parent_code = str(row.get("parent_code") or "").strip()
        code = str(row.get("code") or "").strip()
        if parent_code and code.startswith(parent_code + "_"):
            suffix = code[len(parent_code) + 1 :].strip().lower()
            return suffix or None
    except Exception:
        return None
    return None
