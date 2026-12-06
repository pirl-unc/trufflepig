# Licensed under the Apache License, Version 2.0

"""Calibrated RNA-only clinical biomarker proxies with explicit assay boundaries.

Each proxy runs from a single bulk RNA-seq expression sample (gene-level TPM)
plus optional tumor-attribution / purity / supplied clinical context.  Every
proxy is strictly ``claim_scope="context_only"`` and ``eligibility_established=False``:

- ``msi_mmr`` (#148): calibrated MSI/MMR confirmatory-test triage built on the
  existing mismatch-repair expression ensemble, calibrated by tumor family and
  estimated RNA tumor fraction, preserving supplied higher-authority clinical
  MSI/MMR assays and surfacing discordance.
- ``hrd`` (#149): homologous-recombination-deficiency (HRD-like) transcriptional
  phenotype proxy to prioritize tumor DNA HRR / genomic-scar / matched germline
  testing and explain possible platinum/PARP biology.
- ``pten_pi3k`` (#150): PTEN-low / PI3K-AKT functional-state proxy combining
  bulk PTEN, reliable modeled tumor attribution, cohort percentile, and
  downstream PI3K/AKT/FOXO pathway transcription, requiring PTEN IHC and tumor
  DNA CNA/sequence confirmation.
- ``psma_folh1`` (#151): PSMA / FOLH1 expression-context proxy combining bulk
  FOLH1, reliable modeled tumor attribution, prostate/selected-cancer reference
  percentiles, AR/neuroendocrine lineage state, and normal-tissue reference
  liabilities, prioritizing PSMA PET imaging without acting as a PSMA-PET
  substitute.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
import math
import re
from typing import Any, Mapping


# ── Identifiers & calibration versions ─────────────────────────────────────

MSI_MMR_PROXY_ID = "msi_mmr_expression_triage_rna"
MSI_MMR_CALIBRATION_VERSION = "msi_mmr_triage_cal_v1"
MSI_MMR_CORE_GENES = ("MLH1", "PMS2", "MSH2", "MSH6")

HRD_PROXY_ID = "hrd_transcriptional_phenotype_rna"
HRD_CALIBRATION_VERSION = "hrd_phenotype_cal_v1"
HRD_CORE_HRR_GENES = ("BRCA1", "BRCA2", "RAD51C", "PALB2", "BARD1", "ATM")
HRD_REPLICATION_STRESS_GENES = (
    "POLQ",
    "PARP1",
    "CHEK1",
    "EXO1",
    "BLM",
    "RAD51",
    "FANCI",
    "BRIP1",
    "RRM2",
    "TOP2A",
)
HRD_SPECIFIC_COMPENSATION_GENES = ("POLQ", "PARP1", "CHEK1", "EXO1", "BLM")
HRD_EPIGENETIC_SILENCE_GENES = ("BRCA1", "RAD51C", "PALB2")
HRD_PANEL_GENES = (*HRD_CORE_HRR_GENES, *HRD_REPLICATION_STRESS_GENES)
HRD_CLINICAL_DNA_GENES = frozenset(
    {"BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "ATM", "CDK12", "CHEK2", "BARD1", "BRIP1"}
)

PTEN_PI3K_PROXY_ID = "pten_pi3k_functional_state_rna"
PTEN_PI3K_CALIBRATION_VERSION = "pten_pi3k_state_cal_v1"
PTEN_CORE_GENE = "PTEN"
PI3K_AKT_UP_GENES = (
    "SLC2A1",
    "HK2",
    "LDHA",
    "VEGFA",
    "FASN",
    "SCD",
    "ACLY",
    "CCND1",
    "MYC",
    "EIF4EBP1",
)
PI3K_FOXO_REPRESSED_GENES = (
    "FOXO1",
    "FOXO3",
    "CDKN1B",
    "BCL2L11",
    "TXNIP",
    "INPP4B",
)
PTEN_PI3K_PANEL_GENES = (PTEN_CORE_GENE, *PI3K_AKT_UP_GENES, *PI3K_FOXO_REPRESSED_GENES)
PTEN_PI3K_DNA_GENES = frozenset({"PTEN", "PIK3CA", "AKT1", "AKT2", "AKT3", "PIK3R1"})

PSMA_FOLH1_PROXY_ID = "psma_folh1_expression_context_rna"
PSMA_FOLH1_CALIBRATION_VERSION = "psma_folh1_context_cal_v1"
PSMA_CORE_GENE = "FOLH1"
PSMA_AR_STATE_GENES = ("AR", "KLK3", "KLK2", "TMPRSS2", "NKX3-1", "STEAP4", "SLC45A3")
PSMA_NE_STATE_GENES = ("CHGA", "SYP", "ENO2", "INSM1", "ASCL1", "NCAM1", "NEUROD1")
PSMA_FOLH1_PANEL_GENES = (PSMA_CORE_GENE, *PSMA_AR_STATE_GENES, *PSMA_NE_STATE_GENES)
PSMA_KEY_LIABILITY_TISSUES = (
    "salivary_gland",
    "kidney",
    "duodenum",
    "small_intestine",
    "prostate",
)
# Fallback HPA consensus nTPM snapshot when the pan-cancer matrix is not loaded
# in minimal offline/unit environments (sourced from HPA v23 / pirlygenes).
_FOLH1_NORMAL_LIABILITY_FALLBACK_NTPM: dict[str, float] = {
    "duodenum": 367.3,
    "prostate": 123.7,
    "small_intestine": 101.1,
    "salivary_gland": 29.2,
    "kidney": 19.8,
}


# ── Per-tumor-family calibration tables ────────────────────────────────────

MSI_MMR_FAMILY_CALIBRATION: dict[str, dict[str, Any]] = {
    "colorectal": {
        "in_domain": True,
        "context_group": "CRC",
        "support_threshold": 0.65,
        "non_support_threshold": 0.25,
        "min_purity_for_call": 0.20,
        "borderline_purity": 0.35,
        "expected_sensitivity": 0.92,
        "expected_specificity": 0.96,
        "heldout_leave_tissue_out_accuracy": 0.9570,
        "training_cohorts": ("CRC", "STAD", "UCEC"),
        "training_sample_count": 1386,
        "notes": (
            "In-domain CRC calibration derived from the 3-member sample-gene-z MMR "
            "ensemble (leave-tissue-out CRC accuracy 95.7%, pooled 5-fold 96.3%)."
        ),
    },
    "gastric_upper_gi": {
        "in_domain": True,
        "context_group": "STAD",
        "support_threshold": 0.68,
        "non_support_threshold": 0.25,
        "min_purity_for_call": 0.20,
        "borderline_purity": 0.35,
        "expected_sensitivity": 0.90,
        "expected_specificity": 0.95,
        "heldout_leave_tissue_out_accuracy": 0.9566,
        "training_cohorts": ("CRC", "STAD", "UCEC"),
        "training_sample_count": 1386,
        "notes": (
            "In-domain gastric/GEJ calibration derived from the 3-member MMR "
            "ensemble (leave-tissue-out STAD accuracy 95.7%)."
        ),
    },
    "endometrial_gyne": {
        "in_domain": True,
        "context_group": "UCEC",
        "support_threshold": 0.72,
        "non_support_threshold": 0.22,
        "min_purity_for_call": 0.20,
        "borderline_purity": 0.35,
        "expected_sensitivity": 0.86,
        "expected_specificity": 0.91,
        "heldout_leave_tissue_out_accuracy": 0.8886,
        "training_cohorts": ("CRC", "STAD", "UCEC"),
        "training_sample_count": 1386,
        "notes": (
            "In-domain endometrial calibration with wider indeterminate zone "
            "(leave-tissue-out UCEC accuracy 88.9%) to account for serous/POLE overlap."
        ),
    },
    "other_solid": {
        "in_domain": False,
        "context_group": "",
        "support_threshold": 0.80,
        "non_support_threshold": 0.18,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "expected_sensitivity": None,
        "expected_specificity": None,
        "heldout_leave_tissue_out_accuracy": None,
        "training_cohorts": ("CRC", "STAD", "UCEC"),
        "training_sample_count": 1386,
        "notes": (
            "Out-of-domain tumor family: the MMR ensemble was trained on CRC/STAD/UCEC. "
            "Use wider triage thresholds and confirm with validated clinical MSI/MMR testing."
        ),
    },
}

HRD_FAMILY_CALIBRATION: dict[str, dict[str, Any]] = {
    "ovarian_gyne": {
        "in_domain": True,
        "support_threshold": 0.85,
        "non_support_threshold": 0.10,
        "min_compensation_log2_fold": 0.55,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "prior_hrd_prevalence_tier": "high",
        "notes": (
            "High-prior gynecologic/HGSOC HRD transcriptional phenotype calibration "
            "(exploratory; requires tumor DNA HRR + genomic-scar + germline confirmation)."
        ),
    },
    "breast": {
        "in_domain": True,
        "support_threshold": 0.90,
        "non_support_threshold": 0.10,
        "min_compensation_log2_fold": 0.55,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "prior_hrd_prevalence_tier": "moderate_high",
        "notes": (
            "Breast-cancer HRD transcriptional phenotype calibration; proliferation-guarded "
            "using MMEJ/repair compensation (POLQ/PARP1/CHEK1/EXO1/BLM) and core HRR genes."
        ),
    },
    "prostate": {
        "in_domain": True,
        "support_threshold": 0.95,
        "non_support_threshold": 0.10,
        "min_compensation_log2_fold": 0.55,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "prior_hrd_prevalence_tier": "moderate",
        "notes": (
            "Prostate-cancer HRD transcriptional phenotype calibration; prioritizes "
            "BRCA1/2, PALB2, ATM, and HRR DNA/germline testing."
        ),
    },
    "pancreatic_biliary": {
        "in_domain": True,
        "support_threshold": 0.90,
        "non_support_threshold": 0.05,
        "min_compensation_log2_fold": 0.50,
        "min_purity_for_call": 0.20,
        "borderline_purity": 0.35,
        "prior_hrd_prevalence_tier": "moderate",
        "notes": (
            "Stromal-rich pancreatic/biliary HRD phenotype calibration with explicit "
            "low-purity protection."
        ),
    },
    "solid_other": {
        "in_domain": False,
        "support_threshold": 1.10,
        "non_support_threshold": 0.05,
        "min_compensation_log2_fold": 0.65,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "prior_hrd_prevalence_tier": "low_or_unestablished",
        "notes": (
            "Conservative pan-cancer HRD-like transcriptional exploration outside core "
            "BRCA-associated families."
        ),
    },
}

PTEN_PI3K_FAMILY_CALIBRATION: dict[str, dict[str, Any]] = {
    "prostate": {
        "in_domain": True,
        "pten_low_fold": 0.48,
        "pten_retained_fold": 0.85,
        "pten_low_percentile": 0.22,
        "pi3k_active_threshold": 0.55,
        "pi3k_quiet_threshold": 0.15,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "notes": (
            "Prostate PTEN/PI3K-AKT functional-state context calibration; PTEN IHC "
            "and DNA copy-number/sequence confirmation are mandatory for AKT-pathway decisions."
        ),
    },
    "breast": {
        "in_domain": True,
        "pten_low_fold": 0.45,
        "pten_retained_fold": 0.85,
        "pten_low_percentile": 0.20,
        "pi3k_active_threshold": 0.55,
        "pi3k_quiet_threshold": 0.15,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "notes": (
            "Breast PTEN/PI3K-AKT functional-state context calibration; PIK3CA/AKT1 "
            "mutations frequently activate PI3K transcription with retained PTEN mRNA."
        ),
    },
    "endometrial_gyne": {
        "in_domain": True,
        "pten_low_fold": 0.45,
        "pten_retained_fold": 0.85,
        "pten_low_percentile": 0.20,
        "pi3k_active_threshold": 0.50,
        "pi3k_quiet_threshold": 0.15,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "notes": "Endometrial/gynecologic PTEN/PI3K-AKT functional-state context calibration.",
    },
    "cns_glioma": {
        "in_domain": True,
        "pten_low_fold": 0.45,
        "pten_retained_fold": 0.85,
        "pten_low_percentile": 0.20,
        "pi3k_active_threshold": 0.55,
        "pi3k_quiet_threshold": 0.15,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.35,
        "notes": "Glioma 10q/PTEN functional-state context calibration.",
    },
    "solid_other": {
        "in_domain": False,
        "pten_low_fold": 0.42,
        "pten_retained_fold": 0.85,
        "pten_low_percentile": 0.18,
        "pi3k_active_threshold": 0.60,
        "pi3k_quiet_threshold": 0.15,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "notes": "Conservative pan-cancer PTEN/PI3K-AKT transcriptional context calibration.",
    },
}

PSMA_FOLH1_FAMILY_CALIBRATION: dict[str, dict[str, Any]] = {
    "prostate": {
        "in_domain": True,
        "support_bulk_tpm": 15.0,
        "support_fold_vs_ref": 0.50,
        "support_percentile": 0.35,
        "not_supported_bulk_tpm": 2.0,
        "min_purity_for_call": 0.20,
        "borderline_purity": 0.35,
        "notes": (
            "Prostate FOLH1/PSMA expression-context calibration; combines bulk and "
            "modeled tumor-attributed FOLH1 with AR/NE lineage state and normal-organ "
            "liabilities. Does not substitute for whole-body PSMA PET imaging."
        ),
    },
    "renal": {
        "in_domain": False,
        "support_bulk_tpm": 20.0,
        "support_fold_vs_ref": 2.0,
        "support_percentile": 0.75,
        "not_supported_bulk_tpm": 2.0,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "notes": (
            "Renal FOLH1 context (often tumor neovasculature rather than malignant cells; "
            "PSMA radioligand use is investigational outside mCRPC)."
        ),
    },
    "salivary": {
        "in_domain": False,
        "support_bulk_tpm": 20.0,
        "support_fold_vs_ref": 2.0,
        "support_percentile": 0.75,
        "not_supported_bulk_tpm": 2.0,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "notes": (
            "Salivary-gland tumor FOLH1 context; normal salivary parenchyma natively "
            "expresses FOLH1, complicating bulk source attribution."
        ),
    },
    "solid_other": {
        "in_domain": False,
        "support_bulk_tpm": 20.0,
        "support_fold_vs_ref": 2.0,
        "support_percentile": 0.80,
        "not_supported_bulk_tpm": 2.0,
        "min_purity_for_call": 0.25,
        "borderline_purity": 0.40,
        "notes": (
            "Non-prostate FOLH1 context; bulk signal frequently reflects endothelial / "
            "neovascular expression rather than tumor-cell surface PSMA."
        ),
    },
}


# ── Prohibited clinical-claim guardrail patterns ───────────────────────────

PROHIBITED_RNA_ONLY_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "asserts_msi_high_from_rna",
        re.compile(
            r"\b(?:is|are|confirmed|classified as|established as|called)\s+MSI-?H(?:igh)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_dmmr_from_rna",
        re.compile(
            r"\b(?:is|are|confirmed|classified as|established as|called)\s+dMMR\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_checkpoint_eligible_from_rna",
        re.compile(
            r"(?<!not\s)(?<!never\s)\bcheckpoint[- ]eligible\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_hrd_positive_from_rna",
        re.compile(
            r"\b(?:is|are|confirmed|established as|called)\s+HRD[- ]positive\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_parp_eligible_from_rna",
        re.compile(
            r"(?<!not\s)(?<!never\s)\bPARP[- ](?:inhibitor[- ])?eligible\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_germline_brca_from_rna",
        re.compile(
            r"\b(?:establishes|confirms|proves|indicates)\s+germline\s+BRCA\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_pten_protein_loss_from_rna",
        re.compile(
            r"\b(?:establishes|confirms|proves)\s+PTEN\s+protein\s+loss\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_psma_pet_status_from_rna",
        re.compile(
            r"\b(?:is|are|confirmed|established as|called)\s+PSMA[- ]PET\s+(?:positive|negative)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "asserts_radioligand_eligible_from_rna",
        re.compile(
            r"(?<!not\s)(?<!never\s)\bradioligand[- ]eligible\b",
            re.IGNORECASE,
        ),
    ),
)


def find_prohibited_rna_only_claims(text: str) -> list[str]:
    """Return names of any prohibited RNA-only clinical claim patterns matched."""
    cleaned = str(text or "")
    return [
        name
        for name, pattern in PROHIBITED_RNA_ONLY_CLAIM_PATTERNS
        if pattern.search(cleaned)
    ]


# ── Core typed proxy dataclass ─────────────────────────────────────────────


@dataclass(frozen=True)
class ClinicalRNABiomarkerProxy:
    """One calibrated, auditable RNA-only clinical biomarker proxy."""

    proxy_id: str
    proxy_key: str
    label: str
    status: str
    claim_scope: str
    clinical_claim: str
    eligibility_established: bool
    input_class: str
    reference_cancer_type: str
    tumor_family: str
    calibration_version: str
    calibration_status: str
    calibration: dict[str, Any]
    purity_context: dict[str, Any]
    score: float | None
    raw_score: float | None
    genes_expected: tuple[str, ...]
    genes_measured: tuple[str, ...]
    genes_missing: tuple[str, ...]
    missing_fraction: float
    gene_evidence: tuple[dict[str, Any], ...]
    signal_details: dict[str, Any]
    supplied_clinical_evidence: dict[str, Any]
    decision_basis: str
    confirmation_priority: str
    confirmatory_assay_request: dict[str, Any]
    required_confirmation: tuple[str, ...]
    downstream_effect: str
    prohibited_claims: tuple[str, ...] = field(default_factory=tuple)
    caveats: tuple[str, ...] = field(default_factory=tuple)
    reference_panel_kind: str = "external_observed_cancer_cohort"
    reference_panel_component_codes: tuple[str, ...] = field(default_factory=tuple)
    reference_panel_sources: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.claim_scope != "context_only" or self.clinical_claim != "context_only":
            raise ValueError(
                f"{self.proxy_id}: RNA-only proxy must carry claim_scope='context_only'"
            )
        if self.eligibility_established is not False:
            raise ValueError(
                f"{self.proxy_id}: RNA-only proxy can never set eligibility_established=True"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Shared low-level helpers ───────────────────────────────────────────────


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _clean_symbol_map(values: Mapping[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in (values or {}).items():
        symbol = str(key or "").strip().upper()
        number = _finite_float(value)
        if symbol and number is not None:
            out[symbol] = max(0.0, number)
    return out


def _range_rows_by_symbol(ranges_df) -> dict[str, dict[str, Any]]:
    if ranges_df is None or not hasattr(ranges_df, "columns"):
        return {}
    if "symbol" not in ranges_df.columns:
        return {}
    from .common import ranges_records

    return {
        str(row.get("symbol") or "").strip().upper(): row
        for row in ranges_records(ranges_df)
        if str(row.get("symbol") or "").strip()
    }


def _extract_purity_context(
    purity: Mapping[str, Any] | None,
    *,
    min_purity_for_call: float,
    borderline_purity: float,
) -> dict[str, Any]:
    estimate = None
    if isinstance(purity, Mapping):
        for key in ("overall_estimate", "estimate", "selected_estimate"):
            estimate = _finite_float(purity.get(key))
            if estimate is not None:
                break
    if estimate is not None:
        estimate = max(0.0, min(1.0, estimate))
    if estimate is None:
        state = "unknown"
    elif estimate < min_purity_for_call:
        state = "low"
    elif estimate < borderline_purity:
        state = "borderline"
    else:
        state = "adequate"
    return {
        "estimated_tumor_fraction": round(estimate, 4) if estimate is not None else None,
        "purity_state": state,
        "min_purity_for_call": min_purity_for_call,
        "borderline_purity": borderline_purity,
        "low_purity_preserved": state == "low",
    }


def _canonical_base_code(cancer_type: str) -> str:
    code = str(cancer_type or "").strip().upper()
    if not code:
        return ""
    for suffix in ("_MSI", "_MSS", "_MSIH", "_DMMR", "_PMMR", "_BASAL", "_LUMINAL", "_HER2"):
        if code.endswith(suffix):
            return code[: -len(suffix)]
    return code


def resolve_msi_mmr_family(cancer_type: str) -> str:
    base = _canonical_base_code(cancer_type)
    if base in {"COAD", "READ", "CRC", "COLON", "RECTAL"}:
        return "colorectal"
    if base in {"STAD", "GEJ", "ESCA_ADENO", "ESCA"}:
        return "gastric_upper_gi"
    if base in {"UCEC", "UCS", "ENDOMETRIAL"}:
        return "endometrial_gyne"
    return "other_solid"


def resolve_hrd_family(cancer_type: str) -> str:
    base = _canonical_base_code(cancer_type)
    if base in {"OV", "HGSOC", "UCS", "UCEC", "OVCA"}:
        return "ovarian_gyne"
    if base in {"BRCA", "TNBC"} or base.startswith("BRCA_"):
        return "breast"
    if base in {"PRAD", "CRPC", "NEPC"} or base.startswith("PRAD_"):
        return "prostate"
    if base in {"PAAD", "CHOL", "GBC"}:
        return "pancreatic_biliary"
    return "solid_other"


def resolve_pten_pi3k_family(cancer_type: str) -> str:
    base = _canonical_base_code(cancer_type)
    if base in {"PRAD", "CRPC", "NEPC"} or base.startswith("PRAD_"):
        return "prostate"
    if base in {"BRCA", "TNBC"} or base.startswith("BRCA_"):
        return "breast"
    if base in {"UCEC", "UCS", "OV", "HGSOC"}:
        return "endometrial_gyne"
    if base in {"GBM", "LGG", "GLIOMA"}:
        return "cns_glioma"
    return "solid_other"


def resolve_psma_folh1_family(cancer_type: str) -> str:
    base = _canonical_base_code(cancer_type)
    if base in {"PRAD", "CRPC", "NEPC"} or base.startswith("PRAD_"):
        return "prostate"
    if base in {"KIRC", "KIRP", "KICH"}:
        return "renal"
    if base in {"ADCC", "SGC", "ACINIC"}:
        return "salivary"
    return "solid_other"


def _reference_gene_medians(
    cancer_type: str,
    genes: tuple[str, ...],
) -> tuple[dict[str, float], tuple[str, ...], tuple[str, ...]]:
    """Return external observed-cohort medians for the requested gene tuple."""
    requested = str(cancer_type or "").strip().upper()
    if not requested or not genes:
        return {}, (), ()
    return _reference_gene_medians_cached(requested, tuple(dict.fromkeys(genes)))


@lru_cache(maxsize=64)
def _reference_gene_medians_cached(
    requested: str,
    genes: tuple[str, ...],
) -> tuple[dict[str, float], tuple[str, ...], tuple[str, ...]]:
    import pandas as pd

    from .reference import cancer_reference_expression

    try:
        reference = cancer_reference_expression(
            cancer_types=requested,
            genes=list(genes),
            normalize="tpm_clean",
            format="long",
            include_provenance=True,
        )
    except (FileNotFoundError, KeyError, RuntimeError, ValueError):
        return {}, (), ()
    required = {"Symbol", "expression"}
    if reference is None or reference.empty or not required.issubset(reference.columns):
        return {}, (), ()
    if "normalization" in reference.columns:
        reference = reference[
            reference["normalization"].astype(str).str.lower().eq("tpm_clean")
        ].copy()
    if reference.empty:
        return {}, (), ()
    reference = reference.assign(
        _symbol=reference["Symbol"].fillna("").astype(str).str.strip().str.upper(),
        _expression=pd.to_numeric(reference["expression"], errors="coerce"),
    )
    reference = reference[
        reference["_symbol"].astype(bool) & reference["_expression"].notna()
    ]
    medians_raw = (
        reference.groupby("_symbol", sort=False)["_expression"]
        .median()
        .clip(lower=0.0)
        .astype(float)
        .to_dict()
    )
    medians = {str(k): float(v) for k, v in medians_raw.items()}
    component_codes = tuple(
        sorted(
            {
                str(value).strip().upper()
                for value in reference.get("cancer_code", ())
                if str(value).strip()
            }
        )
    )
    sources = tuple(
        sorted(
            {
                str(value).strip()
                for value in reference.get("source_cohort", ())
                if str(value).strip()
            }
        )
    )
    return medians, component_codes, sources


@lru_cache(maxsize=16)
def _normal_tissue_reference_ntpm(symbol: str) -> dict[str, float]:
    """Return HPA normal-tissue nTPM reference values for one gene."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return {}
    try:
        from .reference import pan_cancer_expression

        df = pan_cancer_expression()
    except Exception:  # noqa: BLE001 — clean fallback for offline/minimal unit tests
        df = None
    if df is not None and not df.empty and "Symbol" in df.columns:
        matches = df[df["Symbol"].astype(str).str.upper() == sym]
        if not matches.empty:
            row = matches.iloc[0]
            out: dict[str, float] = {}
            for col in df.columns:
                if col.endswith("_nTPM"):
                    val = _finite_float(row.get(col))
                    if val is not None:
                        out[col.removesuffix("_nTPM")] = round(max(0.0, val), 2)
            if out:
                return out
    if sym == PSMA_CORE_GENE:
        return dict(_FOLH1_NORMAL_LIABILITY_FALLBACK_NTPM)
    return {}


def _build_gene_evidence_rows(
    genes: tuple[str, ...],
    sample: Mapping[str, float],
    reference: Mapping[str, float],
    range_rows: Mapping[str, dict[str, Any]],
    *,
    pseudocount: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, float]]:
    evidence: list[dict[str, Any]] = []
    folds: dict[str, float] = {}
    log2_folds: dict[str, float] = {}
    for gene in genes:
        bulk_tpm = sample.get(gene)
        ref_tpm = reference.get(gene)
        fold = None
        log2_fold = None
        if bulk_tpm is not None and ref_tpm is not None:
            fold = (bulk_tpm + pseudocount) / (ref_tpm + pseudocount)
            log2_fold = math.log2(max(fold, 1e-6))
            folds[gene] = fold
            log2_folds[gene] = log2_fold
        estimate = range_rows.get(gene) or {}
        evidence.append(
            {
                "symbol": gene,
                "patient_bulk_tpm_measured": (
                    round(bulk_tpm, 3) if bulk_tpm is not None else None
                ),
                "external_cancer_reference_panel_median_tpm": (
                    round(ref_tpm, 3) if ref_tpm is not None else None
                ),
                "fold_vs_external_cancer_reference_panel": (
                    round(fold, 3) if fold is not None else None
                ),
                "log2_fold_vs_external_cancer_reference_panel": (
                    round(log2_fold, 3) if log2_fold is not None else None
                ),
                "patient_tumor_attributed_tpm_rna_model_estimate": (
                    round(val, 3)
                    if (val := _finite_float(estimate.get("attr_tumor_tpm"))) is not None
                    else None
                ),
                "patient_tumor_attributed_fraction_rna_model_estimate": (
                    round(val, 3)
                    if (val := _finite_float(estimate.get("attr_tumor_fraction")))
                    is not None
                    else None
                ),
                "pan_cancer_reference_percentile": (
                    round(val, 3)
                    if (val := _finite_float(estimate.get("tcga_percentile"))) is not None
                    else None
                ),
                "rna_model_source_status": str(
                    estimate.get("attr_status")
                    or estimate.get("attr_top_compartment")
                    or ""
                ),
            }
        )
    return evidence, folds, log2_folds


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _variant_records_for_genes(
    analysis: Mapping[str, Any] | None,
    genes: frozenset[str],
) -> list[dict[str, Any]]:
    if not isinstance(analysis, Mapping):
        return []
    records = analysis.get("variant_records") or []
    matched: list[dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        gene = str(rec.get("gene") or "").strip().upper()
        extra_genes = {str(g or "").strip().upper() for g in (rec.get("genes") or ())}
        if gene in genes or (extra_genes & genes):
            matched.append(dict(rec))
    return matched


# ── Proxy 1 (#148): Calibrated MSI/MMR Expression Triage ──────────────────


def _extract_mmr_vote_from_analysis(
    analysis: Mapping[str, Any] | None,
    reference_cancer_type: str,
) -> dict[str, Any]:
    if not isinstance(analysis, Mapping):
        return {}
    graph = (analysis.get("cancer_type_evidence") or {}).get("staged_evidence_graph") or {}
    channels = graph.get("channels") or []
    if not channels:
        return {}
    from .reporting import select_mismatch_repair_channel_for_report

    channel = select_mismatch_repair_channel_for_report(
        channels, reference_cancer_type or str(analysis.get("cancer_type") or "")
    )
    details = (channel.get("details") or {}) if isinstance(channel, Mapping) else {}
    mmr = details.get("mismatch_repair") or {}
    return dict(mmr) if isinstance(mmr, Mapping) else {}


def _evaluate_clinical_msi_authority(
    clinical_context: Any,
    analysis: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from .clinical_context import (
        ClinicalContext,
        clinical_context_for_analysis,
        evaluate_msi_mmr,
        load_clinical_context,
    )

    if isinstance(clinical_context, ClinicalContext):
        ctx = clinical_context
    elif clinical_context is not None:
        ctx = load_clinical_context(clinical_context)
    elif isinstance(analysis, Mapping):
        ctx = clinical_context_for_analysis(analysis)
    else:
        ctx = ClinicalContext()

    decision = evaluate_msi_mmr(ctx)
    if not decision.assays:
        return {
            "present": False,
            "authority": "none_supplied",
            "clinical_status": "missing",
            "discordant_with_rna": False,
            "discordance_summary": "",
            "assays": (),
        }
    return {
        "present": True,
        "authority": "clinical_higher_authority",
        "clinical_status": decision.status,
        "discordant_with_rna": False,
        "discordance_summary": "",
        "specimen_id": decision.specimen_id,
        "reason": decision.reason,
        "assays": decision.assays,
    }


def score_msi_mmr_rna_proxy(
    sample_tpm_by_symbol: Mapping[str, Any] | None,
    reference_cancer_type: str,
    *,
    ranges_df=None,
    purity: Mapping[str, Any] | None = None,
    mmr_vote: Mapping[str, Any] | None = None,
    clinical_context: Any = None,
    analysis: Mapping[str, Any] | None = None,
) -> ClinicalRNABiomarkerProxy:
    """Calibrate the existing MMR expression ensemble as confirmatory-test triage (#148).

    Converts the raw ensemble output into a tumor-family and purity calibrated
    triage proxy with explicit uncertainty, missing-gene and low-purity
    preservation, higher-authority clinical assay reconciliation, and strict
    ``claim_scope="context_only"`` clinical boundaries.
    """
    sample = _clean_symbol_map(sample_tpm_by_symbol)
    cancer_code = str(reference_cancer_type or "").strip().upper()
    family = resolve_msi_mmr_family(cancer_code)
    cal = dict(MSI_MMR_FAMILY_CALIBRATION[family])
    purity_ctx = _extract_purity_context(
        purity if purity is not None else (analysis.get("purity") if isinstance(analysis, Mapping) else None),
        min_purity_for_call=cal["min_purity_for_call"],
        borderline_purity=cal["borderline_purity"],
    )
    range_rows = _range_rows_by_symbol(ranges_df)

    # Resolve MMR ensemble output: explicit argument -> analysis graph -> live ensemble scorer.
    mmr_details: dict[str, Any] = dict(mmr_vote) if isinstance(mmr_vote, Mapping) else {}
    if not mmr_details:
        mmr_details = _extract_mmr_vote_from_analysis(analysis, cancer_code)

    ensemble_expected_genes: tuple[str, ...] = MSI_MMR_CORE_GENES
    ensemble_genes_measured = 0
    ensemble_genes_total = 0
    if not mmr_details and sample:
        from .expression_classifier import (
            _release_mismatch_repair_ensemble,
            classify_mismatch_repair_expression,
        )

        ensemble = _release_mismatch_repair_ensemble()
        if ensemble is not None:
            gene_union: list[str] = []
            seen: set[str] = set()
            for member in ensemble.get("members") or ():
                for kind, fid in zip(
                    member.get("feature_type") or (),
                    member.get("feature_id") or (),
                ):
                    if kind == "sample_gene_z" and fid not in seen:
                        seen.add(fid)
                        gene_union.append(str(fid).upper())
            ensemble_genes_total = len(gene_union)
            ensemble_genes_measured = sum(1 for g in gene_union if g in sample)
        target_ctx = cancer_code if cal["in_domain"] else "COAD"
        vote = classify_mismatch_repair_expression(sample, target_ctx)
        if vote is not None and isinstance(vote.details, Mapping):
            mmr_details = dict(vote.details)

    # Measure core MMR genes (MLH1/PMS2/MSH2/MSH6) & cohort context when sample present.
    measured_core = tuple(g for g in MSI_MMR_CORE_GENES if g in sample)
    missing_core = tuple(g for g in MSI_MMR_CORE_GENES if g not in sample)
    if measured_core:
        ref_medians, ref_components, ref_sources = _reference_gene_medians(
            cancer_code, MSI_MMR_CORE_GENES
        )
    else:
        ref_medians, ref_components, ref_sources = {}, (), ()
    evidence, folds, _ = _build_gene_evidence_rows(
        MSI_MMR_CORE_GENES, sample, ref_medians, range_rows
    )

    raw_prob = _finite_float(mmr_details.get("msi_probability"))
    decision_threshold = _finite_float(mmr_details.get("decision_threshold"))
    if decision_threshold is None:
        decision_threshold = 0.5
    member_rows = list(mmr_details.get("member_probabilities") or [])
    member_probs = [
        _finite_float(row.get("msi_probability"))
        for row in member_rows
        if isinstance(row, Mapping)
    ]
    members_disagree = bool(
        member_probs
        and (
            any(p is None or not (0.0 <= p <= 1.0) for p in member_probs)
            or len({p >= decision_threshold for p in member_probs if p is not None}) > 1
        )
    )

    # Apply purity-aware calibration adjustment.
    support_thr = float(cal["support_threshold"])
    non_support_thr = float(cal["non_support_threshold"])
    purity_val = purity_ctx["estimated_tumor_fraction"]
    purity_state = purity_ctx["purity_state"]
    purity_adjusted = False
    calibrated_prob = raw_prob

    if raw_prob is not None:
        if purity_state == "low" and purity_val is not None:
            shrink = max(0.15, purity_val / cal["borderline_purity"])
            calibrated_prob = 0.5 + (raw_prob - 0.5) * shrink
            purity_adjusted = True
        elif purity_state == "borderline":
            support_thr = min(0.90, support_thr + 0.05)
            non_support_thr = max(0.10, non_support_thr - 0.05)
            purity_adjusted = True

    cal_record = {
        **cal,
        "effective_support_threshold": round(support_thr, 4),
        "effective_non_support_threshold": round(non_support_thr, 4),
        "indeterminate_zone": [round(non_support_thr, 4), round(support_thr, 4)],
        "purity_adjusted": purity_adjusted,
        "ensemble_genes_measured": ensemble_genes_measured or None,
        "ensemble_genes_total": ensemble_genes_total or None,
    }

    # Determine calibrated RNA triage status.
    caveats: list[str] = [
        "RNA expression triage is context-only; it cannot establish clinical MSI-H, dMMR, or checkpoint-inhibitor eligibility.",
        "Clinical eligibility requires validated MSI PCR / DNA-NGS MSI or MMR IHC for MLH1, PMS2, MSH2, and MSH6.",
    ]
    if not cal["in_domain"]:
        caveats.append(
            f"Tumor family '{family}' ({cancer_code or 'unspecified'}) is outside the MMR ensemble's CRC/STAD/UCEC training domain; thresholds are widened conservatively."
        )

    if raw_prob is None:
        status = "indeterminate"
        basis = (
            "MMR expression ensemble could not be scored due to insufficient panel gene "
            f"coverage (measured {len(measured_core)}/{len(MSI_MMR_CORE_GENES)} core MMR genes"
            + (
                f", {ensemble_genes_measured}/{ensemble_genes_total} ensemble genes"
                if ensemble_genes_total
                else ""
            )
            + ")."
        )
        priority = "standard"
    elif members_disagree:
        status = "discordant"
        basis = (
            f"MMR expression ensemble members disagree across the {decision_threshold:.2f} "
            f"boundary (ensemble mean {raw_prob:.2f}); RNA triage is unresolved and "
            "requires clinical MSI/MMR testing."
        )
        priority = "high"
    elif purity_state == "low":
        status = "indeterminate"
        basis = (
            f"Estimated RNA tumor fraction is low ({purity_val:.0%}, below the "
            f"{cal['min_purity_for_call']:.0%} calibration floor), shrinking the raw MMR "
            f"ensemble score ({raw_prob:.2f} -> calibrated {calibrated_prob:.2f}) into the "
            "indeterminate zone."
        )
        priority = "high" if raw_prob >= cal["support_threshold"] else "standard"
        caveats.append(
            "Low estimated RNA tumor fraction dilutes tumor-intrinsic MMR expression; "
            "do not infer MSS/pMMR or MSI-H/dMMR from this sample's RNA."
        )
    elif calibrated_prob is not None and calibrated_prob >= support_thr:
        status = "supported"
        basis = (
            f"Calibrated {family} MMR RNA triage score ({calibrated_prob:.2f}) exceeds "
            f"the family support threshold ({support_thr:.2f}), strongly prioritizing "
            "confirmatory clinical MSI/MMR testing."
        )
        priority = "high"
    elif calibrated_prob is not None and calibrated_prob <= non_support_thr:
        status = "not_supported"
        basis = (
            f"Calibrated {family} MMR RNA triage score ({calibrated_prob:.2f}) falls "
            f"below the non-support threshold ({non_support_thr:.2f}), favoring MSS-like "
            "expression context; clinical MSI/MMR testing remains required where indicated."
        )
        priority = "routine_if_clinically_indicated"
    else:
        status = "indeterminate"
        basis = (
            f"Calibrated {family} MMR RNA triage score ({calibrated_prob:.2f}) lies "
            f"within the indeterminate zone [{non_support_thr:.2f}, {support_thr:.2f}); "
            "use validated clinical MSI/MMR testing."
        )
        priority = "standard"

    if purity_state == "borderline":
        caveats.append(
            f"Borderline estimated tumor fraction ({purity_val:.0%}) widened the MMR "
            f"indeterminate zone to [{non_support_thr:.2f}, {support_thr:.2f})."
        )
    if missing_core:
        caveats.append(
            "Missing core MMR transcript(s) in sample bulk RNA: "
            + ", ".join(missing_core)
            + "."
        )

    # Preserve supplied higher-authority clinical MSI/MMR assays and detect discordance.
    clinical_auth = _evaluate_clinical_msi_authority(clinical_context, analysis)
    if clinical_auth["present"]:
        clin_status = clinical_auth["clinical_status"]
        if (clin_status == "positive" and status == "not_supported") or (
            clin_status == "negative" and status == "supported"
        ):
            clinical_auth["discordant_with_rna"] = True
            direction = (
                "supplied clinical MSI/MMR is positive while RNA triage is not_supported"
                if clin_status == "positive"
                else "supplied clinical MSI/MMR is negative while RNA triage is supported"
            )
            clinical_auth["discordance_summary"] = (
                f"Clinical/RNA discordance: {direction}. Supplied validated clinical "
                "MSI/MMR retains higher authority; reconcile specimen identity, tumor "
                "content, or expression-preserving MMR defects."
            )
            priority = "reconcile_discordance"
            caveats.append(clinical_auth["discordance_summary"])
        elif clin_status in {"conflicting", "unresolved"}:
            priority = "reconcile_discordance"
            caveats.append(
                "Supplied clinical MSI/MMR evidence is conflicting or unresolved and "
                "requires clinical assay reconciliation."
            )
        elif clin_status in {"positive", "negative"}:
            priority = "clinical_result_supplied"
            caveats.append(
                "Validated clinical MSI/MMR evidence was supplied and retains higher "
                "authority than the RNA expression triage proxy."
            )

    missing_fraction = round(len(missing_core) / len(ensemble_expected_genes), 4)
    return ClinicalRNABiomarkerProxy(
        proxy_id=MSI_MMR_PROXY_ID,
        proxy_key="msi_mmr",
        label="MSI / MMR confirmatory-test triage (RNA context)",
        status=status,
        claim_scope="context_only",
        clinical_claim="context_only",
        eligibility_established=False,
        input_class="single_bulk_rna_gene_tpm",
        reference_cancer_type=cancer_code,
        tumor_family=family,
        calibration_version=MSI_MMR_CALIBRATION_VERSION,
        calibration_status=(
            "family_purity_calibrated_triage_not_clinical_assay"
            if cal["in_domain"]
            else "out_of_domain_exploratory_triage_not_clinical_assay"
        ),
        calibration=cal_record,
        purity_context=purity_ctx,
        score=round(calibrated_prob, 4) if calibrated_prob is not None else None,
        raw_score=round(raw_prob, 4) if raw_prob is not None else None,
        genes_expected=ensemble_expected_genes,
        genes_measured=measured_core,
        genes_missing=missing_core,
        missing_fraction=missing_fraction,
        gene_evidence=tuple(evidence),
        signal_details={
            "context_group": str(mmr_details.get("context_group") or cal["context_group"]),
            "member_probabilities": member_rows,
            "members_disagree": members_disagree,
            "mlh1_bulk_tpm": sample.get("MLH1"),
            "mlh1_cohort_fold": round(folds["MLH1"], 3) if "MLH1" in folds else None,
            "core_mmr_folds": {g: round(folds[g], 3) for g in MSI_MMR_CORE_GENES if g in folds},
        },
        supplied_clinical_evidence=clinical_auth,
        decision_basis=basis,
        confirmation_priority=priority,
        confirmatory_assay_request={
            "summary": (
                "Confirm with validated MSI PCR or DNA-NGS MSI assay, or MMR IHC "
                "for MLH1, PMS2, MSH2, and MSH6."
            ),
            "required_assays": (
                "validated MSI PCR or DNA-NGS MSI result",
                "MMR IHC panel for MLH1, PMS2, MSH2, and MSH6",
            ),
            "required_metadata": (
                "specimen identity",
                "collection and assay date",
                "assay validity and clinical reportability",
                "clinical disease context",
            ),
        },
        required_confirmation=(
            "validated MSI PCR or DNA-NGS MSI assay",
            "MMR IHC for MLH1, PMS2, MSH2, and MSH6",
            "specimen identity, assay date, validity/reportability, and disease context",
        ),
        downstream_effect=(
            "prioritize confirmatory MSI/MMR testing and annotate immunotherapy "
            "context only; never establish MSI-H/dMMR status or checkpoint eligibility"
        ),
        prohibited_claims=(
            "MSI-high from RNA alone",
            "dMMR from RNA alone",
            "checkpoint-inhibitor eligibility from RNA alone",
        ),
        caveats=tuple(caveats),
        reference_panel_component_codes=ref_components,
        reference_panel_sources=ref_sources,
    )


# ── Proxy 2 (#149): Homologous-Recombination-Deficiency (HRD) Phenotype ────


def score_hrd_rna_proxy(
    sample_tpm_by_symbol: Mapping[str, Any] | None,
    reference_cancer_type: str,
    *,
    ranges_df=None,
    purity: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
) -> ClinicalRNABiomarkerProxy:
    """Estimate an HRD-like transcriptional phenotype from bulk gene-level TPM (#149).

    Combines core HRR gene down-regulation (BRCA1/BRCA2/RAD51C/PALB2/BARD1/ATM)
    with replication-stress / MMEJ compensation markers (POLQ/PARP1/CHEK1/EXO1/
    BLM/RAD51/FANCI/BRIP1/RRM2/TOP2A) calibrated by tumor family and purity.
    """
    sample = _clean_symbol_map(sample_tpm_by_symbol)
    cancer_code = str(reference_cancer_type or "").strip().upper()
    family = resolve_hrd_family(cancer_code)
    cal = dict(HRD_FAMILY_CALIBRATION[family])
    purity_ctx = _extract_purity_context(
        purity if purity is not None else (analysis.get("purity") if isinstance(analysis, Mapping) else None),
        min_purity_for_call=cal["min_purity_for_call"],
        borderline_purity=cal["borderline_purity"],
    )
    range_rows = _range_rows_by_symbol(ranges_df)

    measured = tuple(g for g in HRD_PANEL_GENES if g in sample)
    missing = tuple(g for g in HRD_PANEL_GENES if g not in sample)
    missing_fraction = round(len(missing) / len(HRD_PANEL_GENES), 4)
    core_measured = [g for g in HRD_CORE_HRR_GENES if g in sample]
    stress_measured = [g for g in HRD_REPLICATION_STRESS_GENES if g in sample]
    enough_sample = (
        len(measured) >= 10
        and len(core_measured) >= 2
        and len(stress_measured) >= 5
    )

    if enough_sample:
        ref_medians, ref_components, ref_sources = _reference_gene_medians(
            cancer_code, HRD_PANEL_GENES
        )
    else:
        ref_medians, ref_components, ref_sources = {}, (), ()

    evidence, folds, log2_folds = _build_gene_evidence_rows(
        HRD_PANEL_GENES, sample, ref_medians, range_rows
    )

    core_ref_pairs = [g for g in HRD_CORE_HRR_GENES if g in log2_folds]
    stress_ref_pairs = [g for g in HRD_REPLICATION_STRESS_GENES if g in log2_folds]
    comp_ref_pairs = [g for g in HRD_SPECIFIC_COMPENSATION_GENES if g in log2_folds]
    enough_ref = (
        len(core_ref_pairs) >= 2
        and len(stress_ref_pairs) >= 5
        and len(log2_folds) >= 10
    )

    stress_up = _mean([log2_folds[g] for g in stress_ref_pairs]) if stress_ref_pairs else None
    comp_up = _mean([log2_folds[g] for g in comp_ref_pairs]) if comp_ref_pairs else None
    core_suppression = (
        _mean([-log2_folds[g] for g in core_ref_pairs]) if core_ref_pairs else None
    )
    strongly_suppressed_core = [
        g
        for g in HRD_EPIGENETIC_SILENCE_GENES
        if g in folds and folds[g] <= 0.35 and ref_medians.get(g, 0.0) >= 2.0
    ]

    raw_score: float | None = None
    calibrated_score: float | None = None
    if enough_sample and enough_ref and stress_up is not None and core_suppression is not None:
        raw_score = (
            0.65 * stress_up
            + 0.35 * max(0.0, core_suppression)
            + (0.35 if strongly_suppressed_core else 0.0)
        )
        calibrated_score = raw_score

    support_thr = float(cal["support_threshold"])
    non_support_thr = float(cal["non_support_threshold"])
    min_comp_fold = float(cal["min_compensation_log2_fold"])
    purity_val = purity_ctx["estimated_tumor_fraction"]
    purity_state = purity_ctx["purity_state"]
    purity_adjusted = False

    if calibrated_score is not None and raw_score is not None:
        if purity_state == "low" and purity_val is not None:
            calibrated_score = raw_score * max(0.25, purity_val / cal["borderline_purity"])
            purity_adjusted = True
        elif purity_state == "borderline":
            support_thr += 0.10
            purity_adjusted = True

    cal_record = {
        **cal,
        "effective_support_threshold": round(support_thr, 4),
        "effective_non_support_threshold": round(non_support_thr, 4),
        "indeterminate_zone": [round(non_support_thr, 4), round(support_thr, 4)],
        "purity_adjusted": purity_adjusted,
    }

    # Proliferation guard: require specific MMEJ/DNA-damage compensation OR strong core HRR loss.
    passes_compensation_guard = bool(
        (comp_up is not None and comp_up >= min_comp_fold)
        or strongly_suppressed_core
    )

    caveats: list[str] = [
        "Transcriptional HRD-like phenotype is exploratory context only; it cannot establish BRCA1/2 mutation, germline status, biallelic loss, genomic-scar HRD status, or PARP-inhibitor eligibility.",
        "Proliferation and replication stress can elevate DNA-repair transcripts independently of homologous recombination deficiency.",
    ]
    if not cal["in_domain"]:
        caveats.append(
            f"Tumor family '{family}' ({cancer_code or 'unspecified'}) is outside the core BRCA-associated families; thresholds are widened conservatively."
        )

    if not enough_sample:
        status = "indeterminate"
        basis = (
            "Insufficient HRD panel gene coverage in measured bulk RNA: "
            f"measured {len(measured)}/{len(HRD_PANEL_GENES)} genes "
            f"(missing {len(missing)})."
        )
        priority = "standard"
    elif not enough_ref:
        status = "indeterminate"
        basis = (
            f"Measured {len(measured)}/{len(HRD_PANEL_GENES)} HRD panel genes in sample RNA, "
            f"but external {cancer_code or 'cancer'} cohort reference covered only "
            f"{len(log2_folds)}/{len(HRD_PANEL_GENES)} genes."
        )
        priority = "standard"
    elif purity_state == "low":
        status = "indeterminate"
        basis = (
            f"Estimated RNA tumor fraction is low ({purity_val:.0%}, below the "
            f"{cal['min_purity_for_call']:.0%} floor for HRD transcriptional scoring); "
            f"raw HRD phenotype score ({raw_score:.2f}) is preserved as indeterminate."
        )
        priority = "high" if (raw_score is not None and raw_score >= cal["support_threshold"] and passes_compensation_guard) else "standard"
        caveats.append(
            "Low estimated tumor fraction can mask HRR transcript suppression and attenuate replication-stress signatures."
        )
    elif calibrated_score is not None and calibrated_score >= support_thr and passes_compensation_guard:
        status = "supported"
        core_note = (
            f" with marked core HRR suppression ({', '.join(strongly_suppressed_core)})"
            if strongly_suppressed_core
            else ""
        )
        basis = (
            f"HRD-like transcriptional phenotype score ({calibrated_score:.2f}) exceeds the "
            f"{family} threshold ({support_thr:.2f}) with replication-stress/MMEJ compensation "
            f"(mean log2 fold {comp_up:.2f}){core_note}; prioritize tumor DNA HRR, genomic-scar, "
            "and matched germline testing."
        )
        priority = "high"
    elif calibrated_score is not None and calibrated_score <= non_support_thr and not strongly_suppressed_core:
        status = "not_supported"
        basis = (
            f"HRD-like transcriptional phenotype score ({calibrated_score:.2f}) does not "
            f"show elevated replication-stress/HRD compensation in {family}; this does not "
            "exclude BRCA1/2 or HRR mutations."
        )
        priority = "routine_if_clinically_indicated"
    else:
        status = "indeterminate"
        guard_note = (
            " Elevated proliferation markers alone without MMEJ/repair-compensation or core HRR suppression remain indeterminate."
            if (calibrated_score is not None and calibrated_score >= support_thr and not passes_compensation_guard)
            else ""
        )
        basis = (
            f"HRD-like transcriptional phenotype score ({calibrated_score:.2f}) falls in the "
            f"indeterminate zone for {family}.{guard_note} Use DNA HRR/germline and genomic-scar assays."
        )
        priority = "standard"

    if purity_state == "borderline":
        caveats.append(
            f"Borderline estimated tumor fraction ({purity_val:.0%}) increased the HRD support threshold to {support_thr:.2f}."
        )
    if missing:
        caveats.append(
            f"Missing {len(missing)}/{len(HRD_PANEL_GENES)} HRD panel gene(s): "
            + ", ".join(missing[:8])
            + ("..." if len(missing) > 8 else ".")
        )

    # Check supplied higher-authority DNA HRR variants if present on analysis.
    hrr_variants = _variant_records_for_genes(analysis, HRD_CLINICAL_DNA_GENES)
    supplied_clinical: dict[str, Any] = {
        "present": bool(hrr_variants),
        "authority": "clinical_higher_authority" if hrr_variants else "none_supplied",
        "clinical_status": "supplied_dna_hrr_variants" if hrr_variants else "missing",
        "discordant_with_rna": False,
        "discordance_summary": "",
        "variants": tuple(hrr_variants),
    }
    if hrr_variants:
        if status == "not_supported":
            supplied_clinical["discordant_with_rna"] = True
            supplied_clinical["discordance_summary"] = (
                "Supplied DNA HRR variant record(s) take higher authority over the "
                "non-supported RNA HRD transcriptional phenotype; evaluate biallelic "
                "status, genomic scar, and germline context."
            )
            caveats.append(supplied_clinical["discordance_summary"])
        else:
            caveats.append(
                "Supplied DNA HRR variant record(s) retain higher authority than this RNA phenotype proxy."
            )

    return ClinicalRNABiomarkerProxy(
        proxy_id=HRD_PROXY_ID,
        proxy_key="hrd",
        label="HRD-like transcriptional phenotype (RNA context)",
        status=status,
        claim_scope="context_only",
        clinical_claim="context_only",
        eligibility_established=False,
        input_class="single_bulk_rna_gene_tpm",
        reference_cancer_type=cancer_code,
        tumor_family=family,
        calibration_version=HRD_CALIBRATION_VERSION,
        calibration_status=(
            "family_purity_calibrated_exploratory_phenotype"
            if cal["in_domain"]
            else "out_of_domain_exploratory_phenotype"
        ),
        calibration=cal_record,
        purity_context=purity_ctx,
        score=round(calibrated_score, 4) if calibrated_score is not None else None,
        raw_score=round(raw_score, 4) if raw_score is not None else None,
        genes_expected=HRD_PANEL_GENES,
        genes_measured=measured,
        genes_missing=missing,
        missing_fraction=missing_fraction,
        gene_evidence=tuple(evidence),
        signal_details={
            "replication_stress_mean_log2_fold": (
                round(stress_up, 3) if stress_up is not None else None
            ),
            "mmej_compensation_mean_log2_fold": (
                round(comp_up, 3) if comp_up is not None else None
            ),
            "core_hrr_suppression_mean_log2_fold": (
                round(core_suppression, 3) if core_suppression is not None else None
            ),
            "strongly_suppressed_core_hrr_genes": tuple(strongly_suppressed_core),
            "passes_compensation_guard": passes_compensation_guard,
        },
        supplied_clinical_evidence=supplied_clinical,
        decision_basis=basis,
        confirmation_priority=priority,
        confirmatory_assay_request={
            "summary": (
                "Confirm with tumor DNA sequencing (BRCA1/2, PALB2, and HRR genes), "
                "allele-specific copy number / LOH + validated genomic-scar assay, "
                "and matched germline testing."
            ),
            "required_assays": (
                "tumor DNA panel or WGS covering BRCA1, BRCA2, PALB2, RAD51C/D, and HRR genes",
                "allele-specific copy number / LOH and validated clinical genomic-scar assay",
                "matched germline testing or clinical germline report",
            ),
            "required_metadata": (
                "diagnosis and stage",
                "treatment line and current disease state",
                "prior platinum exposure and sensitivity history",
            ),
        },
        required_confirmation=(
            "tumor DNA panel or WGS covering BRCA1/2, PALB2, and other HRR genes",
            "allele-specific copy number / LOH and a validated genomic-scar assay",
            "matched germline testing or clinical germline report",
            "diagnosis, stage, treatment line, platinum history, and current disease state",
        ),
        downstream_effect=(
            "prioritize DNA/germline HRR and genomic-scar testing and explain possible "
            "platinum/PARP biology; never establish germline BRCA, biallelic loss, "
            "HRD status, or PARP eligibility"
        ),
        prohibited_claims=(
            "germline BRCA status from RNA alone",
            "biallelic HRR loss from RNA alone",
            "genomic-scar HRD-positive status from RNA alone",
            "PARP-inhibitor eligibility from RNA alone",
        ),
        caveats=tuple(caveats),
        reference_panel_component_codes=ref_components,
        reference_panel_sources=ref_sources,
    )


# ── Proxy 3 (#150): PTEN / PI3K Functional-State Proxy ────────────────────


def _evaluate_clinical_pten_authority(
    clinical_context: Any,
    analysis: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from .clinical_context import (
        ClinicalContext,
        clinical_assay_records,
        clinical_context_for_analysis,
        load_clinical_context,
    )

    if isinstance(clinical_context, ClinicalContext):
        ctx = clinical_context
    elif clinical_context is not None:
        ctx = load_clinical_context(clinical_context)
    elif isinstance(analysis, Mapping):
        ctx = clinical_context_for_analysis(analysis)
    else:
        ctx = ClinicalContext()

    pten_ihc = tuple(
        rec
        for rec in clinical_assay_records(ctx, kinds=("ihc",))
        if str(rec.get("analyte") or "").strip().upper() == "PTEN"
    )
    dna_variants = tuple(_variant_records_for_genes(analysis, PTEN_PI3K_DNA_GENES))

    if not pten_ihc and not dna_variants:
        return {
            "present": False,
            "authority": "none_supplied",
            "clinical_status": "missing",
            "discordant_with_rna": False,
            "discordance_summary": "",
            "ihc_assays": (),
            "dna_variants": (),
        }

    ihc_results = {str(rec.get("result") or "").strip().lower() for rec in pten_ihc}
    if ihc_results & {"lost", "deficient", "negative"} and ihc_results & {"retained", "not_deficient", "positive"}:
        clin_status = "conflicting_ihc"
    elif ihc_results & {"lost", "deficient"}:
        clin_status = "ihc_pten_deficient"
    elif ihc_results & {"retained", "not_deficient"}:
        clin_status = "ihc_pten_retained"
    elif dna_variants:
        clin_status = "supplied_dna_pi3k_pten_variants"
    else:
        clin_status = "ihc_unresolved"

    return {
        "present": True,
        "authority": "clinical_higher_authority",
        "clinical_status": clin_status,
        "discordant_with_rna": False,
        "discordance_summary": "",
        "ihc_assays": pten_ihc,
        "dna_variants": dna_variants,
    }


def score_pten_pi3k_rna_proxy(
    sample_tpm_by_symbol: Mapping[str, Any] | None,
    reference_cancer_type: str,
    *,
    ranges_df=None,
    purity: Mapping[str, Any] | None = None,
    clinical_context: Any = None,
    analysis: Mapping[str, Any] | None = None,
) -> ClinicalRNABiomarkerProxy:
    """Estimate a PTEN-low / PI3K-AKT functional-state context proxy (#150).

    Combines bulk PTEN expression, reliable modeled tumor attribution,
    cancer-cohort percentile, and downstream PI3K/AKT/FOXO transcriptional
    activity.  PTEN mRNA alone is NOT PTEN protein loss and must never be used
    as an authorized PTEN assay.
    """
    sample = _clean_symbol_map(sample_tpm_by_symbol)
    cancer_code = str(reference_cancer_type or "").strip().upper()
    family = resolve_pten_pi3k_family(cancer_code)
    cal = dict(PTEN_PI3K_FAMILY_CALIBRATION[family])
    purity_ctx = _extract_purity_context(
        purity if purity is not None else (analysis.get("purity") if isinstance(analysis, Mapping) else None),
        min_purity_for_call=cal["min_purity_for_call"],
        borderline_purity=cal["borderline_purity"],
    )
    range_rows = _range_rows_by_symbol(ranges_df)

    measured = tuple(g for g in PTEN_PI3K_PANEL_GENES if g in sample)
    missing = tuple(g for g in PTEN_PI3K_PANEL_GENES if g not in sample)
    missing_fraction = round(len(missing) / len(PTEN_PI3K_PANEL_GENES), 4)
    up_measured = [g for g in PI3K_AKT_UP_GENES if g in sample]
    foxo_measured = [g for g in PI3K_FOXO_REPRESSED_GENES if g in sample]
    enough_sample = (
        PTEN_CORE_GENE in sample
        and len(up_measured) >= 5
        and len(foxo_measured) >= 3
    )

    if enough_sample:
        ref_medians, ref_components, ref_sources = _reference_gene_medians(
            cancer_code, PTEN_PI3K_PANEL_GENES
        )
    else:
        ref_medians, ref_components, ref_sources = {}, (), ()

    evidence, folds, log2_folds = _build_gene_evidence_rows(
        PTEN_PI3K_PANEL_GENES, sample, ref_medians, range_rows
    )

    up_ref_pairs = [g for g in PI3K_AKT_UP_GENES if g in log2_folds]
    foxo_ref_pairs = [g for g in PI3K_FOXO_REPRESSED_GENES if g in log2_folds]
    enough_ref = (
        PTEN_CORE_GENE in folds
        and len(up_ref_pairs) >= 5
        and len(foxo_ref_pairs) >= 3
    )

    # Reliable PTEN tumor attribution check.
    pten_row = range_rows.get(PTEN_CORE_GENE) or {}
    from .reporting import tumor_attribution_context

    pten_source_ctx = tumor_attribution_context(pten_row) if pten_row else {"source_uncertain": False}
    pten_source_uncertain = bool(pten_row and pten_source_ctx.get("source_uncertain"))
    pten_attr_tpm = None if pten_source_uncertain else _finite_float(pten_row.get("attr_tumor_tpm"))
    pten_attr_frac = None if pten_source_uncertain else _finite_float(pten_row.get("attr_tumor_fraction"))
    pten_percentile = _finite_float(pten_row.get("tcga_percentile"))
    pten_bulk_fold = folds.get(PTEN_CORE_GENE)
    pten_ref_tpm = ref_medians.get(PTEN_CORE_GENE)
    pten_tumor_fold = (
        (pten_attr_tpm + 0.5) / (pten_ref_tpm + 0.5)
        if pten_attr_tpm is not None and pten_ref_tpm is not None
        else None
    )

    # Downstream PI3K/AKT transcriptional activity score.
    pi3k_up_mean = _mean([log2_folds[g] for g in up_ref_pairs]) if up_ref_pairs else None
    foxo_repression = (
        _mean([-log2_folds[g] for g in foxo_ref_pairs]) if foxo_ref_pairs else None
    )
    pi3k_pathway_score = (
        0.55 * pi3k_up_mean + 0.45 * foxo_repression
        if pi3k_up_mean is not None and foxo_repression is not None
        else None
    )

    pi3k_active_thr = float(cal["pi3k_active_threshold"])
    pi3k_quiet_thr = float(cal["pi3k_quiet_threshold"])
    pten_low_fold_thr = float(cal["pten_low_fold"])
    pten_retained_fold_thr = float(cal["pten_retained_fold"])
    pten_low_pct_thr = float(cal["pten_low_percentile"])
    purity_val = purity_ctx["estimated_tumor_fraction"]
    purity_state = purity_ctx["purity_state"]
    purity_adjusted = False

    if purity_state == "borderline":
        pi3k_active_thr += 0.08
        purity_adjusted = True

    cal_record = {
        **cal,
        "effective_pi3k_active_threshold": round(pi3k_active_thr, 4),
        "purity_adjusted": purity_adjusted,
    }

    # Evaluate PTEN expression axis & bulk-vs-tumor attribution concordance.
    effective_pten_fold = pten_tumor_fold if pten_tumor_fold is not None else pten_bulk_fold
    pten_low = bool(
        effective_pten_fold is not None
        and (
            effective_pten_fold <= pten_low_fold_thr
            or (
                effective_pten_fold <= pten_low_fold_thr + 0.10
                and pten_percentile is not None
                and pten_percentile <= pten_low_pct_thr
            )
        )
    )
    pten_retained = bool(
        effective_pten_fold is not None
        and effective_pten_fold >= pten_retained_fold_thr
        and (pten_percentile is None or pten_percentile >= 0.30)
    )
    bulk_vs_tumor_conflict = bool(
        pten_bulk_fold is not None
        and pten_tumor_fold is not None
        and (
            (pten_bulk_fold >= pten_retained_fold_thr and pten_tumor_fold <= pten_low_fold_thr)
            or (pten_bulk_fold <= pten_low_fold_thr and pten_tumor_fold >= pten_retained_fold_thr)
        )
    )
    pi3k_active = bool(pi3k_pathway_score is not None and pi3k_pathway_score >= pi3k_active_thr)
    pi3k_quiet = bool(pi3k_pathway_score is not None and pi3k_pathway_score <= pi3k_quiet_thr)

    caveats: list[str] = [
        "PTEN mRNA abundance is not PTEN protein loss and must not be used as an authorized clinical PTEN assay.",
        "PTEN IHC and tumor DNA copy-number/sequence assays provide distinct, clinically required information (protein loss can occur with retained mRNA, and PIK3CA/AKT1 mutations can activate PI3K signaling independently of PTEN).",
    ]
    if pten_source_uncertain:
        caveats.append(
            "Modeled PTEN tumor attribution was uncertain and was not substituted for measured bulk RNA."
        )

    discordance_mode = ""
    if not enough_sample:
        status = "indeterminate"
        basis = (
            "Insufficient PTEN/PI3K panel coverage in measured bulk RNA: "
            f"PTEN={'present' if PTEN_CORE_GENE in sample else 'missing'}, "
            f"measured {len(measured)}/{len(PTEN_PI3K_PANEL_GENES)} panel genes."
        )
        priority = "standard"
    elif not enough_ref:
        status = "indeterminate"
        basis = (
            f"Measured {len(measured)}/{len(PTEN_PI3K_PANEL_GENES)} PTEN/PI3K panel genes, "
            f"but external {cancer_code or 'cancer'} reference coverage was insufficient "
            f"({len(log2_folds)}/{len(PTEN_PI3K_PANEL_GENES)} genes)."
        )
        priority = "standard"
    elif purity_state == "low":
        status = "indeterminate"
        basis = (
            f"Estimated RNA tumor fraction is low ({purity_val:.0%}, below the "
            f"{cal['min_purity_for_call']:.0%} floor); benign stromal PTEN expression can "
            "mask tumor PTEN depletion. Confirm directly with PTEN IHC and tumor DNA testing."
        )
        priority = "high" if pi3k_active else "standard"
        caveats.append(
            "Normal stroma and immune cells express PTEN abundantly; low tumor purity "
            "frequently obscures tumor-intrinsic PTEN mRNA loss."
        )
    elif bulk_vs_tumor_conflict:
        status = "discordant"
        discordance_mode = "bulk_vs_tumor_attribution"
        basis = (
            f"Measured bulk PTEN ({pten_bulk_fold:.2f}x cohort) disagrees with modeled "
            f"tumor-attributed PTEN ({pten_tumor_fold:.2f}x cohort), indicating likely "
            "normal-stroma masking or attribution conflict; resolve with PTEN IHC and DNA CNA/sequencing."
        )
        priority = "high"
    elif pten_low and pi3k_active:
        status = "supported"
        pct_note = f" (reference percentile {pten_percentile:.0%})" if pten_percentile is not None else ""
        basis = (
            f"PTEN expression is depleted ({effective_pten_fold:.2f}x cohort{pct_note}) "
            f"with concordant downstream PI3K/AKT transcriptional activation "
            f"(pathway score {pi3k_pathway_score:.2f} vs threshold {pi3k_active_thr:.2f}); "
            "prioritize PTEN IHC and tumor DNA PTEN/PIK3CA/AKT confirmation."
        )
        priority = "high"
    elif pten_retained and pi3k_active:
        status = "discordant"
        discordance_mode = "pi3k_active_with_retained_pten_mrna"
        basis = (
            f"Downstream PI3K/AKT transcription is elevated (score {pi3k_pathway_score:.2f}) "
            f"despite retained PTEN mRNA ({effective_pten_fold:.2f}x cohort); this pattern "
            "can reflect PIK3CA/AKT1 activation, post-transcriptional PTEN protein loss, or "
            "stromal PTEN masking. Confirm with PTEN IHC and tumor DNA testing."
        )
        priority = "high"
    elif pten_low and not pi3k_active:
        status = "discordant"
        discordance_mode = "pten_mrna_low_without_pi3k_activation"
        basis = (
            f"PTEN mRNA is low ({effective_pten_fold:.2f}x cohort) without strong "
            f"downstream PI3K/AKT transcriptional activation (score {pi3k_pathway_score:.2f}); "
            "confirm functional protein status with PTEN IHC and DNA copy-number/sequence testing."
        )
        priority = "high"
    elif pten_retained and pi3k_quiet:
        status = "not_supported"
        basis = (
            f"PTEN mRNA is retained ({effective_pten_fold:.2f}x cohort) and downstream "
            f"PI3K/AKT pathway transcription is not elevated (score {pi3k_pathway_score:.2f}); "
            "RNA does not exclude PTEN protein loss by IHC or PIK3CA/AKT mutations."
        )
        priority = "routine_if_clinically_indicated"
    else:
        status = "indeterminate"
        basis = (
            f"PTEN expression ({effective_pten_fold:.2f}x cohort) and PI3K/AKT pathway "
            f"score ({pi3k_pathway_score:.2f}) fall in an intermediate zone; confirm with "
            "PTEN IHC and tumor DNA testing when clinically indicated."
        )
        priority = "standard"

    if purity_state == "borderline":
        caveats.append(
            f"Borderline estimated tumor fraction ({purity_val:.0%}) may dilute tumor-specific PTEN loss."
        )

    # Preserve supplied higher-authority PTEN IHC / DNA alterations.
    clinical_auth = _evaluate_clinical_pten_authority(clinical_context, analysis)
    if clinical_auth["present"]:
        clin_status = clinical_auth["clinical_status"]
        if (clin_status == "ihc_pten_deficient" and status == "not_supported") or (
            clin_status == "ihc_pten_retained" and status == "supported"
        ):
            clinical_auth["discordant_with_rna"] = True
            clinical_auth["discordance_summary"] = (
                f"Clinical/RNA discordance: supplied PTEN IHC ({clin_status}) differs from "
                f"RNA PTEN/PI3K proxy ({status}). Supplied clinical PTEN IHC retains higher "
                "authority; review tumor content, focal/heterogeneous loss, and DNA CNA/sequence calls."
            )
            priority = "reconcile_discordance"
            caveats.append(clinical_auth["discordance_summary"])
        elif clin_status in {"ihc_pten_deficient", "ihc_pten_retained"}:
            priority = "clinical_result_supplied"
            caveats.append(
                "Supplied clinical PTEN IHC retains higher authority than the RNA functional-state proxy."
            )

    return ClinicalRNABiomarkerProxy(
        proxy_id=PTEN_PI3K_PROXY_ID,
        proxy_key="pten_pi3k",
        label="PTEN / PI3K-AKT functional-state proxy (RNA context)",
        status=status,
        claim_scope="context_only",
        clinical_claim="context_only",
        eligibility_established=False,
        input_class="single_bulk_rna_gene_tpm",
        reference_cancer_type=cancer_code,
        tumor_family=family,
        calibration_version=PTEN_PI3K_CALIBRATION_VERSION,
        calibration_status=(
            "family_purity_calibrated_exploratory_state"
            if cal["in_domain"]
            else "out_of_domain_exploratory_state"
        ),
        calibration=cal_record,
        purity_context=purity_ctx,
        score=round(pi3k_pathway_score, 4) if pi3k_pathway_score is not None else None,
        raw_score=round(effective_pten_fold, 4) if effective_pten_fold is not None else None,
        genes_expected=PTEN_PI3K_PANEL_GENES,
        genes_measured=measured,
        genes_missing=missing,
        missing_fraction=missing_fraction,
        gene_evidence=tuple(evidence),
        signal_details={
            "pten_bulk_tpm": sample.get(PTEN_CORE_GENE),
            "pten_bulk_fold_vs_cohort": round(pten_bulk_fold, 3) if pten_bulk_fold is not None else None,
            "pten_tumor_attributed_tpm": round(pten_attr_tpm, 3) if pten_attr_tpm is not None else None,
            "pten_tumor_attributed_fraction": round(pten_attr_frac, 3) if pten_attr_frac is not None else None,
            "pten_tumor_fold_vs_cohort": round(pten_tumor_fold, 3) if pten_tumor_fold is not None else None,
            "pten_source_uncertain": pten_source_uncertain,
            "pten_cohort_percentile": round(pten_percentile, 3) if pten_percentile is not None else None,
            "pi3k_akt_up_mean_log2_fold": round(pi3k_up_mean, 3) if pi3k_up_mean is not None else None,
            "foxo_repression_mean_log2_fold": round(foxo_repression, 3) if foxo_repression is not None else None,
            "pi3k_pathway_score": round(pi3k_pathway_score, 3) if pi3k_pathway_score is not None else None,
            "discordance_mode": discordance_mode,
        },
        supplied_clinical_evidence=clinical_auth,
        decision_basis=basis,
        confirmation_priority=priority,
        confirmatory_assay_request={
            "summary": (
                "Confirm with clinical PTEN IHC (assay, specimen, score, date) and "
                "tumor DNA copy-number + sequence calls for PTEN, PIK3CA, and AKT1/2/3."
            ),
            "required_assays": (
                "PTEN IHC with assay identifier, specimen identity, score, and date",
                "tumor DNA copy-number (CNA) and sequence calls for PTEN, PIK3CA, and AKT-pathway genes",
            ),
            "required_metadata": (
                "pathology estimate of tumor content",
                "diagnosis, stage, line of therapy, and prior PI3K/AKT/mTOR inhibitors",
            ),
        },
        required_confirmation=(
            "PTEN IHC with assay, specimen, score, and date",
            "tumor DNA copy number and sequence calls for PTEN/PIK3CA/AKT-pathway genes",
            "pathology estimate of tumor content",
            "diagnosis, stage, line of therapy, and prior pathway inhibitors",
        ),
        downstream_effect=(
            "prioritize PTEN IHC and DNA confirmation, explain pathway state and "
            "discordance, and inform contextual ranking only after confirmed eligibility; "
            "never create eligibility or claim PTEN protein loss from mRNA alone"
        ),
        prohibited_claims=(
            "PTEN protein loss from mRNA alone",
            "authorized PTEN IHC replacement",
            "PI3K/AKT-inhibitor eligibility from RNA alone",
        ),
        caveats=tuple(caveats),
        reference_panel_component_codes=ref_components,
        reference_panel_sources=ref_sources,
    )


# ── Proxy 4 (#151): PSMA / FOLH1 Expression-Context Proxy ─────────────────


def _assess_ar_ne_state(
    sample: Mapping[str, float],
    ref_medians: Mapping[str, float],
    therapy_response_scores: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Summarize AR & neuroendocrine transcriptional state and heterogeneity risk."""
    ar_state = "indeterminate"
    ne_state = "indeterminate"
    ar_log2: float | None = None
    ne_log2: float | None = None

    if isinstance(therapy_response_scores, Mapping):
        ar_obj = therapy_response_scores.get("AR_signaling")
        ne_obj = therapy_response_scores.get("NE_differentiation")
        if ar_obj is not None and getattr(ar_obj, "state", None):
            ar_state = str(getattr(ar_obj, "state"))
        if ne_obj is not None and getattr(ne_obj, "state", None):
            ne_state = str(getattr(ne_obj, "state"))

    ar_folds = [
        math.log2(max((sample[g] + 0.5) / (ref_medians[g] + 0.5), 1e-6))
        for g in PSMA_AR_STATE_GENES
        if g in sample and g in ref_medians
    ]
    ne_folds = [
        math.log2(max((sample[g] + 0.5) / (ref_medians[g] + 0.5), 1e-6))
        for g in PSMA_NE_STATE_GENES
        if g in sample and g in ref_medians
    ]
    if ar_folds:
        ar_log2 = _mean(ar_folds)
        if ar_state == "indeterminate" and ar_log2 is not None:
            if ar_log2 >= 0.5:
                ar_state = "up"
            elif ar_log2 <= -0.8:
                ar_state = "down"
            else:
                ar_state = "retained"
    if ne_folds:
        ne_log2 = _mean(ne_folds)
        if ne_state == "indeterminate" and ne_log2 is not None:
            if ne_log2 >= 1.0:
                ne_state = "up"
            elif ne_log2 <= 0.2:
                ne_state = "low"
            else:
                ne_state = "mixed"

    if ne_state == "up" and ar_state == "down":
        risk = "high"
        note = (
            "AR-low / neuroendocrine-high transcriptional state carries high risk of "
            "PSMA loss and inter-lesional heterogeneity (PSMA-negative / FDG-avid disease)."
        )
    elif ne_state == "up":
        risk = "high"
        note = (
            "Neuroendocrine transcriptional markers are elevated, increasing risk of "
            "lineage plasticity and heterogeneous PSMA expression across lesions."
        )
    elif ar_state == "down":
        risk = "moderate"
        note = (
            "AR signaling is suppressed (compatible with ADT/ARPI pressure), which can "
            "dynamically modulate FOLH1/PSMA expression and increase spatial heterogeneity."
        )
    else:
        risk = "standard"
        note = (
            "Single-biopsy RNA cannot exclude inter-lesional PSMA heterogeneity; "
            "whole-body PSMA PET imaging is required."
        )

    return {
        "ar_state": ar_state,
        "ne_state": ne_state,
        "ar_mean_log2_fold": round(ar_log2, 3) if ar_log2 is not None else None,
        "ne_mean_log2_fold": round(ne_log2, 3) if ne_log2 is not None else None,
        "heterogeneity_risk": risk,
        "heterogeneity_note": note,
    }


def score_psma_folh1_rna_proxy(
    sample_tpm_by_symbol: Mapping[str, Any] | None,
    reference_cancer_type: str,
    *,
    ranges_df=None,
    purity: Mapping[str, Any] | None = None,
    therapy_response_scores: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
) -> ClinicalRNABiomarkerProxy:
    """Assess PSMA / FOLH1 expression context without acting as a PSMA-PET substitute (#151).

    Combines measured bulk FOLH1, reliable modeled tumor attribution, prostate /
    selected-cancer reference percentiles, AR & neuroendocrine transcriptional
    state, and normal-tissue reference expression liabilities.
    """
    sample = _clean_symbol_map(sample_tpm_by_symbol)
    cancer_code = str(reference_cancer_type or "").strip().upper()
    family = resolve_psma_folh1_family(cancer_code)
    cal = dict(PSMA_FOLH1_FAMILY_CALIBRATION[family])
    purity_ctx = _extract_purity_context(
        purity if purity is not None else (analysis.get("purity") if isinstance(analysis, Mapping) else None),
        min_purity_for_call=cal["min_purity_for_call"],
        borderline_purity=cal["borderline_purity"],
    )
    range_rows = _range_rows_by_symbol(ranges_df)

    measured = tuple(g for g in PSMA_FOLH1_PANEL_GENES if g in sample)
    missing = tuple(g for g in PSMA_FOLH1_PANEL_GENES if g not in sample)
    missing_fraction = round(len(missing) / len(PSMA_FOLH1_PANEL_GENES), 4)

    if PSMA_CORE_GENE in sample:
        ref_medians, ref_components, ref_sources = _reference_gene_medians(
            cancer_code, PSMA_FOLH1_PANEL_GENES
        )
        prad_medians, _, _ = (
            (ref_medians, ref_components, ref_sources)
            if cancer_code == "PRAD"
            else _reference_gene_medians("PRAD", (PSMA_CORE_GENE,))
        )
    else:
        ref_medians, ref_components, ref_sources = {}, (), ()
        prad_medians = {}

    evidence, folds, _ = _build_gene_evidence_rows(
        PSMA_FOLH1_PANEL_GENES, sample, ref_medians, range_rows
    )

    folh1_bulk = sample.get(PSMA_CORE_GENE)
    folh1_ref = ref_medians.get(PSMA_CORE_GENE)
    folh1_prad_ref = prad_medians.get(PSMA_CORE_GENE)
    folh1_fold = folds.get(PSMA_CORE_GENE)
    folh1_fold_vs_prad = (
        (folh1_bulk + 0.5) / (folh1_prad_ref + 0.5)
        if folh1_bulk is not None and folh1_prad_ref is not None
        else None
    )

    folh1_row = range_rows.get(PSMA_CORE_GENE) or {}
    from .reporting import tumor_attribution_context

    source_ctx = tumor_attribution_context(folh1_row) if folh1_row else {"source_uncertain": False}
    source_uncertain = bool(folh1_row and source_ctx.get("source_uncertain"))
    attr_tpm = None if source_uncertain else _finite_float(folh1_row.get("attr_tumor_tpm"))
    attr_frac = None if source_uncertain else _finite_float(folh1_row.get("attr_tumor_fraction"))
    folh1_percentile = _finite_float(folh1_row.get("tcga_percentile"))
    source_conflict = bool(
        folh1_row
        and not source_uncertain
        and (
            (attr_frac is not None and attr_frac < 0.30)
            or bool(folh1_row.get("tme_dominant"))
            or bool(folh1_row.get("matched_normal_over_predicted"))
        )
    )

    trs = (
        therapy_response_scores
        if therapy_response_scores is not None
        else (analysis.get("therapy_response_scores") if isinstance(analysis, Mapping) else None)
    )
    ar_ne = _assess_ar_ne_state(sample, ref_medians, trs)

    # Normal-tissue reference liabilities (salivary, kidney, GI, prostate, plus top HPA).
    normal_ntpm = (
        _normal_tissue_reference_ntpm(PSMA_CORE_GENE)
        if folh1_bulk is not None
        else dict(_FOLH1_NORMAL_LIABILITY_FALLBACK_NTPM)
    )
    key_liabilities = {
        tissue: normal_ntpm[tissue]
        for tissue in PSMA_KEY_LIABILITY_TISSUES
        if tissue in normal_ntpm
    }
    top_normal = [
        {"tissue": tissue, "ntpm": value}
        for tissue, value in sorted(normal_ntpm.items(), key=lambda kv: kv[1], reverse=True)[:6]
    ]

    purity_val = purity_ctx["estimated_tumor_fraction"]
    purity_state = purity_ctx["purity_state"]
    support_tpm_thr = float(cal["support_bulk_tpm"])
    support_fold_thr = float(cal["support_fold_vs_ref"])
    support_pct_thr = float(cal["support_percentile"])
    not_supported_tpm_thr = float(cal["not_supported_bulk_tpm"])
    purity_adjusted = False
    if purity_state == "borderline":
        support_tpm_thr *= 1.25
        purity_adjusted = True

    cal_record = {
        **cal,
        "effective_support_bulk_tpm": round(support_tpm_thr, 2),
        "purity_adjusted": purity_adjusted,
    }

    caveats: list[str] = [
        "FOLH1 bulk RNA is target-expression context from a single specimen; it is NOT a substitute for PSMA PET imaging and cannot call a patient PSMA-PET positive/negative or radioligand eligible.",
        "Normal-tissue FOLH1 reference expression (salivary gland, kidney, small intestine/duodenum) drives known on-target radioligand liabilities (xerostomia, renal/GI uptake).",
    ]
    if family != "prostate":
        caveats.append(
            f"Outside prostate cancer ({cancer_code or family}), FOLH1 expression often reflects tumor neovasculature rather than malignant cells; PSMA radioligand therapy is investigational."
        )
    if ar_ne["heterogeneity_risk"] in {"high", "moderate"}:
        caveats.append(ar_ne["heterogeneity_note"])

    bulk_meets_support = bool(
        folh1_bulk is not None
        and folh1_bulk >= support_tpm_thr
        and (
            (folh1_fold is not None and folh1_fold >= support_fold_thr)
            or (folh1_percentile is not None and folh1_percentile >= support_pct_thr)
            or (family == "prostate" and folh1_ref is None and folh1_bulk >= support_tpm_thr)
        )
    )

    if folh1_bulk is None:
        status = "indeterminate"
        basis = "FOLH1 was not measured in the sample's bulk RNA expression input."
        priority = "standard"
    elif purity_state == "low":
        status = "indeterminate"
        basis = (
            f"Estimated RNA tumor fraction is low ({purity_val:.0%}, below the "
            f"{cal['min_purity_for_call']:.0%} floor); measured bulk FOLH1 ({folh1_bulk:.1f} TPM) "
            "cannot reliably separate tumor vs normal-tissue signal. Confirm with PSMA PET imaging."
        )
        priority = "high" if folh1_bulk >= cal["support_bulk_tpm"] else "standard"
        caveats.append(
            "Low estimated tumor fraction makes both negative and positive single-sample FOLH1 RNA interpretations unreliable."
        )
    elif source_uncertain:
        status = "indeterminate"
        basis = (
            f"Measured bulk FOLH1 is {folh1_bulk:.1f} TPM, but modeled tumor attribution "
            "is uncertain; prioritize PSMA PET imaging to assess lesion-level target uptake."
        )
        priority = "high" if bulk_meets_support else "standard"
        caveats.append("Modeled FOLH1 tumor attribution was uncertain.")
    elif source_conflict:
        status = "indeterminate"
        basis = (
            f"Measured bulk FOLH1 is {folh1_bulk:.1f} TPM, but modeled attribution assigns "
            "the signal predominantly to non-tumor background/normal tissue rather than tumor cells; "
            "use PSMA PET imaging to evaluate target expression."
        )
        priority = "standard"
        caveats.append(
            "Bulk FOLH1 signal appears background- or matched-normal-dominated rather than cleanly tumor-attributed."
        )
    elif (
        ar_ne["ne_state"] == "up"
        and ar_ne["ar_state"] == "down"
        and folh1_bulk >= support_tpm_thr
        and folh1_bulk < support_tpm_thr * 2.0
    ):
        status = "indeterminate"
        basis = (
            f"Measured bulk FOLH1 ({folh1_bulk:.1f} TPM) is moderate, but an AR-low / "
            "neuroendocrine-high state indicates high risk of heterogeneous or PSMA-negative "
            "lesions; prioritize paired PSMA PET / cross-sectional imaging review."
        )
        priority = "high"
    elif bulk_meets_support:
        status = "supported"
        source_clause = (
            f"; modeled tumor-attributed FOLH1 is {attr_tpm:.1f} TPM ({attr_frac:.0%} of bulk)"
            if attr_tpm is not None and attr_frac is not None
            else ""
        )
        fold_clause = f" ({folh1_fold:.2f}x {cancer_code or family} reference)" if folh1_fold is not None else ""
        basis = (
            f"Measured bulk FOLH1 is {folh1_bulk:.1f} TPM{fold_clause}{source_clause}, "
            "supporting prioritization of clinical PSMA PET imaging rather than substituting for it."
        )
        priority = "high"
    elif folh1_bulk < not_supported_tpm_thr:
        status = "not_supported"
        basis = (
            f"Measured bulk FOLH1 is low ({folh1_bulk:.2f} TPM) in this specimen; this does "
            "not rule out PSMA-avid disease at other metastatic sites due to spatial heterogeneity."
        )
        priority = "routine_if_clinically_indicated"
    else:
        status = "indeterminate"
        basis = (
            f"Measured bulk FOLH1 ({folh1_bulk:.1f} TPM) is intermediate for {family}; "
            "clinical PSMA PET imaging is required to evaluate whole-body target uptake."
        )
        priority = "standard"

    return ClinicalRNABiomarkerProxy(
        proxy_id=PSMA_FOLH1_PROXY_ID,
        proxy_key="psma_folh1",
        label="PSMA / FOLH1 expression context (not a PSMA-PET substitute)",
        status=status,
        claim_scope="context_only",
        clinical_claim="context_only",
        eligibility_established=False,
        input_class="single_bulk_rna_gene_tpm",
        reference_cancer_type=cancer_code,
        tumor_family=family,
        calibration_version=PSMA_FOLH1_CALIBRATION_VERSION,
        calibration_status=(
            "family_purity_calibrated_target_context"
            if cal["in_domain"]
            else "out_of_domain_target_context"
        ),
        calibration=cal_record,
        purity_context=purity_ctx,
        score=round(folh1_bulk, 3) if folh1_bulk is not None else None,
        raw_score=round(folh1_fold, 4) if folh1_fold is not None else None,
        genes_expected=PSMA_FOLH1_PANEL_GENES,
        genes_measured=measured,
        genes_missing=missing,
        missing_fraction=missing_fraction,
        gene_evidence=tuple(evidence),
        signal_details={
            "folh1_bulk_tpm": round(folh1_bulk, 3) if folh1_bulk is not None else None,
            "folh1_reference_median_tpm": round(folh1_ref, 3) if folh1_ref is not None else None,
            "folh1_prad_reference_median_tpm": round(folh1_prad_ref, 3) if folh1_prad_ref is not None else None,
            "folh1_fold_vs_reference": round(folh1_fold, 3) if folh1_fold is not None else None,
            "folh1_fold_vs_prad_reference": round(folh1_fold_vs_prad, 3) if folh1_fold_vs_prad is not None else None,
            "folh1_tumor_attributed_tpm": round(attr_tpm, 3) if attr_tpm is not None else None,
            "folh1_tumor_attributed_fraction": round(attr_frac, 3) if attr_frac is not None else None,
            "folh1_cohort_percentile": round(folh1_percentile, 3) if folh1_percentile is not None else None,
            "source_uncertain": source_uncertain,
            "source_conflict": source_conflict,
            "ar_ne_state": ar_ne,
            "normal_tissue_liabilities_ntpm": key_liabilities,
            "top_normal_tissue_expression_ntpm": top_normal,
        },
        supplied_clinical_evidence={
            "present": False,
            "authority": "none_supplied",
            "clinical_status": "missing_psma_pet",
            "discordant_with_rna": False,
            "discordance_summary": "",
        },
        decision_basis=basis,
        confirmation_priority=priority,
        confirmatory_assay_request={
            "summary": (
                "Confirm target uptake with clinical PSMA PET report and images "
                "(e.g., 68Ga-PSMA-11 or 18F-DCFPyL) plus pathology/lesion site "
                "and clinical castration/treatment history."
            ),
            "required_assays": (
                "PSMA PET report and images for radioligand-therapy selection",
                "pathology report and current biopsied lesion/site",
            ),
            "required_metadata": (
                "diagnosis, stage, and castration state",
                "treatment line and prior AR-pathway, taxane, and radioligand therapy",
                "organ function (renal, marrow, salivary) and performance status",
            ),
        },
        required_confirmation=(
            "PSMA PET report and images for radioligand-therapy selection",
            "pathology and current lesion/site",
            "diagnosis, stage, castration state, treatment line, and prior AR-pathway/taxane/radioligand therapy",
            "organ function and performance status",
        ),
        downstream_effect=(
            "prioritize PSMA PET imaging and explain lineage/spatial heterogeneity "
            "and normal-organ liabilities; never claim PSMA-PET positive/negative "
            "or radioligand eligibility from RNA alone"
        ),
        prohibited_claims=(
            "PSMA-PET positive from RNA alone",
            "PSMA-PET negative from RNA alone",
            "radioligand-therapy eligibility from RNA alone",
        ),
        caveats=tuple(caveats),
        reference_panel_component_codes=ref_components,
        reference_panel_sources=ref_sources,
    )


# ── Collection orchestrator ────────────────────────────────────────────────


ALL_CLINICAL_RNA_PROXY_KEYS: tuple[str, ...] = (
    "msi_mmr",
    "hrd",
    "pten_pi3k",
    "psma_folh1",
)


def score_clinical_rna_biomarker_proxies(
    sample_tpm_by_symbol: Mapping[str, Any] | None,
    reference_cancer_type: str,
    *,
    ranges_df=None,
    purity: Mapping[str, Any] | None = None,
    mmr_vote: Mapping[str, Any] | None = None,
    clinical_context: Any = None,
    therapy_response_scores: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
    include_proxies: tuple[str, ...] | list[str] | set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Score the requested subset (or all 4) calibrated RNA-only clinical proxies."""
    selected = (
        ALL_CLINICAL_RNA_PROXY_KEYS
        if include_proxies is None
        else tuple(k for k in ALL_CLINICAL_RNA_PROXY_KEYS if k in set(include_proxies))
    )
    out: dict[str, dict[str, Any]] = {}
    if "msi_mmr" in selected:
        out["msi_mmr"] = score_msi_mmr_rna_proxy(
            sample_tpm_by_symbol,
            reference_cancer_type,
            ranges_df=ranges_df,
            purity=purity,
            mmr_vote=mmr_vote,
            clinical_context=clinical_context,
            analysis=analysis,
        ).to_dict()
    if "hrd" in selected:
        out["hrd"] = score_hrd_rna_proxy(
            sample_tpm_by_symbol,
            reference_cancer_type,
            ranges_df=ranges_df,
            purity=purity,
            analysis=analysis,
        ).to_dict()
    if "pten_pi3k" in selected:
        out["pten_pi3k"] = score_pten_pi3k_rna_proxy(
            sample_tpm_by_symbol,
            reference_cancer_type,
            ranges_df=ranges_df,
            purity=purity,
            clinical_context=clinical_context,
            analysis=analysis,
        ).to_dict()
    if "psma_folh1" in selected:
        out["psma_folh1"] = score_psma_folh1_rna_proxy(
            sample_tpm_by_symbol,
            reference_cancer_type,
            ranges_df=ranges_df,
            purity=purity,
            therapy_response_scores=therapy_response_scores,
            analysis=analysis,
        ).to_dict()
    return out


# ── Therapy-row matchers & downstream bounded annotations ──────────────────


_MSI_MMR_TEXT = re.compile(
    r"\b(?:msi-?h|dmmr|mismatch repair|microsatellite)\b",
    re.IGNORECASE,
)
_CHECKPOINT_AGENTS = re.compile(
    r"\b(?:pembrolizumab|nivolumab|dostarlimab|ipilimumab|atezolizumab|durvalumab|avelumab|cemiplimab)\b",
    re.IGNORECASE,
)
_HRD_PARP_TEXT = re.compile(
    r"\b(?:olaparib|niraparib|rucaparib|talazoparib|parp|hrd|brca1|brca2|palb2|homologous recombination)\b",
    re.IGNORECASE,
)
_PTEN_PI3K_TEXT = re.compile(
    r"\b(?:pten|pik3ca|akt1|capivasertib|alpelisib|inavolisib|ipatasertib|pi3k)\b",
    re.IGNORECASE,
)
_PSMA_FOLH1_TEXT = re.compile(
    r"\b(?:folh1|psma|pluvicto|vipivotide|177lu-psma|225ac-psma)\b",
    re.IGNORECASE,
)


def _target_row_text(target_row: Any) -> str:
    if not hasattr(target_row, "get"):
        return ""
    return " ".join(
        str(target_row.get(key) or "")
        for key in (
            "agent",
            "agent_class",
            "indication",
            "rationale",
            "eligibility_note",
            "eligibility_basis",
            "indication_biomarker",
        )
    )


def target_row_uses_msi_mmr(target_row: Any) -> bool:
    if not hasattr(target_row, "get"):
        return False
    if str(target_row.get("indication_biomarker") or "").strip().lower() == "msi_high":
        return True
    text = _target_row_text(target_row)
    return bool(_MSI_MMR_TEXT.search(text) or _CHECKPOINT_AGENTS.search(text))


def target_row_uses_hrd(target_row: Any) -> bool:
    if not hasattr(target_row, "get"):
        return False
    symbol = str(target_row.get("symbol") or "").strip().upper()
    if symbol in HRD_CLINICAL_DNA_GENES or symbol in {"PARP1", "PARP2"}:
        return True
    return bool(_HRD_PARP_TEXT.search(_target_row_text(target_row)))


def target_row_uses_pten_pi3k(target_row: Any) -> bool:
    if not hasattr(target_row, "get"):
        return False
    symbol = str(target_row.get("symbol") or "").strip().upper()
    if symbol in PTEN_PI3K_DNA_GENES:
        return True
    return bool(_PTEN_PI3K_TEXT.search(_target_row_text(target_row)))


def target_row_uses_psma_folh1(target_row: Any) -> bool:
    if not hasattr(target_row, "get"):
        return False
    symbol = str(target_row.get("symbol") or "").strip().upper()
    if symbol == PSMA_CORE_GENE:
        return True
    return bool(_PSMA_FOLH1_TEXT.search(_target_row_text(target_row)))


def _proxy_for_analysis(analysis: Any, key: str) -> dict[str, Any]:
    if not isinstance(analysis, Mapping):
        return {}
    proxies = analysis.get("rna_biomarker_proxies") or {}
    proxy = proxies.get(key) if isinstance(proxies, Mapping) else None
    return dict(proxy) if isinstance(proxy, Mapping) else {}


def msi_mmr_proxy_therapy_context(target_row: Any, analysis: Any) -> str:
    """Distinguish RNA MSI/MMR triage from validated clinical eligibility on therapy rows."""
    if not target_row_uses_msi_mmr(target_row):
        return ""
    proxy = _proxy_for_analysis(analysis, "msi_mmr")
    if not proxy:
        return ""
    clinical = proxy.get("supplied_clinical_evidence") or {}
    status = str(proxy.get("status") or "indeterminate")
    if clinical.get("present"):
        clin_status = str(clinical.get("clinical_status") or "")
        if clinical.get("discordant_with_rna"):
            return (
                f"Validated clinical MSI/MMR ({clin_status}) retains authority over "
                f"discordant RNA triage ({status}); reconcile specimen/assay before selection"
            )
        if clin_status in {"positive", "negative"}:
            return (
                f"Validated clinical MSI/MMR ({clin_status}) governs eligibility; "
                f"RNA MSI/MMR triage ({status}) is supporting context only"
            )
    if status == "supported":
        return (
            "RNA MSI/MMR triage prioritizes confirmatory MSI PCR / DNA-NGS or MMR IHC; "
            "RNA triage does not establish validated MSI-H/dMMR eligibility"
        )
    if status == "discordant":
        return (
            "RNA MSI/MMR ensemble members disagree; resolve with validated MSI PCR / "
            "DNA-NGS or MMR IHC (RNA does not establish eligibility)"
        )
    if status == "not_supported":
        return (
            "RNA MSI/MMR triage is not prioritized (MSS-like expression context); "
            "validated clinical MSI/MMR testing still governs eligibility"
        )
    return (
        "RNA MSI/MMR triage is indeterminate; validated clinical MSI PCR / DNA-NGS "
        "or MMR IHC is required for eligibility"
    )


def hrd_proxy_therapy_context(target_row: Any, analysis: Any) -> str:
    """Bounded RNA HRD phenotype annotation for PARP/HRR therapy rows."""
    if not target_row_uses_hrd(target_row):
        return ""
    proxy = _proxy_for_analysis(analysis, "hrd")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    if status == "supported":
        return (
            "RNA HRD-like transcriptional phenotype prioritizes tumor DNA HRR, "
            "genomic-scar, and germline BRCA/PALB2 testing (possible platinum/PARP biology; "
            "does not establish BRCA mutation, HRD status, or PARP eligibility)"
        )
    if status == "not_supported":
        return (
            "RNA HRD-like transcriptional phenotype is not elevated, but cannot "
            "exclude BRCA1/2 or HRR mutations; confirm with DNA/germline testing"
        )
    return (
        "RNA HRD-like transcriptional phenotype is indeterminate; tumor DNA HRR, "
        "genomic-scar, and germline testing govern eligibility"
    )


def pten_pi3k_proxy_therapy_context(target_row: Any, analysis: Any) -> str:
    """Bounded RNA PTEN/PI3K functional-state annotation for pathway therapy rows."""
    if not target_row_uses_pten_pi3k(target_row):
        return ""
    proxy = _proxy_for_analysis(analysis, "pten_pi3k")
    if not proxy:
        return ""
    clinical = proxy.get("supplied_clinical_evidence") or {}
    status = str(proxy.get("status") or "indeterminate")
    if clinical.get("discordant_with_rna"):
        return (
            "Supplied clinical PTEN IHC retains authority over discordant RNA PTEN/PI3K "
            "state; confirm DNA PTEN/PIK3CA/AKT status before pathway-inhibitor selection"
        )
    if status == "supported":
        return (
            "RNA PTEN-low/PI3K-active context prioritizes PTEN IHC and tumor DNA "
            "PTEN/PIK3CA/AKT confirmation; contextual only and does not establish eligibility"
        )
    if status == "discordant":
        return (
            "RNA PTEN expression and downstream PI3K/AKT transcription are discordant; "
            "resolve with clinical PTEN IHC and tumor DNA CNA/sequence testing"
        )
    if status == "not_supported":
        return (
            "RNA PTEN/PI3K context does not suggest PTEN-low pathway activation, "
            "but retained PTEN mRNA does not exclude PTEN protein loss or PIK3CA/AKT mutation"
        )
    return (
        "RNA PTEN/PI3K functional state is indeterminate; clinical PTEN IHC and "
        "tumor DNA CNA/sequence testing are required"
    )


def psma_folh1_proxy_therapy_context(target_row: Any, analysis: Any) -> str:
    """Bounded RNA PSMA/FOLH1 expression-context annotation for PSMA therapy rows."""
    if not target_row_uses_psma_folh1(target_row):
        return ""
    proxy = _proxy_for_analysis(analysis, "psma_folh1")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    ar_ne = (proxy.get("signal_details") or {}).get("ar_ne_state") or {}
    hetero = (
        " (high AR-low/NE heterogeneity risk)"
        if ar_ne.get("heterogeneity_risk") == "high"
        else ""
    )
    if status == "supported":
        return (
            f"RNA FOLH1 expression context prioritizes clinical PSMA PET imaging{hetero}; "
            "RNA is not a PSMA-PET substitute and does not establish radioligand eligibility"
        )
    if status == "not_supported":
        return (
            f"Single-specimen bulk FOLH1 RNA is low{hetero}, which cannot exclude "
            "PSMA-avid disease at other lesions; clinical PSMA PET governs selection"
        )
    return (
        f"RNA FOLH1 expression context is indeterminate{hetero}; whole-body PSMA PET "
        "imaging and clinical review are required for radioligand selection"
    )


def rna_biomarker_proxy_therapy_context(target_row: Any, analysis: Any) -> str:
    """Unified therapy-row context across HER2 and the 4 clinical RNA-only proxies."""
    from .biomarker_proxies import her2_proxy_therapy_context

    parts = [
        her2_proxy_therapy_context(target_row, analysis),
        msi_mmr_proxy_therapy_context(target_row, analysis),
        hrd_proxy_therapy_context(target_row, analysis),
        pten_pi3k_proxy_therapy_context(target_row, analysis),
        psma_folh1_proxy_therapy_context(target_row, analysis),
    ]
    return "; ".join(part for part in parts if part)


# ── Bounded report summary lines & confirmatory evidence requests ──────────


def msi_mmr_proxy_summary_line(analysis: Any) -> str:
    proxy = _proxy_for_analysis(analysis, "msi_mmr")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    basis = str(proxy.get("decision_basis") or "").strip()
    clinical = proxy.get("supplied_clinical_evidence") or {}
    if clinical.get("discordant_with_rna"):
        tag = "clinical/RNA discordance"
        tail = (
            "Supplied validated clinical MSI/MMR retains higher authority; reconcile "
            "specimen and assay findings."
        )
    elif status == "supported":
        tag = "high priority for confirmation"
        tail = (
            "Prioritize validated MSI PCR / DNA-NGS or MMR IHC (MLH1, PMS2, MSH2, MSH6). "
            "RNA triage alone cannot establish MSI-H/dMMR or checkpoint eligibility."
        )
    elif status == "discordant":
        tag = "ensemble models disagree"
        tail = "Confirm with validated MSI PCR / DNA-NGS or MMR IHC."
    elif status == "not_supported":
        tag = "not prioritized by RNA"
        tail = (
            "Expression context is MSS-like, but RNA cannot replace validated clinical "
            "MSI/MMR testing when clinically indicated."
        )
    else:
        tag = "indeterminate"
        tail = "Use validated clinical MSI PCR / DNA-NGS or MMR IHC to determine status."
    return f"**MSI/MMR RNA triage proxy ({tag}):** {basis} {tail}"


def hrd_proxy_summary_line(analysis: Any) -> str:
    proxy = _proxy_for_analysis(analysis, "hrd")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    basis = str(proxy.get("decision_basis") or "").strip()
    if status == "supported":
        tag = "high priority for DNA/germline HRR testing"
        tail = (
            "Prioritize tumor DNA HRR sequencing, allele-specific LOH/genomic-scar testing, "
            "and matched germline genetics. RNA cannot establish germline BRCA, biallelic "
            "loss, or PARP eligibility."
        )
    elif status == "not_supported":
        tag = "not elevated by RNA"
        tail = (
            "Does not show an HRD-like transcriptional phenotype, but cannot exclude "
            "BRCA1/2 or HRR mutations."
        )
    else:
        tag = "indeterminate"
        tail = (
            "Use tumor DNA HRR, genomic-scar, and matched germline assays to assess HRD "
            "biology and treatment eligibility."
        )
    return f"**HRD RNA phenotype proxy ({tag}):** {basis} {tail}"


def pten_pi3k_proxy_summary_line(analysis: Any) -> str:
    proxy = _proxy_for_analysis(analysis, "pten_pi3k")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    basis = str(proxy.get("decision_basis") or "").strip()
    if status == "supported":
        tag = "high priority for PTEN IHC and DNA confirmation"
        tail = (
            "Confirm with clinical PTEN IHC and tumor DNA CNA/sequence calls for "
            "PTEN/PIK3CA/AKT; PTEN mRNA alone cannot establish protein loss or eligibility."
        )
    elif status == "discordant":
        tag = "pathway/expression discordant"
        tail = (
            "Resolve the PTEN-expression versus PI3K/AKT-pathway discrepancy with "
            "clinical PTEN IHC and tumor DNA CNA/sequence testing."
        )
    elif status == "not_supported":
        tag = "not prioritized by RNA"
        tail = (
            "Retained PTEN mRNA does not rule out PTEN protein loss by IHC or "
            "PIK3CA/AKT alterations."
        )
    else:
        tag = "indeterminate"
        tail = "Use clinical PTEN IHC and tumor DNA testing when clinically indicated."
    return f"**PTEN/PI3K RNA state proxy ({tag}):** {basis} {tail}"


def psma_folh1_proxy_summary_line(analysis: Any) -> str:
    proxy = _proxy_for_analysis(analysis, "psma_folh1")
    if not proxy:
        return ""
    status = str(proxy.get("status") or "indeterminate")
    basis = str(proxy.get("decision_basis") or "").strip()
    if status == "supported":
        tag = "prioritizes PSMA PET imaging"
        tail = (
            "Confirm lesion-level uptake with whole-body PSMA PET imaging and review "
            "salivary/renal/GI normal-organ liabilities; RNA cannot substitute for PSMA PET "
            "or establish radioligand eligibility."
        )
    elif status == "not_supported":
        tag = "low bulk FOLH1 in this specimen"
        tail = (
            "Single-biopsy low FOLH1 RNA cannot exclude PSMA-avid disease elsewhere; "
            "clinical PSMA PET imaging governs radioligand selection."
        )
    else:
        tag = "indeterminate"
        tail = (
            "Use clinical PSMA PET imaging and pathology/treatment history to assess "
            "target uptake and heterogeneity."
        )
    return f"**PSMA/FOLH1 RNA context proxy ({tag}):** {basis} {tail}"


def rna_biomarker_proxy_summary_entries(analysis: Any) -> list[dict[str, Any]]:
    """Return ordered summary entries for all active RNA proxies on ``analysis``."""
    from .biomarker_proxies import her2_proxy_summary_line

    proxies = analysis.get("rna_biomarker_proxies") if isinstance(analysis, Mapping) else None
    if not isinstance(proxies, Mapping) or not proxies:
        return []

    builders = (
        ("her2", her2_proxy_summary_line),
        ("msi_mmr", msi_mmr_proxy_summary_line),
        ("hrd", hrd_proxy_summary_line),
        ("pten_pi3k", pten_pi3k_proxy_summary_line),
        ("psma_folh1", psma_folh1_proxy_summary_line),
    )
    entries: list[dict[str, Any]] = []
    for key, builder in builders:
        proxy = proxies.get(key)
        if not isinstance(proxy, Mapping):
            continue
        text = builder(analysis)
        if not text:
            continue
        status = str(proxy.get("status") or "indeterminate")
        clinical = proxy.get("supplied_clinical_evidence") or {}
        highlight = status in {"supported", "discordant"} or bool(clinical.get("discordant_with_rna"))
        entries.append(
            {
                "key": key,
                "status": status,
                "highlight": highlight,
                "text": text,
            }
        )
    return entries


def rna_biomarker_proxy_summary_lines(
    analysis: Any,
    *,
    highlighted_only: bool = False,
) -> list[str]:
    return [
        entry["text"]
        for entry in rna_biomarker_proxy_summary_entries(analysis)
        if not highlighted_only or entry["highlight"]
    ]


def rna_biomarker_proxy_evidence_requests(analysis: Any) -> list[Any]:
    """Build structured confirmatory ``EvidenceRequirement`` rows for active RNA proxies."""
    from .therapy_eligibility import EvidenceRequirement

    proxies = analysis.get("rna_biomarker_proxies") if isinstance(analysis, Mapping) else None
    if not isinstance(proxies, Mapping) or not proxies:
        return []

    specs = (
        ("hrd", "rna_proxy_hrd_confirmation", "hrd_confirmation", "HRD / HRR DNA & germline confirmation"),
        ("pten_pi3k", "rna_proxy_pten_confirmation", "pten_confirmation", "PTEN IHC & PI3K/AKT DNA confirmation"),
        ("psma_folh1", "rna_proxy_psma_pet_confirmation", "psma_pet_confirmation", "PSMA PET imaging confirmation"),
    )
    out: list[EvidenceRequirement] = []
    for key, req_key, kind, label in specs:
        proxy = proxies.get(key)
        if not isinstance(proxy, Mapping):
            continue
        status = str(proxy.get("status") or "indeterminate")
        clinical = proxy.get("supplied_clinical_evidence") or {}
        priority = str(proxy.get("confirmation_priority") or "standard")
        if status not in {"supported", "discordant"} and not clinical.get("discordant_with_rna"):
            continue
        req = proxy.get("confirmatory_assay_request") or {}
        question = str(req.get("summary") or "").strip()
        accepted = tuple(
            str(item)
            for item in (proxy.get("required_confirmation") or ())
            if str(item).strip()
        )
        out.append(
            EvidenceRequirement(
                req_key,
                kind,
                "missing" if not clinical.get("present") else "unresolved",
                str(proxy.get("decision_basis") or "").strip(),
                question,
                accepted,
                evidence={
                    "proxy_id": proxy.get("proxy_id"),
                    "status": status,
                    "claim_scope": proxy.get("claim_scope", "context_only"),
                    "calibration_version": proxy.get("calibration_version"),
                },
                priority="high" if priority in {"high", "reconcile_discordance"} else "routine",
                label=label,
            )
        )
    return out


__all__ = [
    "ALL_CLINICAL_RNA_PROXY_KEYS",
    "ClinicalRNABiomarkerProxy",
    "HRD_CALIBRATION_VERSION",
    "HRD_CORE_HRR_GENES",
    "HRD_FAMILY_CALIBRATION",
    "HRD_PANEL_GENES",
    "HRD_PROXY_ID",
    "HRD_REPLICATION_STRESS_GENES",
    "MSI_MMR_CALIBRATION_VERSION",
    "MSI_MMR_CORE_GENES",
    "MSI_MMR_FAMILY_CALIBRATION",
    "MSI_MMR_PROXY_ID",
    "PI3K_AKT_UP_GENES",
    "PI3K_FOXO_REPRESSED_GENES",
    "PROHIBITED_RNA_ONLY_CLAIM_PATTERNS",
    "PSMA_AR_STATE_GENES",
    "PSMA_CORE_GENE",
    "PSMA_FOLH1_CALIBRATION_VERSION",
    "PSMA_FOLH1_FAMILY_CALIBRATION",
    "PSMA_FOLH1_PANEL_GENES",
    "PSMA_FOLH1_PROXY_ID",
    "PSMA_KEY_LIABILITY_TISSUES",
    "PSMA_NE_STATE_GENES",
    "PTEN_CORE_GENE",
    "PTEN_PI3K_CALIBRATION_VERSION",
    "PTEN_PI3K_FAMILY_CALIBRATION",
    "PTEN_PI3K_PANEL_GENES",
    "PTEN_PI3K_PROXY_ID",
    "find_prohibited_rna_only_claims",
    "hrd_proxy_summary_line",
    "hrd_proxy_therapy_context",
    "msi_mmr_proxy_summary_line",
    "msi_mmr_proxy_therapy_context",
    "psma_folh1_proxy_summary_line",
    "psma_folh1_proxy_therapy_context",
    "pten_pi3k_proxy_summary_line",
    "pten_pi3k_proxy_therapy_context",
    "resolve_hrd_family",
    "resolve_msi_mmr_family",
    "resolve_psma_folh1_family",
    "resolve_pten_pi3k_family",
    "rna_biomarker_proxy_evidence_requests",
    "rna_biomarker_proxy_summary_entries",
    "rna_biomarker_proxy_summary_lines",
    "rna_biomarker_proxy_therapy_context",
    "score_clinical_rna_biomarker_proxies",
    "score_hrd_rna_proxy",
    "score_msi_mmr_rna_proxy",
    "score_psma_folh1_rna_proxy",
    "score_pten_pi3k_rna_proxy",
    "target_row_uses_hrd",
    "target_row_uses_msi_mmr",
    "target_row_uses_psma_folh1",
    "target_row_uses_pten_pi3k",
]
