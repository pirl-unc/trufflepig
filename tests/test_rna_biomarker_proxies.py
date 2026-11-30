"""Tests for calibrated RNA-only clinical biomarker proxies (#148-#151)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from trufflepig.biomarker_proxies import score_rna_biomarker_proxies
from trufflepig.brief import _expression_independent_evidence_gap
from trufflepig.clinical_context import ClinicalAssay, ClinicalContext, ClinicalSource
from trufflepig.report_content import build_report_content, render_report_summary
from trufflepig.report_view import build_report_view
from trufflepig.rna_biomarker_proxies import (
    ClinicalRNABiomarkerProxy,
    HRD_CALIBRATION_VERSION,
    HRD_PANEL_GENES,
    HRD_REPLICATION_STRESS_GENES,
    MSI_MMR_CALIBRATION_VERSION,
    MSI_MMR_CORE_GENES,
    PI3K_AKT_UP_GENES,
    PI3K_FOXO_REPRESSED_GENES,
    PSMA_AR_STATE_GENES,
    PSMA_FOLH1_CALIBRATION_VERSION,
    PSMA_NE_STATE_GENES,
    PTEN_PI3K_CALIBRATION_VERSION,
    find_prohibited_rna_only_claims,
    hrd_proxy_summary_line,
    hrd_proxy_therapy_context,
    msi_mmr_proxy_summary_line,
    msi_mmr_proxy_therapy_context,
    psma_folh1_proxy_summary_line,
    psma_folh1_proxy_therapy_context,
    pten_pi3k_proxy_summary_line,
    pten_pi3k_proxy_therapy_context,
    rna_biomarker_proxy_evidence_requests,
    rna_biomarker_proxy_summary_lines,
    rna_biomarker_proxy_therapy_context,
    score_clinical_rna_biomarker_proxies,
    score_hrd_rna_proxy,
    score_msi_mmr_rna_proxy,
    score_psma_folh1_rna_proxy,
    score_pten_pi3k_rna_proxy,
)


def _mock_ref(monkeypatch, medians_by_cancer=None, default_value=10.0):
    def _fake_medians(cancer_type, genes):
        code = str(cancer_type or "").strip().upper()
        overrides = (medians_by_cancer or {}).get(code) or {}
        medians = {g: float(overrides.get(g, default_value)) for g in genes}
        return medians, (code or "MOCK",), ("mock_external_cohort",)

    monkeypatch.setattr(
        "trufflepig.rna_biomarker_proxies._reference_gene_medians",
        _fake_medians,
    )
    monkeypatch.setattr(
        "trufflepig.rna_biomarker_proxies._normal_tissue_reference_ntpm",
        lambda symbol: {
            "duodenum": 367.3,
            "prostate": 123.7,
            "small_intestine": 101.1,
            "salivary_gland": 29.2,
            "kidney": 19.8,
        },
    )


def _mmr_vote(prob, members=None, context_group="CRC"):
    if members is None:
        members = [
            {"member": "m1", "msi_probability": prob},
            {"member": "m2", "msi_probability": prob},
            {"member": "m3", "msi_probability": prob},
        ]
    return {
        "context_group": context_group,
        "msi_probability": prob,
        "decision_threshold": 0.5,
        "member_probabilities": members,
    }


def _clinical_msi_context(result: str, kind: str = "msi"):
    assay = ClinicalAssay(
        kind=kind,
        result=result,
        method="PCR" if kind == "msi" else "IHC",
        specimen_id="SP-001",
        scope="current",
        validity="validated",
        reportability="reportable",
        source=ClinicalSource(title="Synthetic validated clinical report"),
    )
    return ClinicalContext(specimen_id="SP-001", assays=(assay,))


def _clinical_pten_ihc_context(result: str):
    assay = ClinicalAssay(
        kind="ihc",
        analyte="PTEN",
        result=result,
        method="IHC",
        test_id="FDA:P250031",
        specimen_id="SP-002",
        scope="current",
        validity="validated",
        reportability="reportable",
        source=ClinicalSource(title="Synthetic PTEN IHC report"),
    )
    return ClinicalContext(specimen_id="SP-002", assays=(assay,))


# ── Invariants ─────────────────────────────────────────────────────────────


def test_dataclass_enforces_context_only_and_no_eligibility():
    base_kwargs = dict(
        proxy_id="test_proxy",
        proxy_key="hrd",
        label="Test proxy",
        status="supported",
        claim_scope="context_only",
        clinical_claim="context_only",
        eligibility_established=False,
        input_class="single_bulk_rna_gene_tpm",
        reference_cancer_type="OV",
        tumor_family="ovarian_gyne",
        calibration_version="v1",
        calibration_status="test",
        calibration={},
        purity_context={},
        score=1.0,
        raw_score=1.0,
        genes_expected=(),
        genes_measured=(),
        genes_missing=(),
        missing_fraction=0.0,
        gene_evidence=(),
        signal_details={},
        supplied_clinical_evidence={},
        decision_basis="basis",
        confirmation_priority="high",
        confirmatory_assay_request={},
        required_confirmation=(),
        downstream_effect="context",
    )
    with pytest.raises(ValueError, match="claim_scope='context_only'"):
        ClinicalRNABiomarkerProxy(**{**base_kwargs, "claim_scope": "diagnostic"})
    with pytest.raises(ValueError, match="eligibility_established=True"):
        ClinicalRNABiomarkerProxy(**{**base_kwargs, "eligibility_established": True})


# ── #148: Calibrated MSI/MMR Expression Triage ─────────────────────────────


def test_msi_mmr_proxy_family_calibration_and_thresholds(monkeypatch):
    _mock_ref(monkeypatch)
    sample = {g: 12.0 for g in MSI_MMR_CORE_GENES}
    sample["MLH1"] = 1.2

    # 0.70 exceeds CRC threshold (0.65) -> supported,
    # but sits inside UCEC indeterminate zone [0.22, 0.72) -> indeterminate,
    # and inside out-of-domain PRAD zone [0.18, 0.80) -> indeterminate.
    coad = score_msi_mmr_rna_proxy(
        sample, "COAD", purity={"overall_estimate": 0.60}, mmr_vote=_mmr_vote(0.70, context_group="CRC")
    )
    ucec = score_msi_mmr_rna_proxy(
        sample, "UCEC", purity={"overall_estimate": 0.60}, mmr_vote=_mmr_vote(0.70, context_group="UCEC")
    )
    prad = score_msi_mmr_rna_proxy(
        sample, "PRAD", purity={"overall_estimate": 0.60}, mmr_vote=_mmr_vote(0.70, context_group="")
    )

    assert coad.status == "supported"
    assert coad.tumor_family == "colorectal"
    assert coad.calibration_version == MSI_MMR_CALIBRATION_VERSION
    assert coad.claim_scope == "context_only"
    assert coad.eligibility_established is False
    assert coad.confirmation_priority == "high"
    assert coad.calibration["heldout_leave_tissue_out_accuracy"] == pytest.approx(0.9570)

    assert ucec.status == "indeterminate"
    assert ucec.tumor_family == "endometrial_gyne"
    assert ucec.calibration["indeterminate_zone"] == [0.22, 0.72]

    assert prad.status == "indeterminate"
    assert prad.tumor_family == "other_solid"
    assert prad.calibration["in_domain"] is False

    # Exact confirmatory assay request must include MSI PCR / DNA-NGS and all 4 MMR IHC proteins.
    req_text = " ".join(coad.required_confirmation) + " " + coad.confirmatory_assay_request["summary"]
    for token in ("MSI PCR", "DNA-NGS", "MLH1", "PMS2", "MSH2", "MSH6", "specimen"):
        assert token in req_text


def test_msi_mmr_proxy_preserves_low_purity_borderline_purity_missing_genes_and_discordance(
    monkeypatch,
):
    _mock_ref(monkeypatch)
    sample = {"MLH1": 1.0, "MSH2": 10.0}  # PMS2 and MSH6 missing

    # Low purity (<0.20) shrinks score toward 0.50 and preserves low-purity indeterminate state.
    low_purity = score_msi_mmr_rna_proxy(
        sample,
        "COAD",
        purity={"overall_estimate": 0.12},
        mmr_vote=_mmr_vote(0.92),
    )
    assert low_purity.status == "indeterminate"
    assert low_purity.purity_context["low_purity_preserved"] is True
    assert low_purity.score is not None and low_purity.score < low_purity.raw_score
    assert low_purity.confirmation_priority == "high"
    assert set(low_purity.genes_missing) == {"PMS2", "MSH6"}
    assert low_purity.missing_fraction == pytest.approx(0.5)

    # Borderline purity (0.28) widens CRC support threshold from 0.65 -> 0.70.
    borderline = score_msi_mmr_rna_proxy(
        sample,
        "COAD",
        purity={"overall_estimate": 0.28},
        mmr_vote=_mmr_vote(0.67),
    )
    assert borderline.status == "indeterminate"
    assert borderline.calibration["effective_support_threshold"] == pytest.approx(0.70)
    assert borderline.calibration["purity_adjusted"] is True

    # Member disagreement across 0.50 -> discordant.
    disagree = score_msi_mmr_rna_proxy(
        sample,
        "COAD",
        purity={"overall_estimate": 0.65},
        mmr_vote=_mmr_vote(
            0.58,
            members=[
                {"member": "m1", "msi_probability": 0.85},
                {"member": "m2", "msi_probability": 0.20},
                {"member": "m3", "msi_probability": 0.69},
            ],
        ),
    )
    assert disagree.status == "discordant"
    assert disagree.signal_details["members_disagree"] is True

    # Missing ensemble gene coverage -> indeterminate with missing genes preserved.
    missing_cov = score_msi_mmr_rna_proxy({"MLH1": 5.0}, "COAD", purity={"overall_estimate": 0.60})
    assert missing_cov.status == "indeterminate"
    assert len(missing_cov.genes_missing) == 3


def test_msi_mmr_proxy_preserves_clinical_authority_and_surfaces_discordance(monkeypatch):
    _mock_ref(monkeypatch)
    sample = {g: 10.0 for g in MSI_MMR_CORE_GENES}

    # Clinical MSS (negative) vs strong RNA triage (supported) -> clinical authority retained, discordance surfaced.
    clin_neg = score_msi_mmr_rna_proxy(
        sample,
        "COAD",
        purity={"overall_estimate": 0.60},
        mmr_vote=_mmr_vote(0.92),
        clinical_context=_clinical_msi_context("MSS", kind="msi"),
    )
    assert clin_neg.status == "supported"
    assert clin_neg.supplied_clinical_evidence["present"] is True
    assert clin_neg.supplied_clinical_evidence["authority"] == "clinical_higher_authority"
    assert clin_neg.supplied_clinical_evidence["clinical_status"] == "negative"
    assert clin_neg.supplied_clinical_evidence["discordant_with_rna"] is True
    assert clin_neg.confirmation_priority == "reconcile_discordance"
    assert clin_neg.eligibility_established is False

    # Clinical dMMR (positive) vs RNA not_supported -> discordance surfaced, clinical retains authority.
    clin_pos_disc = score_msi_mmr_rna_proxy(
        sample,
        "COAD",
        purity={"overall_estimate": 0.60},
        mmr_vote=_mmr_vote(0.08),
        clinical_context=_clinical_msi_context("dMMR", kind="mmr"),
    )
    assert clin_pos_disc.status == "not_supported"
    assert clin_pos_disc.supplied_clinical_evidence["discordant_with_rna"] is True
    assert clin_pos_disc.confirmation_priority == "reconcile_discordance"

    # Therapy row distinguishes RNA triage vs validated clinical eligibility.
    pembro_row = {
        "symbol": "PDCD1",
        "agent": "pembrolizumab",
        "indication": "MSI-H / dMMR metastatic colorectal cancer",
        "indication_biomarker": "msi_high",
    }
    rna_only = score_msi_mmr_rna_proxy(
        sample, "COAD", purity={"overall_estimate": 0.60}, mmr_vote=_mmr_vote(0.92)
    )
    ctx_rna_only = msi_mmr_proxy_therapy_context(
        pembro_row, {"rna_biomarker_proxies": {"msi_mmr": rna_only.to_dict()}}
    )
    ctx_discordant = msi_mmr_proxy_therapy_context(
        pembro_row, {"rna_biomarker_proxies": {"msi_mmr": clin_neg.to_dict()}}
    )
    assert "does not establish validated MSI-H/dMMR eligibility" in ctx_rna_only
    assert "retains authority" in ctx_discordant
    assert find_prohibited_rna_only_claims(ctx_rna_only) == []
    assert find_prohibited_rna_only_claims(ctx_discordant) == []


# ── #149: HRD Phenotype Proxy ──────────────────────────────────────────────


def _hrd_supported_sample():
    sample = {g: 10.0 for g in HRD_PANEL_GENES}
    for g in HRD_REPLICATION_STRESS_GENES:
        sample[g] = 45.0  # ~4.3x reference (~2.1 log2 fold)
    sample["BRCA1"] = 1.5  # strong suppression (~0.19x)
    sample["RAD51C"] = 2.0
    return sample


def _hrd_quiet_sample():
    sample = {g: 9.0 for g in HRD_PANEL_GENES}
    for g in HRD_REPLICATION_STRESS_GENES:
        sample[g] = 6.0
    return sample


def test_hrd_proxy_supported_not_supported_proliferation_guard_and_family_calibration(
    monkeypatch,
):
    _mock_ref(monkeypatch, default_value=10.0)

    ov_supported = score_hrd_rna_proxy(
        _hrd_supported_sample(), "OV", purity={"overall_estimate": 0.60}
    )
    assert ov_supported.status == "supported"
    assert ov_supported.tumor_family == "ovarian_gyne"
    assert ov_supported.calibration_version == HRD_CALIBRATION_VERSION
    assert ov_supported.claim_scope == "context_only"
    assert ov_supported.eligibility_established is False
    assert ov_supported.confirmation_priority == "high"
    assert "BRCA1" in ov_supported.signal_details["strongly_suppressed_core_hrr_genes"]

    # Non-supported quiet sample.
    brca_quiet = score_hrd_rna_proxy(
        _hrd_quiet_sample(), "BRCA", purity={"overall_estimate": 0.60}
    )
    assert brca_quiet.status == "not_supported"
    assert brca_quiet.tumor_family == "breast"

    # Proliferation-only confounder (high TOP2A/RRM2/FANCI/BRIP1/RAD51, normal POLQ/PARP1/CHEK1/EXO1/BLM & core HRR).
    prolif = {g: 10.0 for g in HRD_PANEL_GENES}
    for g in ("TOP2A", "RRM2", "FANCI", "BRIP1", "RAD51"):
        prolif[g] = 160.0
    prolif_res = score_hrd_rna_proxy(prolif, "BRCA", purity={"overall_estimate": 0.60})
    assert prolif_res.status == "indeterminate"
    assert prolif_res.signal_details["passes_compensation_guard"] is False

    # Low purity -> indeterminate with low_purity_preserved.
    low_p = score_hrd_rna_proxy(
        _hrd_supported_sample(), "OV", purity={"overall_estimate": 0.14}
    )
    assert low_p.status == "indeterminate"
    assert low_p.purity_context["low_purity_preserved"] is True

    # Missing genes -> indeterminate with missingness preserved.
    missing = score_hrd_rna_proxy({"BRCA1": 1.0, "POLQ": 40.0}, "OV")
    assert missing.status == "indeterminate"
    assert missing.missing_fraction > 0.8

    # Supplied DNA BRCA2 variant preserves clinical authority & surfaces discordance when RNA not_supported.
    analysis_with_dna = {
        "variant_records": [
            {"gene": "BRCA2", "variant": "p.S1982fs", "variant_type": "mutation"}
        ]
    }
    dna_disc = score_hrd_rna_proxy(
        _hrd_quiet_sample(), "BRCA", purity={"overall_estimate": 0.60}, analysis=analysis_with_dna
    )
    assert dna_disc.supplied_clinical_evidence["present"] is True
    assert dna_disc.supplied_clinical_evidence["discordant_with_rna"] is True

    # Therapy row prioritizes DNA/germline testing, never grants PARP eligibility.
    parp_row = {"symbol": "BRCA1", "agent": "olaparib", "indication": "BRCA-mutated HGSOC"}
    ctx = hrd_proxy_therapy_context(
        parp_row, {"rna_biomarker_proxies": {"hrd": ov_supported.to_dict()}}
    )
    assert "does not establish BRCA mutation, HRD status, or PARP eligibility" in ctx
    assert find_prohibited_rna_only_claims(ctx) == []


# ── #150: PTEN / PI3K Functional-State Proxy ───────────────────────────────


def _pten_pi3k_sample(*, pten=2.0, pi3k_up=35.0, foxo=2.5):
    sample = {"PTEN": pten}
    for g in PI3K_AKT_UP_GENES:
        sample[g] = pi3k_up
    for g in PI3K_FOXO_REPRESSED_GENES:
        sample[g] = foxo
    return sample


def test_pten_pi3k_proxy_all_four_states_attribution_and_clinical_ihc(monkeypatch):
    _mock_ref(monkeypatch, default_value=10.0)
    reliable_low_ranges = pd.DataFrame(
        [
            {
                "symbol": "PTEN",
                "attr_tumor_tpm": 1.8,
                "attr_tumor_fraction": 0.72,
                "tcga_percentile": 0.08,
            }
        ]
    )

    # 1. Supported: low PTEN + active PI3K/AKT + repressed FOXO.
    supported = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=2.0, pi3k_up=35.0, foxo=2.5),
        "PRAD",
        ranges_df=reliable_low_ranges,
        purity={"overall_estimate": 0.60},
    )
    assert supported.status == "supported"
    assert supported.tumor_family == "prostate"
    assert supported.calibration_version == PTEN_PI3K_CALIBRATION_VERSION
    assert supported.claim_scope == "context_only"
    assert supported.eligibility_established is False
    assert supported.signal_details["pten_cohort_percentile"] == pytest.approx(0.08)

    # 2. Not supported: retained PTEN + quiet PI3K/AKT.
    not_supported = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=12.0, pi3k_up=8.0, foxo=12.0),
        "PRAD",
        purity={"overall_estimate": 0.60},
    )
    assert not_supported.status == "not_supported"

    # 3a. Discordant: retained PTEN mRNA with strong PI3K/AKT activation (e.g. PIK3CA/AKT1 or post-transcriptional loss).
    disc_pi3k = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=12.0, pi3k_up=40.0, foxo=2.0),
        "BRCA",
        purity={"overall_estimate": 0.60},
    )
    assert disc_pi3k.status == "discordant"
    assert disc_pi3k.signal_details["discordance_mode"] == "pi3k_active_with_retained_pten_mrna"

    # 3b. Discordant: low PTEN mRNA without PI3K/AKT activation.
    disc_pten_only = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=1.5, pi3k_up=9.0, foxo=11.0),
        "PRAD",
        purity={"overall_estimate": 0.60},
    )
    assert disc_pten_only.status == "discordant"
    assert disc_pten_only.signal_details["discordance_mode"] == "pten_mrna_low_without_pi3k_activation"

    # 3c. Discordant: bulk PTEN retained (normal stroma) vs modeled tumor-attributed PTEN depleted.
    disc_attr = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=12.0, pi3k_up=35.0, foxo=2.5),
        "PRAD",
        ranges_df=reliable_low_ranges,
        purity={"overall_estimate": 0.60},
    )
    assert disc_attr.status == "discordant"
    assert disc_attr.signal_details["discordance_mode"] == "bulk_vs_tumor_attribution"

    # 4. Indeterminate: low purity AND uncertain tumor attribution ignored.
    uncertain_ranges = pd.DataFrame(
        [
            {
                "symbol": "PTEN",
                "attr_tumor_tpm": 1.0,
                "attr_tumor_fraction": 0.90,
                "attribution_low_purity": True,
            }
        ]
    )
    low_p = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=2.0, pi3k_up=35.0, foxo=2.5),
        "PRAD",
        ranges_df=uncertain_ranges,
        purity={"overall_estimate": 0.15},
    )
    assert low_p.status == "indeterminate"
    assert low_p.signal_details["pten_source_uncertain"] is True
    assert low_p.signal_details["pten_tumor_attributed_tpm"] is None

    # Clinical PTEN IHC retains higher authority & detects clinical/RNA discordance.
    ihc_disc = score_pten_pi3k_rna_proxy(
        _pten_pi3k_sample(pten=12.0, pi3k_up=8.0, foxo=12.0),
        "PRAD",
        purity={"overall_estimate": 0.60},
        clinical_context=_clinical_pten_ihc_context("deficient"),
    )
    assert ihc_disc.supplied_clinical_evidence["present"] is True
    assert ihc_disc.supplied_clinical_evidence["clinical_status"] == "ihc_pten_deficient"
    assert ihc_disc.supplied_clinical_evidence["discordant_with_rna"] is True
    assert ihc_disc.confirmation_priority == "reconcile_discordance"

    # Therapy row for capivasertib stays contextual only.
    capi_row = {
        "symbol": "PTEN",
        "agent": "capivasertib + abiraterone + prednisone",
        "indication": "PTEN-deficient mHSPC",
    }
    ctx = pten_pi3k_proxy_therapy_context(
        capi_row, {"rna_biomarker_proxies": {"pten_pi3k": supported.to_dict()}}
    )
    assert "PTEN IHC" in ctx
    assert "does not establish eligibility" in ctx
    assert find_prohibited_rna_only_claims(ctx) == []


# ── #151: PSMA / FOLH1 Expression-Context Proxy ────────────────────────────


def _psma_sample(*, folh1=140.0, ar=25.0, ne=1.0):
    sample = {"FOLH1": folh1}
    for g in PSMA_AR_STATE_GENES:
        sample[g] = ar
    for g in PSMA_NE_STATE_GENES:
        sample[g] = ne
    return sample


def test_psma_folh1_proxy_states_ar_ne_heterogeneity_and_normal_liabilities(monkeypatch):
    _mock_ref(
        monkeypatch,
        medians_by_cancer={
            "PRAD": {"FOLH1": 100.0, **{g: 20.0 for g in PSMA_AR_STATE_GENES}, **{g: 2.0 for g in PSMA_NE_STATE_GENES}},
            "KIRC": {"FOLH1": 5.0},
        },
        default_value=10.0,
    )
    tumor_ranges = pd.DataFrame(
        [
            {
                "symbol": "FOLH1",
                "attr_tumor_tpm": 118.0,
                "attr_tumor_fraction": 0.84,
                "tcga_percentile": 0.78,
            }
        ]
    )

    supported = score_psma_folh1_rna_proxy(
        _psma_sample(folh1=140.0, ar=25.0, ne=1.0),
        "PRAD",
        ranges_df=tumor_ranges,
        purity={"overall_estimate": 0.60},
    )
    assert supported.status == "supported"
    assert supported.tumor_family == "prostate"
    assert supported.calibration_version == PSMA_FOLH1_CALIBRATION_VERSION
    assert supported.claim_scope == "context_only"
    assert supported.eligibility_established is False
    liabilities = supported.signal_details["normal_tissue_liabilities_ntpm"]
    assert "salivary_gland" in liabilities and "kidney" in liabilities
    assert "PSMA PET" in supported.confirmatory_assay_request["summary"]

    # AR-low / NE-high with moderate FOLH1 -> indeterminate with high heterogeneity risk.
    ne_plasticity = score_psma_folh1_rna_proxy(
        _psma_sample(folh1=22.0, ar=1.0, ne=40.0),
        "PRAD",
        purity={"overall_estimate": 0.55},
    )
    assert ne_plasticity.status == "indeterminate"
    assert ne_plasticity.signal_details["ar_ne_state"]["heterogeneity_risk"] == "high"
    assert ne_plasticity.confirmation_priority == "high"

    # Low bulk FOLH1 -> not_supported, but never says PSMA-PET negative.
    low_folh1 = score_psma_folh1_rna_proxy(
        _psma_sample(folh1=0.6, ar=2.0, ne=50.0),
        "PRAD",
        purity={"overall_estimate": 0.55},
    )
    assert low_folh1.status == "not_supported"
    assert "does not rule out PSMA-avid disease" in low_folh1.decision_basis

    # Background/TME-dominated attribution -> indeterminate.
    tme_ranges = pd.DataFrame(
        [
            {
                "symbol": "FOLH1",
                "attr_tumor_tpm": 8.0,
                "attr_tumor_fraction": 0.12,
                "tme_dominant": True,
            }
        ]
    )
    tme_res = score_psma_folh1_rna_proxy(
        _psma_sample(folh1=65.0),
        "KIRC",
        ranges_df=tme_ranges,
        purity={"overall_estimate": 0.55},
    )
    assert tme_res.status == "indeterminate"
    assert tme_res.signal_details["source_conflict"] is True
    assert tme_res.tumor_family == "renal"

    # Low purity -> indeterminate.
    low_p = score_psma_folh1_rna_proxy(
        _psma_sample(folh1=90.0), "PRAD", purity={"overall_estimate": 0.12}
    )
    assert low_p.status == "indeterminate"
    assert low_p.purity_context["low_purity_preserved"] is True

    # Therapy row prioritizes PSMA PET, never says PSMA-PET positive or radioligand eligible.
    psma_row = {"symbol": "FOLH1", "agent": "177Lu-PSMA-617", "indication": "PSMA+ mCRPC"}
    ctx = psma_folh1_proxy_therapy_context(
        psma_row, {"rna_biomarker_proxies": {"psma_folh1": supported.to_dict()}}
    )
    assert "PSMA PET" in ctx
    assert "not a PSMA-PET substitute" in ctx
    assert find_prohibited_rna_only_claims(ctx) == []


# ── End-to-End Integration, Reports & Negative Guardrails ──────────────────


def test_collection_report_rendering_evidence_requests_and_guardrails(monkeypatch):
    _mock_ref(monkeypatch, default_value=10.0)
    monkeypatch.setattr(
        "trufflepig.biomarker_proxies._reference_panel",
        lambda cancer_type: (
            {g: 1.0 for g in ("ERBB2", "GRB7", "STARD3", "MIEN1", "PGAP3")},
            (cancer_type,),
            ("mock_external_cohort",),
        ),
    )

    sample = {
        **_hrd_supported_sample(),
        **_pten_pi3k_sample(pten=2.0, pi3k_up=35.0, foxo=2.5),
        **_psma_sample(folh1=140.0, ar=25.0, ne=1.0),
        **{g: 10.0 for g in MSI_MMR_CORE_GENES},
        "ERBB2": 30.0,
        "GRB7": 12.0,
        "STARD3": 9.0,
        "MIEN1": 8.0,
        "PGAP3": 7.0,
    }
    proxies = score_rna_biomarker_proxies(
        sample,
        "PRAD",
        purity={"overall_estimate": 0.60},
        mmr_vote=_mmr_vote(0.92, context_group="CRC"),
    )
    assert set(proxies.keys()) == {"her2", "msi_mmr", "hrd", "pten_pi3k", "psma_folh1"}

    # JSON serializability + hard boundary checks across every proxy.
    serialized = json.dumps(proxies)
    assert serialized
    for key, payload in proxies.items():
        assert payload["clinical_claim"] == "context_only", key
        assert payload["eligibility_established"] is False, key
        if key != "her2":
            assert payload["claim_scope"] == "context_only", key
            assert payload["calibration_version"], key
            assert payload["confirmatory_assay_request"]["summary"], key

    analysis = {
        "cancer_type": "PRAD",
        "sample_mode": "solid",
        "purity": {"overall_estimate": 0.60},
        "rna_biomarker_proxies": proxies,
    }

    # Summary lines & guardrail audit.
    lines = rna_biomarker_proxy_summary_lines(analysis)
    assert len(lines) == 5
    for line in lines:
        assert find_prohibited_rna_only_claims(line) == [], line

    # Individual summary helpers.
    for fn in (
        msi_mmr_proxy_summary_line,
        hrd_proxy_summary_line,
        pten_pi3k_proxy_summary_line,
        psma_folh1_proxy_summary_line,
    ):
        text = fn(analysis)
        assert text
        assert find_prohibited_rna_only_claims(text) == [], text

    # Unified therapy-row context & _expression_independent_evidence_gap wiring.
    for row in (
        {"symbol": "BRCA1", "agent": "olaparib", "indication": "BRCA-mutated mCRPC", "indication_biomarker": "mutation"},
        {"symbol": "PTEN", "agent": "capivasertib + abiraterone + prednisone", "indication": "PTEN-deficient mHSPC", "indication_biomarker": "clinical_target_assay"},
        {"symbol": "FOLH1", "agent": "177Lu-PSMA-617", "indication": "PSMA+ mCRPC", "indication_biomarker": "imaging"},
    ):
        ctx = rna_biomarker_proxy_therapy_context(row, analysis)
        gap = _expression_independent_evidence_gap(row, analysis)
        assert ctx
        assert ctx in gap
        assert find_prohibited_rna_only_claims(gap) == [], gap

    # Confirmatory evidence requests surfaced in structured report content.
    reqs = rna_biomarker_proxy_evidence_requests(analysis)
    req_keys = {r.key for r in reqs}
    assert {"rna_proxy_hrd_confirmation", "rna_proxy_pten_confirmation", "rna_proxy_psma_pet_confirmation"} <= req_keys

    content = build_report_content(
        analysis,
        pd.DataFrame(),
        "PRAD",
        "",
        report_view=build_report_view(analysis),
    )
    summary_md = render_report_summary(content)
    assert "HRD RNA phenotype proxy" in summary_md
    assert "PTEN/PI3K RNA state proxy" in summary_md
    assert "PSMA/FOLH1 RNA context proxy" in summary_md
    assert find_prohibited_rna_only_claims(summary_md) == []

    # None of the mutation/assay/imaging-gated therapies become selected from RNA proxies alone!
    for assessment in content.therapy_assessments:
        if assessment["agent"] in {
            "olaparib",
            "olaparib + abiraterone + prednisone",
            "niraparib + abiraterone + prednisone",
            "capivasertib + abiraterone + prednisone",
            "177Lu-PSMA-617",
            "pembrolizumab",
        }:
            assert assessment["selected"] is False, assessment["agent"]


def test_score_clinical_rna_biomarker_proxies_subset_filter(monkeypatch):
    _mock_ref(monkeypatch, default_value=10.0)
    subset = score_clinical_rna_biomarker_proxies(
        _hrd_supported_sample(),
        "OV",
        purity={"overall_estimate": 0.60},
        include_proxies=("hrd",),
    )
    assert list(subset.keys()) == ["hrd"]
    assert subset["hrd"]["status"] == "supported"
