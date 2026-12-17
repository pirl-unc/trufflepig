"""Tests for machine-readable RNA purity evidence export (pirl-unc/trufflepig#209)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from trufflepig import (
    PURITY_EVIDENCE_SCHEMA,
    PURITY_EVIDENCE_SCHEMA_VERSION,
    __version__,
    build_purity_evidence_estimate,
    build_purity_evidence_record,
    write_purity_evidence_record,
)
from trufflepig.clinical_context import ClinicalContext, SpecimenMetadata
from trufflepig.sample_context import SampleContext


def test_reference_calibrated_purity_evidence_export(tmp_path):
    expr_file = tmp_path / "sample_tpm.tsv"
    expr_file.write_text("gene\ttpm\nTP53\t42.0\n", encoding="utf-8")

    purity_result = {
        "cancer_type": "LUAD",
        "reference_cancer_type": "LUAD",
        "reference_expression_source": "TCGA",
        "overall_estimate": 0.58,
        "overall_lower": 0.49,
        "overall_upper": 0.67,
        "purity_consistency": {"flag": "ok"},
        "components": {
            "signature": {"genes": ["NKX2-1", "SFTPB"], "purity": 0.60, "lower": 0.51, "upper": 0.69, "stability": 0.91},
            "lineage": {"genes": ["NAPSA"], "purity": 0.56, "lower": 0.47, "upper": 0.65, "stability": 0.86, "concordance": 0.9},
            "stromal": {"enrichment": 0.25, "n_genes": 12},
            "immune": {"enrichment": 0.18, "n_genes": 15},
            "estimate_purity": 0.57,
            "estimate_gated_for_lineage": False,
            "estimate_gated_for_reference": False,
            "integration": {"source": "random_effects_logit", "signature_deprioritized": False},
        },
    }
    clin_ctx = ClinicalContext(
        specimen_id="SPEC-LUAD-01",
        specimen=SpecimenMetadata(collected_at="2026-05-01", site="lung_lul"),
    )
    sample_ctx = SampleContext(library_prep="poly_a", preservation="fresh_frozen")

    record = build_purity_evidence_record(
        purity_result,
        specimen_id="SPEC-LUAD-01",
        aliquot_id="ALQ-RNA-01",
        fraction="unsorted_bulk",
        sample_context=sample_ctx,
        clinical_context=clin_ctx,
        source_uri=str(expr_file),
    )

    out_path = Path(write_purity_evidence_record(tmp_path / "purity-evidence.json", record))
    reloaded = json.loads(out_path.read_text(encoding="utf-8"))

    assert reloaded["schema"] == PURITY_EVIDENCE_SCHEMA
    assert reloaded["schema_version"] == PURITY_EVIDENCE_SCHEMA_VERSION
    assert reloaded["specimen_id"] == "SPEC-LUAD-01"
    assert len(reloaded["estimates"]) == 1

    est = reloaded["estimates"][0]
    assert est["assay"] == "rna_bulk"
    assert est["modality"] == "rna"
    assert est["quantity"] == "rna_tumor_content_estimate"
    assert est["units"] == "fraction_of_rna_reference_calibrated"
    assert est["point_estimate"] == pytest.approx(0.58)
    assert est["specimen"]["aliquot_id"] == "ALQ-RNA-01"
    assert est["specimen"]["fraction"] == "unsorted_bulk"
    assert est["specimen"]["collection_timepoint"] == "2026-05-01"
    assert est["specimen"]["anatomic_region"] == "lung_lul"
    assert est["specimen"]["preservation"] == "fresh_frozen"
    assert est["uncertainty"]["status"] == "interval"
    assert est["uncertainty"]["lower"] == pytest.approx(0.49)
    assert est["uncertainty"]["upper"] == pytest.approx(0.67)
    assert est["uncertainty"]["interval_type"] == "random_effects_interval"
    assert est["uncertainty"]["is_calibrated_ci"] is False
    assert est["method"]["name"] == "trufflepig"
    assert est["method"]["version"] == __version__
    assert est["method"]["calibration_reference"] == "TCGA:LUAD"
    assert est["method"]["components"]["signature"]["n_genes"] == 2
    assert est["qc"]["status"] == "pass"
    assert est["source"]["uri"] == str(expr_file)
    assert est["source"]["sha256"] and len(est["source"]["sha256"]) == 64


def test_fallback_uncertain_and_lineage_gated_purity_evidence_export():
    purity_result = {
        "cancer_type": "SARC",
        "reference_cancer_type": "SARC",
        "reference_expression_source": "TCGA",
        "overall_estimate": 0.42,
        "overall_lower": 0.25,
        "overall_upper": 0.61,
        "ci_widening_factor": 1.35,
        "degradation_caveat": {"widened_lower": 0.25, "widened_upper": 0.61},
        "purity_interval_widened_for_fragility": {"hypothesis_spread": 0.28},
        "purity_consistency": {"flag": "decomposition_discordant", "message": "Decomposition disagrees with signature"},
        "components": {
            "signature": {"genes": ["MDM2"], "purity": 0.39, "lower": 0.28, "upper": 0.52, "stability": 0.62},
            "estimate_purity": None,
            "estimate_gated_for_lineage": True,
            "estimate_gated_for_reference": False,
            "integration": {"source": "estimate+decomposition", "signature_deprioritized": True},
        },
    }
    sample_ctx = SampleContext(library_prep="exome_capture", preservation="ffpe")
    est = build_purity_evidence_estimate(
        purity_result,
        specimen_id="SPEC-SARC-02",
        aliquot_id="ALQ-RNA-FFPE",
        sample_context=sample_ctx,
    )
    assert est["uncertainty"]["interval_type"] == "method_spread"
    assert est["uncertainty"]["is_calibrated_ci"] is False
    assert est["method"]["fallback_path"] == "estimate+decomposition"
    assert est["method"]["components"]["ci_widening_factor"] == pytest.approx(1.35)
    assert est["qc"]["status"] == "warn"
    for flag in (
        "estimate_gated_for_lineage",
        "signature_deprioritized",
        "decomposition_discordant",
        "purity_interval_widened_for_fragility",
        "degradation_ci_widened",
        "preservation_ffpe",
        "rna_exome_capture",
    ):
        assert flag in est["qc"]["flags"]


def test_missing_purity_remains_null_and_unavailable():
    est = build_purity_evidence_estimate(
        {
            "cancer_type": "SARC",
            "reference_cancer_type": None,
            "overall_estimate": None,
            "overall_lower": None,
            "overall_upper": None,
            "components": {"estimate_gated_for_lineage": True},
        },
        specimen_id="SPEC-MISS-03",
        aliquot_id="ALQ-RNA-03",
    )
    assert est["point_estimate"] is None
    assert est["uncertainty"]["status"] == "unavailable"
    assert est["uncertainty"]["lower"] is None
    assert est["uncertainty"]["upper"] is None
    assert est["qc"]["status"] == "unavailable"
    assert "estimate_gated_for_lineage" in est["qc"]["flags"]


def test_enriched_and_unsorted_aliquots_stay_separate_under_one_specimen():
    unsorted = build_purity_evidence_estimate(
        {"cancer_type": "PAAD", "reference_cancer_type": "PAAD", "reference_expression_source": "TCGA",
         "overall_estimate": 0.31, "overall_lower": 0.22, "overall_upper": 0.42, "components": {}},
        specimen_id="SPEC-PAAD-05",
        aliquot_id="ALQ-UNSORTED",
        fraction="unsorted_bulk",
    )
    enriched = build_purity_evidence_estimate(
        {"cancer_type": "PAAD", "reference_cancer_type": "PAAD", "reference_expression_source": "TCGA",
         "overall_estimate": 0.81, "overall_lower": 0.74, "overall_upper": 0.88, "components": {}},
        specimen_id="SPEC-PAAD-05",
        aliquot_id="ALQ-EPCAM-SORTED",
        fraction="epcam_flow_sorted_tumor",
    )
    record = build_purity_evidence_record([unsorted, enriched], specimen_id="SPEC-PAAD-05")
    assert len(record["estimates"]) == 2
    by_aliquot = {e["specimen"]["aliquot_id"]: e for e in record["estimates"]}
    assert by_aliquot["ALQ-UNSORTED"]["specimen"]["fraction"] == "unsorted_bulk"
    assert by_aliquot["ALQ-UNSORTED"]["point_estimate"] == pytest.approx(0.31)
    assert by_aliquot["ALQ-EPCAM-SORTED"]["specimen"]["fraction"] == "epcam_flow_sorted_tumor"
    assert by_aliquot["ALQ-EPCAM-SORTED"]["point_estimate"] == pytest.approx(0.81)

    with pytest.raises(ValueError, match="Duplicate estimate_id"):
        build_purity_evidence_record([unsorted, unsorted], specimen_id="SPEC-PAAD-05")
