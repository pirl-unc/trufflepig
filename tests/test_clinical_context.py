"""Clinical assay results, specimen limitations and the shared report path."""

from dataclasses import is_dataclass, replace
import json
from pathlib import Path

import pandas as pd
import pytest

from trufflepig.clinical_context import (
    ClinicalAssay,
    ClinicalContext,
    ClinicalSource,
    SpecimenMetadata,
    evaluate_msi_mmr,
    load_clinical_context,
    report_identity,
)


def assay(result="MSI-H", **changes):
    values = dict(
        kind="mmr" if result in {"dMMR", "pMMR"} else "msi",
        result=result,
        method="IHC" if result in {"dMMR", "pMMR"} else "PCR",
        specimen_id="specimen-A",
        scope="current",
        validity="validated",
        reportability="reportable",
        reported_at="2026-08-01",
        source=ClinicalSource(title="Synthetic clinical pathology report"),
    )
    return ClinicalAssay(**{**values, **changes})


def context(*assays):
    return ClinicalContext(specimen_id="specimen-A", assays=assays)


@pytest.mark.parametrize(
    "result, expected",
    [
        ("MSI-H", "positive"),
        ("dMMR", "positive"),
        ("MSI-L", "negative"),
        ("MSS", "negative"),
        ("pMMR", "negative"),
        ("indeterminate", "unresolved"),
        ("pending", "unresolved"),
        ("not_tested", "unresolved"),
        ("unknown", "unresolved"),
    ],
)
def test_clinical_assay_results_are_not_presence_checks(result, expected):
    assert evaluate_msi_mmr(context(assay(result))).status == expected


@pytest.mark.parametrize(
    "changes, limitation",
    [
        ({"scope": "historical"}, "historical"),
        ({"specimen_id": "specimen-B"}, "different specimen"),
        ({"specimen_id": ""}, "identity is missing"),
        ({"validity": "failed"}, "validity is failed"),
        ({"validity": "unverified"}, "unverified"),
        ({"reportability": "unreportable"}, "unreportable"),
        ({"method": "RNA_expression"}, "clinical assay method"),
        ({"method": "RNA_reads"}, "clinical assay method"),
        ({"source": ClinicalSource()}, "source is missing"),
        ({"source": ClinicalSource(title="Extraction", review_status="proposed")}, "proposed"),
    ],
)
def test_unusable_positive_assays_retain_their_limits(changes, limitation):
    decision = evaluate_msi_mmr(context(assay(**changes)))
    assert decision.status == "unresolved"
    assert limitation in " ".join(decision.assays[0]["limitations"])


def test_context_without_explicit_specimen_binding_cannot_open_a_gate():
    assert evaluate_msi_mmr(ClinicalContext(assays=(assay(),))).status == "unresolved"


@pytest.mark.parametrize("negative", ["MSS", "pMMR"])
def test_conflicting_current_sources_are_preserved(negative):
    ctx = context(assay(), assay(negative))
    decision = evaluate_msi_mmr(ctx)
    assert decision.status == "conflicting"
    assert len(decision.assays) == 2
    assert load_clinical_context(ctx.public_dict()) == ctx


def test_historical_or_failed_negatives_do_not_override_current_usable_positive():
    for changes in ({"scope": "historical"}, {"validity": "failed"}, {"specimen_id": "other"}):
        decision = evaluate_msi_mmr(context(assay(), assay("MSS", **changes)))
        assert decision.satisfied
        assert decision.assays[1]["limitations"]


def test_mmr_protein_results_are_retained_without_inventing_an_overall_result():
    proteins = {"MLH1": "lost", "PMS2": "lost", "MSH2": "retained", "MSH6": "retained"}
    uncalled = assay("unknown", kind="mmr", method="IHC", protein_results=proteins)
    assert evaluate_msi_mmr(context(uncalled)).status == "unresolved"
    contradictory = replace(uncalled, result="pMMR")
    assert evaluate_msi_mmr(context(contradictory)).status == "conflicting"
    assert evaluate_msi_mmr(context(assay(), replace(contradictory, validity="failed"))).satisfied
    ctx = context(assay("dMMR", protein_results=proteins))
    assert evaluate_msi_mmr(ctx).satisfied
    assert load_clinical_context(ctx.public_dict()).assays[0].protein_results == proteins


def test_mmr_protein_results_are_an_immutable_defensive_snapshot():
    from trufflepig.analyze.models import AnalyzeConfig

    proteins = {"MLH1": "retained", "PMS2": "retained"}
    record = assay("pMMR", protein_results=proteins)
    original_id = record.id
    proteins["MLH1"] = "lost"

    assert is_dataclass(record) and is_dataclass(record.protein_results)
    assert record.protein_results["MLH1"] == "retained"
    with pytest.raises(TypeError):
        record.protein_results["MLH1"] = "lost"

    exported = record.public_dict()
    exported["protein_results"]["MLH1"] = "lost"
    config = AnalyzeConfig(input_path="sample.tsv", clinical_context=context(record))
    assert record.id == original_id
    assert config.clinical_context.assays[0].protein_results["MLH1"] == "retained"
    assert evaluate_msi_mmr(config.clinical_context).status == "negative"


def test_clinical_dataclasses_share_json_safe_public_serialization():
    source = ClinicalSource(title="Pathology")
    record = assay("dMMR", source=source, protein_results={"MLH1": "lost"})
    ctx = context(record)

    assert source.public_dict() == {
        "title": "Pathology",
        "reference": "",
        "excerpt": "",
        "review_status": "supplied",
    }
    serialized = ctx.public_dict()
    assert json.loads(json.dumps(serialized)) == serialized
    serialized["assays"][0]["protein_results"]["MLH1"] = "retained"
    assert record.protein_results["MLH1"] == "lost"


@pytest.mark.parametrize(
    "payload",
    [
        [],
        None,
        "text",
        {"schema_version": 2},
        {"schema_version": True},
        {"assays": {}},
        {"typo": "MSI-H"},
        {"assays": [{"kind": "MSI"}]},
        {"assays": [{"kind": "msi", "result": "possibly MSI-H"}]},
        {"assays": [{"kind": "msi", "reported_at": "2026-99-01"}]},
        {"assays": [{"kind": "msi", "source": {"titel": "typo"}}]},
        {"assays": [{"kind": "msi", "protein_results": {"MLH1": "lost"}}]},
    ],
)
def test_invalid_json_contract_fails_loudly(tmp_path, payload):
    path = tmp_path / "context.json"
    path.write_text(json.dumps(payload))
    with pytest.raises((ValueError, TypeError)):
        load_clinical_context(path)


def test_duplicate_ids_and_impossible_dates_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        context(assay(), assay())
    with pytest.raises(ValueError, match="precedes"):
        assay(collected_at="2026-09-01", reported_at="2026-08-01")


def test_config_captures_context_before_source_file_changes(tmp_path):
    from trufflepig.analyze.models import AnalyzeConfig

    path = tmp_path / "context.json"
    original = context(assay())
    path.write_text(json.dumps(original.public_dict()))
    config = AnalyzeConfig(input_path="sample.tsv", clinical_context=path)
    path.write_text(json.dumps(context(assay("MSS")).public_dict()))
    assert config.public_dict()["clinical_context"] == original.public_dict()


@pytest.mark.parametrize("fields", [
    {"purpose": "patient"}, {"display_label": 42}, {"collected_at": "2026-02-30"},
    {"collected_at": "20260909"}, {"unexpected": "not silently ignored"},
])
def test_specimen_metadata_rejects_invalid_or_unknown_fields(fields):
    with pytest.raises(ValueError):
        load_clinical_context({"specimen": fields})


def test_filename_and_cell_line_label_do_not_establish_specimen_purpose():
    ctx = ClinicalContext(specimen=SpecimenMetadata(cell_line_id="HCC1395"))
    identity = report_identity(ctx, source_path="HCC1395/research/gene_tpm.tsv")
    assert identity["purpose"] == "unknown"
    assert load_clinical_context(ctx.public_dict()) == ctx
    proposed = replace(ctx, specimen=SpecimenMetadata(
        purpose="research", source=ClinicalSource(review_status="proposed"),
    ))
    assert report_identity(proposed)["purpose"] == "unknown"


def test_display_identity_is_independent_of_table_selection_and_source_basename():
    a = report_identity(ClinicalContext(), source_path="source-A/gene_tpm.tsv", sample_selector="column-1")
    b = report_identity(ClinicalContext(), source_path="source-B/gene_tpm.tsv", sample_selector="column-1")
    c = report_identity(ClinicalContext(), source_path="source-A/gene_tpm.tsv", sample_selector="column-2")
    assert len({r["title"] for r in (a, b, c)}) == 3
    ctx = ClinicalContext(specimen_id="specimen-A", specimen=SpecimenMetadata(display_label="Display label"))
    named = report_identity(ctx, source_path="source-A/gene_tpm.tsv", sample_selector="column-2")
    assert named["title"] == "Display label"
    assert named["sample_selector"] == "column-2"
    assert named["specimen_id"] == "specimen-A"


def test_specimen_display_label_does_not_select_rows_from_a_multisample_table(tmp_path, monkeypatch):
    from trufflepig.analyze.models import AnalyzeConfig
    from trufflepig import load_expression as le

    monkeypatch.setattr(le, "find_gene_name_from_ensembl_gene_id", lambda _: "GENE_A")
    source = tmp_path / "expression.csv"
    source.write_text("analysis_id,ensembl_gene,gene_tpm_cognizant_corrector\nS1,ENSG1,5\nS2,ENSG1,99\n")
    config = AnalyzeConfig(
        input_path=str(source), sample_id_col="analysis_id", sample_id_value="S2",
        clinical_context={"specimen_id": "specimen-A", "specimen": {"display_label": "S1"}},
    )
    expression = le.load_expression_data(
        config.input_path, sample_id_col=config.sample_id_col, sample_id_value=config.sample_id_value,
        verbose=False, progress=False,
    )
    assert expression["TPM"].tolist() == [99.0]
    identity = report_identity(config.clinical_context, source_path=config.input_path, sample_selector=config.sample_id_value)
    assert identity["title"] == "S1" and identity["sample_selector"] == "S2"


def colorectal_analysis(ctx=None):
    return {
        "cancer_type": "COAD",
        "cancer_type_source": "user-specified",
        "analysis_constraints": {"cancer_type": "COAD"},
        "sample_mode": "solid",
        "purity": {},
        "clinical_context": (ctx or context()).public_dict(),
    }


def colorectal_pembrolizumab(analysis):
    from trufflepig.reporting import cancer_therapy_panel_for_analysis

    _, subtype, panel = cancer_therapy_panel_for_analysis("COAD", analysis)
    row = next(r for r in panel.to_dict("records") if r["agent"] == "pembrolizumab")
    return row, subtype


@pytest.mark.parametrize(
    "result, expected",
    [
        ("MSI-H", True),
        ("dMMR", True),
        ("MSS", False),
        ("pMMR", False),
        ("pending", False),
        ("unknown", False),
        ("indeterminate", False),
    ],
)
def test_real_colorectal_panel_uses_clinical_assays_without_fake_variants(result, expected):
    from trufflepig.brief import recommend_therapies
    from trufflepig.report_content import assess_therapy
    from trufflepig.therapy_eligibility import evaluate_therapy_eligibility

    analysis = colorectal_analysis(context(assay(result)))
    row, subtype = colorectal_pembrolizumab(analysis)
    decision = evaluate_therapy_eligibility(row, analysis, panel_subtype=subtype)
    assert decision.direct_evidence_supported is expected
    assert not decision.supplied_variant_supported
    assert decision.permits_review is expected
    assert (
        bool(recommend_therapies(pd.DataFrame([row]), pd.DataFrame(), analysis=analysis))
        is expected
    )
    assessment = assess_therapy(row, analysis=analysis, panel_subtype=subtype)
    assert assessment["eligibility"]["permits_review"] is expected
    assert result in " ".join(assessment["rationale"])


def test_positive_assay_does_not_clear_a_supplied_contraindication():
    from trufflepig.therapy_eligibility import evaluate_therapy_eligibility

    analysis = colorectal_analysis(context(assay()))
    analysis["treatment_history"] = [{"therapy": "Keytruda", "status": "contraindicated"}]
    row, subtype = colorectal_pembrolizumab(analysis)
    decision = evaluate_therapy_eligibility(row, analysis, panel_subtype=subtype)
    assert decision.direct_evidence_supported
    assert not decision.permits_review


def test_fake_gene_variant_and_untyped_status_cannot_supply_msi():
    from trufflepig.therapy_eligibility import evaluate_therapy_eligibility

    analysis = colorectal_analysis()
    analysis["analysis_constraints"]["msi_status"] = "MSI-H"
    analysis["variant_records"] = [
        {"gene": "PDCD1", "variant": "MSI-H", "variant_type": "mutation"}
    ]
    row, subtype = colorectal_pembrolizumab(analysis)
    assert not evaluate_therapy_eligibility(row, analysis, panel_subtype=subtype).permits_review


def test_negative_and_conflicting_assays_block_even_with_prior_benefit():
    from trufflepig.therapy_eligibility import evaluate_therapy_eligibility

    for ctx in (context(assay("MSS")), context(assay(), assay("pMMR"))):
        analysis = colorectal_analysis(ctx)
        analysis["treatment_history"] = [{"therapy": "pembrolizumab", "status": "major_benefit"}]
        row, subtype = colorectal_pembrolizumab(analysis)
        decision = evaluate_therapy_eligibility(row, analysis, panel_subtype=subtype)
        assert decision.history_supported and not decision.permits_review


def test_negative_assay_does_not_suppress_unrelated_diagnosis_request():
    from trufflepig.report_content import build_report_content
    from trufflepig.report_view import build_report_view

    analysis = colorectal_analysis(context(assay("MSS")))
    analysis["cancer_type_source"] = "inferred"
    analysis["analysis_constraints"] = {}
    content = build_report_content(
        analysis, pd.DataFrame(), "COAD", "", report_view=build_report_view(analysis)
    )
    assert any(r["key"] == "diagnosis" for r in content.evidence_requests)
    assert not any(r["key"] == "msi_high" for r in content.evidence_requests)


@pytest.mark.parametrize(
    "result, phrase",
    [
        ("MSI-H", "satisfies the biomarker requirement"),
        ("MSS", "does not satisfy an MSI-H/dMMR indication"),
    ],
)
def test_both_detailed_tables_preserve_the_assay_decision(result, phrase):
    from trufflepig.brief import build_actionable
    from trufflepig.main import _build_target_report
    from trufflepig.report_view import build_report_view

    analysis = colorectal_analysis(context(assay(result)))
    analysis["purity"] = {"overall_estimate": 0.5, "overall_lower": 0.3, "overall_upper": 0.7}
    ranges = pd.DataFrame(
        {
            "symbol": pd.Series(dtype=str),
            "category": pd.Series(dtype=str),
            "is_cta": pd.Series(dtype=bool),
            "is_surface": pd.Series(dtype=bool),
            "median_est": pd.Series(dtype=float),
            "observed_tpm": pd.Series(dtype=float),
        }
    )
    for text in (
        build_actionable(analysis, ranges, "COAD", "", report_view=build_report_view(analysis)),
        _build_target_report(ranges, analysis, "COAD", analysis["purity"]),
    ):
        row = next(line for line in text.splitlines() if "| pembrolizumab |" in line)
        assert phrase in row
        assert "eligibility not supplied" not in row


@pytest.mark.parametrize("result", ["MSI-H", "MSS", "pending"])
def test_answering_request_updates_shared_markdown_json_pdf_and_manifest(tmp_path, result):
    from pypdf import PdfReader
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzeRun, AnalyzePaths, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content, render_report_summary
    from trufflepig.report_view import build_report_view

    analysis = colorectal_analysis()
    view = build_report_view(analysis, sample_id="synthetic-clinical-assay")
    initial = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    request = next(r for r in initial.evidence_requests if r["kind"] == "msi_high")
    assert "pembrolizumab" in request["affects"]
    ctx = context(assay(result))
    analysis["clinical_context"] = ctx.public_dict()
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    followup = [r for r in content.evidence_requests if r["kind"] == "msi_high"]
    assert bool(followup) is (result == "pending")
    if followup:
        assert followup[0]["id"] == request["id"]
        assert followup[0]["evidence"][0]["assays"][0]["result"] == result
    candidate = next(a for a in content.therapy_assessments if a["agent"] == "pembrolizumab")
    assert candidate["selected"] is (result == "MSI-H")
    assert candidate["selection"]["status"] == {
        "MSI-H": "reviewable", "MSS": "clinical_blocker", "pending": "eligibility_pending",
    }[result]
    if candidate["selected"]:
        assert any(r["kind"] == "clinical_setting" for r in content.evidence_requests)
    prefix = "synthetic-clinical-assay"
    summary = render_report_summary(content)
    if candidate["selected"]:
        information = summary.split("## What would change the treatment options", 1)[1].split("## ", 1)[0]
        assert "unresectable or metastatic colorectal cancer" in information
        assert "requires validated MSI-H/dMMR" not in information
    elif followup:
        assert "MSI/MMR" in summary and "Msi high" not in summary
    (tmp_path / f"{prefix}-summary.md").write_text(summary)
    run = AnalyzeRun(
        AnalyzeConfig(input_path="synthetic.tsv", clinical_context=ctx),
        InputResolution("synthetic.tsv", None, False, "gene"),
        AnalyzePaths(tmp_path, prefix, prefix),
    )
    write_analysis_output_records(run, view, content=content)
    doc = json.loads((tmp_path / f"{prefix}-report.json").read_text())
    manifest = json.loads((tmp_path / f"{prefix}-manifest.json").read_text())
    assert doc["clinical_context"] == manifest["config"]["clinical_context"] == ctx.public_dict()
    pdf = PdfReader(tmp_path / f"{prefix}-interpretive-report.pdf")
    pdf_text = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
    for phrase in [result, "Synthetic clinical pathology report", "specimen-A", "2026-08-01"]:
        assert phrase in summary and phrase in pdf_text
    if result == "MSS":
        assert "does not satisfy an MSI-H/dMMR indication" in summary
        assert "Known blockers and current treatments" in summary
    if result == "pending":
        assert "Approved options pending clinical confirmation" in summary
    assert "missing usable target RNA" not in summary


def test_rna_triage_changes_request_priority_without_opening_gate(monkeypatch):
    import trufflepig.brief as brief
    from trufflepig.report_content import build_report_content, render_report_summary
    from trufflepig.report_view import build_report_view

    channel = {"details": {"mismatch_repair": {"msi_probability": 0.9}}}
    monkeypatch.setattr(brief, "mismatch_repair_summary_context", lambda analysis: channel)
    analysis = colorectal_analysis()
    view = build_report_view(analysis, sample_id="synthetic-rna-proxy")
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    assert content.evidence_requests[0]["key"] == "msi_high"
    assert content.evidence_requests[0]["priority"] == "high"
    assert not any(
        a["selected"] for a in content.therapy_assessments if a["agent"] == "pembrolizumab"
    )
    analysis["clinical_context"] = context(assay("MSS")).public_dict()
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    assert not any(r["key"] == "msi_high" for r in content.evidence_requests)
    assert "Clinical/RNA discordance" in render_report_summary(content)
    assert not any(
        a["selected"] for a in content.therapy_assessments if a["agent"] == "pembrolizumab"
    )


@pytest.mark.parametrize("result", [None, "MSI-H", "MSS", "pending"])
def test_pole_and_mlh1_rna_preserve_independent_clinical_msi_decision(tmp_path, monkeypatch, result):
    from pypdf import PdfReader
    import trufflepig.brief as brief
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzeRun, AnalyzePaths, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content, render_report_summary
    from trufflepig.report_view import build_report_view
    from trufflepig.variants import VariantRecord, variant_evidence_records

    ctx = context(assay(result)) if result else context()
    analysis = colorectal_analysis(ctx)
    variant = VariantRecord(gene="POLE", variant="p.P286R", variant_type="missense",
                            result_status="positive", source_path="synthetic-clinical-variant.tsv")
    analysis["variant_records"] = [variant.public_dict()]
    assert variant_evidence_records(analysis)[0]["gene"] == "POLE"
    channel = {"details": {"mismatch_repair": {
        "context_group": "CRC", "msi_probability": 0.81,
        "mlh1_expression": {"tpm": 18.0, "cohort_ratio": 1.01},
    }}}
    monkeypatch.setattr(brief, "mismatch_repair_summary_context", lambda analysis: channel)
    view = build_report_view(analysis, sample_id="synthetic-mlh1-observation")
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    candidate = next(a for a in content.therapy_assessments if a["agent"] == "pembrolizumab")
    assert candidate["selected"] is (result == "MSI-H")
    requirement = next(r for r in candidate["eligibility"]["requirements"] if r["kind"] == "msi_high")
    assert requirement["status"] == {None: "missing", "MSI-H": "satisfied", "MSS": "blocked", "pending": "unresolved"}[result]
    assert any(r["key"] == "msi_high" for r in content.evidence_requests) is (result in {None, "pending"})

    prefix = "synthetic-mlh1-observation"
    summary = render_report_summary(content)
    (tmp_path / f"{prefix}-summary.md").write_text(summary)
    run = AnalyzeRun(AnalyzeConfig(input_path="synthetic.tsv", clinical_context=ctx),
                     InputResolution("synthetic.tsv", None, False, "gene"),
                     AnalyzePaths(tmp_path, prefix, prefix))
    write_analysis_output_records(run, view, content=content)
    document = json.loads((tmp_path / f"{prefix}-report.json").read_text())
    paragraph = next(b["text"] for s in document["sections"] for b in s["blocks"]
                     if "Mismatch-repair RNA context:" in b.get("text", ""))
    pdf = PdfReader(tmp_path / f"{prefix}-interpretive-report.pdf")
    pdf_text = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
    for phrase in ["MSI-like probability 0.81", "MLH1 bulk RNA measures 18 TPM (101% of the cohort-typical level)",
                   "does not establish MLH1 protein retention", "clinical MSI/MMR status or immunotherapy eligibility"]:
        assert phrase in summary and phrase in paragraph and phrase in pdf_text
    assert "POLE proofreading mutation" not in paragraph
    assert "mRNA is retained" not in paragraph
    assert document["clinical_context"] == ctx.public_dict()
    if result == "MSS":
        assert "Clinical/RNA discordance" in summary and "Clinical/RNA discordance" in pdf_text


def test_cli_context_round_trip(tmp_path, monkeypatch):
    from trufflepig import cli, main
    from trufflepig.analyze.models import AnalyzeConfig

    ctx = replace(context(assay("dMMR")), specimen=SpecimenMetadata(
        purpose="research", display_label="Explicit CLI identity",
        source=ClinicalSource(title="Synthetic sample manifest"),
    ))
    path = tmp_path / "clinical.json"
    path.write_text(json.dumps(ctx.public_dict()))
    captured = {}

    def capture(**kwargs):
        captured.update(AnalyzeConfig(**kwargs).public_dict())

    monkeypatch.setattr(main, "analyze", capture)
    assert (
        cli.main(
            [
                "run",
                "--sample",
                str(tmp_path / "sample.tsv"),
                "--workspace",
                str(tmp_path / "out"),
                "--clinical-context",
                str(path),
            ]
        )
        == 0
    )
    assert captured["clinical_context"] == ctx.public_dict()


def test_web_upload_normalizes_the_same_context(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from trufflepig.web import WebSettings, create_app

    captured = {}

    def capture(cmd, log_path, status_path):
        captured["cmd"] = cmd

    monkeypatch.setattr("trufflepig.web.runs._spawn", capture)
    settings = WebSettings(runs_root=tmp_path / "runs", uploads_root=tmp_path / "uploads")
    client = TestClient(create_app(settings))
    ctx = replace(context(assay()), specimen=SpecimenMetadata(
        purpose="research", display_label="Reference α", cell_line_id="Synthetic-line",
        source=ClinicalSource(title="Reference-material catalog"),
    ))
    response = client.post(
        "/api/run",
        files={
            "sample": ("sample.tsv", b"gene\tTPM\n", "text/plain"),
            "clinical_context": ("context.json", json.dumps(ctx.public_dict()), "application/json"),
        },
    )
    assert response.status_code == 200, response.text
    cmd = captured["cmd"]
    path = Path(cmd[cmd.index("--clinical-context") + 1])
    assert load_clinical_context(path) == ctx
    assert "Clinical assay results" in client.get("/").text
    # A JSON scalar is data, not permission to load a server-side file.
    response = client.post(
        "/api/run",
        files={
            "sample": ("sample.tsv", b"gene\tTPM\n", "text/plain"),
            "clinical_context": ("context.json", json.dumps(str(path)), "application/json"),
        },
    )
    assert response.status_code == 400


@pytest.mark.parametrize("purpose", ["clinical", "research", "unknown"])
def test_specimen_purpose_changes_framing_without_changing_molecular_facts(tmp_path, purpose):
    from pypdf import PdfReader
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzeRun, AnalyzePaths, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content, render_report_summary
    from trufflepig.report_view import build_report_view

    baseline = colorectal_analysis(context(assay()))
    view = build_report_view(baseline, sample_id="table-column-A")
    before = build_report_content(baseline, pd.DataFrame(), "COAD", "", report_view=view)
    # Literal punctuation and Unicode must survive full title wrapping.
    label = "Léa α | specimen [A] * reference " * 8
    ctx = replace(context(assay()), specimen=SpecimenMetadata(
        display_label=label, purpose=purpose, cell_line_id="Synthetic-line",
        collected_at="2026-07-29", site="supplied site",
        source=ClinicalSource(title="Specimen metadata source"),
    ))
    analysis = {**baseline, "clinical_context": ctx.public_dict(), "report_input": {
        "source_path": "source-A/gene_tpm.tsv", "sample_selector": "table-column-A",
        "selector_column": "sample",
    }}
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    assert content.therapy_assessments == before.therapy_assessments
    assert content.clinical_context["assays"] == before.clinical_context["assays"]
    assert content.identity["sample_selector"] == "table-column-A"
    assert content.identity["purpose"] == purpose
    conclusion = next(s for s in content.sections if s["id"] == "conclusion")
    evidence = next(s for s in content.sections if s["id"] == "evidence")
    assert not any("Specimen metadata source" in b.get("text", "") for b in conclusion["blocks"])
    assert any("Specimen metadata source" in b.get("text", "") for b in evidence["blocks"])
    assert len(content.specimen_blocks) == 2
    assert any(r["kind"] == "clinical_setting" for r in content.evidence_requests) is (purpose != "research")
    assert [r for r in content.evidence_requests if r["kind"] != "clinical_setting"] == [
        r for r in before.evidence_requests if r["kind"] != "clinical_setting"
    ]
    prefix = "specimen-context"
    summary = render_report_summary(content)
    (tmp_path / f"{prefix}-summary.md").write_text(summary)
    run = AnalyzeRun(
        AnalyzeConfig(input_path="source-A/gene_tpm.tsv", sample_id_col="sample",
                      sample_id_value="table-column-A", clinical_context=ctx),
        InputResolution("source-A/gene_tpm.tsv", None, False, "gene"),
        AnalyzePaths(tmp_path, prefix, prefix),
    )
    write_analysis_output_records(run, view, content=content)
    doc = json.loads((tmp_path / f"{prefix}-report.json").read_text())
    manifest = json.loads((tmp_path / f"{prefix}-manifest.json").read_text())
    assert doc["clinical_context"] == manifest["config"]["clinical_context"] == ctx.public_dict()
    assert doc["headline"] == json.loads(json.dumps(view.public_dict()))
    reader = PdfReader(tmp_path / f"{prefix}-interpretive-report.pdf")
    text = " ".join(" ".join(p.extract_text() for p in reader.pages).split())
    assert label.strip() in text
    for required in ["MSI-H", "specimen-A", "2026-07-29", "Specimen metadata source"]:
        assert required in summary and required in text
    for page in reader.pages:
        assert content.identity["document_id"] in page.extract_text()
    framing = {"clinical": "Supplied clinical specimen", "research": "Research-only sample", "unknown": "Specimen purpose is unknown"}[purpose]
    assert framing in summary and framing in text
    if purpose == "research":
        assert "research hypotheses" in summary
        assert "Reconcile the supplied clinical assay reports, current disease setting" not in summary


def test_clinical_provenance_renders_literally(tmp_path):
    from pypdf import PdfReader
    from trufflepig.report_language import render_report_paragraph, report_plain_text
    from trufflepig.report_content import build_report_content, render_report_summary
    from trufflepig.report_document import write_report_document
    from trufflepig.report_pdf import build_interpretive_report_pdf
    from trufflepig.report_view import build_report_view

    source = ClinicalSource(
        title="Lab | amended report", excerpt="Literal A*02:01 / A*24:02; {{source}}"
    )
    ctx = context(assay(source=source, specimen_id="specimen|A"))
    decision = evaluate_msi_mmr(ctx)
    text = render_report_paragraph("clinical_assay_decision", decision=decision.public_dict())
    assert r"specimen\|A" in text
    assert "specimen|A" in report_plain_text(text)
    analysis = colorectal_analysis(ctx)
    view = build_report_view(analysis, sample_id="literal-clinical-source")
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    (tmp_path / "literal-clinical-source-summary.md").write_text(render_report_summary(content))
    write_report_document(tmp_path, "literal-clinical-source", report_view=view, content=content)
    pdf = PdfReader(build_interpretive_report_pdf(tmp_path))
    extracted = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
    assert source.title in extracted and source.excerpt in extracted


@pytest.mark.parametrize(
    "kind, supplied, canonical",
    [
        ("msi", "MSI High", "MSI-H"),
        ("msi", "MSI H", "MSI-H"),
        ("msi", "not tested", "not_tested"),
        ("msi", "stable", "MSS"),
        ("mmr", "d MMR", "dMMR"),
        ("mmr", "deficient", "dMMR"),
        ("mmr", "Mismatch repair proficient", "pMMR"),
    ],
)
def test_result_spacing_and_whole_value_synonyms_are_canonical(kind, supplied, canonical):
    from trufflepig.clinical_context import ClinicalAssay

    assert ClinicalAssay(kind=kind, result=supplied).result == canonical


def test_unreadable_context_files_name_the_problem(tmp_path):
    with pytest.raises(FileNotFoundError, match="Clinical context file not found"):
        load_clinical_context(tmp_path / "missing.json")
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_clinical_context(malformed)


def test_config_with_per_protein_mmr_findings_remains_hashable():
    from trufflepig.analyze.models import AnalyzeConfig

    payload = {
        "specimen_id": "S1",
        "assays": [
            {
                "kind": "mmr",
                "result": "dMMR",
                "method": "IHC",
                "specimen_id": "S1",
                "scope": "current",
                "validity": "validated",
                "reportability": "reportable",
                "source": {"title": "Pathology report"},
                "protein_results": {"MLH1": "lost", "PMS2": "lost"},
            }
        ],
    }
    config = AnalyzeConfig(input_path="sample.tsv", clinical_context=payload)
    assert hash(config) == hash(AnalyzeConfig(input_path="sample.tsv", clinical_context=payload))


def test_protein_conflict_is_decided_by_limitation_code_not_wording():
    from trufflepig.clinical_context import PROTEIN_RESULT_CONFLICT, ClinicalContext

    ctx = ClinicalContext(
        specimen_id="S1",
        assays=(
            {
                "kind": "mmr",
                "result": "pMMR",
                "method": "IHC",
                "specimen_id": "S1",
                "scope": "current",
                "validity": "validated",
                "reportability": "reportable",
                "source": {"title": "Pathology report"},
                "protein_results": {"MLH1": "lost"},
            },
        ),
    )
    decision = evaluate_msi_mmr(ctx)
    assert decision.status == "conflicting"
    assert decision.assays[0]["limitation_codes"] == [PROTEIN_RESULT_CONFLICT]


@pytest.mark.parametrize(
    "mlh1_expression,expected_phrase,forbidden_phrase",
    [
        (
            {"tpm": 18.0, "cohort_ratio": 1.01},
            "MLH1 bulk RNA measures 18 TPM (101% of the cohort-typical level)",
            "POLE proofreading mutation",
        ),
        (
            {"tpm": 4.0, "cohort_ratio": 0.24},
            "MLH1 bulk RNA measures 4 TPM (24% of the cohort-typical level)",
            "promoter silencing",
        ),
        (
            None,
            "RNA expression does not establish clinical MSI/MMR status or immunotherapy eligibility",
            "MLH1 bulk RNA measures",
        ),
    ],
)
def test_mlh1_high_low_and_missing_cases_agree_across_json_disk_markdown_and_pdf(
    tmp_path, monkeypatch, mlh1_expression, expected_phrase, forbidden_phrase
):
    from pypdf import PdfReader
    import trufflepig.brief as brief
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzePaths, AnalyzeRun, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content
    from trufflepig.report_view import build_report_view

    ctx = context()
    analysis = colorectal_analysis(ctx)
    mmr = {"context_group": "CRC", "msi_probability": 0.81}
    if mlh1_expression is not None:
        mmr["mlh1_expression"] = mlh1_expression
    monkeypatch.setattr(
        brief,
        "mismatch_repair_summary_context",
        lambda _analysis: {"details": {"mismatch_repair": mmr}},
    )
    prefix = "mmr-parity"
    view = build_report_view(analysis, sample_id=prefix)
    content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view)
    run = AnalyzeRun(
        AnalyzeConfig(input_path="synthetic.tsv", clinical_context=ctx),
        InputResolution("synthetic.tsv", None, False, "gene"),
        AnalyzePaths(tmp_path, prefix, prefix),
    )
    write_analysis_output_records(run, view, content=content)
    disk_md = (tmp_path / f"{prefix}-summary.md").read_text()
    document = json.loads((tmp_path / f"{prefix}-report.json").read_text())
    paragraph = next(
        b["text"]
        for s in document["sections"]
        for b in s["blocks"]
        if "Mismatch-repair RNA context:" in b.get("text", "")
    )
    pdf = PdfReader(tmp_path / f"{prefix}-interpretive-report.pdf")
    pdf_text = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
    assert expected_phrase in disk_md and expected_phrase in paragraph and expected_phrase in pdf_text
    assert forbidden_phrase not in disk_md and forbidden_phrase not in paragraph and forbidden_phrase not in pdf_text


def test_same_basename_quantifier_dirs_and_multisample_selectors_stay_distinguishable(tmp_path):
    from pypdf import PdfReader
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzePaths, AnalyzeRun, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content
    from trufflepig.report_view import build_report_view

    def emit(subdir, *, source_path, selector="", selector_col="", fallback="kallisto_expression", ctx=None):
        out = tmp_path / subdir
        out.mkdir()
        ctx = ctx or ClinicalContext()
        analysis = {
            **colorectal_analysis(ctx),
            "report_input": {
                "source_path": source_path,
                "sample_selector": selector,
                "selector_column": selector_col,
            },
        }
        view = build_report_view(analysis, sample_id=fallback)
        content = build_report_content(analysis, pd.DataFrame(), "COAD", "", report_view=view, prefix="out")
        run = AnalyzeRun(
            AnalyzeConfig(
                input_path=source_path,
                sample_id_col=selector_col or None,
                sample_id_value=selector or None,
                clinical_context=ctx,
            ),
            InputResolution(source_path, None, False, "gene"),
            AnalyzePaths(out, "out", fallback),
        )
        write_analysis_output_records(run, view, content=content)
        md = (out / "out-summary.md").read_text()
        doc = json.loads((out / "out-report.json").read_text())
        pdf_pages = [p.extract_text() for p in PdfReader(out / "out-interpretive-report.pdf").pages]
        return md, doc, " ".join(" ".join(pdf_pages).split()), pdf_pages

    from trufflepig.report_language import report_plain_text

    # Same generic quantifier directory basename, omitted metadata -> distinguishable honest fallback.
    md_a, doc_a, pdf_a, _ = emit("a", source_path="/runs/alpha/kallisto_expression/abundance.tsv")
    md_b, doc_b, pdf_b, _ = emit("b", source_path="/runs/beta/kallisto_expression/abundance.tsv")
    assert doc_a["identity"]["document_id"] != doc_b["identity"]["document_id"]
    assert doc_a["identity"]["title"] != doc_b["identity"]["title"]
    assert doc_a["identity"]["purpose"] == "unknown"
    assert report_plain_text(md_a.splitlines()[0]) == f"# Summary: {doc_a['identity']['title']}"
    assert report_plain_text(md_b.splitlines()[0]) == f"# Summary: {doc_b['identity']['title']}"
    assert doc_a["identity"]["document_id"] in pdf_a and doc_b["identity"]["document_id"] in pdf_b
    assert "/runs/alpha/kallisto_expression/abundance.tsv" in report_plain_text(md_a)
    assert "/runs/alpha/kallisto_expression/abundance.tsv" in pdf_a

    # Multi-sample table: same source file, different selectors -> distinguishable & selector preserved.
    md_s1, doc_s1, pdf_s1, _ = emit(
        "ms1", source_path="cohort_matrix.tsv", selector="S_001", selector_col="sample_id", fallback="S_001"
    )
    md_s2, doc_s2, pdf_s2, _ = emit(
        "ms2", source_path="cohort_matrix.tsv", selector="S_002", selector_col="sample_id", fallback="S_002"
    )
    assert doc_s1["identity"]["document_id"] != doc_s2["identity"]["document_id"]
    assert "Sample selector: S_001 (column sample_id)" in md_s1.replace(r"\_", "_")
    assert "Sample selector: S_001 (column sample_id)" in pdf_s1
    assert "Sample selector: S_002 (column sample_id)" in pdf_s2


def test_written_summary_and_research_terminology_and_no_cell_line_filename_inference(tmp_path):
    from pypdf import PdfReader
    from trufflepig.analyze.models import AnalyzeConfig, AnalyzePaths, AnalyzeRun, InputResolution
    from trufflepig.analyze.flow import write_analysis_output_records
    from trufflepig.report_content import build_report_content
    from trufflepig.report_view import build_report_view

    # Filename-only resemblance to a cell line must NOT infer research purpose.
    no_ctx = ClinicalContext()
    baseline = {
        **colorectal_analysis(no_ctx),
        "report_input": {"source_path": "/data/HCC1395_kallisto.tsv", "sample_selector": "HCC1395"},
    }
    view_cell_name = build_report_view(baseline, sample_id="HCC1395")
    content_cell_name = build_report_content(baseline, pd.DataFrame(), "COAD", "", report_view=view_cell_name)
    assert content_cell_name.identity["purpose"] == "unknown"

    # Explicit research-only specimen preserves display title in written summary.md and uses sample terminology.
    research_ctx = replace(
        context(assay("MSI-H")),
        specimen=SpecimenMetadata(
            display_label="HCC1395 reference cell line (α-replicate)",
            purpose="research",
            cell_line_id="HCC1395",
            source=ClinicalSource(title="Public reference catalog"),
        ),
    )
    research_analysis = {
        **colorectal_analysis(research_ctx),
        "report_input": {"source_path": "/data/HCC1395_kallisto.tsv", "sample_selector": "HCC1395"},
    }
    prefix = "hcc1395-research"
    view = build_report_view(research_analysis, sample_id="kallisto_expression")
    content = build_report_content(research_analysis, pd.DataFrame(), "COAD", "", report_view=view, prefix=prefix)
    run = AnalyzeRun(
        AnalyzeConfig(input_path="/data/HCC1395_kallisto.tsv", clinical_context=research_ctx),
        InputResolution("/data/HCC1395_kallisto.tsv", None, False, "gene"),
        AnalyzePaths(tmp_path, prefix, "kallisto_expression"),
    )
    write_analysis_output_records(run, view, content=content)
    disk_md = (tmp_path / f"{prefix}-summary.md").read_text()
    doc = json.loads((tmp_path / f"{prefix}-report.json").read_text())
    pdf = PdfReader(tmp_path / f"{prefix}-interpretive-report.pdf")
    pdf_text = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())

    # Written Markdown must preserve the explicit display label (not revert to kallisto_expression).
    assert "HCC1395 reference cell line" in disk_md.splitlines()[0]
    assert "kallisto_expression" not in disk_md.splitlines()[0]
    # Research-only framing and sample terminology across Markdown, JSON figure captions, and PDF.
    assert "Research-only sample" in disk_md and "Research-only sample" in pdf_text
    assert "Sample bulk TPM (measured)" in disk_md and "Sample bulk TPM (measured)" in pdf_text
    assert "Sample tumor-attributed TPM" in disk_md and "Sample tumor-attributed TPM" in pdf_text
    assert "do not request personal treatment-fitness information" in disk_md
    assert "Research hypothesis" in disk_md
    assert "Patient bulk TPM" not in disk_md and "Patient bulk TPM" not in pdf_text
    assert "Patient tumor-attributed TPM" not in disk_md and "Patient tumor-attributed TPM" not in pdf_text
    for fig in doc["figures"]:
        assert "Patient bulk TPM" not in (fig["caption"] or "")
        assert "Patient tumor-attributed TPM" not in (fig["caption"] or "")
        assert "patient-matched normal" not in (fig["caption"] or "")
    for page in pdf.pages:
        page_text = page.extract_text()
        assert doc["identity"]["document_id"] in page_text
        assert "Research only" in page_text
