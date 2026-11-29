"""Subtype figure branches describe RNA without inventing clinical states."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import trufflepig.plot_subtype_signature as plotting


@pytest.mark.parametrize("code", ["PRAD", "BRCA", "LUAD"])
@pytest.mark.parametrize("a,b", [(30.0, 1.0), (1.0, 30.0), (1.0, 1.0), (30.0, 30.0)])
def test_subtype_figure_keeps_rna_context_and_separates_tpm_labels(
    monkeypatch, tmp_path, code, a, b
):
    contrast = plotting.SUBTYPE_CONTRASTS[code][0]
    signatures = {
        contrast["axis_a"]: {"up": [{"symbol": "AR"}]},
        contrast["axis_b"]: {"up": [{"symbol": "ASCL1"}]},
    }
    monkeypatch.setattr(plotting, "load_therapy_signatures", lambda: {})
    monkeypatch.setattr(plotting, "_sigs_for_cancer", lambda *args: signatures)
    monkeypatch.setattr(
        plotting,
        "pan_cancer_expression",
        lambda **kwargs: pd.DataFrame({"Symbol": ["AR", "ASCL1"], f"{code}_TPM": [10.0, 10.0]}),
    )
    frame = pd.DataFrame({"gene_symbol": ["AR", "ASCL1"], "TPM": [a, b]})
    output = tmp_path / "subtype.png"
    figure = plotting.plot_subtype_signature(frame, code, save_to_filename=output, save_dpi=100)
    try:
        caption = " ".join(text.get_text() for text in figure.texts)
        assert "RNA" in caption
        for claim in [
            "NEPC — AR collapsed",
            "post-ADT) without NE emergence — CRPC",
            "Triple-negative pattern — checkpoint",
            "TKI resistance; checkpoint",
        ]:
            assert claim not in caption
        assert output.stat().st_size > 0
        for axis, value in zip(figure.axes, (a, b)):
            assert any(f"{value:.1f} TPM" == t.get_text() for t in axis.texts)
            for t in axis.texts:
                assert t.get_ha() == "right"
                assert 0 < t.get_position()[0] < 1
    finally:
        plt.close(figure)


def _mock_subtype_inputs(monkeypatch, code):
    contrast = plotting.SUBTYPE_CONTRASTS[code][0]
    signatures = {
        contrast["axis_a"]: {"up": [{"symbol": "GENE_A"}]},
        contrast["axis_b"]: {"up": [{"symbol": "GENE_B"}]},
    }
    monkeypatch.setattr(plotting, "load_therapy_signatures", lambda: {})
    monkeypatch.setattr(plotting, "_sigs_for_cancer", lambda *args: signatures)
    monkeypatch.setattr(
        plotting,
        "pan_cancer_expression",
        lambda **kwargs: pd.DataFrame(
            {"Symbol": ["GENE_A", "GENE_B"], f"{code}_TPM": [10.0, 10.0]}
        ),
    )


@pytest.mark.parametrize("code", ["PRAD", "BRCA", "LUAD"])
@pytest.mark.parametrize("a,b", [(10.0, 10.0), (11.0, 9.0), (30.0, 10.0)])
def test_subtype_figure_ambiguous_and_mixed_patterns_retain_uncertainty(
    monkeypatch, tmp_path, code, a, b
):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    _mock_subtype_inputs(monkeypatch, code)
    frame = pd.DataFrame({"gene_symbol": ["GENE_A", "GENE_B"], "TPM": [a, b]})
    output = tmp_path / f"subtype-{code}-{a}-{b}.png"
    figure = plotting.plot_subtype_signature(frame, code, save_to_filename=output, save_dpi=100)
    try:
        caption = " ".join(" ".join(t.get_text() for t in figure.texts).split())
        assert "near the cohort reference" in caption
        assert "Both RNA programs are lower" not in caption
        assert "NEPC" not in caption
        assert "post-ADT" not in caption
        assert "CRPC" not in caption
        assert output.stat().st_size > 0
        # Visually verify the wrapped caption stays below the axes x-label without overlap.
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        caption_artist = figure.texts[-1]
        caption_box = caption_artist.get_window_extent(renderer)
        for ax in figure.axes:
            xlabel_box = ax.xaxis.label.get_window_extent(renderer)
            assert caption_box.y1 <= xlabel_box.y0 + 1.0
    finally:
        plt.close(figure)


def test_subtype_figure_labels_supplied_clinical_context_and_research_purpose(monkeypatch, tmp_path):
    _mock_subtype_inputs(monkeypatch, "PRAD")
    frame = pd.DataFrame({"gene_symbol": ["GENE_A", "GENE_B"], "TPM": [1.0, 30.0]})

    fig_supplied = plotting.plot_subtype_signature(
        frame,
        "PRAD",
        supplied_diagnosis="PRAD",
        treatment_history=[{"therapy": "enzalutamide", "status": "progressed"}],
        save_to_filename=tmp_path / "supplied.png",
        save_dpi=100,
    )
    try:
        caption = " ".join(" ".join(t.get_text() for t in fig_supplied.texts).split())
        assert "Supplied clinical context:" in caption
        assert "diagnosis PRAD" in caption
        assert "does not override the finalized report call" in caption
        assert "treatment history recorded separately from RNA" in caption
    finally:
        plt.close(fig_supplied)

    fig_research = plotting.plot_subtype_signature(
        frame,
        "PRAD",
        clinical_context={
            "specimen": {
                "purpose": "research",
                "source": {"title": "Cell line catalog", "review_status": "supplied"},
            }
        },
        save_to_filename=tmp_path / "research.png",
        save_dpi=100,
    )
    try:
        caption = " ".join(" ".join(t.get_text() for t in fig_research.texts).split())
        assert "Research-only sample" in caption
        assert "not establish a clinical diagnosis" in caption
        assert "patient therapy recommendation" in caption
    finally:
        plt.close(fig_research)

    # Unreviewed ("proposed") research purpose must not be silently applied.
    fig_proposed = plotting.plot_subtype_signature(
        frame,
        "PRAD",
        clinical_context={
            "specimen": {
                "purpose": "research",
                "source": {"title": "Draft", "review_status": "proposed"},
            }
        },
    )
    try:
        caption = " ".join(" ".join(t.get_text() for t in fig_proposed.texts).split())
        assert "Research-only sample" not in caption
    finally:
        plt.close(fig_proposed)
