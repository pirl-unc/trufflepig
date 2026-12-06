# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serialize the authored report, finalized headline and emitted figure manifest.

The report model is built from evidence decisions before rendering. Markdown and
PDF present its sections; JSON retains identities, eligibility and provenance.
No report content is recovered by parsing generated prose.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    from .report_view import Purity, ReportView

SCHEMA_VERSION = 2

# Reader-facing figure manifest: (filename-suffix, title, static caption or None).
# A None caption is authored from the frozen evidence when the manifest is built.
# The interpretation is what the figure *means* for the decision — it replaces
# captioning a figure with its PNG filename. Figures are gated on existence at
# emit time (a belief that never fired never wrote its plot), so a manifest entry's
# ``present`` flag is belief-gated. Ordering mirrors the patient PDF: compact QC,
# final-call composition/purity, selected biological analyses, then recommendations.
#
# Preliminary ranker leaders, alternative decomposition candidates, raw reference
# maps, and redundant technical plots are intentionally absent. Individual PNGs
# and the evidence tables retain them for technical review.
FIGURE_REGISTRY = [
    (
        "priority-targets.png",
        "Targets to prioritize for follow-up",
        "Curated treatment pathways and exploratory RNA targets are shown separately. "
        "Ranking combines evidence, estimated RNA source and healthy-tissue context from external reference panels; "
        "it is not a drug-response score. Mutation-specific therapies still require the exact molecular result.",
    ),
    (
        "priority-target-context.png",
        "Target RNA source and healthy-tissue context",
        "Left: Patient bulk TPM (measured; black dot); Patient tumor-attributed TPM "
        "(estimated by RNA model) is shown only when sufficiently resolved "
        "(teal diamond; line = estimated range). Middle: evidence for the RNA's source. "
        "'Tumor source uncertain' means the expressing cells cannot be reliably identified. "
        "'Non-tumor source plausible' means other cells could explain the signal; tumor expression is not excluded. "
        "Right: Healthy-tissue expression (external reference panel). TPM values use a compressed scale above 1. "
        "These estimates do not establish tumor-cell protein expression or clinical safety.",
    ),
    (
        "actionable-targets.png",
        "Expression of candidate targets",
        "Patient bulk TPM (measured), modeled tumor-cell-equivalent TPM and "
        "Healthy-tissue expression (external reference panel). "
        "Tumor-cell-equivalent values adjust for tumor RNA fraction; source-attribution values "
        "elsewhere describe contributions to bulk RNA. "
        "Expression supports a follow-up hypothesis; it does not establish a target mutation, "
        "clinical target positivity or treatment benefit.",
    ),
    (
        "sample-context.png",
        "Sample quality context",
        "The main quality findings and their effect on interpretation. Library and RNA condition "
        "are inferred from expression; they do not replace laboratory quality measurements. "
        "Detailed diagnostic signals remain in the analysis tables.",
    ),
    (
        "degradation-index.png",
        "RNA degradation check",
        "Each row compares a long/short gene-expression ratio with its reference: "
        "below 1 means less long-transcript RNA; above 1 means more. "
        "A broad downward shift can support degradation. An upward shift can reflect library bias "
        "and does not establish intact RNA. Labels list the long gene first.",
    ),
    (
        "decomposition-composition.png",
        "Estimated RNA composition",
        "Conditional bulk-RNA decomposition weights for Estimated tumor fraction "
        "and fitted external healthy-tissue, immune, and stromal references. "
        "These are not cell counts or per-gene subtraction percentages. "
        "The expected lineage-normal contribution is estimated by the RNA model "
        "from an external reference panel, not a patient-matched normal specimen.",
    ),
    (
        "decomposition-components.png",
        "Tumor microenvironment components",
        "The selected final-call model partitions its non-tumor RNA weight among "
        "external stromal and immune references; each gene can have a different "
        "source attribution. All entries are RNA-model estimates, not measured cell counts.",
    ),
    (
        "purity-methods.png",
        "Purity estimates and uncertainty",
        None,  # The named caption uses the same frozen methods as the figure.
    ),
    (
        "therapy-pathway-state.png",
        "Therapy pathway state",
        "Left: pathway and its inferred state. Middle: whether the measured gene panel normally rises "
        "or falls when that pathway is active. Right: observed RNA relative to the cancer-cohort median (1x). "
        "Genes that rise with activity support activation when high; genes that fall with activity "
        "support activation when low. Values are measured expression, not predictions of treatment response. "
        "Bulk muscle or stromal RNA can contribute to these patterns.",
    ),
    (
        "subtype-signature.png",
        "Subtype RNA context",
        "Cohort-relative expression of the displayed subtype-panel genes provides "
        "biological context. It does not establish a clinical subtype, treatment "
        "history or drug eligibility, and does not change the finalized report call.",
    ),
]


# --------------------------------------------------------------------------- #
# Artifact discovery.
# --------------------------------------------------------------------------- #
def find_prefix(analyze_dir: Path) -> str:
    summaries = sorted(
        path
        for path in analyze_dir.glob("*-summary.md")
        if not path.name.endswith("-cancer-type-signal-summary.md")
    )
    if summaries:
        latest = max(summaries, key=lambda path: path.stat().st_mtime)
        return latest.name.removesuffix("-summary.md")
    analyses = sorted(analyze_dir.glob("*-analysis.md"))
    if analyses:
        latest = max(analyses, key=lambda path: path.stat().st_mtime)
        return latest.name.removesuffix("-analysis.md")
    raise FileNotFoundError(f"No *-summary.md or *-analysis.md found in {analyze_dir}")


def find_figure(analyze_dir: Path, prefix: str, suffix: str) -> Optional[Path]:
    name = f"{prefix}-{suffix}"
    candidates = [
        analyze_dir / name,
        analyze_dir / "figures" / name,
    ]
    candidates.extend(analyze_dir.glob(f"**/{name}"))
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


# --------------------------------------------------------------------------- #
# Document assembly.
# --------------------------------------------------------------------------- #
def build_figure_manifest(
    analyze_dir: Path,
    prefix: str,
    *,
    purity: "Purity",
    purpose: str = "unknown",
) -> List[dict]:
    """The belief-gated reader-figure manifest: every registry figure, each with a
    ``present`` flag (True iff the pipeline actually emitted the plot — which it
    only does when the underlying belief passed threshold) and its resolved path."""
    manifest: List[dict] = []
    unresolved_captions = {
        "decomposition-composition.png": (
            "Selected operational tumor/background model used for attribution; "
            "not a resolved sample-composition measurement."
        ),
        "decomposition-components.png": (
            "Components from the selected operational model; not a resolved "
            "sample-composition measurement."
        ),
    }
    if purity.is_unresolved and purity.unresolved_reason not in {
        "cancer_type_unresolved", "same_lineage_not_identifiable",
    }:
        from .brief import purity_estimator_scenario_text
        from .report_language import purity_source_label

        selected = f"Selected {purity_source_label(purity.selected_source)}"
        if purity.estimate is not None:
            selected += f": {purity.estimate:.0%}"
            if purity.lower is not None and purity.upper is not None:
                selected += f" [{purity.lower:.0%}–{purity.upper:.0%}]"
        selected += " used for downstream decomposition and target attribution."
        scenarios = purity_estimator_scenario_text(purity.scenarios)
        disagreement = "Quantitative tumor fraction is unresolved because the estimators disagree."
        if scenarios:
            disagreement += f" Named estimator scenarios: {scenarios}."
        unresolved_captions = {
            "decomposition-composition.png": (
                f"{selected} {disagreement} Displayed composition is conditional on "
                "the selected model, not a resolved sample-composition measurement."
            ),
            "decomposition-components.png": (
                f"{selected} {disagreement} Displayed component weights are conditional "
                "on the selected model, not a resolved sample-composition measurement."
            ),
        }
    elif purity.unresolved_reason == "cancer_type_unresolved":
        unresolved_captions = dict.fromkeys(
            unresolved_captions,
            "Exploratory subtraction model only. Tumor identity is unresolved; "
            "the modeled fraction may include benign muscle or stroma.",
        )
    elif purity.unresolved_reason == "same_lineage_not_identifiable":
        stress = (
            f" Same-lineage stress-test range {purity.same_lineage_range[0]:.0%}–"
            f"{purity.same_lineage_range[1]:.0%} is an assumption range, "
            "not a confidence interval."
            if purity.same_lineage_range else ""
        )
        unresolved_captions = {
            "decomposition-composition.png": (
                "Selected operating model for target attribution. Tumor and benign "
                "same-lineage cells cannot be cleanly separated from this bulk RNA."
                + stress
            ),
            "decomposition-components.png": (
                "External reference weights from the selected operating model; not "
                "a resolved malignant-versus-benign cell composition."
                + stress
            ),
        }
    number = 0
    for suffix, title, caption in FIGURE_REGISTRY:
        if purity.is_unresolved:
            caption = unresolved_captions.get(suffix, caption)
        if suffix == "purity-methods.png":
            from .report_language import render_report_paragraph

            caption = render_report_paragraph("purity_methods", purity=purity)
        if purity.same_lineage_range and suffix in {
            "priority-targets.png", "priority-target-context.png",
        }:
            caption = (caption or "") + (
                " Target source bands include the same-lineage reallocation stress test; "
                "scenario-dependent targets have provisional source support."
            )
        if purpose == "research" and caption:
            if suffix == "subtype-signature.png":
                caption = (
                    "Research-only sample: cohort-relative expression of the displayed "
                    "subtype-panel genes provides biological context. It does not establish "
                    "a clinical subtype, treatment history, or patient therapy recommendation, "
                    "and does not change the finalized report call."
                )
            else:
                caption = (
                    caption.replace("Patient bulk TPM", "Sample bulk TPM")
                    .replace("Patient tumor-attributed TPM", "Sample tumor-attributed TPM")
                    .replace("patient-matched normal specimen", "matched normal specimen")
                )
        figure = find_figure(analyze_dir, prefix, suffix)
        if purity.unresolved_reason == "cancer_type_unresolved" and suffix in {
            "priority-targets.png", "priority-target-context.png", "actionable-targets.png",
        }:
            figure = None
        present = figure is not None
        if present:
            number += 1
        manifest.append(
            {
                "suffix": suffix,
                "title": f"Figure {number}. {title}" if present else title,
                "number": number if present else None,
                "anchor": f"figure-{number}" if present else None,
                "caption": caption,
                "present": present,
                "path": figure.relative_to(analyze_dir).as_posix() if present else None,
            }
        )
    return manifest


def build_report_document(
    analyze_dir: Path,
    prefix: Optional[str] = None,
    *,
    report_view: "ReportView",
    content,
) -> dict:
    """Assemble the structured report document for one analyze directory.

    ``report_view`` is the authoritative headline. ``content`` is the authored
    report model shared with Markdown; the builder never parses generated prose.
    """
    analyze_dir = Path(analyze_dir)
    if prefix is None:
        prefix = find_prefix(analyze_dir)
    headline = report_view.public_dict()
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "prefix": prefix,
        "sample_id": report_view.sample_id,
        "headline": headline,
        **content.public_dict(),
        "figures": build_figure_manifest(
            analyze_dir,
            prefix,
            purity=report_view.purity,
            purpose=str((getattr(content, "identity", None) or {}).get("purpose") or "unknown"),
        ),
    }
    figures_by_suffix = {f["suffix"]: f for f in document["figures"] if f["present"]}
    for section in document["sections"]:
        for block in section["blocks"]:
            references = [figures_by_suffix[s] for s in block.get("figure_suffixes", []) if s in figures_by_suffix]
            if references:
                block["text"] += " See " + ", ".join(
                    f"[Figure {f['number']}](#{f['anchor']})" for f in references
                ) + "."
    detail = next(section for section in document["sections"] if section["id"] == "evidence")
    detail["blocks"] = [
        {"kind": "figure", **figure} for figure in document["figures"] if figure["present"]
    ] + detail["blocks"]
    return document


def write_report_document(
    analyze_dir: Path,
    prefix: str,
    *,
    report_view: "ReportView",
    content,
) -> Path:
    """Build and write ``<prefix>-report.json`` into *analyze_dir*; return its path."""
    analyze_dir = Path(analyze_dir)
    document = build_report_document(
        analyze_dir,
        prefix,
        report_view=report_view,
        content=content,
    )
    path = analyze_dir / f"{prefix}-report.json"
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False))
    # Resolve references only after plots have been emitted, then render both
    # reader formats from this final document. --no-figures cannot leave dangling links.
    from .report_language import render_report_template

    summary_title = (document.get("identity") or {}).get("title") or document["sample_id"]
    (analyze_dir / f"{prefix}-summary.md").write_text(render_report_template(
        "report", sample_id=summary_title, sections=document["sections"],
    ))
    return path


def load_report_document(analyze_dir: Path, prefix: Optional[str] = None) -> dict:
    """Load the structured ``<prefix>-report.json`` written by the pipeline."""
    analyze_dir = Path(analyze_dir)
    if prefix is None:
        prefix = find_prefix(analyze_dir)
    path = analyze_dir / f"{prefix}-report.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No structured report document found at {path}; rerun analysis to create it"
        )
    return json.loads(path.read_text(errors="replace"))
