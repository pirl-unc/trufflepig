# Changelog

This file records user-facing CLI and library changes that are not
inferable from a diff. Internal refactors and bug-fixes go in commit
messages, not here.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/).
Shipped entries are grouped under their release version; work not yet assigned
to a release remains grouped under its merging PR.

## 1.33.1 — 2026-11-30 — modularize cancer_type_evidence and main monoliths

- Decomposed `trufflepig/cancer_type_evidence.py` (11,132 → 389 lines) into
  12 acyclic, domain-cohesive submodules under `trufflepig/_evidence/`
  (`_constants`, `_ontology`, `_models`, `_context_conflicts`, `_channels`,
  `_contrast`, `_reference_panels`, `_panels_and_rare`, `_reference_features`,
  `_learned_classifier`, `_learned_consensus`, `_selection`, plus `_facade`),
  preserving 100% of exported symbols, `@lru_cache` objects, and monkeypatch
  seams on `trufflepig.cancer_type_evidence`.
- Decomposed `trufflepig/main.py` (11,474 → 344 lines) into 11 acyclic,
  domain-cohesive submodules under `trufflepig/_analysis/` (`_constants`,
  `_registry_cli`, `_io_and_qc`, `_display`, `_decomposition_purity`,
  `_scope_context`, `_report_differential`, `_report_evidence`,
  `_report_text`, `_report_targets`, `_pipeline`, plus `_facade`), preserving
  100% of exported symbols, `@lru_cache` objects, `--no-figures` patching, and
  monkeypatch seams on `trufflepig.main`.

## 1.33.0 — 2026-11-30 — calibrated RNA-only clinical biomarker proxies & CI shard hardening

- Added `trufflepig/rna_biomarker_proxies.py` implementing four calibrated,
  explicitly `claim_scope="context_only"` (`eligibility_established=False`)
  single-sample RNA biomarker proxies with per-tumor-family and purity
  calibration, missing-gene and low-purity preservation, higher-authority
  clinical assay reconciliation, and structured confirmatory assay requests:
  - **MSI/MMR confirmatory-test triage** (`#148`): calibrates the existing
    3-member MMR expression ensemble by tumor family (`colorectal`,
    `gastric_upper_gi`, `endometrial_gyne`, `other_solid`) and purity,
    preserves supplied validated MSI/MMR results as higher-authority evidence
    with explicit clinical/RNA discordance detection, and distinguishes RNA
    triage from validated eligibility in therapy rows and reports.
  - **HRD-like transcriptional phenotype** (`#149`): estimates an HRD-like
    phenotype combining core HRR suppression and proliferation-guarded
    replication-stress/MMEJ compensation to prioritize tumor DNA HRR,
    genomic-scar/LOH, and matched germline testing.
  - **PTEN/PI3K functional-state proxy** (`#150`): combines bulk `PTEN`,
    reliable modeled tumor attribution, cohort percentile, and downstream
    PI3K/AKT/FOXO transcriptional activity with `supported` / `not_supported` /
    `discordant` / `indeterminate` states requiring clinical PTEN IHC and DNA
    confirmation.
  - **PSMA/FOLH1 expression-context proxy** (`#151`): combines bulk `FOLH1`,
    reliable modeled tumor attribution, prostate/selected-cancer reference
    context, AR/neuroendocrine lineage state, and normal-tissue reference
    liabilities (salivary gland, kidney, GI) to prioritize PSMA PET imaging
    without substituting for it.
- Documented per-family calibration, held-out/synthetic validation methodology,
  and clinical guardrails in `docs/rna-biomarker-proxies.md`.
- Hardened CI timeout behavior in `.github/workflows/tests.yml` and
  `pyproject.toml` with `faulthandler_timeout = 180`, per-step
  `timeout-minutes` bounds (`15m` evidence/sarcoma shards, `25m` unit shards),
  and a `35m` job ceiling.

## 1.31.1 — 2026-11-27 — repository docs, notes, and scripts cleanup

- Removed the unreferenced `uv.lock` file.
- Moved internal planning/redesign notes and the calibration baseline snapshot
  from `docs/` into `notes/` (`notes/rnaseq-cancer-call-redesign.md`,
  `notes/report-belief-consistency-and-friendliness-plan.md`,
  `notes/calibration-baseline.json`) and updated documentation/test references.
- Organized 30 standalone experiment/diagnostic/AB scripts under
  `scripts/experiments/`, keeping operational report, calibration, and data
  utilities in `scripts/`.

## 1.31.0 — 2026-11-26 — pirlygenes 6.4.0 & OncoRef 1.52+ CTA policy adoption

- The runtime reference stack now requires `pirlygenes>=6.4.0,<7` and
  `oncoref>=1.52.0,<2`, adopting OncoRef's active `target_selection` CTA
  catalog, 4-way CTA sex partition (`CTA-M`, `CTA-F`, `CTA-MF`, `CTA-P`),
  and active manifest provenance.
- CLI workspace manifests (`meta.json`) now record active CTA policy
  provenance (`cta_policy`) alongside `pirlygenes_version`.
- `trufflepig.reference.raw_hpa_cell_type_expression()` and
  `hpa_cell_type_expression()` fall back cleanly to OncoRef's pinned HPA v23
  `nTPM` single-cell table when `oncoref.hpa_cell_type_expression()` raises
  `KeyError('nTPM')` against HPA v25.1 `nCPM`.

## 1.30.4 — 2026-10-25 — report expression provenance

- The interpretive Markdown and PDF now define measured patient bulk RNA,
  model-estimated tumor attribution and context, and external cancer and
  healthy-tissue references before the first expression table.
- Expression tables, figure captions, and plot legends now identify the
  origin of their values. The lineage-normal component is explicitly an
  external reference fitted by the RNA model, not a patient-matched specimen.
- Per-gene tumor-attributed RNA shares are named separately from the
  sample-wide estimated tumor fraction.
- Expanded figure legends are placed below expression plots so they do not
  cover target rows.

## 1.30.3 — 2026-10-24 — osteosarcoma same-lineage source stress test

- Osteosarcoma reports with broad sarcoma purity calibration and a large
  bone/mesenchymal reference fit now show the operating purity separately from
  a same-lineage reallocation range. The range is an assumption stress test,
  not a confidence interval or a patient-matched normal sample.
- Target source bands and curated target RNA ranks now show whether material
  tumor signal persists or changes across those allocations. Scenario-dependent
  target attribution remains provisional while clinical eligibility retains
  its separate requirements.

## 1.30.2 — 2026-10-23 — purity scenario context and pandas 3 input loading

- When purity estimators disagree, the conclusion and composition captions now
  name the selected operational estimator, its downstream use, and each
  competing estimate with its own interval. The report keeps the quantitative
  tumor fraction unresolved instead of combining those intervals.
- Fine osteosarcoma reports now identify broad sarcoma lineage-calibration
  genes as a parent reference panel, without presenting them as an
  osteosarcoma-specific purity panel.
- Expression tables with missing Ensembl IDs load under pandas 3.1 instead of
  failing during gene-ID consolidation.

## 1.26.2 — 2026-09-05 — external-reference and trial-eligibility clarity

- Decomposition labels now call site-shaped normal-tissue matches external
  reference contexts instead of host contexts, and the interpretive PDF carries
  the explicit reminder that this RNA match does not establish biopsy or
  metastatic site. Unresolved comparison fits use the same plain external
  reference wording instead of a host-background label.
- Prostate ifinatamab deruxtecan rows no longer imply that B7-H3 expression or a
  companion assay is a trial eligibility requirement; disease state, treatment
  history, cohort status, and recruiting-site availability still require
  clinical confirmation.
- Interpretive therapy tables consistently label their mixed gene and drug
  column `Target / agent`, including agent-only recommendations.

## 1.26.1 — 2026-09-04 — report-language and therapy-shortlist corrections

- Patient-facing cancer-type narratives now describe preliminary bulk patterns,
  RNA background models, and inferred background context in plain, explicitly
  model-estimated language without presenting a discarded subtype or an inferred
  biopsy/metastatic site as a result.
- Target-dependent trial rows with no estimated tumor support no longer bypass
  the concise therapy shortlist because of hyphenated or co-expression wording.
- Current-status report overrides identify the planned BPX-601 study as not yet
  recruiting and the osteosarcoma trastuzumab deruxtecan study as suspended at
  last curation; both continue to require live registry and site verification.
- Interpretive PDF therapy tables label mixed gene/agent entries as
  `Target / agent` rather than implying that an agent-only proposal is a target.

## 1.26.0 — 2026-09-04 — patient-facing RNA interpretation and decision provenance

### Cancer identity and composition

- Decomposition now emits a typed cancer-type decision at the entity-evidence
  stage, distinguishes majority-supported from decomposition-only selections,
  and marks decisions that cannot select the report diagnosis as blocked.
- Same-lineage tumor and background programs can leave purity quantitatively
  unresolved instead of manufacturing a precise estimate; model-estimated
  composition labels are written in plain language and identify external
  reference panels explicitly.
- Preliminary whole-bulk RNA similarities remain audit evidence but no longer
  appear as patient-facing diagnosis plots or competing report labels.

### Targets and therapy follow-up

- RNA-only biomarker proxies now nominate confirmatory follow-up for MSI/MMR,
  HER2, FGFR3, BRAF/RAS, PTEN, PSMA, homologous-recombination repair, and related
  eligibility questions while stating that bulk RNA does not establish the
  required clinical biomarker.
- Cancer-testis-antigen prioritization uses model-estimated tumor RNA with an
  uncertainty interval and preserves expression-family ambiguity rather than
  overstating exact paralog attribution.
- Therapy shortlists retain diagnosis and molecular-eligibility gates, so a
  pathway pattern or negative/inconclusive alteration result cannot independently
  select a drug.

### Report safety and presentation

- Patient-facing PDFs focus on quality control, the final analysis, prioritized
  targets, and actionable follow-up; preliminary decomposition guesses remain in
  the machine-readable audit trail.
- Final report refreshes clear stale cancer-call rescue metadata, and generated
  Markdown/PDF labels consistently describe estimates as model-derived rather
  than measurements from a matched patient normal.
- The runtime reference stack now requires `pirlygenes>=6.0.2,<7` and
  `oncoref>=1.8.193,<2`.

## 1.25.0 — 2026-08-26 — typed variant provenance (issues #140 and #141)

- `VariantRecord` now distinguishes assembly-neutral symbolic calls from
  coordinate-bearing calls and retains source format, caller version, genome
  build, Ensembl release, and validated 1-based intervals.
- Generic CSV/TSV/Excel/JSON tables can preserve ordinary coordinate and build
  columns. Coordinate records require one consistent GRCh37 or GRCh38 build;
  callers can validate an expected build without changing assembly-neutral
  symbolic calls.
- VCF and MAF inputs now fail closed instead of passing through the generic
  table reader. Dedicated standards-aware adapters and opt-in liftover remain
  tracked in issues #140 and #141.

## 1.24.0 — 2026-08-21 — residual identity and spindle-sarcoma therapy safety

### Cancer identity and decomposition

- Cancer-type evidence now evaluates tumor-residual identity across the complete
  candidate/template decomposition beam and requires agreement after the final
  report-scope refit before changing the headline diagnosis.
- Broad signatures use fixed-universe within-sample percentiles; marker programs
  use log1p clean TPM plus cohort percentiles; and decomposition, purity, and
  background arithmetic use linear clean TPM. Housekeeping normalization is no
  longer part of a default decision path.
- Metastatic host tissue, sibling references, aggregate parents, and molecular
  status children are kept distinct from the active tumor entity throughout
  evidence fusion, purity reconciliation, attribution, and reporting.

### Spindle-sarcoma treatment guidance

- Infantile fibrosarcoma, congenital mesoblastic nephroma, and NTRK-rearranged
  spindle-cell neoplasms retain distinct diagnostic contexts and require a
  verified compatible variant before molecular therapy is shortlisted.
- Dedicated report-scope panels cover ALK-positive IMT, COL1A1–PDGFB-positive
  DFSP, and malignant PEComa while preventing sibling sarcoma therapies from
  leaking into an unrelated subtype.
- Structured variant parsing now preserves fusion pairs and fails closed for
  negative, inconclusive, pending, failed-filter, and low-quality assay results
  without confusing pathogenicity metadata with assay outcome status.
- `--variants` and `VariantRecord` are the canonical input API for exact and
  symbolic somatic variants. Legacy alteration names remain compatibility-only;
  sample-level genomic states such as MSI-H are kept outside the variant model.

## 1.23.0 — 2026-07-21 — ancestry-aware sibling entity reasoning

### Cancer-type reasoning

- Curated sibling contrasts now resolve their participants through the cancer
  registry, allowing stable parent panels to adjudicate specific child calls
  without replacing an agreeing child with its parent.
- Consensus vetoes, marker-coherence checks, and deterministic tie-breaking now
  operate on the active descendant context, so parent-level evidence cannot
  bypass a coherent subtype or explicit broad/coarse agreement.
- Reports keep diagnosis, analysis-reference, and expression-reference roles
  explicit. Ancestor references are labeled as context only, and a sibling
  subtype is excluded rather than mixed into the active report branch.

### Reference compatibility

- Lineage panels use trufflepig's bounded artifact reference accessor instead
  of materializing pirlygenes' full expression-summary union.
- Reference integration follows the installed oncoref/pirlygenes artifact
  layout while preserving exact-reference preference, parent fallback, and
  per-normalization provenance.

## 1.22.0 — 2026-07-20 — staged cancer-type evidence graph

### Entity uncertainty and parent abstention

- Same-lineage entity arbitration now compares learned full-profile,
  pan-cancer signature, whole-profile centroid, curated positive/negative
  marker, exact-reference, and composition-reference evidence as independent
  groups. A lower-confidence learned leaf can only replace the active call
  when it wins with at least two non-learned groups; one strong model cannot
  select a leaf by itself.
- When credible evidence is split between descendant branches, the call can
  abstain to their deepest reportable registry parent (for example `CRC` for a
  COAD-versus-READ conflict). The parent decision and every axis vote are
  retained in `staged_evidence_graph` and the signal-matrix audit output.
- Learned molecular/risk labels support their reportable parent entity rather
  than being emitted as RNA-established status claims (for example an
  `LAML_ELN*` vote may support `LAML`, never the ELN risk group itself).

### New surface

- `cancer_type_evidence` now includes a `staged_evidence_graph` with a
  registry-derived lineage path plus a family -> coarse_type -> exact_subtype
  selection order. Molecular/status labels such as MSI/MSS, POLE, HPV, PAM50,
  mutation-defined cohorts, cytogenetic/risk groups, and observed fusion drivers
  are exposed as orthogonal axes rather than forced into the lineage tree.
- Evidence rows now expose separate channels for bulk RNA, composition
  reference, exact/deconvolved expression references, marker programs,
  rare/fusion anchors, purity/background attribution, deconvolution context,
  and therapy-context compatibility.
- Contrast-discriminator evidence now records an explicit
  `contrast_discriminator_active_ambiguity` block so reports and audits can
  distinguish local top-code ambiguity resolution from coarse/secondary-context
  marker evidence that should be recorded but not select the report label.

## Unreleased — hierarchical compartment→leaf cancer-type call (PR #86)

### Behavior change

- The cancer-type ranker now runs a **hierarchical** call. A stage-1
  *compartment* classifier (`cancer_type_centroid.compartment_call`)
  decides the histogenesis compartment (Epithelial / Sarcoma /
  Hematolymphoid / Melanoma / Neuroendocrine / CNS / Germ cell /
  Embryonal) by whole-profile correlation against the **full
  subtype-aware cohort reference** (~118 representative-cohort medoids
  incl. BRCA_Basal / SARC_* subtypes / rare types — **never** the 33
  subtype-averaged TCGA bulk centroids, which mis-place subtype-shifted
  tumors like basal breast), aggregated per compartment by a robust
  top-3-mean (so one promiscuous rare cohort can't carry a group).
- When that compartment call is **confident** (top-3-mean rho margin
  ≥ 0.025), `rank_cancer_type_candidates` restricts the leaves considered
  at stage 2 to that compartment: a stable two-tier re-rank floats
  in-compartment leaves above out-of-compartment ones. Below the margin
  it abstains and defers to the marker ranker — on the local set every
  *confident* compartment call is correct, so the gate never demotes a
  correct leaf. **Sarcoma stays broad** — no single sarcoma leaf is ever
  promoted. Stage-2 leaf ranking remains the existing geomean support
  score, now on the reduced candidate set.
- A **hallmark-gene veto** drops candidates whose defining type-specific
  markers are near-absent (e.g. a Melanoma/SKCM candidate with
  MLANA/PMEL/TYR ≈ 0 on a carcinoma), gated to cross-compartment
  candidates so a subtype variant is never dropped against its broad
  type's hallmarks. Never empties the candidate set.

### New surface

- `cancer_type_centroid.compartment_call`, `in_compartment`,
  `restrict_rows_to_compartment`, `hallmark_fit`, `hallmark_veto` — the
  stage-1 + veto API. The centroid reference is now the full subtype-aware
  representative-cohort set (pirlygenes `cohort_expression_views`).
- Candidate rows gain `compartment_in_set` and `hallmark_fit`; the top row
  gains `centroid_coarse_lineage`, `centroid_lineage_margin`,
  `centroid_lineage_confident`, `centroid_compartment_restricted`, and
  `hallmark_vetoed`. The cancer-candidates TSV surfaces
  `compartment_in_set`, `centroid_coarse_lineage`, and
  `centroid_compartment_restricted`.
- Architecture, the hcc1395 reference-bias case study, and the stage-2
  bake-off recorded in `docs/cancer-type-hierarchical-classifier.md`.

## Unreleased — lineage panels wiring (PR #44)

### New surface

- **`trufflepig.lineage_panels.LINEAGE_PANELS`** is wired into the
  cancer-type evidence consolidator as a new selector
  (`_add_lineage_panel_features`). The panel set covers 15 cohorts
  (BRCA_BASAL, BRCA_LUMINAL, ESCA_SQUAMOUS, BLCA_LUMINAL,
  BLCA_BASAL, HNSC, LIHC, PAAD, CHOL, UCEC, MESO, ACC, THYM,
  PCPG, LUAD) with HGNC-symbol-curated `obligate` + `high_markers` +
  `low_markers` triples. Internal lookups go through Ensembl
  gene_ids; symbol → ID resolution flows through
  `trufflepig.common.panel_symbols_to_gene_ids` (the single
  Ensembl-lookup path).
- **`LineagePanel.program_note`** (new field) carries a one-line
  transcriptional-program note per panel — surfaced in the report
  as the **`Subtype:`** follow-on line. Single source of truth:
  add or edit notes on the panel itself, not in `brief.py`.
- **`analysis["lineage_panel_evidence"]`** now appears on the
  analysis dict when the panel selector ran. Carries
  `top_panel`, `top_score`, `top_rationale`,
  `top_panel_program_note`, `margin_over_second`, and a
  `promotion` block describing whether the panel actually promoted
  a report label or was held back. Lands in
  `*-analysis-parameters.json`.
- **Two new evidence lines in `*-brief.md` / `*-summary.md`**:
  - **`Lineage panel:`** — the raw evidence reading (panel name,
    score, rationale, "supports the X call" / "noted, did not
    change the call (REASON)").
  - **`Subtype:`** — the panel's `program_note` (basal-like
    breast program, hepatocyte program, etc.).

### Calibration metric rename (back-compat aliases shipped)

- **`broad_*` → `first_pass_*`**, **`consolidated_*` → `final_call_*`**
  across the calibration script's JSON / TSV output and the
  bundled `docs/calibration-baseline.json`. The names now narrate
  the pipeline: `first_pass` = the RNA classifier's initial guess,
  `final_call` = the call after the evidence-weighting selectors
  have weighed in. Affected keys (writer + baseline both):
  `broad_top_code` → `first_pass_code`,
  `broad_top_support` → `first_pass_support`,
  `broad_top1_accuracy` → `first_pass_top1_accuracy`,
  `broad_top3_accuracy` → `first_pass_top3_accuracy`,
  `consolidated_cancer_type` → `final_call_cancer_type`,
  `consolidated_top1_accuracy` → `final_call_top1_accuracy`,
  `delta_consolidated_vs_broad_top1` →
  `delta_final_call_vs_first_pass_top1`,
  `broad_correct_consolidated_wrong` →
  `first_pass_right_final_call_wrong`,
  `broad_only_code_match_rate` → `first_pass_only_code_match_rate`,
  `n_lifted_by_consolidation` → `n_lifted_by_final_call`,
  and the per-sample matching variants.
  *Migration:* the old keys are still emitted for one release
  cycle via `_add_back_compat_aliases`. After the next release,
  drop the back-compat helper. The blocker / rationale prose in
  `cancer_type_evidence` and `brief.py` was also updated:
  "broad RNA candidates" → "first-pass RNA candidates", etc.

### Report quality / clinical readability

- **Pessimistic handling for unresolvable panel markers.** A panel
  marker symbol that can't be resolved to an Ensembl gene_id no
  longer silently passes the check. Unresolvable obligate →
  panel returns no-score with explicit rationale. Unresolvable
  high_marker → high_misses. Unresolvable low_marker →
  low_violations (the negative-marker check defaults to "presumed
  expressed", the conservative choice). Each unresolvable marker
  is logged exactly once per process.
- **AI-slop wording audit.** The PanelEvidence rationale and the
  lineage_panel blocker strings dropped robotic phrasing
  (`obligate gate failed` → `required marker {sym} absent`,
  `low-markers compliant` → `negative markers below threshold`,
  `lineage-panel discriminator` → `lineage panel reading`,
  `promoted X as the report label` → `supports the X call` /
  `proposes X`, `recorded as evidence only` →
  `noted, did not change the call`,
  `**Subtype signal:** ... pattern detected` →
  `**Subtype:** {panel} — {note}`).

### Calibration

Calibration on TCGA-160 + HPA-50 + Local-19 against
`docs/calibration-baseline.json`:

| Track | Baseline | This PR |
|---|---|---|
| TCGA-160 `first_pass_top1` | 79.37% | 79.4% (unchanged) |
| TCGA-160 `first_pass_top3` | 93.13% | 93.1% (unchanged) |
| **TCGA-160 `final_call_top1`** | **72.5%** | **76.9%** (+4.4 pp) |
| `first_pass_right_final_call_wrong` | 11 | 4 |
| **`lineage_panel` firings (TCGA)** | — | **13, 100% correct** |
| HPA-50 healthy / tumor-like | 37 / 13 | 37 / 13 |
| Local-19 code match | 100% | 100% |

7 of 11 previously-misconsolidated samples now keep the correct
first-pass call (4× LIHC, 1× CHOL, 2× PCPG) — the lineage_panel
selector defends the first-pass call when its `parent_cohort`
matches the first-pass top-1 (`class_rank=2`,
"same-code reinforcement"). Cross-code promotion stays at
`class_rank=1` so it cannot override a confident first-pass call.


## Unreleased — cancer-type evidence consolidation (PR #41)

### Breaking changes

- **`--expression-qc-rescue` mode parser narrowed** (`trufflepig run`):
  the only accepted values are now `auto` and `always`. The previously
  accepted disabling aliases (`off`, `never`, `none`, `false`, `0`, `no`)
  have been removed. Dirty TPM is no longer a supported analysis mode —
  the pre-rescue raw values are still preserved on the per-sample
  expression-QC record so downstream consumers can inspect them.
  *Migration:* if a wrapper script was passing `--expression-qc-rescue off`,
  drop the flag (or pass `auto`); the analysis pipeline now always
  technical-RNA-normalizes when removable features are present.

- **`support_norm` renamed to `support_fraction_of_top`** (breaking
  JSON/TSV schema change). The field is per-candidate
  `support_score / max(support_score)` — the top candidate is always
  `1.0`, runners-up read as "fraction of the leader's RNA support".
  It is not a probability, not a sum-to-one share, and not a raw
  score. The old `_norm` suffix conflated "normalized in math" with
  "normalized to the max"; the new name makes both jobs explicit.
  Affected outputs: `*-cancer-candidates.tsv`,
  `*-analysis-parameters.json` (`candidate_trace[].support_norm` →
  `candidate_trace[].support_fraction_of_top`), and all
  `*_support_norm` variants in `cancer_type_evidence.details`
  (`competing_background_support_norm`, `tumor_label_support_norm`,
  `parent_support_norm`, `context_support_norm`, etc.).
  *Migration:* `s/support_norm/support_fraction_of_top/g` in any
  consumer code or pinned baseline JSON. No back-compat alias is
  shipped.

- **`renormalize_to_million=False` removed from reference accessors**:
  `trufflepig.reference.pan_cancer_expression`,
  `tcga_deconvolved_expression`, and `subtype_deconvolved_expression` no
  longer accept the `renormalize_to_million` keyword. All three always
  return TPM-1e6-normalized data. Callers that previously opted out for
  decomposition templates now share the same normalized scale; the
  decomposition scoring parameters were recalibrated to match — see
  `scripts/calibrate_decomposition.py` and `docs/CALIBRATION.md`.
  *Migration:* drop the keyword from any direct callers. If you need
  the native-scale data, regenerate it from the underlying pirlygenes
  artifacts directly.

### Performance

- **`_local_expression_reference_panels` cache no longer thrashes.**
  Previously the call site in
  `_add_local_expression_reference_features` keyed the `lru_cache` on
  `tuple(sorted(support_by_code))`, which varied per sample. Each
  analyzed sample rebuilt the full panel set (loading
  `cancer_reference_expression` + `subtype_deconvolved_expression` +
  iterating registry rows). The call site now passes the unfiltered
  default; the consumer filters per-panel against the live
  `support_by_code` so the semantic outcome is unchanged but the
  cache stays hot. Surfaced by per-step calibration where the
  per-sample wall time dropped from ~20 s to ~5 s.

### New surface

- `trufflepig.cancer_type_evidence.select_report_scope_from_evidence`
  is the single entry point for picking the report-label cancer type from
  broad RNA support, related-context support, RNA markers, fine
  references, local expression references, fusions, and tumor-label
  refinement. See `tests/test_cancer_type_evidence.py` for the shape of
  the returned dict.
- `analysis["cancer_type_evidence"]` is now populated whenever no
  user-supplied `cancer_type` and no registry-derived `report_scope` is
  in play. See `_apply_cancer_type_evidence` in `trufflepig/main.py`.

### Report quality / clinical readability

- **"Not measured" cell now distinguishes three states.** Therapy-table
  and biomarker-table cells previously rendered `*not measured*` for any
  target without a row in `ranges_df`, collapsing two clinically distinct
  conditions: (a) gene was measured-as-zero in the input
  (`TPM < 0.01`, real RNA-level negative), and (b) gene symbol was not in
  the input file at all (coverage gap / pipeline issue). Cells now render
  `0.0 (below detection)` and `*not in input*` respectively, with matching
  interpretation-cell text. See `target_observation_state` /
  `format_missing_observation_cell` in `trufflepig/reporting.py`. The
  three-state classifier reads the new
  `ranges_df.attrs["sample_input_symbols"]` set populated by
  `estimate_tumor_expression_ranges`.
- **Confidence badge respects 3-way candidate ties.** Top-3 broad-RNA
  candidates within 15% relative geomean of the top now drop the call
  confidence to `low` / provisional. Previously a sample like
  PFO017-liver (SARC 1.000 / ESCA 0.891 / BLCA 0.867) showed a
  `moderate confidence` badge despite the body explicitly calling the
  fit `ambiguous`. The runner-up threshold also widened from 10% to 15%
  to match the same band. See `compute_call_confidence` in
  `trufflepig/confidence.py`.
- **Summary now surfaces biomarker outliers.** A new
  `## Notable biomarker outliers` section appears in `*-summary.md` for
  curated-key-gene panels: any biomarker-panel gene with TPM ≥ 50 *and*
  (≥ 10× amplified vs peak healthy tissue OR ≥ 95th-percentile in TCGA
  cohort) is listed, ranked by amplification fold. This lifts canonical
  drivers like MDM2 ~38× in OS, RUNX2 ~50×, CDK4 ~14× — previously only
  visible in the analysis-report biomarker panel — into the headline.
  Excludes genes already in the top-therapy block to avoid duplication.
- **Summary now surfaces CTAs.** A new `## Notable CTAs` section lists
  cancer-testis antigens with TPM ≥ 10 (PAGE family in OS, HORMAD1 in
  NUTM, PRAME, etc.) — vaccine / TCR-T-relevant signals that the
  approved-therapy registry typically omits because no FDA agent exists
  for that exact cancer type.
- **Empty therapy shortlist now explains why.** The generic
  `No approved or trialed agents with a measured, tumor-supported target`
  line is replaced by a breakdown: `of N curated agents, X measured
  and present but filtered as non-tumor-supported; Y measured below
  detection (real RNA-level negative); Z not present in input file
  (coverage gap, investigate symbol mapping)`. Distinguishes biology
  from coverage-gap artifacts.

### Inference cleanups

- **Selector-cascade audit fixes** (`trufflepig/cancer_type_evidence.py`):
  - Subtype-deconvolved-expression accessor no longer crashes when the
    DataFrame is missing a `subtype` column (was indexing with a scalar
    `True`, raising `KeyError`).
  - Tie-break in `select_report_scope_from_evidence` is now fully
    deterministic: highest priority first, then *ascending* cancer-type
    alphabetical. The prior `reverse=True` flipped both fields,
    producing Z-before-A on ties.
  - `tumor_label_refinement` no longer defaults missing `support_fraction_of_top`
    to 1.0 (would have silently treated a missing-field background top
    candidate as fully supported) — now defaults to 0.0.
  - `_selection_method_label` returns distinct display strings per
    selector (`local_expression_reference` and `fine_reference`
    previously both rendered as `exact_expression_reference`, making
    JSON traces ambiguous).
- **Selector routing now uses `selected_by`, not evidence-source
  membership** (`trufflepig/main.py` `_apply_cancer_type_evidence`).
  When multiple selectors fire on the same hypothesis, the routing
  into `rare_scope_inference` vs `fine_scope_inference` is now keyed
  off the winning selector, not naive set membership. Prior code
  would route a `fine_reference`-selected hypothesis into
  `rare_scope_inference` purely because `rare_marker` also appeared
  in the source list.
- **`rare_inference.build_sample_tpm_by_symbol` exception narrowed**
  from bare `except Exception` to `(ImportError, KeyError, ValueError,
  TypeError)` to avoid masking unrelated errors.
- **Code-review followups** (`trufflepig/cancer_type_evidence.py`,
  `trufflepig/healthy_vs_tumor.py`):
  - `RareRnaPolicy` gained an explicit `top_context_promotes_to_full`
    field (default `True`, preserves current NUTM / salivary / default
    behavior) and a named `effective_context_support` method. The
    prior `effective_context = max(context_support, float(top_is_context))`
    was load-bearing but anonymous; the new naming makes "broad
    top is one of my compatible contexts → treat context as fully
    supported" inspectable in the policy table.
  - `related_context_is_top` no longer OR-accumulates across panels —
    a passing-but-weaker panel's `True` no longer leaks into a
    stronger panel's `False`. The flag now reflects the *winning*
    panel (highest `local_support` for this hypothesis).
  - Unified `related_context_code` delimiter to `,` across both
    `local_expression_reference` and `rare_marker` selectors
    (previously `,` vs `;` — downstream consumers had to know which
    selector fired to choose the split character).
  - Named `_LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR = 0.35` (was magic
    number two lines below `_LOCAL_REFERENCE_MIN_BURDEN_RATIO = 0.10`,
    confusing on first read).
  - `_public_evidence_sort_key` uses the same explicit-negation
    pattern as the selectable sort — both lists tie-break on
    *ascending* cancer_type, consistently.
  - `healthy_vs_tumor.py:629` wraps `np.log2` input in `np.nan_to_num`
    to suppress `RuntimeWarning: invalid value encountered in log2`
    on missing-symbol NaN values.

### Test additions

- `tests/test_cancer_type_evidence.py`:
  - `test_empty_candidate_trace_does_not_crash` — pins the all-empty
    contract (degenerate analysis with no broad-RNA output).
  - `test_single_element_candidate_trace_runs_only_broad_path` —
    `tumor_label_refinement` requires rank-2 evidence; single-row
    trace must still emit a broad-RNA hypothesis.
  - `test_equally_prioritized_hypotheses_break_ties_alphabetically` —
    deterministic tie-break on identical priority.
  - `test_subtype_deconvolved_expression_without_subtype_column` —
    defensive against the prior `sub[scalar_bool]` crash bug when the
    DataFrame is missing a `subtype` column.
- `tests/test_apply_cancer_type_evidence.py`:
  - `test_routing_uses_selected_by_not_set_membership` — routing into
    `rare_scope_inference` vs `fine_scope_inference` now keys off the
    winning selector, not naive set membership.
