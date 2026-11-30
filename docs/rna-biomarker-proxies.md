# RNA-Only Clinical Biomarker Proxies

Trufflepig implements calibrated, explicitly non-diagnostic clinical biomarker
proxies that operate from a single bulk RNA-seq expression sample (gene-level
TPM), optional tumor-attribution / purity estimates, and supplied clinical
assay context.

Every RNA-only proxy enforces two hard invariants at construction time:

- `claim_scope = "context_only"` (`clinical_claim = "context_only"`)
- `eligibility_established = False`

These proxies may **prioritize confirmatory testing**, **surface clinical/RNA
discordance**, and **add biological context** to downstream therapy rows. They
must **never** establish assay-defined clinical eligibility or override a
supplied validated clinical assay.

## Summary of RNA-Only Proxies

| Proxy Key | Issue | Calibration Version | Allowed Statuses | Confirmatory Assay / Clinical Input Required | Prohibited RNA-Only Claims |
| --- | --- | --- | --- | --- | --- |
| `msi_mmr` | #148 | `msi_mmr_triage_cal_v1` | `supported`, `not_supported`, `discordant`, `indeterminate` | Validated MSI PCR or DNA-NGS MSI, or MMR IHC (MLH1, PMS2, MSH2, MSH6) with specimen ID/date & disease context | MSI-high, dMMR, checkpoint-inhibitor eligibility |
| `hrd` | #149 | `hrd_phenotype_cal_v1` | `supported`, `not_supported`, `indeterminate` | Tumor DNA panel/WGS (BRCA1/2, PALB2, HRR genes) + allele-specific LOH/genomic-scar assay + matched germline testing | Germline BRCA status, biallelic HRR loss, HRD-positive status, PARP eligibility |
| `pten_pi3k` | #150 | `pten_pi3k_state_cal_v1` | `supported`, `not_supported`, `discordant`, `indeterminate` | PTEN IHC (assay, specimen, score, date) + tumor DNA CNA & sequence calls for PTEN/PIK3CA/AKT + pathology tumor content | PTEN protein loss, authorized PTEN assay replacement, PI3K/AKT-inhibitor eligibility |
| `psma_folh1` | #151 | `psma_folh1_context_cal_v1` | `supported`, `not_supported`, `indeterminate` | PSMA PET report & images + pathology/site + castration state, line, prior AR/taxane/radioligand therapy, organ function | PSMA-PET positive/negative, radioligand-therapy eligibility |
| `her2` | existing | `her2_erbb2_amplicon_rna_v1_exploratory` | `supported`, `not_supported`, `discordant`, `indeterminate` | HER2 IHC + reflex ISH/FISH + clinical setting | HER2 IHC score, HER2-low/negative, HER2-directed eligibility |

## Per-Family & Purity Calibration

### 1. MSI / MMR Confirmatory-Test Triage (`msi_mmr`, #148)

Built on the packaged 3-member `sample_gene_z` mismatch-repair expression
ensemble (`trufflepig/data/mismatch-repair-expression-ensemble.csv`, trained on
`n=1,386` CRC/STAD/UCEC samples).

#### Held-out Validation (Packaged Ensemble)

- Pooled 5-fold cross-validation accuracy: **96.32%**
- Leave-tissue-out accuracy (overall): **93.43%**
  - Colorectal (`CRC`): **95.70%**
  - Gastric (`STAD`): **95.66%**
  - Endometrial (`UCEC`): **88.86%**

#### Family & Purity Operating Table (`msi_mmr_triage_cal_v1`)

| Tumor Family | In-Domain | Support Threshold | Non-Support Threshold | Indeterminate Zone | Min Purity Floor | Borderline Purity | Expected Sens / Spec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `colorectal` (`COAD`, `READ`, `CRC`) | Yes | `0.65` | `0.25` | `[0.25, 0.65)` | `0.20` | `0.35` | `0.92 / 0.96` |
| `gastric_upper_gi` (`STAD`, `ESCA`, `GEJ`) | Yes | `0.68` | `0.25` | `[0.25, 0.68)` | `0.20` | `0.35` | `0.90 / 0.95` |
| `endometrial_gyne` (`UCEC`, `UCS`) | Yes | `0.72` | `0.22` | `[0.22, 0.72)` | `0.20` | `0.35` | `0.86 / 0.91` |
| `other_solid` (out-of-domain) | No | `0.80` | `0.18` | `[0.18, 0.80)` | `0.25` | `0.40` | unestablished |

- **Low-purity preservation (`purity < min_purity_for_call`)**: the calibrated
  probability is shrunk toward `0.50` (`0.5 + (p_raw - 0.5) * max(0.15, purity / borderline_purity)`),
  `purity_context.low_purity_preserved` is set to `True`, and `status` is held
  at `indeterminate` (while preserving `confirmation_priority="high"` if raw
  probability exceeded the family support threshold so clinical testing is not
  suppressed).
- **Borderline purity (`min_purity <= purity < borderline_purity`)**: widens
  thresholds by `±0.05` and emits a purity caveat.
- **Member disagreement**: if any ensemble members split across the `0.50`
  decision boundary, `status` is explicitly `discordant`.
- **Higher-authority clinical assay preservation**: supplied clinical MSI/MMR
  records (via `clinical_context`) are evaluated through `evaluate_msi_mmr` and
  retained as `authority="clinical_higher_authority"`. Clinical/RNA conflicts
  (e.g., clinical `positive` + RNA `not_supported`, or clinical `negative` +
  RNA `supported`) set `discordant_with_rna=True` and
  `confirmation_priority="reconcile_discordance"` without letting RNA override
  the clinical assay.

### 2. HRD-Like Transcriptional Phenotype (`hrd`, #149)

Combines two biological modules against external selected-cancer reference
medians (`log2((sample_tpm + 0.5) / (ref_tpm + 0.5))`):

- **Core HRR repair genes (suppression signal)**: `BRCA1`, `BRCA2`, `RAD51C`,
  `PALB2`, `BARD1`, `ATM` (with explicit epigenetic-silencing flag when
  `BRCA1`, `RAD51C`, or `PALB2` falls to `<= 0.35x` cohort median at
  `ref_tpm >= 2.0`).
- **Replication-stress / MMEJ / BRCAness compensation genes (elevation signal)**:
  `POLQ`, `PARP1`, `CHEK1`, `EXO1`, `BLM`, `RAD51`, `FANCI`, `BRIP1`, `RRM2`,
  `TOP2A`.
- **Proliferation guard**: prevents pure cell-cycle/proliferation elevation
  (`TOP2A`/`RRM2` alone) from triggering `supported` by requiring specific
  MMEJ/DNA-damage compensation (`POLQ`/`PARP1`/`CHEK1`/`EXO1`/`BLM` mean log2
  fold above family threshold) or marked core HRR suppression.

| Tumor Family | In-Domain | Support Threshold | Non-Support Threshold | Min Compensation log2 Fold | Min Purity Floor |
| --- | --- | --- | --- | --- | --- |
| `ovarian_gyne` (`OV`, `HGSOC`, `UCEC`, `UCS`) | Yes | `0.85` | `0.10` | `0.55` | `0.25` |
| `breast` (`BRCA`, `TNBC`) | Yes | `0.90` | `0.10` | `0.55` | `0.25` |
| `prostate` (`PRAD`, `CRPC`) | Yes | `0.95` | `0.10` | `0.55` | `0.25` |
| `pancreatic_biliary` (`PAAD`, `CHOL`) | Yes | `0.90` | `0.05` | `0.50` | `0.20` |
| `solid_other` | No | `1.10` | `0.05` | `0.65` | `0.25` |

### 3. PTEN / PI3K Functional-State Proxy (`pten_pi3k`, #150)

Combines four evidence elements:

1. Measured bulk `PTEN` expression relative to the external cancer reference.
2. Modeled tumor-attributed `PTEN` from `ranges_df` **only when source
   attribution is reliable** (never substituting uncertain or low-purity
   attributions).
3. Cancer-cohort reference percentile (`tcga_percentile`).
4. Downstream PI3K/AKT/mTOR transcriptional score combining AKT/mTORC1
   induced targets (`SLC2A1`, `HK2`, `LDHA`, `VEGFA`, `FASN`, `SCD`, `ACLY`,
   `CCND1`, `MYC`, `EIF4EBP1`) and FOXO-repressed targets (`FOXO1`, `FOXO3`,
   `CDKN1B`, `BCL2L11`, `TXNIP`, `INPP4B`).

Explicitly surfaces `discordant` states for:
- PI3K/AKT activation with retained `PTEN` mRNA (consistent with `PIK3CA`/`AKT1`
  activation, post-transcriptional PTEN protein loss, or stromal PTEN masking)
- Low `PTEN` mRNA without downstream PI3K/AKT activation
- Bulk versus modeled tumor-attributed `PTEN` disagreement

Supplied clinical PTEN IHC and DNA `PTEN`/`PIK3CA`/`AKT1` variants retain
higher authority and surface clinical/RNA discordance when present.

### 4. PSMA / FOLH1 Expression-Context Proxy (`psma_folh1`, #151)

Combines five evidence elements:

1. Measured bulk `FOLH1` TPM.
2. Modeled tumor-attributed `FOLH1` TPM and fraction (when reliable).
3. Selected-cancer and prostate (`PRAD`) reference medians and cohort percentile.
4. AR (`AR`, `KLK3`, `KLK2`, `TMPRSS2`, `NKX3-1`, `STEAP4`, `SLC45A3`) and
   neuroendocrine (`CHGA`, `SYP`, `ENO2`, `INSM1`, `ASCL1`, `NCAM1`, `NEUROD1`)
   transcriptional state to quantify lineage-plasticity and spatial
   heterogeneity risk.
5. Normal-tissue reference liabilities from HPA (`salivary_gland`, `kidney`,
   `duodenum`, `small_intestine`, `prostate`) reflecting xerostomia and
   renal/GI uptake sinks.

## Validation & Regression Testing Methodology

Because outcome-linked clinical cohorts for HRD genomic scars, PTEN IHC, and
PSMA PET are external to bulk RNA-only packaging, Trufflepig validates these
proxies with a two-tier strategy:

1. **Held-out cohort validation** (documented above for the packaged MMR
   ensemble across `n=1,386` CRC/STAD/UCEC samples with leave-tissue-out
   splits).
2. **Synthetic calibration & boundary verification**
   (`tests/test_rna_biomarker_proxies.py`): deterministic synthetic expression
   fixtures testing positive/negative/indeterminate/discordant operating zones
   across tumor families, low-purity and borderline-purity degradation,
   missing-gene coverage preservation, proliferation confounding rejection
   (HRD), bulk-vs-tumor attribution conflict (PTEN & PSMA), AR-low/NE-high
   heterogeneity flagging (PSMA), higher-authority clinical assay override and
   discordance detection, therapy-row distinction between RNA triage and
   validated eligibility, and regex guardrail audits ensuring zero prohibited
   clinical claims appear in generated JSON, summary lines, therapy context, or
   Markdown reports.
