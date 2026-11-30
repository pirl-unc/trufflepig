"""Thresholds, marker panels, and policy constants for cancer-type evidence."""

from __future__ import annotations

import logging
import re


_LOGGER = logging.getLogger("trufflepig.cancer_type_evidence")


# Source-class rank used as the tie-breaker when two evidence kinds compute
# identical (class_rank, strength). Higher = preferred. The numeric values are
# arbitrary; only their relative order matters. Keep this list in sync with
# every selected_by string that calls consider_for_report_label.
_SELECTED_BY_TIEBREAK_RANK: dict[str, int] = {
    "direct_fusion": 6,
    "fused_evidence": 5,
    "entity_evidence_consensus": 5,
    "fine_reference": 5,
    "local_expression_reference": 4,
    "lineage_panel": 4,
    "pan_cancer_signature_subtype": 4,
    "learned_expression_classifier": 4,
    "contrast_discriminator": 3,
    "tumor_label_refinement": 3,
    "coarse_composition_reference": 2,
    "rare_marker": 2,
    "pan_cancer_signature_ranker": 1,
    "primary_expression_match": 1,
}


# Definitive molecular evidence: a detected fusion is diagnostic and outranks whole-profile
# expression (which can be contaminated / low-purity), so the centroid corroboration in
# ``_pick_selected`` never overrides it.
_DEFINITIVE_SELECTORS: frozenset[str] = frozenset({"direct_fusion"})


# Whole-profile centroid corroboration margin (Spearman rho). At a CONFIDENT compartment call the
# centroid re-ranks the already-selectable hypotheses, preferring one it out-correlates the authority
# winner by at least this much — enough to flip a marker tie (NUT carcinoma over the salivary ADCC
# look-alike; osteosarcoma over the MDM2-amplicon liposarcoma) while leaving near-ties to the markers.
_CENTROID_CORROBORATION_MARGIN = 0.015


_CENTROID_SAME_LINEAGE_MARKER_MARGIN = 0.035


# Thresholds for the lineage_panel selector — gates when a
# trufflepig.lineage_panels panel result is strong enough to
# propose a cancer type. See issue #42 + lineage_panels.py for
# the design rationale. Conservative defaults so this only fires
# on clean within-family discrimination cases.
_LINEAGE_PANEL_MIN_SCORE = 0.60


_LINEAGE_PANEL_MIN_MARGIN_OVER_SECOND = 0.20


_LINEAGE_PANEL_OUT_OF_BEAM_MIN_SCORE = 0.85


_LINEAGE_PANEL_OUT_OF_BEAM_MIN_MARGIN = 0.25


# How many evaluated panels to record in ``lineage_panel_all`` for
# downstream rendering / debugging. Mirrors the broad-top-5 cap
# used by other selectors so reports stay scannable.
_LINEAGE_PANEL_ALL_LIMIT = 5


_SQUAMOUS_CONTEXT_CODES = frozenset({"HNSC", "LUSC", "ESCA", "CESC", "THYM"})


_SALIVARY_CODES = frozenset({"ADCC", "ACINIC"})


_RHABDOID_CODES = frozenset({"ATRT", "RT"})


_RHABDOID_SMARCB1_MAX_TPM_BY_CODE = {
    "RT": 5.0,
    "ATRT": 40.0,
}


_OS_OSTEOGENIC_MARKERS = (
    "RUNX2",
    "SATB2",
    "IBSP",
    "BGLAP",
    "ALPL",
    "SPP1",
    "SP7",
    "DLX5",
    "DLX6",
    "DMP1",
    "MEPE",
)


_OS_MATRIX_MARKERS = (
    "COL1A1",
    "COL1A2",
    "LUM",
    "FN1",
    "BGN",
    "COL6A1",
    "PCOLCE",
    "MXRA8",
    "COL5A2",
    "MMP14",
)


_OS_AMPLICON_MARKERS = ("MDM2", "CDK4", "FRS2")


_BACKGROUND_LIKE_FAMILIES = frozenset({"MESENCHYMAL"})


_CRC_REGISTRY_ROOT = "CRC"


_CRC_FAMILY_COMPETITOR_MIN_SUPPORT = 0.80


_CRC_FAMILY_COMPETITOR_MIN_FAMILY_SUPPORT = 0.60


_CRC_FAMILY_COMPETITOR_MAX_RANK = 6


_PRIMARY_CONTEXT_DOMINANCE_MIN_SUPPORT = 0.85


_PRIMARY_CONTEXT_DOMINANCE_MIN_RATIO = 0.95


_TUMOR_LABEL_MIN_SUPPORT = 0.70


_TUMOR_LABEL_MIN_SIGNATURE_RATIO = 0.85


_TUMOR_LABEL_MIN_FAMILY_SUPPORT = 0.65


_LEARNED_EXPRESSION_MIN_PROBABILITY = 0.55


_LEARNED_EXPRESSION_STRONG_PROBABILITY = 0.85


_LEARNED_EXPRESSION_CONTEXT_FREE_STRONG_PROBABILITY = 0.97


_LEARNED_EXPRESSION_MIN_MARGIN = 0.10


_LEARNED_EXPRESSION_CONTEXT_FREE_MIN_MARGIN = 0.50


_LEARNED_EXPRESSION_MIN_CONTEXT_SUPPORT = 0.30


_LEARNED_EXPRESSION_MIN_HIERARCHICAL_CONTEXT = 0.70


# Final hierarchy adjudication is deliberately stricter than ordinary learned
# evidence admission.  On the deterministic 3-train/2-test representative
# split, hierarchy-entity calls at p>=0.97 and margin>=0.50 were 50/50
# entity-compatible.  Family and compartment agreement make the release gate
# narrower still.
_LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_SUPPORT = 0.97


_LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_MARGIN = 0.50


_LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_FAMILY_SUPPORT = 0.90


_LEARNED_HIERARCHY_ENTITY_ADJUDICATION_MIN_COMPARTMENT_SUPPORT = 0.90


# Cross-lineage arbitration has two independently defensible paths.  The
# strong-entity path was 79/79 lineage-compatible on the leakage-free holdout
# at p>=0.85/margin>=0.50.  The lower entity path requires near-unanimous
# family+compartment votes plus a selection-grade curated marker program; it
# recovers heterogeneous sibling-distributed cases without memorizing weak
# all-QC-fail/outlier representatives.
_LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_SUPPORT = 0.85


_LEARNED_HIERARCHY_LINEAGE_STRONG_ENTITY_MARGIN = 0.50


_LEARNED_HIERARCHY_LINEAGE_CORROBORATED_ENTITY_SUPPORT = 0.50


_LEARNED_HIERARCHY_LINEAGE_CORROBORATED_FAMILY_SUPPORT = 0.95


_LEARNED_HIERARCHY_LINEAGE_CORROBORATED_COMPARTMENT_SUPPORT = 0.95


# Entity refinement below the calibrated single-model path is deliberately a
# consensus rule, not another probability threshold.  A learned entity vote
# must be joined by two independent evidence groups and win a majority of the
# available groups.  This structural requirement applies uniformly to every
# cancer type and keeps one unusually confident model from manufacturing a
# leaf call on its own.
_ENTITY_CONSENSUS_MIN_SUPPORTING_AXES = 3


_ENTITY_CONSENSUS_MIN_NONLEARNED_AXES = 2


_FUSED_EVIDENCE_CONTEXT_FREE_LEARNED_PROBABILITY = 0.97


_FUSED_EVIDENCE_CONTEXT_FREE_CENTROID_SUPPORT = 0.35


_FUSED_EVIDENCE_MIN_SCORE = 0.25


_FUSED_EVIDENCE_PAN_SIGNATURE_WEIGHT = 0.30


_FUSED_EVIDENCE_CENTROID_WEIGHT = 0.40


_FUSED_EVIDENCE_LEARNED_WEIGHT = 1.20


_FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_PROBABILITY = 0.93


_FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_MARGIN = 0.50


_FUSED_EVIDENCE_STRONG_LEARNED_ENTITY_SUPPORT = 0.90


_FUSED_EVIDENCE_STRONG_LEARNED_LINEAGE_SUPPORT = 0.80


_FUSED_EVIDENCE_EXACT_REFERENCE_WEIGHT = 1.25


_FUSED_EVIDENCE_LINEAGE_PANEL_WEIGHT = 1.10


_FUSED_EVIDENCE_EXACT_STAGE_BONUS = 0.45


_FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_FRACTION = 0.45


_FUSED_EVIDENCE_LEARNED_WEAK_REFERENCE_MAX_BURDEN = 0.20


_FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_FRACTION = 0.75


_FUSED_EVIDENCE_MARKER_COHERENT_REFERENCE_MIN_BURDEN = 0.50


_FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_CENTROID = 0.95


_FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_SUPPORT = 0.30


_FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_FRACTION = 0.35


_FUSED_EVIDENCE_CENTROID_ANCHORED_REFERENCE_MIN_BURDEN = 0.10


_FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_LEARNED = 0.95


_FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_CENTROID = 0.95


_FUSED_EVIDENCE_LEARNED_COMPARTMENT_CONTEXT_MIN_SIGNATURE = 0.75


_FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SUPPORT = 0.25


_FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_MARGIN = 0.10


_FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SIGNATURE = 0.85


_FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MAX_RANK = 3


# The learned-family-anchored context COMPONENT is base + support·fam + signature·broad.
# Named here so the admission/channel gates key off the component's guaranteed minimum (when the
# feature flag fires: fam≥MIN_SUPPORT, broad≥MIN_SIGNATURE) instead of a rounder bar the component
# can never reach — otherwise a legitimately family-anchored candidate lands in a dead zone where
# the flag is set yet it is blocked as "lacks a non-ranker admission path".
_FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_BASE = 0.45


_FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SUPPORT_WEIGHT = 0.30


_FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SIGNATURE_WEIGHT = 0.25


_FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_MIN_COMPONENT = round(
    _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_BASE
    + _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SUPPORT_WEIGHT
    * _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SUPPORT
    + _FUSED_EVIDENCE_LEARNED_FAMILY_ANCHOR_SIGNATURE_WEIGHT
    * _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SIGNATURE,
    4,
)


_FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MIN_TOP_SUPPORT = (
    _FUSED_EVIDENCE_LEARNED_FAMILY_CONTEXT_MIN_SUPPORT
)


_FUSED_EVIDENCE_LEARNED_FAMILY_CONFLICT_MAX_CANDIDATE_SUPPORT = 0.25


_REPORT_LABEL_BLOCKING_ORTHOGONAL_AXES = frozenset(
    {
        "amplification_status",
        "copy_number_p53",
        "driver_mutation",
        "hematologic_risk_status",
        "mismatch_repair",
        "molecular_status",
        "polymerase_epsilon",
        "viral_status",
    }
)


_PAN_SIGNATURE_MARKER_PROGRAM_MIN_SUPPORT = 0.45


_LOCAL_REFERENCE_TOP_MARKERS = 24


_LOCAL_REFERENCE_MIN_TPM = 5.0


_LOCAL_REFERENCE_MIN_LOG2_VS_PAN = 1.0


_LOCAL_REFERENCE_MIN_CONTEXT_SUPPORT = 0.45


_LOCAL_REFERENCE_MIN_MARKER_FRACTION = 0.45


_LOCAL_REFERENCE_MIN_MARKER_FRACTION_BY_CODE = {
    "MBL": 0.85,
}


_LOCAL_REFERENCE_MIN_BURDEN_RATIO = 0.10


# Anchor used to turn the burden ratio into a [0,1] score in the
# local-reference support computation. ``burden_support = min(burden_ratio
# / _ANCHOR, 1.0)`` saturates at this burden ratio — chosen empirically
# such that a panel hitting ~35% of its expected reference burden scores
# 1.0 on the burden term, leaving the remaining headroom for marker
# fraction and context support. Independent of the *blocker* threshold
# above (``_MIN_BURDEN_RATIO = 0.10``), which only gates whether the
# panel fires at all.
_LOCAL_REFERENCE_BURDEN_SCORE_ANCHOR = 0.35


_LOCAL_REFERENCE_MIN_SUPPORT = 0.65


_LOCAL_REFERENCE_NEAR_TOP_CONTEXT_MIN_SUPPORT = 0.90


_LOCAL_REFERENCE_NEAR_TOP_MAX_TOP_RATIO = 1.10


_LOCAL_REFERENCE_DECONVOLVED_PRIORITY_BONUS = 0.06


_LOCAL_REFERENCE_CONTEXT_FOCUS_PRIORITY_BONUS = 0.08


_LOCAL_REFERENCE_FAMILY_SPECIFICITY_PRIORITY_BONUS = 0.03


_LOCAL_REFERENCE_STATUS_PARENT_PRIORITY_PENALTY = 0.05


_LOCAL_REFERENCE_HIGH_CONFIDENCE_SUPPORT = 0.90


_LOCAL_REFERENCE_HIGH_CONFIDENCE_CONTEXT_SUPPORT = 0.85


_LOCAL_REFERENCE_HIGH_CONFIDENCE_MARKER_FRACTION = 0.75


_LOCAL_REFERENCE_HIGH_CONFIDENCE_BURDEN_RATIO = 0.50


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SUPPORT = 0.90


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_MARKER_FRACTION = 0.80


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_BURDEN_RATIO = 0.50


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_MARKERS = 2


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_MIN_SPECIFIC_FRACTION = 0.30


_LOCAL_REFERENCE_SKIP_FAMILIES = frozenset({"rare"})


# Cross-lineage local-reference promotions need a clean ontology marker program.
# ``mixed`` means expected-low/conflicting markers are also present; that can be
# useful annotation, but it is not enough to relabel a sample across lineages.
_LOCAL_REFERENCE_CROSS_LINEAGE_MARKER_STATUSES = frozenset({"consistent"})


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_GENERIC_PRIMARY_TISSUES = frozenset(
    {"", "soft_tissue", "connective_tissue", "smooth_muscle"}
)


_PERMISSIVE_BACKGROUND_EXPECTED_LOW_GENES = frozenset(
    {
        "PTPRC",
        "MS4A1",
        "CD3D",
        "CD3E",
        "CD79A",
        "CD79B",
    }
)


_UNEXPECTED_LOW_GENE_LINEAGE: dict[str, str] = {
    "EPCAM": "epithelial",
    "KRT5": "epithelial",
    "KRT8": "epithelial",
    "KRT14": "epithelial",
    "KRT18": "epithelial",
    "KRT19": "epithelial",
    "ACTA2": "mesenchymal",
    "DES": "mesenchymal",
    "MYOD1": "mesenchymal",
    "MYOG": "mesenchymal",
}


# Only a defining fusion constrains whether the entity itself may be selected.
# ``subtype`` means that a molecular subset exists inside the diagnosis (for
# example TFE3-rearranged PEComa); it does not make that fusion a prerequisite
# for the broader entity.
_FUSION_DRIVEN_REFERENCE_STATES = frozenset({"defining"})


_LOCAL_REFERENCE_SIGNATURE_ANCHOR_BLOCKED_LINEAGES_BY_PRIMARY_TISSUE = {
    "": frozenset({"epithelial"}),
    "soft_tissue": frozenset({"epithelial"}),
    "connective_tissue": frozenset({"epithelial"}),
    "smooth_muscle": frozenset({"epithelial"}),
    # SOX10/S100B/peripheral-nerve programs overlap CNS glial and melanocytic
    # tumors. Without explicit sarcoma/SARC context they are useful annotation,
    # not enough to relabel a coherent GBM/LGG/SKCM/UVM first-pass call.
    "nerve_sheath": frozenset({"epithelial", "melanocytic", "neural"}),
    # Retinal differentiation can overlap neuroendocrine programs; require
    # CNS/embryonal-compatible context before it can displace SCLC/PCPG-like
    # broad RNA evidence.
    "retina": frozenset({"neuroendocrine"}),
}


_LOCAL_REFERENCE_GENERIC_ANCHOR_MARKERS = frozenset(
    {
        "ACTA2",
        "CD34",
        "CDK4",
        "COL1A1",
        "COL1A2",
        "EPCAM",
        "FRS2",
        "HMGA2",
        "KRT5",
        "KRT8",
        "KRT14",
        "KRT18",
        "MDM2",
        "PTPRC",
        "SOX2",
        "TP63",
        "TSPAN31",
        "VIM",
        "YEATS4",
    }
)


_COARSE_REFERENCE_MIN_RHO = 0.75


_COARSE_REFERENCE_MIN_MARGIN = 0.03


_COARSE_REFERENCE_MIN_TYPE_SPECIFIC_HITS = 2


_COARSE_REFERENCE_TISSUE_TIE_WINDOW = 0.02


_COARSE_REFERENCE_MIN_TISSUE_TIE_SCORE = 0.75


_COARSE_REFERENCE_TISSUE_TIE_MIN_DELTA = 0.03


_COARSE_REFERENCE_MIN_PRIMARY_TISSUE_SUPPORT = 0.75


_CONTRAST_DISCRIMINATOR_MIN_CONTEXT_SUPPORT = 0.60


_CONTRAST_DISCRIMINATOR_MIN_SCORE = 0.65


_CONTRAST_DISCRIMINATOR_MIN_MARGIN = 0.25


_CONTRAST_DISCRIMINATOR_MIN_PRIMARY_HITS = 1


_CONTRAST_DISCRIMINATOR_MIN_TOTAL_HITS = 2


_CONTRAST_DISCRIMINATOR_STRONG_SCORE = 0.80


_CONTRAST_DISCRIMINATOR_STRONG_MARGIN = 0.35


_CONTRAST_DISCRIMINATOR_STRONG_TOTAL_HITS = 3


_CONTRAST_DISCRIMINATOR_PRIMARY_HIGH_TPM = 5.0


_CONTRAST_DISCRIMINATOR_SUPPORTING_HIGH_TPM = 2.0


_CONTRAST_DISCRIMINATOR_LOW_TPM = 1.0


_ENTITY_CONSENSUS_MARKER_AXIS = "curated_marker_program"


_ENTITY_CONSENSUS_REFERENCE_AXIS = "exact_expression_reference"


_ENTITY_CONSENSUS_COMPOSITION_AXIS = "composition_reference"


_ENTITY_CONSENSUS_DECOMPOSITION_AXIS = "decomposition_cancer_type_decision"


_ADCC_PROMOTING_MIN_MYB_TPM = 20.0


_ADCC_STRONG_MYB_AXIS_TPM = 75.0


_ADCC_LOW_MYB_BASAL_BREAST_MIN_SCORE = 0.75


_ADCC_LUMINAL_BREAST_MIN_SCORE = 0.60


_ADCC_LUMINAL_BREAST_MIN_POSITIVE_HITS = 4


_ADCC_LOW_MYB_BASAL_BREAST_MIN_BRCA_CONTEXT = 0.75


_MTC_NEURAL_CREST_CONTEXT_CODES = frozenset({"PCPG"})


_MTC_NEURAL_CREST_COMPETITOR_CODES = ("NBL_MYCNnonamp", "NBL_MYCNamp", "PCPG")


_MTC_SPECIFIC_ANCHOR_MIN_TPM = {
    "CEACAM5": 5.0,
    "CALCR": 5.0,
    "RET": 50.0,
}


_HEPB_ADULT_LIVER_CONTEXT_CODES = frozenset({"LIHC"})


_HEPB_FETAL_ANCHOR_MIN_TPM = {
    "DLK1": 5.0,
    "SALL4": 5.0,
    "IGF2": 100.0,
}


_FUSION_DEFINED_NATIVE_TISSUE_MIN_SCORE = 0.75


_FUSION_DEFINED_NATIVE_TISSUE_TIE_WINDOW = 0.02


_FUSION_DEFINED_STRONG_RNA_SURROGATES = {
    "ADCC": (("MYB", _ADCC_STRONG_MYB_AXIS_TPM), ("MYBL1", _ADCC_STRONG_MYB_AXIS_TPM)),
    "NUTM": (("NUTM1", 10.0),),
}


# Keyed on pirlygenes' lineage-only family ontology (5.12+). Retired
# ``pediatric-*`` / ``net`` keys are kept as harmless back-compat aliases (older
# pirlygenes); ``test_taxonomy_robustness`` guarantees every *live* family is
# covered so ongoing pirlygenes curation can't silently leave one unmapped.
_LOCAL_REFERENCE_CONTEXT_CODES_BY_FAMILY = {
    "sarcoma": ("SARC",),
    "pediatric-bone": ("SARC",),
    "pediatric-soft": ("SARC",),
    # No TCGA salivary cohort exists. Use the broad epithelial cohorts that
    # salivary/lacrimal/breast ADCC medoids actually project onto, then require
    # the ADCC marker/fusion axis before a fusion-defined salivary code can
    # become the report label.
    "salivary": ("HNSC", "LUAD", "BRCA"),
    "heme-bcell": ("DLBC", "LAML", "THYM"),
    "heme-plasma": ("DLBC", "LAML", "THYM"),
    "heme-tcell": ("DLBC", "LAML", "THYM"),
    "heme-myeloid": ("LAML", "DLBC", "THYM"),
    "cns": ("GBM", "LGG"),
    "pediatric-cns": ("GBM", "LGG"),
    "embryonal": ("GBM",),
    "pediatric-liver": ("LIHC", "CHOL"),
    "neuroendocrine": ("PCPG", "LUAD", "LUSC", "PAAD"),
    "net": ("PCPG", "LUAD", "LUSC", "PAAD"),
    "pediatric-net": ("PCPG", "LUAD", "LUSC"),
}


_STRUCTURAL_MESENCHYMAL_PRIMARY_TISSUES = frozenset(
    {
        "adipose",
        "adipose_tissue",
        "muscle",
        "nerve",
        "nerve_sheath",
        "peripheral_nerve",
        "skeletal_muscle",
        "smooth_muscle",
        "soft_tissue",
    }
)


_FUSION_DRIVER_GENE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,10}\b")


_GLOBAL_LEARNED_AUDIT_FIELDS = (
    "learned_expression_flat_top_predictions",
    "learned_expression_flat_entity_supports",
    "learned_expression_flat_feature_space",
    "learned_expression_top_entity_label",
    "learned_expression_top_entity_support",
    "learned_expression_top_entity_margin",
    "learned_expression_top_family_label",
    "learned_expression_top_family_support",
    "learned_expression_top_family_margin",
    "learned_expression_top_compartment_label",
    "learned_expression_top_compartment_support",
)
