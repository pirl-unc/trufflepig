"""Constants, configuration maps, and CLI decorator shims for trufflepig.main."""

import logging
import re


# The migrated CLI body retains argh-style @named(...) decorators on
# `analyze`, `compare_analyze`, `data`, `cancers`, `plot-expression`,
# `plot-cancer-cohorts` for documentation. They were the argh CLI's
# command-name overrides; nothing dispatches off them now (the
# trufflepig CLI in :mod:`trufflepig.cli` calls these functions
# directly by Python name). Provide a no-op so argh isn't a runtime
# dependency.
def named(_name):  # noqa: D401 - argh-style decorator shim
    """No-op decorator preserved from the pre-migration argh CLI."""

    def _wrap(fn):
        return fn

    return _wrap


_LOGGER = logging.getLogger("trufflepig.main")


_DATASET_SOURCES = {
    "ADC-approved": "Wiley, doi:10.1002/cac2.12517",
    "ADC-trials": "EJC, doi:10.1016/j.ejca.2023.113342",
    "ADC-withdrawn": "FDA records",
    "bispecific-antibodies-approved": "FDA/EMA approvals",
    "cancer-driver-genes": "Bailey et al. 2018, Cell",
    "cancer-driver-variants": "Bailey et al. 2018, Cell",
    "cancer-surfaceome": "Hu et al. 2021, Nature Cancer (TCSA L3)",
    "cancer-testis-antigens": "CTpedia, CTexploreR, daSilva2017 + HPA v23",
    "CAR-T-approved": "FDA approvals",
    # class1-mhc-presentation-pathway and interferon-response merged into gene-sets.csv
    "housekeeping-genes": "Eisenberg & Levanon 2013",
    "gene-sets": "Pre-resolved gene sets (immune, oncogenic, DNA repair, MHC1 presentation, IFN response)",
    "multispecific-tcell-engager-trials": "Literature curation 2024",
    "pan-cancer-expression": "HPA v23 (nTPM) + GDC/STAR (median TPM), 33 TCGA types",
    "radioligand-targets": "Literature curation 2026",
    "surface-proteins": "Bausch-Fluck et al. 2018, PNAS (SURFY/CSPA)",
    "TCR-T-approved": "FDA approvals",
    "TCR-T-trials": "Literature curation 2024",
    "disease-state-rules": "Per-cancer narrative rule catalog (#202)",
    "narrative-gene-sets": "Named gene sets for #202 disease-state rules",
    "degenerate-subtype-pairs": "Subtype disambiguation catalog (#198)",
    "fusion-surrogate-expression": "Fusion-surrogate gene catalog (#198)",
    "rare-cancer-rna-surrogates": "Rare-cancer RNA-surrogate hypothesis rules",
    "rare-cancer-fusion-rules": "Rare-cancer direct-fusion hypothesis rules",
    "fusion-expression-effects": "Fusion downstream-expression consistency rules",
    "mutation-expression-effects": "Mutation/CNV downstream-expression hypothesis rules",
}


_GENERIC_OUTPUT_NAME_PARTS = {
    "",
    "sample",
    "input",
    "expression",
    "gene-expression",
    "gene_expression",
    "gene-expression.csv",
    "gene_expression_salmon",
    "transcript_expression_salmon",
    "rna_stringtie_gene_expression",
    "gene_abundance",
    "abundance",
    "quant",
    "quant.gene_tpm",
    "pipeline_results",
    "mcdb-workflow_results",
    "fda-submission",
    "analysis",
    "results",
    "processed",
    "salmon_rich_quant",
}


_PREFERRED_SAMPLE_ID_PATTERNS = [
    re.compile(r"(?i)\b(pfo\d{3,})\b"),
    re.compile(r"(?i)\b(rs)\b"),
    re.compile(r"\b(TL-\d{2}-[A-Z0-9]+)\b"),
    re.compile(r"\b(BG\d{5,})\b"),
    re.compile(r"\b(PSNLDx\d+)\b", re.IGNORECASE),
]


_CLINICAL_GROUP_ORDER = {
    "Carcinomas and epithelial tumors": 0,
    "Sarcoma, bone, and soft-tissue tumors": 1,
    "Hematologic malignancies": 2,
    "Neuroendocrine and neural-crest tumors": 3,
    "CNS tumors": 4,
    "Embryonal and blastemal tumors": 5,
    "Other pediatric solid tumors": 6,
    "Endocrine tumors": 7,
    "Melanoma": 8,
    "Germ-cell tumors": 9,
    "Salivary tumors": 10,
}


_MT_EXPECTED_MISSING_PREPS = frozenset({"poly_a", "exome_capture"})


# Genes annotated in the therapy_response AR_signaling *up* panel but
# also core ISGs — used to tag per-gene surface-target fold-changes as
# "IFN-driven" when the IFN_response axis is active.
_CORE_ISG_SURFACE = frozenset(
    {
        "HLA-A",
        "HLA-B",
        "HLA-C",
        "HLA-F",
        "HLA-E",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "HLA-DRA",
        "HLA-DRB1",
        "B2M",
        "TAP1",
        "TAP2",
        "STAT1",
        "IRF1",
        "ISG15",
        "IFIT1",
        "IFIT3",
        "MX1",
        "OAS1",
        "OAS2",
        "CXCL9",
        "CXCL10",
    }
)


# ── Output-directory lock (#82) ─────────────────────────────────────────
#
# Two concurrent ``analyze`` invocations pointed at the same
# ``--output-dir`` would happily overwrite each other's artifacts
# because ``_clean_prefix_outputs`` wipes stale files at start and both
# runs race to write to the same filenames. The result is a silently
# inconsistent report (figures from one run, markdowns from the other).
#
# Cheap fix: write an advisory ``.trufflepig.lock`` with the runner's
# pid + start time. A second invocation into the same directory while
# the lock-owner is still alive bails out with a clear error directing
# the user to ``--force`` or a different ``--output-dir``.
#
# Not a true concurrency guarantee — a race still exists between the
# stale-lock unlink and the new write — but the common accidental
# double-launch case is caught and diagnosed instead of silently
# corrupting the output.
_LOCKFILE_NAME = ".trufflepig.lock"


_TX_HEADER_TOKENS = frozenset(
    {
        "name",
        "target_id",
        "transcript_id",
        "transcript",
        "transcriptid",
        "targetid",
        "effectivelength",
        "numreads",
    }
)


_GENE_HEADER_TOKENS = frozenset(
    {
        "gene",
        "gene symbol",
        "gene_symbol",
        "genesymbol",
        "geneid",
        "gene_id",
        "ensembl_gene_id",
    }
)


# When ``--no-figures`` is set, ``_analyze_body`` rebinds every plot_*
# attribute it can reach to a no-op for the duration of the call.
# Each rebinding is appended to this queue so ``analyze()``'s
# ``finally`` clause can restore the originals before returning —
# important because a second invocation in the same process (tests,
# batch runners, service mode) would otherwise inherit the no-op
# state and silently skip figure generation.
_NOOP_PLOT_RESTORE_QUEUE: list[tuple[object, str, object]] = []


_TEMPLATE_PRIMARY_COMPATIBILITY = {
    "met_adrenal": ("adrenal",),
    "met_bone": ("bone",),
    "met_brain": ("brain", "cerebr", "cns"),
    "met_liver": ("liver",),
    "met_lung": ("lung",),
    "met_lymph_node": ("lymph_node", "lymph", "tonsil", "thymus", "spleen"),
    "met_peritoneal": ("peritone", "mesothelial", "appendix"),
    "met_skin": ("skin",),
    "met_soft_tissue": (
        "soft_tissue",
        "smooth_muscle",
        "adipose",
        "skeletal_muscle",
        "vascular",
    ),
}


_MET_SITE_TISSUE_TO_HINT = {
    "adrenal_gland": "adrenal",
    "bone_marrow": "bone",
    "cerebellum": "brain",
    "cerebral_cortex": "brain",
    "hippocampal_formation": "brain",
    "amygdala": "brain",
    "basal_ganglia": "brain",
    "hypothalamus": "brain",
    "midbrain": "brain",
    "choroid_plexus": "brain",
    "spinal_cord": "brain",
    "liver": "liver",
    "lung": "lung",
    "lymph_node": "lymph_node",
    "skin": "skin",
}


_MET_TEMPLATE_TO_SITE_HINT = {
    "met_adrenal": "adrenal",
    "met_bone": "bone",
    "met_brain": "brain",
    "met_liver": "liver",
    "met_lung": "lung",
    "met_lymph_node": "lymph_node",
    "met_peritoneal": "peritoneal",
    "met_skin": "skin",
    "met_soft_tissue": "soft_tissue",
}


_WEAK_MET_SITE_WARNING = "Metastatic-site evidence below template-specific threshold"


_CHANNEL_DISPLAY_LABELS = {
    "pan_cancer_signature_ranker": "Pan-cancer signature ranker",
    "fused_evidence": "Fused evidence model",
    "lineage_panel": "Lineage marker panel",
    "learned_expression_classifier": "Learned expression classifier",
    "composition_reference": "Coarse composition reference",
    "exact_expression_reference": "Exact expression reference",
    "deconvolved_tumor_reference": "Deconvolved tumor reference",
    "marker_program": "Marker-program coherence",
    "purity_attribution": "Purity/background attribution",
    "rare_fusion_anchor": "Rare marker/fusion anchor",
    "contrast_discriminator": "Local contrast discriminator",
}


# A lineage gene whose per-gene purity ratio (sample ÷ TCGA reference) is a low
# outlier but which is still expressed at a real TPM is a reference-scaling
# artifact — its TCGA reference is very high — NOT evidence the tumor lost the
# gene (#85.2). Narrating CDK4 at 101 TPM as "de-differentiated" contradicts the
# therapy tables that show it highly expressed. Only a gene that is BOTH a
# low-ratio outlier AND expressed below this floor reads as possible loss.
_LINEAGE_EXPRESSED_TPM_FLOOR = 10.0
