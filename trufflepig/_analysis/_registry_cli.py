"""Dataset metadata and cancer-type registry inspection commands."""

from typing import Any

from pirlygenes.gene_sets_cancer import cancer_therapy_targets
from trufflepig.reference import cancer_types
from ..plot import (
    CANCER_TYPE_ALIASES,
    CANCER_TYPE_NAMES,
)
from ..reporting import filter_current_therapy_targets

from ._facade import main_attr
from ._constants import (
    _CLINICAL_GROUP_ORDER,
    _DATASET_SOURCES,
    named,
)


@named("data")
def print_dataset_info():
    """List all bundled datasets with row counts and sources."""
    import pandas as pd

    from pirlygenes.load_dataset import get_all_csv_paths

    total_size = 0
    print("\nBundled datasets (shipped with pip install, no downloads needed):\n")
    print(f"  {'Dataset':<40s} {'Rows':>6s}  {'Size':>8s}  Source")
    print(f"  {'─' * 40}  {'─' * 6}  {'─' * 8}  {'─' * 40}")
    for csv_path in get_all_csv_paths():
        df = pd.read_csv(str(csv_path))
        name = csv_path.name.removesuffix(".gz").removesuffix(".csv")
        size = csv_path.stat().st_size
        total_size += size
        if size >= 1024 * 1024:
            size_str = "%.1f MB" % (size / 1024 / 1024)
        else:
            size_str = "%.0f KB" % (size / 1024)
        source = _DATASET_SOURCES.get(name, "")
        print(f"  {name:<40s} {len(df):>6d}  {size_str:>8s}  {source}")
    print(f"\n  Total: {total_size / 1024 / 1024:.1f} MB\n")

    # Cancer types
    types = cancer_types()
    print(f"  Cancer types ({len(types)}):\n")
    print(f"  {'Code':<6s}  {'Full name':<45s}  Aliases")
    print(f"  {'─' * 6}  {'─' * 45}  {'─' * 30}")
    # Build reverse alias map: code -> [aliases]
    code_to_aliases = {}
    for alias, code in CANCER_TYPE_ALIASES.items():
        code_to_aliases.setdefault(code, []).append(alias)
    for code in types:
        full_name = CANCER_TYPE_NAMES.get(code, "")
        aliases = ", ".join(sorted(code_to_aliases.get(code, [])))
        print(f"  {code:<6s}  {full_name:<45s}  {aliases}")
    print()


def clinical_group_for_row(row) -> str:
    """Map a registry row to its reader-facing clinical group.

    Sarcoma membership routes through the canonical
    ``tumor_type_ontology.is_sarcoma_code`` (i.e. pirlygenes'
    ``sarcoma_lineage_codes()``) rather than a hardcoded SARC_* allowlist,
    so new sarcoma subtypes are grouped correctly without a trufflepig edit.
    """
    from ..tumor_type_ontology import is_sarcoma_code

    getter = row.get if hasattr(row, "get") else (lambda k, d=None: row[k])
    family_value = str(getter("family", "") or "").strip()
    code = str(getter("code", "") or "").strip()
    if family_value.startswith("carcinoma-") or code in {"NUTM", "THYM"}:
        return "Carcinomas and epithelial tumors"
    if is_sarcoma_code(code) or family_value in {
        "sarcoma",
        "pediatric-bone",
        "pediatric-soft",
    }:
        return "Sarcoma, bone, and soft-tissue tumors"
    if family_value.startswith("heme-"):
        return "Hematologic malignancies"
    if family_value in {"neuroendocrine", "net", "pediatric-net"}:
        return "Neuroendocrine and neural-crest tumors"
    if family_value in {"cns", "pediatric-cns"}:
        return "CNS tumors"
    if family_value in {"embryonal", "pediatric-embryonal"}:
        return "Embryonal and blastemal tumors"
    if family_value.startswith("pediatric-"):
        return "Other pediatric solid tumors"
    if family_value == "endocrine":
        return "Endocrine tumors"
    if family_value == "melanoma":
        return "Melanoma"
    if family_value == "germ-cell":
        return "Germ-cell tumors"
    if family_value in {"salivary"}:
        return "Salivary tumors"
    return family_value or "Other"


@named("cancers")
def print_cancer_registry(
    family: str | None = None,
    tissue: str | None = None,
    show_all: bool = True,
    details: bool = False,
):
    """List cancer types in the registry with data-availability columns.

    :param family: Restrict to one family (e.g. "sarcoma", "heme-myeloid", "net").
    :param tissue: Restrict to one primary tissue (e.g. "bone", "lymph_node").
    :param show_all: Show full registry including rows without expression data.
    :param details: Print per-row expression and curation provenance.
    """
    from collections import defaultdict

    from trufflepig.cancer_ontology import cancer_type_registry
    from pirlygenes.gene_sets_cancer import (

        cancer_biomarker_genes,

    )

    from trufflepig.reference import (

        tcga_deconvolved_expression, subtype_deconvolved_expression,

    )
    from pirlygenes.load_dataset import get_data

    registry_df = cancer_type_registry()
    df = registry_df
    if family:
        df = df[df["family"] == family]
    if tissue:
        df = df[df["primary_tissue"] == tissue]
    if df.empty:
        print("No registry entries match the given filters.")
        return

    tcga_deconv = tcga_deconvolved_expression()
    tcga_codes = (
        set(tcga_deconv["cancer_code"].unique()) if tcga_deconv is not None else set()
    )
    sub_deconv = subtype_deconvolved_expression()
    expression_sources_by_code = defaultdict(set)
    exact_expression_sources_by_code = defaultdict(set)
    child_subtype_refs_by_parent = defaultdict(set)
    canonical_code_by_upper = {
        str(row["code"]).strip().upper(): str(row["code"]).strip()
        for _, row in registry_df.iterrows()
        if str(row["code"]).strip()
    }

    def _canonical_code(value):
        code = str(value).strip()
        return canonical_code_by_upper.get(code.upper(), code)

    def _source_cohort_values(frame):
        # Deconvolved-expression frames may omit ``source_cohort`` (the TCGA
        # deconvolved reference carries no per-cohort provenance), so guard
        # the column rather than relying on a DataFrame ``.get`` default.
        if "source_cohort" not in frame.columns:
            return set()
        return {
            str(v)
            for v in frame["source_cohort"].dropna().unique()
            if str(v).strip()
        }

    parent_by_code = {
        str(row["code"]).strip(): _parent
        for _, row in registry_df.iterrows()
        for _parent in [str(row.get("parent_code") or "").strip()]
        if str(row["code"]).strip()
    }
    if tcga_deconv is not None:
        for code, group_df in tcga_deconv.groupby("cancer_code"):
            code_s = _canonical_code(code)
            sources = _source_cohort_values(group_df)
            expression_sources_by_code[code_s].update(sources)
            exact_expression_sources_by_code[code_s].update(sources)
    if sub_deconv is not None and "subtype" in sub_deconv.columns:
        for code, group_df in sub_deconv.groupby("cancer_code"):
            code_s = _canonical_code(code)
            sources = _source_cohort_values(group_df)
            nonblank_subtype = group_df["subtype"].fillna("").astype(str).str.strip()
            if nonblank_subtype.eq("").all():
                expression_sources_by_code[code_s].update(sources)
                exact_expression_sources_by_code[code_s].update(sources)
                parent = parent_by_code.get(code_s, "")
                if parent:
                    child_subtype_refs_by_parent[parent].add(code_s)
        for subtype, group_df in sub_deconv.dropna(subset=["subtype"]).groupby(
            "subtype"
        ):
            subtype_s = _canonical_code(subtype)
            if not subtype_s or subtype_s.lower() == "nan":
                continue
            sources = _source_cohort_values(group_df)
            expression_sources_by_code[subtype_s].update(sources)
            exact_expression_sources_by_code[subtype_s].update(sources)
            parent = parent_by_code.get(subtype_s, "")
            if not parent and "_" in subtype_s:
                parent = subtype_s.split("_", 1)[0]
            if parent:
                child_subtype_refs_by_parent[parent].add(subtype_s)

    def _count_by_code(dataset_name, column):
        try:
            data = get_data(dataset_name)
        except Exception:
            return {}
        if column not in data.columns:
            return {}
        return data[column].dropna().astype(str).value_counts().to_dict()

    lineage_counts = _count_by_code("lineage-genes", "Cancer_Type")
    matched_normal_counts = defaultdict(int)
    for dataset_name in (
        "tumor-up-vs-matched-normal",
        "heme-tumor-up-vs-matched-normal",
    ):
        for code, count in _count_by_code(dataset_name, "cancer_code").items():
            matched_normal_counts[code] += int(count)
    therapy_axis_counts = defaultdict(int)
    try:
        therapy_axes = get_data("therapy-response-signatures")
        for value in therapy_axes.get("cancer_context", []).dropna():
            for part in str(value).split(";"):
                code = part.strip()
                if code and code != "pan_cancer":
                    therapy_axis_counts[code] += 1
    except Exception:
        pass

    def _safe_count(fn, *args, **kwargs):
        try:
            return len(fn(*args, **kwargs) or [])
        except Exception:
            return 0

    def _clean(value):
        """Normalise pandas NaN / blank / 'nan' to the empty string."""
        if value is None:
            return ""
        s = str(value).strip()
        if s.lower() == "nan":
            return ""
        return s

    def _resolve_lookup(row):
        """Hierarchical key-genes lookup.

        Prefers the explicit ``subtype_key`` column when non-empty
        (e.g. SARC_LMS -> SARC + 'leiomyosarcoma'). Falls back to the
        code-suffix heuristic only when the code abbreviation already
        matches the key-genes subtype literally (SARC_GIST -> 'gist');
        otherwise returns the code itself with no subtype so the
        lookup falls back to the parent's full-panel union."""
        code = _clean(row["code"])
        parent_code = _clean(row.get("parent_code"))
        subtype_key = _clean(row.get("subtype_key"))
        if subtype_key and parent_code:
            return parent_code, subtype_key
        if parent_code and code.startswith(parent_code + "_"):
            suffix = code[len(parent_code) + 1 :].lower()
            if suffix:
                return parent_code, suffix
        return code, None

    def _source_label(value):
        source = _clean(value)
        labels = {
            "BEATAML_OHSU_2022": "BeatAML OHSU 2022",
            "GSE118014_ALVAREZ_2018": "GEO GSE118014",
            "GSE299759_MEIJER_2026": "GEO GSE299759",
            "GSE75885_DELESPAUL_2017": "GEO GSE75885",
            "ICGC": "ICGC",
            "LITERATURE_CURATED": "curated literature",
            "MMRF_COMMPASS": "MMRF CoMMpass",
            "TARGET_ALL_2018": "TARGET ALL 2018",
            "TARGET_NBL_2018": "TARGET NBL 2018",
            "TARGET_OS_2020": "TARGET OS 2020",
            "TARGET_RMS_2014": "TARGET RMS 2014",
            "TARGET_RT_2017": "TARGET rhabdoid 2017",
            "TARGET_AML_2018": "TARGET AML 2018",
            "TARGET_UNSPECIFIED": "TARGET",
            "TARGET_WT_2015": "TARGET Wilms 2015",
            "SCLC_UCOLOGNE_2015": "SCLC UCologne 2015",
            "TCGA_BRCA_PAM50": "TCGA BRCA PAM50",
            "TCGA_HNSC": "TCGA HNSC",
            "TCGA_HNSC_HPV": "TCGA HNSC HPV strata",
            "TCGA_LUAD": "TCGA LUAD",
            "TCGA_LUAD_MUT": "TCGA LUAD mutation strata",
            "TCGA_XENA_TOIL": "TCGA/Xena/TOIL",
            "TREEHOUSE_POLYA_25_01": "Treehouse v25.01 PolyA",
            "TREEHOUSE_RIBOD_25_01": "Treehouse v25.01 RiboD",
            "TREEHOUSE_v25.01": "Treehouse v25.01",
        }
        return labels.get(source, source or "unknown")

    def _source_prefix(value):
        source = _clean(value)
        prefixes = {
            "BEATAML_OHSU_2022": "BeatAML",
            "GSE118014_ALVAREZ_2018": "GEO",
            "GSE299759_MEIJER_2026": "GEO",
            "GSE75885_DELESPAUL_2017": "GEO",
            "ICGC": "ICGC",
            "MMRF_COMMPASS": "CoMMpass",
            "SCLC_UCOLOGNE_2015": "UCologne",
            "TARGET_ALL_2018": "TARGET",
            "TARGET_AML_2018": "TARGET",
            "TARGET_NBL_2018": "TARGET",
            "TARGET_OS_2020": "TARGET",
            "TARGET_RMS_2014": "TARGET",
            "TARGET_RT_2017": "TARGET",
            "TARGET_UNSPECIFIED": "TARGET",
            "TARGET_WT_2015": "TARGET",
            "TCGA_BRCA_PAM50": "TCGA/PAM50",
            "TCGA_HNSC": "TCGA",
            "TCGA_HNSC_HPV": "TCGA/HPV",
            "TCGA_LUAD": "TCGA",
            "TCGA_LUAD_MUT": "TCGA/mut",
            "TCGA_XENA_TOIL": "TCGA",
            "TREEHOUSE_POLYA_25_01": "Treehouse",
            "TREEHOUSE_RIBOD_25_01": "Treehouse/RiboD",
            "TREEHOUSE_v25.01": "Treehouse",
        }
        return prefixes.get(source, source or "unknown")

    def _family_label(value):
        family_value = _clean(value)
        labels = {
            "carcinoma-breast": "breast carcinomas",
            "carcinoma-gi": "gastrointestinal carcinomas",
            "carcinoma-gu": "genitourinary / gynecologic carcinomas",
            "carcinoma-head-neck": "head and neck carcinomas",
            "carcinoma-lung": "lung carcinomas",
            "carcinoma-mesothelial": "mesothelial tumors",
            "cns": "adult CNS tumors",
            "endocrine": "endocrine tumors",
            "germ-cell": "germ-cell tumors",
            "heme-bcell": "B-cell malignancies",
            "heme-myeloid": "myeloid malignancies",
            "heme-plasma": "plasma-cell malignancies",
            "heme-tcell": "T-cell malignancies",
            "melanoma": "melanoma",
            "neuroendocrine": "neuroendocrine tumors",
            "embryonal": "embryonal / blastemal tumors",
            "net": "neuroendocrine tumors",
            "pediatric-bone": "pediatric bone tumors",
            "pediatric-cns": "pediatric CNS tumors",
            "pediatric-embryonal": "pediatric embryonal tumors",
            "pediatric-eye": "pediatric eye tumors",
            "pediatric-liver": "pediatric liver tumors",
            "pediatric-net": "pediatric neural-crest tumors",
            "pediatric-soft": "pediatric soft-tissue tumors",
            "rare": "rare epithelial / notochord tumors",
            "salivary": "salivary gland tumors",
            "sarcoma": "adult / refined sarcoma labels",
            "thymic": "thymic tumors",
        }
        return labels.get(family_value, family_value.replace("-", " ") or "other")

    def _expression_label(code):
        labels = []
        if code in tcga_codes:
            labels.append(f"TCGA:{code}")
        for source in sorted(exact_expression_sources_by_code.get(code, set())):
            prefix = _source_prefix(source)
            label = f"{prefix}:{code}"
            if label not in labels:
                labels.append(label)
        if code in child_subtype_refs_by_parent:
            labels.append(f"{len(child_subtype_refs_by_parent[code])} child refs")
        return "; ".join(labels) if labels else "none"

    def _exact_expression_source_label(code):
        sources = sorted(exact_expression_sources_by_code.get(code, set()))
        return "; ".join(_source_label(source) for source in sources) or "-"

    def _expression_source_label(code):
        sources = set(expression_sources_by_code.get(code, set()))
        for child_code in child_subtype_refs_by_parent.get(code, set()):
            sources.update(expression_sources_by_code.get(child_code, set()))
        sources = sorted(sources)
        return "; ".join(_source_label(source) for source in sources) or "-"

    def _curation_source_label(row):
        source = _source_label(row.get("source_cohort"))
        pmid = _clean(row.get("source_pmid"))
        if pmid:
            return f"{source}; {pmid}"
        return source

    _clinical_group = clinical_group_for_row
    group_order = _CLINICAL_GROUP_ORDER

    def _group_sort_key(group):
        return group_order.get(str(group), 99)

    def _clip(value, width):
        text = "" if value is None else str(value).rstrip()
        if not text.strip():
            text = "-"
        if len(text) <= width:
            return text
        if width <= 1:
            return text[:width]
        return text[: width - 1] + "."

    def _row(cells, widths, aligns=None):
        aligns = aligns or ["<"] * len(cells)
        parts = []
        for value, width, align in zip(cells, widths, aligns):
            clipped = _clip(value, width)
            parts.append(f"{clipped:{align}{width}}")
        return "  ".join(parts).rstrip()

    def _rule(widths):
        return "  ".join("-" * width for width in widths)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        code = _clean(row["code"])
        lookup_code, subtype = _resolve_lookup(row)
        if subtype is not None:
            bm_count = _safe_count(cancer_biomarker_genes, lookup_code, subtype=subtype)
            tg_df = main_attr("cancer_therapy_targets", cancer_therapy_targets)(lookup_code, subtype=subtype)
        else:
            bm_count = _safe_count(cancer_biomarker_genes, lookup_code)
            tg_df = main_attr("cancer_therapy_targets", cancer_therapy_targets)(lookup_code) if code else None
        tg_df = main_attr("filter_current_therapy_targets", filter_current_therapy_targets)(tg_df)
        tg_count = 0 if tg_df is None else len(tg_df)
        expression = _expression_label(code)
        parent = _clean(row.get("parent_code"))
        lineage_count = int(lineage_counts.get(code, 0))
        matched_normal_count = int(matched_normal_counts.get(code, 0))
        therapy_axis_count = int(therapy_axis_counts.get(code, 0))

        if not show_all and expression == "none" and not bm_count and not tg_count:
            continue

        records.append(
            {
                "group": _clinical_group(row),
                "family": _clean(row.get("family")),
                "is_child": bool(parent),
                "code": code,
                "parent": parent or "-",
                "name": _clean(row.get("name")),
                "tissue": _clean(row.get("primary_tissue")),
                "template": _clean(row.get("primary_template")),
                "expression": expression,
                "expression_source": _expression_source_label(code),
                "exact_expression_source": _exact_expression_source_label(code),
                "biomarkers": bm_count,
                "targets": tg_count,
                "lineage": lineage_count,
                "matched_normal": matched_normal_count,
                "therapy_axes": therapy_axis_count,
                "curation_source": _curation_source_label(row),
            }
        )

    print(f"\nCancer-type registry — {len(records)} entries\n")
    print("Legend:")
    print("  Expr ref: source-qualified numeric expression context, e.g. TCGA:SARC or Treehouse:SARC_SYN.")
    print("            Cancer codes stay unprefixed; source prefixes only describe the expression reference.")
    print(
        "  External normal reference means lineage-normal markers from a reference panel "
        "(not a normal sample from this patient); Response means therapy-response axis rows."
    )
    print("  Parent rows are coarse/default reference scopes; child rows are refined labels.")
    print("  Curation source is separate from expression data; pass --details to print row-level provenance.\n")

    coverage_fields = [
        ("Expression ref", lambda r: r["expression"] != "none"),
        ("Biomarkers", lambda r: r["biomarkers"] > 0),
        ("Targets", lambda r: r["targets"] > 0),
        ("Lineage", lambda r: r["lineage"] > 0),
        ("External normal reference", lambda r: r["matched_normal"] > 0),
        ("Response axes", lambda r: r["therapy_axes"] > 0),
    ]
    print("Coverage audit:")
    audit_widths = [24, 10, 10]
    print(_row(["Layer", "With data", "Missing"], audit_widths, ["<", ">", ">"]))
    print(_rule(audit_widths))
    for label, predicate in coverage_fields:
        have = sum(1 for record in records if predicate(record))
        print(_row([label, have, len(records) - have], audit_widths, ["<", ">", ">"]))

    expression_source_examples = defaultdict(list)
    for record in records:
        for source in record["exact_expression_source"].split("; "):
            if source and source != "-":
                expression_source_examples[source].append(record["code"])
    if expression_source_examples:
        print("\nExpression sources represented by exact row refs:")
        for source, codes in sorted(expression_source_examples.items()):
            examples = ", ".join(codes[:8])
            suffix = "" if len(codes) <= 8 else f", ... (+{len(codes) - 8})"
            print(f"- {source}: {len(codes)} rows ({examples}{suffix})")

    gap_rows = []
    for group_name in sorted({r["group"] for r in records}, key=_group_sort_key):
        group_records = [r for r in records if r["group"] == group_name]
        missing_expression = [r["code"] for r in group_records if r["expression"] == "none"]
        missing_targets = [r["code"] for r in group_records if r["targets"] == 0]
        missing_biomarkers = [r["code"] for r in group_records if r["biomarkers"] == 0]
        if missing_expression or missing_targets or missing_biomarkers:
            gap_rows.append(
                [
                    group_name,
                    len(missing_expression),
                    ", ".join(missing_expression[:10])
                    + (f", ... (+{len(missing_expression) - 10})" if len(missing_expression) > 10 else ""),
                    len(missing_biomarkers),
                    len(missing_targets),
                ]
            )
    if gap_rows:
        print("\nMissing-data focus:")
        for row in gap_rows:
            group_name, no_expr, gap_examples, no_biomarkers, no_targets = row
            print(
                f"- {group_name}: no expr {no_expr}, no biomarkers "
                f"{no_biomarkers}, no targets {no_targets}; expr gaps: "
                f"{gap_examples or '-'}"
            )

    records = sorted(
        records,
        key=lambda r: (
            _group_sort_key(r["group"]),
            r["family"],
            r["is_child"],
            r["code"],
        ),
    )
    current_group = None
    row_widths = [18, 8, 27, 10, 7, 7, 6, 8, 16, 36]
    row_aligns = ["<", "<", "<", ">", ">", ">", ">", ">", "<", "<"]
    current_family = None
    show_family_sections = False
    for record in records:
        if record["group"] != current_group:
            current_group = record["group"]
            group_records = [r for r in records if r["group"] == current_group]
            family_values = sorted({r["family"] for r in group_records})
            families = ", ".join(f"{f} ({_family_label(f)})" for f in family_values)
            show_family_sections = len(family_values) > 1
            current_family = None
            print(f"\nClinical group: {current_group} ({len(group_records)} entries)")
            print(f"Families: {families}")
            parent_rows = [
                r
                for r in group_records
                if any(child["parent"] == r["code"] for child in group_records)
            ]
            if parent_rows:
                print("Parent scopes:")
                for parent_row in parent_rows:
                    child_codes = [
                        child["code"]
                        for child in group_records
                        if child["parent"] == parent_row["code"]
                    ]
                    examples = ", ".join(child_codes[:8])
                    suffix = (
                        ""
                        if len(child_codes) <= 8
                        else f", ... (+{len(child_codes) - 8})"
                    )
                    print(
                        f"  {parent_row['code']}: fallback parent for "
                        f"{len(child_codes)} refined labels ({examples}{suffix})"
                    )
            print(
                _row(
                    [
                        "Code",
                        "Parent",
                        "Expr ref",
                        "Biomarkers",
                        "Targets",
                        "Lineage",
                        "Normal",
                        "Response",
                        "Tissue",
                        "Name",
                    ],
                    row_widths,
                    row_aligns,
                )
            )
            print(_rule(row_widths))

        if show_family_sections and record["family"] != current_family:
            current_family = record["family"]
            print(f"[{current_family}] {_family_label(current_family)}")

        code_display = (
            f"  {record['code']}" if record["parent"] != "-" else record["code"]
        )
        print(
            _row(
                [
                    code_display,
                    record["parent"],
                    record["expression"],
                    record["biomarkers"],
                    record["targets"],
                    record["lineage"],
                    record["matched_normal"],
                    record["therapy_axes"],
                    record["tissue"],
                    record["name"],
                ],
                row_widths,
                row_aligns,
            )
        )
        if details:
            print(
                "  "
                + _clip(record["code"], 18).ljust(18)
                + "  expression data="
                + _clip(record["expression_source"], 52)
                + "; exact="
                + _clip(record["exact_expression_source"], 36)
                + "; curation="
                + _clip(record["curation_source"], 48)
            )
    print()
