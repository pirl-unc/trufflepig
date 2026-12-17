# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Machine-readable RNA tumor purity evidence export (``openvax2.purity_evidence.v1``).

Packages the existing :func:`trufflepig.tumor_purity.estimate_tumor_purity` output
into a specimen- and aliquot-scoped JSON record interoperable with OpenVax
consumers (``openvax/openvax#7``, ``openvax/vaxrank#991``, ``pirl-unc/trufflepig#209``).

This module performs no new purity estimation; it preserves the RNA-derived
quantity and units, estimator version, interval semantics, component signals,
calibration/fallback provenance, and lineage/quality caveats without relabeling
RNA tumor content as DNA cellularity or averaging across aliquots.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .version import __version__

PURITY_EVIDENCE_SCHEMA = "openvax2.purity_evidence.v1"
PURITY_EVIDENCE_SCHEMA_VERSION = 1


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _file_sha256(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        path = Path(path_str).expanduser()
        if not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _summarize_components(purity_result: Mapping[str, Any]) -> dict[str, Any]:
    raw_components = purity_result.get("components")
    components: Mapping[str, Any] = raw_components if isinstance(raw_components, Mapping) else {}
    out: dict[str, Any] = {}

    for name in ("signature", "lineage"):
        sub = components.get(name)
        if not isinstance(sub, Mapping):
            continue
        entry: dict[str, Any] = {}
        for key in ("purity", "lower", "upper", "stability", "concordance", "detection_fraction", "support_factor"):
            val = _opt_float(sub.get(key))
            if val is not None:
                entry[key] = round(val, 4)
        genes = sub.get("genes")
        if isinstance(genes, Sequence) and not isinstance(genes, (str, bytes)):
            entry["n_genes"] = len(genes)
        winning = _opt_str(sub.get("winning_subtype"))
        if winning:
            entry["winning_subtype"] = winning
        if entry:
            out[name] = entry

    for key in ("stromal", "immune"):
        sub = components.get(key)
        if isinstance(sub, Mapping):
            enrichment = _opt_float(sub.get("enrichment"))
            n_genes = sub.get("n_genes")
            entry = {}
            if enrichment is not None:
                entry["enrichment"] = round(enrichment, 4)
            if isinstance(n_genes, int) and not isinstance(n_genes, bool):
                entry["n_genes"] = n_genes
            if entry:
                out[key] = entry

    est_purity = _opt_float(components.get("estimate_purity"))
    if est_purity is not None:
        out["estimate_purity"] = round(est_purity, 4)

    raw_decomp = components.get("decomposition")
    if isinstance(raw_decomp, Mapping):
        decomp_summary: dict[str, Any] = {}
        for key in ("purity", "lower", "upper", "residual_fraction", "tumor_fraction"):
            val = _opt_float(raw_decomp.get(key))
            if val is not None:
                decomp_summary[key] = round(val, 4)
        if decomp_summary:
            out["decomposition"] = decomp_summary

    raw_integ = components.get("integration")
    if isinstance(raw_integ, Mapping):
        src = _opt_str(raw_integ.get("source"))
        if src:
            out["integration_source"] = src
        if isinstance(raw_integ.get("signature_deprioritized"), bool):
            out["signature_deprioritized"] = raw_integ["signature_deprioritized"]

    widen = _opt_float(purity_result.get("ci_widening_factor"))
    if widen is not None:
        out["ci_widening_factor"] = round(widen, 3)

    return out


def build_purity_evidence_estimate(
    purity_result: Mapping[str, Any],
    *,
    specimen_id: str,
    aliquot_id: str | None = None,
    fraction: str | None = None,
    collection_timepoint: str | None = None,
    anatomic_region: str | None = None,
    patient_id: str | None = None,
    preservation: str | None = None,
    sample_context: Any = None,
    clinical_context: Any = None,
    source_uri: str | None = None,
    source_format: str = "trufflepig.estimate_tumor_purity",
    source_sha256: str | None = None,
    generated_at: str | None = None,
    estimate_id: str | None = None,
    assay: str = "rna_bulk",
    trufflepig_version: str | None = None,
) -> dict[str, Any]:
    """Build one ``openvax2.purity_evidence.v1`` estimate dict from ``estimate_tumor_purity`` output.

    Parameters
    ----------
    purity_result : Mapping[str, Any]
        Return dictionary from :func:`trufflepig.tumor_purity.estimate_tumor_purity`
        (or ``analysis["purity"]`` after sample-context / decomposition reconciliation).
    specimen_id : str
        Biological specimen identifier shared across assays.
    aliquot_id : str, optional
        Aliquot identifier distinguishing separate extractions or enrichments
        (e.g. unsorted bulk vs. flow-sorted tumor aliquot).
    fraction : str, optional
        Enrichment/fraction label (e.g. ``"unsorted_bulk"``, ``"epcam_flow_sorted_tumor"``).
    collection_timepoint : str, optional
        Collection timepoint or ISO date; falls back to ``clinical_context.specimen.collected_at``.
    anatomic_region : str, optional
        Biopsy/resection site; falls back to ``clinical_context.specimen.site``.
    patient_id : str, optional
        Optional patient identifier.
    preservation : str, optional
        Sample preservation (e.g. ``"fresh_frozen"``, ``"ffpe"``); falls back to
        ``sample_context.preservation`` when present and known.
    sample_context : SampleContext, optional
        Optional upstream :class:`trufflepig.sample_context.SampleContext` for preservation
        and library-prep caveats.
    clinical_context : ClinicalContext, optional
        Optional :class:`trufflepig.clinical_context.ClinicalContext` for specimen metadata.
    source_uri : str, optional
        URI or path of the upstream expression table or Trufflepig output artifact.
    source_format : str
        Artifact format tag for the provenance receipt.
    source_sha256 : str, optional
        Explicit SHA-256 hex digest; computed automatically when ``source_uri`` is a local file.
    generated_at : str, optional
        ISO-8601 UTC timestamp; defaults to current UTC time.
    estimate_id : str, optional
        Unique identifier within a ``PurityEvidenceRecord``.
    assay : str
        Assay type (default ``"rna_bulk"``).
    trufflepig_version : str, optional
        Estimator version override (defaults to :data:`trufflepig.version.__version__`).

    Returns
    -------
    dict[str, Any]
        Estimate object conforming to ``openvax2.purity_evidence.v1``.
    """
    if not isinstance(purity_result, Mapping):
        raise TypeError("purity_result must be a mapping")

    spec_id = _opt_str(specimen_id)
    if not spec_id:
        raise ValueError("specimen_id must be non-empty")

    clin_spec = getattr(clinical_context, "specimen", None)
    eff_timepoint = _opt_str(collection_timepoint) or _opt_str(getattr(clin_spec, "collected_at", None))
    eff_region = _opt_str(anatomic_region) or _opt_str(getattr(clin_spec, "site", None))
    ctx_pres = _opt_str(getattr(sample_context, "preservation", None))
    eff_pres = _opt_str(preservation) or (ctx_pres if ctx_pres and ctx_pres != "unknown" else None)

    raw_components = purity_result.get("components")
    components: Mapping[str, Any] = raw_components if isinstance(raw_components, Mapping) else {}
    raw_integ = components.get("integration")
    integration: Mapping[str, Any] = raw_integ if isinstance(raw_integ, Mapping) else {}
    integration_source = _opt_str(integration.get("source"))

    pt_raw = _opt_float(purity_result.get("overall_estimate"))
    pt = round(min(1.0, max(0.0, pt_raw)), 4) if pt_raw is not None else None
    lo_raw = _opt_float(purity_result.get("overall_lower"))
    hi_raw = _opt_float(purity_result.get("overall_upper"))

    flags: list[str] = []
    caveats: list[str] = [
        "RNA-derived tumor content reflects transcriptional abundance and reference calibration, "
        "not nuclear DNA tumor cell fraction."
    ]

    if components.get("estimate_gated_for_lineage"):
        flags.append("estimate_gated_for_lineage")
        caveats.append("ESTIMATE stromal/immune surrogate gated out for this lineage compartment.")
    if components.get("estimate_gated_for_reference"):
        flags.append("estimate_gated_for_reference")
        caveats.append("ESTIMATE surrogate gated out because reference lacks a non-tumor baseline.")
    if integration.get("signature_deprioritized"):
        flags.append("signature_deprioritized")
        caveats.append("Signature component deprioritized during purity integration.")

    consistency = purity_result.get("purity_consistency")
    if isinstance(consistency, Mapping):
        c_flag = _opt_str(consistency.get("flag"))
        if c_flag and c_flag.lower() not in {"ok", "consistent", "none"}:
            flags.append(c_flag)
            c_msg = _opt_str(consistency.get("message"))
            if c_msg:
                caveats.append(c_msg)

    fallback_parts: list[str] = []
    if integration_source:
        fallback_parts.append(integration_source)
    if purity_result.get("decomposition_purity_rejected"):
        flags.append("decomposition_purity_rejected")
        fallback_parts.append("classifier_fallback_after_fragile_decomposition")
        caveats.append("Fragile decomposition purity disagreed with independent signals; fell back to classifier purity.")
    if purity_result.get("purity_interval_widened_for_fragility"):
        flags.append("purity_interval_widened_for_fragility")
        caveats.append("Purity interval widened across plausible decomposition hypotheses due to template fragility.")
    if purity_result.get("unresolved_purity_discordance"):
        flags.append("unresolved_purity_discordance")
        caveats.append("Decomposition and independent RNA purity signals remain discordant.")
    if purity_result.get("degradation_caveat"):
        flags.append("degradation_ci_widened")
        caveats.append("Purity interval widened to account for RNA degradation/FFPE context.")

    if eff_pres in {"ffpe", "degraded"} and f"preservation_{eff_pres}" not in flags:
        flags.append(f"preservation_{eff_pres}")
    lib_prep = _opt_str(getattr(sample_context, "library_prep", None))
    if lib_prep == "exome_capture":
        flags.append("rna_exome_capture")
        caveats.append("Hybrid-capture RNA library may alter marker abundance relative to poly-A/total-RNA references.")

    # Uncertainty block: never claim is_calibrated_ci=True for model/spread intervals
    if pt is None:
        uncertainty: dict[str, Any] = {
            "status": "unavailable",
            "lower": None,
            "upper": None,
            "interval_type": None,
            "confidence_level": None,
            "is_calibrated_ci": False,
            "notes": "Trufflepig overall_estimate is unavailable/missing; do not coerce to 0.0.",
        }
        qc_status = "unavailable"
    elif lo_raw is not None and hi_raw is not None:
        lo = round(min(pt, max(0.0, lo_raw)), 4)
        hi = round(max(pt, min(1.0, hi_raw)), 4)
        if integration_source and "random" in integration_source.lower():
            interval_type = "random_effects_interval"
            conf_level: float | None = 0.95
            iv_note = "Logit-space random-effects interval across RNA purity components (not a calibrated DNA cellularity CI)."
        else:
            interval_type = "method_spread"
            conf_level = None
            iv_note = "Cross-component RNA purity range (not a calibrated statistical confidence interval)."
        uncertainty = {
            "status": "interval",
            "lower": lo,
            "upper": hi,
            "interval_type": interval_type,
            "confidence_level": conf_level,
            "is_calibrated_ci": False,
            "notes": iv_note,
        }
        qc_status = "warn" if flags else "pass"
    else:
        uncertainty = {
            "status": "point_only_unquantified",
            "lower": None,
            "upper": None,
            "interval_type": None,
            "confidence_level": None,
            "is_calibrated_ci": False,
            "notes": "Point estimate only; interval bounds unavailable.",
        }
        qc_status = "warn" if flags else "pass"

    ref_code = _opt_str(purity_result.get("reference_cancer_type")) or _opt_str(purity_result.get("cancer_type"))
    ref_src = _opt_str(purity_result.get("reference_expression_source"))
    calib_ref = ":".join(tok for tok in (ref_src, ref_code) if tok) or None
    units = "fraction_of_rna_reference_calibrated" if calib_ref else "fraction_of_transcriptome"

    est_id = _opt_str(estimate_id) or f"trufflepig_{_opt_str(aliquot_id) or spec_id}"
    ts = _opt_str(generated_at) or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    receipt: dict[str, Any] | None = None
    src_uri = _opt_str(source_uri)
    if src_uri:
        receipt = {
            "uri": src_uri,
            "format": str(source_format or "").strip(),
            "sha256": _opt_str(source_sha256) or _file_sha256(src_uri),
            "generated_at": ts,
            "producer": "trufflepig",
        }

    return {
        "estimate_id": est_id,
        "specimen": {
            "specimen_id": spec_id,
            "aliquot_id": _opt_str(aliquot_id),
            "fraction": _opt_str(fraction),
            "collection_timepoint": eff_timepoint,
            "anatomic_region": eff_region,
            "patient_id": _opt_str(patient_id),
            "preservation": eff_pres,
        },
        "assay": str(assay or "rna_bulk").strip().lower(),
        "modality": "rna",
        "quantity": "rna_tumor_content_estimate",
        "units": units,
        "point_estimate": pt,
        "uncertainty": uncertainty,
        "method": {
            "name": "trufflepig",
            "version": _opt_str(trufflepig_version) or __version__,
            "calibration_reference": calib_ref,
            "fallback_path": "; ".join(dict.fromkeys(fallback_parts)) if fallback_parts else None,
            "components": _summarize_components(purity_result),
        },
        "qc": {
            "status": qc_status,
            "flags": list(dict.fromkeys(flags)),
            "caveats": list(dict.fromkeys(caveats)),
        },
        "source": receipt,
        "notes": [],
    }


def build_purity_evidence_record(
    estimates: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    specimen_id: str,
    aliquot_id: str | None = None,
    fraction: str | None = None,
    collection_timepoint: str | None = None,
    anatomic_region: str | None = None,
    patient_id: str | None = None,
    preservation: str | None = None,
    sample_context: Any = None,
    clinical_context: Any = None,
    source_uri: str | None = None,
    source_format: str = "trufflepig.estimate_tumor_purity",
    source_sha256: str | None = None,
    generated_at: str | None = None,
    estimate_id: str | None = None,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a versioned ``openvax2.purity_evidence.v1`` record for one specimen.

    Accepts either a single raw ``estimate_tumor_purity()`` dictionary or a
    sequence of pre-built estimate dictionaries (for example, keeping unsorted
    bulk and tumor-enriched aliquots separate under one specimen record).
    """
    spec_id = _opt_str(specimen_id)
    if not spec_id:
        raise ValueError("specimen_id must be non-empty")

    if isinstance(estimates, Mapping):
        if "estimate_id" in estimates and "specimen" in estimates:
            est_list = [dict(estimates)]
        else:
            est_list = [
                build_purity_evidence_estimate(
                    estimates,
                    specimen_id=spec_id,
                    aliquot_id=aliquot_id,
                    fraction=fraction,
                    collection_timepoint=collection_timepoint,
                    anatomic_region=anatomic_region,
                    patient_id=patient_id,
                    preservation=preservation,
                    sample_context=sample_context,
                    clinical_context=clinical_context,
                    source_uri=source_uri,
                    source_format=source_format,
                    source_sha256=source_sha256,
                    generated_at=generated_at,
                    estimate_id=estimate_id,
                )
            ]
    elif isinstance(estimates, Sequence) and not isinstance(estimates, (str, bytes)):
        est_list = [dict(item) for item in estimates]
    else:
        raise TypeError("estimates must be a purity result mapping or sequence of estimate mappings")

    seen_ids: set[str] = set()
    for item in est_list:
        eid = _opt_str(item.get("estimate_id"))
        if not eid:
            raise ValueError("Every estimate must have a non-empty estimate_id")
        if eid in seen_ids:
            raise ValueError(f"Duplicate estimate_id {eid!r} in purity evidence record")
        seen_ids.add(eid)
        item_spec = item.get("specimen")
        if not isinstance(item_spec, Mapping) or _opt_str(item_spec.get("specimen_id")) != spec_id:
            raise ValueError(f"Estimate {eid!r} specimen_id does not match record specimen_id={spec_id!r}")

    return {
        "schema": PURITY_EVIDENCE_SCHEMA,
        "schema_version": PURITY_EVIDENCE_SCHEMA_VERSION,
        "specimen_id": spec_id,
        "estimates": est_list,
        "conflicts": [],
        "notes": [str(n).strip() for n in notes if str(n).strip()],
    }


def write_purity_evidence_record(path: str | Path, record: Mapping[str, Any]) -> str:
    """Write a ``openvax2.purity_evidence.v1`` JSON record to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(record), indent=2) + "\n", encoding="utf-8")
    return str(target)
