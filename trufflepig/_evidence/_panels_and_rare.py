"""Pan-cancer signature ranker, lineage panels, rare markers, and direct fusions."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ._facade import evidence_attr
from ._constants import (
    _ADCC_PROMOTING_MIN_MYB_TPM,
    _CRC_REGISTRY_ROOT,
    _ENTITY_CONSENSUS_MARKER_AXIS,
    _LINEAGE_PANEL_ALL_LIMIT,
    _LINEAGE_PANEL_MIN_MARGIN_OVER_SECOND,
    _LINEAGE_PANEL_MIN_SCORE,
    _LINEAGE_PANEL_OUT_OF_BEAM_MIN_MARGIN,
    _LINEAGE_PANEL_OUT_OF_BEAM_MIN_SCORE,
    _LOCAL_REFERENCE_MIN_SUPPORT,
    _LOGGER,
)
from ._ontology import (
    _broad_lineage_for_code,
    _clean,
    _code_has_registry_ancestor,
    _rare_rules_by_id,
    _registry_by_code,
    _safe_bool,
    _safe_float,
    _safe_int,
    _split_semicolon,
)
from ._models import (
    CancerTypeEvidence,
    _hypothesis,
    _rare_rna_policy,
)
from ._context_conflicts import (
    _analysis_has_expression_concentration_warning,
    _analysis_has_expression_lineage_conflict,
    _background_top_compartment_conflict,
    _best_crc_family_trace_candidate,
    _broad_coarse_consensus_context,
    _candidate_rows,
    _close_trace_candidate_for_lineage,
    _context_support_by_code,
    _fusion_defined_context_conflict_reason,
    _local_reference_cross_lineage_conflict,
    _local_reference_unexpected_low_lineage_conflict,
    _marker_coherence,
    _marker_coherence_positive_complete,
    _marker_coherence_selection_grade,
    _marker_coherence_unexpected_low_count,
    _mtc_neural_crest_conflict,
    _pan_signature_marker_program_selectable,
    _strong_conflicting_coarse_reference,
    _strong_fusion_defined_rna_surrogate,
    _top_code,
    _unconfirmed_fusion_defined_context_conflict,
)


def add_pan_cancer_signature_ranker_evidence(
    hypotheses: dict[str, CancerTypeEvidence],
    analysis: Mapping[str, Any],
) -> None:
    candidate_rows = _candidate_rows(analysis)
    for rank, row in enumerate(candidate_rows, start=1):
        code = _clean(row.get("code"))
        if not code:
            continue
        support = _safe_float(row.get("support_fraction_of_top"))
        if support <= 0 and rank == 1:
            support = 1.0
        hypothesis = _hypothesis(hypotheses, code)
        hypothesis.add_source("pan_cancer_signature_ranker")
        hypothesis.expression_reference_cancer_type = code
        hypothesis.reference_cancer_type = code
        hypothesis.broad_rna_support = max(hypothesis.broad_rna_support, support)
        hypothesis.broad_rna_rank = rank
        hypothesis.details.update(dict(row))
        hypothesis.details.pop("code", None)
        hypothesis.details["support_fraction_of_top"] = round(support, 4)
        hypothesis.details["pan_cancer_signature_support"] = round(support, 4)
        hypothesis.details["pan_cancer_signature_rank"] = rank
        if not _code_has_registry_ancestor(code, _CRC_REGISTRY_ROOT):
            crc_competitor = _best_crc_family_trace_candidate(analysis)
            if crc_competitor:
                hypothesis.details["pan_cancer_signature_crc_family_competitor"] = (
                    crc_competitor
                )
        if rank == 1:
            hypothesis.basis = hypothesis.basis or (
                "top pan-cancer signature-ranker match"
            )
            hypothesis.consider_for_report_label(
                selected_by="pan_cancer_signature_ranker",
                can_select=False,
                blocking_reasons=(
                    "pan-cancer signature-ranker evidence is candidate/context "
                    "only; fused evidence must supply an independent admission "
                    "path before it can select the report label",
                ),
                priority=(0, support),
            )
        winning_subtype = _clean(row.get("winning_subtype"))
        if winning_subtype and winning_subtype != code:
            subtype_hypothesis = _hypothesis(hypotheses, winning_subtype)
            subtype_hypothesis.add_source("pan_cancer_signature_subtype")
            subtype_hypothesis.expression_reference_cancer_type = winning_subtype
            subtype_hypothesis.reference_cancer_type = code
            subtype_hypothesis.related_context_code = code
            subtype_hypothesis.related_context_support = max(
                subtype_hypothesis.related_context_support,
                support,
            )
            subtype_hypothesis.broad_rna_support = max(
                subtype_hypothesis.broad_rna_support,
                support,
            )
            subtype_hypothesis.broad_rna_rank = rank
            subtype_hypothesis.basis = subtype_hypothesis.basis or (
                f"{code} pan-cancer signature-ranker candidate resolves to {winning_subtype}"
            )
            subtype_hypothesis.details.update(
                {
                    "parent_broad_rna_code": code,
                    "parent_broad_rna_rank": rank,
                    "parent_pan_cancer_signature_code": code,
                    "parent_pan_cancer_signature_rank": rank,
                    "parent_support_fraction_of_top": round(float(support), 4),
                    "winning_subtype_from_candidate_trace": winning_subtype,
                }
            )
            if rank == 1:
                blockers: list[str] = []
                background_compartment = _background_top_compartment_conflict(row)
                close_candidate = (
                    _close_trace_candidate_for_lineage(
                        candidate_rows[rank:],
                        background_compartment,
                        min_support=0.80,
                    )
                    if background_compartment
                    else {}
                )
                if close_candidate:
                    subtype_hypothesis.details[
                        "broad_subtype_background_compartment_conflict"
                    ] = {
                        "parent_code": code,
                        "winning_subtype": winning_subtype,
                        "centroid_compartment_lineage": background_compartment,
                        "close_compartment_candidate": _clean(
                            close_candidate.get("code")
                        ),
                        "close_compartment_candidate_support": round(
                            _safe_float(
                                close_candidate.get("support_fraction_of_top")
                            ),
                            4,
                        ),
                    }
                    blockers.append(
                        f"{code} winning subtype {winning_subtype} is treated "
                        "as background/context because the signature parent is "
                        "background-like while the whole-profile compartment "
                        f"and a close broad candidate support {background_compartment} "
                        f"({subtype_hypothesis.details['broad_subtype_background_compartment_conflict']['close_compartment_candidate']})"
                    )
                if blockers:
                    subtype_hypothesis.report_label_candidate = True
                    subtype_hypothesis.label_status = "blocked"
                    subtype_hypothesis.label_basis = "pan_cancer_signature_subtype"
                    subtype_hypothesis.blocking_reasons = tuple(blockers)


def _add_pan_cancer_signature_marker_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
) -> None:
    if not sample_tpm_by_symbol:
        return
    for hypothesis in hypotheses.values():
        if (
            "pan_cancer_signature_ranker" not in hypothesis.evidence_sources
            or hypothesis.broad_rna_support <= 0
        ):
            continue
        coherence = evidence_attr("_marker_coherence", _marker_coherence)(hypothesis.cancer_type, sample_tpm_by_symbol)
        if not coherence:
            continue
        hypothesis.details["pan_cancer_signature_marker_coherence"] = coherence
        if _marker_coherence_positive_complete(coherence):
            fraction = _safe_float(coherence.get("detected_fraction"))
            support = float(
                np.clip(0.5 * hypothesis.broad_rna_support + 0.5 * fraction, 0.0, 1.0)
            )
            selectable = _pan_signature_marker_program_selectable(coherence)
            if selectable:
                hypothesis.family_marker_support = max(
                    hypothesis.family_marker_support,
                    support,
                )
            hypothesis.details["pan_cancer_signature_marker_support"] = round(
                support,
                4,
            )
            hypothesis.details["pan_cancer_signature_marker_selectable"] = bool(
                selectable
            )
            hypothesis.details["pan_cancer_signature_marker_status"] = (
                "positive_complete_mixed"
                if _marker_coherence_unexpected_low_count(coherence)
                else "positive_complete"
            )


def _rare_marker_support_status(
    finding: Mapping[str, Any],
    rule: Mapping[str, Any],
) -> tuple[bool, int, int, int]:
    support_genes = list(finding.get("support_genes") or [])
    missing_support_genes = list(finding.get("missing_support_genes") or [])
    min_support = _safe_int(
        finding.get("min_support_genes"),
        _safe_int(rule.get("min_support_genes"), 0),
    )
    required_count = _safe_int(
        finding.get("required_support_gene_count"),
        len(support_genes) + len(missing_support_genes),
    )
    support_count = _safe_int(finding.get("support_gene_count"), len(support_genes))
    if "support_pass" in finding:
        support_pass = _safe_bool(finding.get("support_pass"), default=False)
    else:
        support_pass = support_count >= min_support
    return support_pass, support_count, min_support, required_count


def _rare_marker_expression_support(
    finding: Mapping[str, Any],
    *,
    support_count: int,
    min_support: int,
    required_count: int,
) -> float:
    primary_tpm = _safe_float(finding.get("surrogate_tpm"))
    threshold = max(_safe_float(finding.get("threshold_tpm")), 1e-9)
    primary_support = min(primary_tpm / threshold, 1.0)
    if required_count <= 0:
        return primary_support
    threshold_support = min(support_count / max(min_support, 1), 1.0)
    breadth_support = min(support_count / max(required_count, 1), 1.0)
    co_marker_support = 0.70 * threshold_support + 0.30 * breadth_support
    return float(0.75 * primary_support + 0.25 * co_marker_support)


def _add_lineage_panel_features(
    hypotheses: dict[str, CancerTypeEvidence],
    sample_tpm_by_symbol: Mapping[str, float],
    analysis: Mapping[str, Any],
    *,
    sample_tpm_by_gene_id: Mapping[str, float] | None = None,
) -> dict[str, Any] | None:
    """Evaluate ``trufflepig.lineage_panels`` against the sample and
    register hypotheses for any panel that clearly wins.

    A "clear entity win" requires:
      - top panel score >= ``_LINEAGE_PANEL_MIN_SCORE`` (positive
        markers cohort-comparable, low markers compliant, obligates
        passed),
      - either score separation from the best panel belonging to a
        different cancer entity, or a complete positive/negative-marker
        program with no complete competing entity program,
      - panel's parent_cohort is a valid registry code.

    Returns the ``summarize_evidence`` dict (with an extra
    ``promotion`` block describing whether the panel actually
    promoted a report-label hypothesis) whenever panels were
    successfully evaluated, even if no panel cleared the promotion
    gates. The caller can stash this on the
    cancer_type_evidence return so downstream consumers (reports,
    analysis-parameters.json) can render the panel verdict. Returns
    ``None`` when evaluation was skipped (empty sample, missing
    module, evaluator exception).

    Graceful degradation: when ``pirlygenes`` or the pan-cancer
    expression frame is unavailable, the cross-code path falls back to
    requiring ``fit_quality.label in {"weak", "ambiguous"}``
    (the same-code shortcut still works since it only compares
    string codes, not registry families). This degrades panel
    sensitivity but keeps the rest of the consolidator running —
    preferred over crashing.

    See issue #42 and ``docs/CANCER_CALL_DECISION_FLOW.md`` for the
    design context. Failures are non-fatal — selector logs and
    returns; the broader cancer-type-evidence pipeline still runs.
    """
    if not sample_tpm_by_symbol and not sample_tpm_by_gene_id:
        return None
    try:
        from ..lineage_panels import (
            LINEAGE_PANELS,
            complete_program_entity_decision,
            evaluate_panels,
            summarize_evidence,
        )
    except ImportError:
        evidence_attr("_LOGGER", _LOGGER).warning(
            "lineage_panels unavailable; skipping selector", exc_info=True
        )
        return None

    # Internal lookups go through gene_id. If the caller didn't pre-
    # compute the ID-keyed view (the existing main.py path passes
    # only sample_tpm_by_symbol), build it on the fly via the shared
    # symbol→ID resolver in common.py. Both views are equivalent for
    # our purposes; the ID-keyed view is what ``evaluate_panels``
    # actually consumes.
    if sample_tpm_by_gene_id is None or not sample_tpm_by_gene_id:
        try:
            from ..common import panel_symbols_to_gene_ids
        except ImportError:
            return None
        sym_to_id = panel_symbols_to_gene_ids(list(sample_tpm_by_symbol.keys()))
        built: dict[str, float] = {}
        for sym, tpm in sample_tpm_by_symbol.items():
            gid = sym_to_id.get(sym)
            if not gid:
                continue
            existing = built.get(gid)
            f_tpm = float(tpm)
            if existing is None or f_tpm > existing:
                built[gid] = f_tpm
        sample_tpm_by_gene_id = built

    try:
        evidence = evaluate_panels(LINEAGE_PANELS, sample_tpm_by_gene_id)
    except Exception:  # noqa: BLE001
        evidence_attr("_LOGGER", _LOGGER).warning("evaluate_panels failed; skipping selector", exc_info=True)
        return None

    summary = dict(summarize_evidence(evidence))
    program_decision = complete_program_entity_decision(evidence)
    summary["entity_program_decision"] = program_decision
    # Initialize the promotion block once — every return path below
    # rewrites it (either with the appropriate blocker string for an
    # early-return reason, or with the final can_promote verdict at
    # the bottom). No setdefault dance needed.
    summary["promotion"] = {"promoted": False, "code": None, "blockers": []}
    top_score = float(summary.get("top_score") or 0.0)
    margin = float(summary.get("margin_over_second") or 0.0)
    top_panel = summary.get("top_panel")
    if not top_panel or top_score < _LINEAGE_PANEL_MIN_SCORE:
        summary["promotion"]["blockers"].append(
            f"top score {top_score:.2f} below threshold "
            f"{_LINEAGE_PANEL_MIN_SCORE:.2f}"
        )
        return summary
    entity_margin = _safe_float(
        program_decision.get("margin_over_competing_entity"),
        margin,
    )
    separated_by_score = entity_margin >= _LINEAGE_PANEL_MIN_MARGIN_OVER_SECOND
    separated_by_complete_program = bool(program_decision.get("decisive"))
    if not separated_by_score and not separated_by_complete_program:
        summary["promotion"]["blockers"].append(
            f"margin over competing cancer entity {entity_margin:.2f} below "
            f"threshold {_LINEAGE_PANEL_MIN_MARGIN_OVER_SECOND:.2f}, and "
            f"{program_decision.get('reason') or 'the top program is not decisive'}"
        )
        return summary

    # Map panel back to its parent_cohort (the cancer code we'd
    # propose). Find the LineagePanel by name.
    panel = next((p for p in LINEAGE_PANELS if p.name == top_panel), None)
    if panel is None or not panel.parent_cohort:
        summary["promotion"]["blockers"].append(
            "winning panel has no parent_cohort mapping"
        )
        return summary
    code = _clean(panel.parent_cohort)
    if not code:
        summary["promotion"]["blockers"].append(
            "winning panel parent_cohort did not clean to a code"
        )
        return summary

    # A complete phenotype plus explicit multi-marker tissue-identity groups
    # is qualitatively different from a generic morphology panel. It can
    # resolve an out-of-beam site call because it establishes origin with
    # lineage-specific markers rather than re-reading the same whole-profile
    # similarity that produced the broad ranker, centroid, and composition
    # calls. ``complete_program_entity_decision`` also requires that no other
    # cancer entity has a complete competing program.
    identity_program_decisive = bool(
        separated_by_complete_program
        and getattr(panel, "identity_marker_groups", ())
        and program_decision.get("top_identity_specific")
    )

    # Stamp the winning panel's biological program note onto the
    # summary so brief.py can render the subtype line without
    # importing LINEAGE_PANELS. Single source of truth: the note
    # lives ONLY on LineagePanel.program_note.
    summary["top_panel_program_note"] = str(getattr(panel, "program_note", "") or "")

    top_rationale = summary.get("top_rationale") or f"{top_panel} matched"
    hypothesis = _hypothesis(hypotheses, code)
    hypothesis.add_source("lineage_panel")
    # ``basis`` is set ONLY when no prior selector has stamped one. A
    # higher-priority selector (fine_reference, local_expression_reference)
    # that fired earlier already owns the rationale string used in the
    # report; lineage_panel piggybacks its own narrative via the
    # ``lineage_panel_*`` keys in ``details`` (rendered separately by
    # brief.py). This avoids the panel narrative clobbering a more
    # specific selector's basis line.
    hypothesis.basis = hypothesis.basis or (
        f"lineage panel reading: {top_rationale}"
    )
    hypothesis.details.update(
        {
            "lineage_panel_top": top_panel,
            "lineage_panel_score": round(top_score, 4),
            "lineage_panel_margin_over_second": round(margin, 4),
            "lineage_panel_margin_over_competing_entity": round(entity_margin, 4),
            "lineage_panel_decision_basis": (
                "score_separation"
                if separated_by_score
                else "complete_program_dominance"
            ),
            "lineage_panel_entity_program_decision": program_decision,
            "lineage_panel_identity_program_decisive": (
                identity_program_decisive
            ),
            "lineage_panel_rationale": top_rationale,
            "lineage_panel_all": [
                {"name": e.panel_name, "score": round(e.score, 4)}
                for e in evidence[:_LINEAGE_PANEL_ALL_LIMIT]
            ],
        }
    )
    # Promotion gate: lineage_panel is a tie-breaker, not an override.
    # The whole point is to augment uncertainty — when the broad classifier
    # is confident, defer to it. Two gates must pass to promote:
    #
    #   (a) ``code`` must be in the broad top-5 candidates. Outside that
    #       set the panel can't promote (BRCA_LUMINAL firing on a UCEC
    #       sample because FOXA1+GATA3 overlap is the classic failure;
    #       it cost ~12% consolidated top-1 on TCGA-160 in early testing).
    #   (b) One of:
    #       * SAME-CODE REINFORCEMENT — ``code`` equals the broad top-1.
    #         The cancer call doesn't change; the panel's contribution
    #         is the subtype/program detail recorded in ``details``
    #         (rendered via the brief.py subtype-signal line).
    #       * BROAD EXPLICITLY UNCERTAIN — ``fit_quality.label`` is "weak"
    #         or "ambiguous". The only condition under which a panel
    #         may CHANGE the cancer code: broad has told us it doesn't
    #         trust its own call.
    #
    #   Two earlier iterations were tried and rejected:
    #     - Top-1/top-2 support ratio < 1.30. Fired on sibling-subtype
    #       draws (SKCM vs UVM, both melanocytic) where the family IS
    #       settled — it just enabled cross-family overrides (SKCM →
    #       BRCA) the user explicitly didn't want.
    #     - Same-family (registry ``family`` column matches). Within a
    #       family, panels can still be too similar — STAD and PAAD are
    #       both ``carcinoma-gi``, and the PAAD panel scored high on a
    #       broad-confident STAD sample (TCGA-D7-6524-01), flipping the
    #       call to PAAD. Family-only check is not specific enough.
    #
    # If neither gate passes, the selector still records the panel
    # evidence in details so reports / downstream confidence can surface
    # the rationale — just no report-label promotion.
    trace = analysis.get("candidate_trace") or []
    broad_top_codes = [str(r.get("code") or "") for r in trace[:5]]
    in_broad_top = code in broad_top_codes

    fit_label = ""
    fit_quality = analysis.get("fit_quality") or {}
    if isinstance(fit_quality, Mapping):
        fit_label = str(fit_quality.get("label") or "").strip().lower()
    broad_uncertain = fit_label in {"weak", "ambiguous"}

    broad_top_code = _clean(trace[0].get("code")) if trace else ""
    same_code = bool(broad_top_code and broad_top_code == code)

    marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)
    broad_top_marker_coherence = (
        evidence_attr("_marker_coherence", _marker_coherence)(broad_top_code, sample_tpm_by_symbol)
        if broad_top_code
        else {}
    )
    broad_top_unexpected_low_conflict = (
        _local_reference_unexpected_low_lineage_conflict(
            broad_top_code,
            broad_top_marker_coherence,
            analysis,
            min_support=0.60,
        )
        if broad_top_marker_coherence
        else {}
    )
    broad_top_marker_contradicted = bool(
        broad_top_marker_coherence
        and (
            not _marker_coherence_selection_grade(broad_top_marker_coherence)
            or broad_top_unexpected_low_conflict
        )
    )
    concentration_warning = _analysis_has_expression_concentration_warning(analysis)
    lineage_conflict_warning = _analysis_has_expression_lineage_conflict(analysis)
    out_of_beam_rescue = bool(
        not in_broad_top
        and (concentration_warning or lineage_conflict_warning)
        and top_score >= _LINEAGE_PANEL_OUT_OF_BEAM_MIN_SCORE
        and margin >= _LINEAGE_PANEL_OUT_OF_BEAM_MIN_MARGIN
    )
    identity_program_rescue = bool(
        not in_broad_top and identity_program_decisive
    )

    can_promote = bool(
        (in_broad_top and (same_code or broad_uncertain))
        or out_of_beam_rescue
        or identity_program_rescue
    )
    blockers: list[str] = []
    if not in_broad_top and not (out_of_beam_rescue or identity_program_rescue):
        blockers.append(
            f"{code} is not among the top-5 first-pass RNA candidates; "
            "lineage panels only refine candidates the first-pass "
            "classifier already considered unless a very strong panel is "
            "paired with a technical expression-concentration warning or "
            "an expression/code lineage conflict"
        )
    elif not (out_of_beam_rescue or identity_program_rescue) and not (
        same_code or broad_uncertain
    ):
        blockers.append(
            f"first-pass top-1 ({broad_top_code or 'unknown'}) differs "
            f"from panel parent_cohort ({code}) and the first-pass "
            "classifier is confident — the lineage panel reading is "
            "noted but the first-pass call is preserved"
        )
    consensus_context = _broad_coarse_consensus_context(analysis)
    if (
        can_promote
        and not same_code
        and not identity_program_decisive
        and consensus_context
        and consensus_context != code
    ):
        blockers.append(
            "pan-cancer signature-ranker context and coarse reference matching both support "
            f"{consensus_context}; lineage panel {top_panel} is noted as a "
            "program signal, not a cross-site report-label override"
        )
        can_promote = False
    conflicting_coarse = (
        _strong_conflicting_coarse_reference(analysis, code)
        if can_promote and not same_code and not identity_program_decisive
        else {}
    )
    if conflicting_coarse:
        blockers.append(
            "lineage panel program conflicts with independent composition "
            f"reference {conflicting_coarse['code']} (rho "
            f"{conflicting_coarse['rho']:.2f}; primary tissue "
            f"{conflicting_coarse.get('primary_tissue') or 'unknown'} "
            f"rho {conflicting_coarse.get('primary_tissue_score', 0.0):.2f}); "
            "recorded as a program signal rather than a cross-site report-label "
            "override"
        )
        can_promote = False
    # The lineage panel is already a complete positive/negative program at
    # the resolution it names. Do not veto a coherent descendant program with
    # the generic parent marker set: basal BRCA, for example, is expected to
    # lack luminal markers that make up much of the broad BRCA sanity panel.
    # Keep broad parent coherence as audit context, not a second, correlated
    # gate over the more specific program.
    if marker_coherence:
        hypothesis.details["lineage_panel_parent_marker_coherence"] = (
            marker_coherence
        )
    if out_of_beam_rescue:
        hypothesis.details["lineage_panel_out_of_beam_rescue"] = {
            "score": round(top_score, 4),
            "margin_over_second": round(margin, 4),
            "expression_concentration_warning": bool(concentration_warning),
            "expression_lineage_conflict": bool(lineage_conflict_warning),
            "broad_top_marker_contradicted": bool(broad_top_marker_contradicted),
            "broad_top_marker_coherence": broad_top_marker_coherence,
            "broad_top_unexpected_low_conflict": broad_top_unexpected_low_conflict,
            "panel_marker_coherence": top_rationale,
            "generic_marker_coherence": marker_coherence,
        }
    if identity_program_rescue:
        hypothesis.details["lineage_panel_identity_program_rescue"] = {
            "program_decision": dict(program_decision),
            "identity_marker_groups": [
                list(group) for group in panel.identity_marker_groups
            ],
            "identity_marker_hits": list(
                (summary.get("panels") or [{}])[0].get(
                    "identity_marker_hits",
                    (),
                )
            ),
            "broad_top_code": broad_top_code,
            "role": "specific_tumor_identity_over_shared_morphology",
        }
    # Class-rank policy:
    #   - SAME-CODE REINFORCEMENT (panel agrees with broad top-1) →
    #     class 2. This lets the panel DEFEND a correct broad call
    #     against an aggressive local_expression_reference promotion
    #     to a different code (the LIHC→HEPB / PCPG→NBL pattern
    #     observed on TCGA-160). Same-code reinforcement is safe to
    #     elevate because it cannot change the cancer code — it only
    #     blocks other selectors from changing it.
    #   - CROSS-CODE PROMOTION (panel proposes a different code via
    #     fit_quality=weak/ambiguous) → class 1. The panel still
    #     competes with rare_marker and primary_expression_match, but
    #     fine_reference and local_expression_reference (which use
    #     class 2) still win when they have stronger support.
    class_rank = 4 if identity_program_decisive else (2 if same_code else 1)
    hypothesis.admit_adjudication_support(
        _ENTITY_CONSENSUS_MARKER_AXIS,
        top_score,
        selector="lineage_panel",
        blocking_reasons=blockers,
    )
    hypothesis.consider_for_report_label(
        selected_by="lineage_panel",
        can_select=can_promote,
        blocking_reasons=blockers,
        priority=(class_rank, top_score),
    )
    summary["promotion"] = {
        "promoted": bool(can_promote),
        "code": code,
        "blockers": list(blockers),
    }
    return summary


def _add_rare_marker_features(
    hypotheses: dict[str, CancerTypeEvidence],
    finding: Mapping[str, Any],
    analysis: Mapping[str, Any],
    sample_tpm_by_symbol: Mapping[str, float],
) -> None:
    code = _clean(finding.get("cancer_type"))
    rule_id = _clean(finding.get("rule_id"))
    if not code or not rule_id:
        return

    rule = evidence_attr("_rare_rules_by_id", _rare_rules_by_id)().get(rule_id, {})
    support_pass, support_count, min_support, required_count = (
        _rare_marker_support_status(finding, rule)
    )
    if finding.get("exclusion_genes_observed") or not support_pass:
        return
    rule_promotes = _safe_bool(rule.get("promote_report_scope"), default=True)
    context_codes = set(_split_semicolon(rule.get("context_codes")))
    support_by_code = _context_support_by_code(analysis)
    top = _top_code(analysis)
    hypothesis = _hypothesis(hypotheses, code)
    has_local_exact_support = (
        "local_expression_reference" in hypothesis.evidence_sources
        and hypothesis.fine_reference_support >= _LOCAL_REFERENCE_MIN_SUPPORT
    )
    has_high_confidence_local_exact_support = bool(
        has_local_exact_support
        and hypothesis.details.get("local_reference_high_confidence")
    )
    adcc_basal_breast_conflict = bool(
        hypothesis.details.get("adcc_low_myb_basal_breast_conflict")
    )
    adcc_breast_program_conflict = bool(
        hypothesis.details.get("adcc_breast_program_conflict")
    )
    fusion_defined_context_conflict = (
        hypothesis.details.get("fusion_defined_context_conflict_details")
        if hypothesis.details.get("fusion_defined_context_conflict")
        else {}
    )
    cross_lineage_marker_conflict = (
        hypothesis.details.get("local_reference_cross_lineage_marker_conflict_details")
        if hypothesis.details.get("local_reference_cross_lineage_marker_conflict")
        else {}
    )
    has_direct_fusion = hypothesis.direct_fusion_support > 0
    registry_row = evidence_attr("_registry_by_code", _registry_by_code)().get(code, {})
    classification_target = _safe_bool(
        registry_row.get("is_classification_target"),
        default=True,
    )
    fusion_defined_code = _clean(registry_row.get("fusion_driven")).lower() == "defining"
    context_support = max(
        (support_by_code.get(context_code, 0.0) for context_code in context_codes),
        default=0.0,
    )
    top_is_context = bool(top and top in context_codes)
    marker_support = _rare_marker_expression_support(
        finding,
        support_count=support_count,
        min_support=min_support,
        required_count=required_count,
    )

    policy = _rare_rna_policy(code)
    effective_context = policy.effective_context_support(
        top_is_context=top_is_context,
        related_context_support=context_support,
    )
    marker_context_support = (
        policy.marker_weight * marker_support
        + policy.context_weight * effective_context
        + policy.top_context_weight * float(top_is_context)
    )
    top_lineage_passes = policy.top_lineage_passes(top_code=top)
    context_passes = top_lineage_passes and policy.context_passes(
        top_code=top,
        top_is_context=top_is_context,
        related_context_support=context_support,
    )
    blockers: list[str] = []
    if not rule_promotes:
        blockers.append("rule is a diagnostic prompt only")
    if rule_promotes and not classification_target and not has_direct_fusion:
        blockers.append(
            f"{code} is not a registry classification target; RNA-surrogate "
            "evidence remains a diagnostic prompt unless direct molecular "
            "evidence establishes the entity"
        )
    if (
        code == "ADCC"
        and rule_promotes
        and not has_direct_fusion
        and adcc_breast_program_conflict
    ):
        details = hypothesis.details.get("adcc_breast_program_conflict_details") or {}
        program = _clean(details.get("program")) or "BRCA"
        blockers.append(
            "no-fusion ADCC RNA surrogate conflicts with a strong "
            f"{program} lineage program in BRCA-compatible expression context"
        )
    if (
        fusion_defined_code
        and rule_promotes
        and not has_direct_fusion
        and not fusion_defined_context_conflict
    ):
        primary_tissue = _clean(registry_row.get("primary_tissue"))
        fusion_defined_context_conflict = (
            _unconfirmed_fusion_defined_context_conflict(
                code=code,
                context_codes=tuple(sorted(context_codes)),
                primary_tissue=primary_tissue,
                analysis=analysis,
                sample_tpm_by_symbol=sample_tpm_by_symbol,
            )
        )
    if (
        fusion_defined_code
        and rule_promotes
        and not has_direct_fusion
        and fusion_defined_context_conflict
    ):
        blockers.append(
            _fusion_defined_context_conflict_reason(
                fusion_defined_context_conflict
            )
        )
    if rule_promotes and not has_direct_fusion and not cross_lineage_marker_conflict:
        marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)
        if marker_coherence:
            if top_is_context and top:
                active_context_codes = (top,)
            elif context_codes:
                best_context = max(
                    context_codes,
                    key=lambda context_code: support_by_code.get(context_code, 0.0),
                )
                active_context_codes = (best_context,)
            else:
                active_context_codes = ()
            cross_lineage_marker_conflict = evidence_attr("_local_reference_cross_lineage_conflict", _local_reference_cross_lineage_conflict)(
                code,
                tuple(active_context_codes),
                marker_coherence,
            )
    strong_rna_surrogate = _strong_fusion_defined_rna_surrogate(
        code,
        sample_tpm_by_symbol,
    )
    if (
        rule_promotes
        and not has_direct_fusion
        and cross_lineage_marker_conflict
        and not bool(strong_rna_surrogate.get("strong"))
    ):
        blockers.append(
            "cross-lineage RNA-marker promotion requires a coherent "
            f"{code} marker program; observed "
            f"{cross_lineage_marker_conflict['detected']}/"
            f"{cross_lineage_marker_conflict['total']} expected high "
            f"markers ({cross_lineage_marker_conflict['marker_status']}) "
            "while the compatible RNA context is "
            f"{', '.join(cross_lineage_marker_conflict['context_codes'])}"
        )
    adcc_low_myb_marker = (
        code == "ADCC"
        and rule_promotes
        and _clean(finding.get("surrogate")).upper() == "MYB"
        and _safe_float(finding.get("surrogate_tpm")) < _ADCC_PROMOTING_MIN_MYB_TPM
    )
    if adcc_low_myb_marker and not adcc_breast_program_conflict:
        if adcc_basal_breast_conflict:
            blockers.append(
                "low-MYB ADCC RNA surrogate conflicts with a strong "
                "BRCA_BASAL lineage program in BRCA-compatible expression context"
            )
        elif not has_high_confidence_local_exact_support:
            blockers.append(
                "ADCC MYB promoter signal "
                f"{_safe_float(finding.get('surrogate_tpm')):.1f} TPM is below "
                f"{_ADCC_PROMOTING_MIN_MYB_TPM:.1f} TPM"
            )
    if (
        code == "ADCC"
        and rule_promotes
        and not has_direct_fusion
        and support_count < required_count
        and (
            not has_high_confidence_local_exact_support
            or adcc_basal_breast_conflict
            or adcc_breast_program_conflict
        )
    ):
        blockers.append(
            "ADCC RNA promotion requires a complete MYB-axis co-marker set "
            "or high-confidence ADCC expression-reference support"
        )
    if (
        code == "ADCC"
        and rule_promotes
        and not has_direct_fusion
        and not has_high_confidence_local_exact_support
    ):
        adcc_marker_coherence = hypothesis.details.get("local_reference_marker_coherence")
        if not isinstance(adcc_marker_coherence, Mapping):
            adcc_marker_coherence = evidence_attr("_marker_coherence", _marker_coherence)(code, sample_tpm_by_symbol)
        unexpected_low_genes = list(
            (adcc_marker_coherence or {}).get("unexpected_low_genes") or []
        )
        if unexpected_low_genes:
            blockers.append(
                "ADCC RNA promotion without fusion or high-confidence exact "
                "expression-reference support requires a clean marker program; "
                "expected-low markers are present "
                f"({', '.join(_clean(gene) for gene in unexpected_low_genes[:6])})"
            )
    if not top_lineage_passes:
        allowed = ", ".join(sorted(policy.required_top_lineages))
        observed = _broad_lineage_for_code(top) or "unknown"
        blockers.append(
            f"top expression-reference lineage {observed} is not one of {allowed}"
        )
    if top_lineage_passes and not context_passes:
        if context_codes:
            allowed = ", ".join(sorted(context_codes))
            blockers.append(f"expression-reference context is not one of {allowed}")
        else:
            blockers.append("expression-reference context does not support this marker")
    if marker_context_support < policy.min_marker_context_support:
        blockers.append(
            "marker/context support "
            f"{marker_context_support:.2f} is below "
            f"{policy.min_marker_context_support:.2f}"
        )
    mtc_neural_crest_conflict: dict[str, Any] = {}
    if code == "MTC" and rule_promotes and not has_direct_fusion:
        mtc_neural_crest_conflict = _mtc_neural_crest_conflict(
            top_code=top,
            support_by_code=support_by_code,
            sample_tpm_by_symbol=sample_tpm_by_symbol,
        )
        if mtc_neural_crest_conflict:
            blockers.append(
                "MTC CALCA-axis RNA prompt is not specific enough to override "
                "a PCPG/neural-crest expression context without CEACAM5/CALCR "
                "or high RET anchor support"
            )

    hypothesis.add_source("rare_marker")
    hypothesis.expression_reference_cancer_type = (
        hypothesis.expression_reference_cancer_type or top
    )
    hypothesis.reference_cancer_type = hypothesis.reference_cancer_type or top
    # Use comma delimiter to match the local-reference path at line 1138 —
    # the field is a multi-context list and downstream consumers should not
    # need to handle two different separators based on which selector fired.
    hypothesis.related_context_code = (
        ",".join(sorted(context_codes)) if context_codes else hypothesis.related_context_code
    )
    hypothesis.related_context_support = max(
        hypothesis.related_context_support,
        context_support,
    )
    hypothesis.related_context_is_top = hypothesis.related_context_is_top or top_is_context
    hypothesis.rna_marker_support = max(hypothesis.rna_marker_support, marker_support)
    hypothesis.basis = hypothesis.basis or finding.get("basis") or ""
    hypothesis.confirmatory_tests = (
        hypothesis.confirmatory_tests or finding.get("confirmatory_tests") or ""
    )
    hypothesis.caveat = hypothesis.caveat or finding.get("caveat") or ""
    hypothesis.source = hypothesis.source or finding.get("source") or ""
    hypothesis.details.update(
        {
            "rule_id": rule_id,
            "rule_promotes_report_scope": rule_promotes,
            "registry_classification_target": classification_target,
            "surrogate": finding.get("surrogate"),
            "surrogate_tpm": finding.get("surrogate_tpm"),
            "threshold_tpm": finding.get("threshold_tpm"),
            "support_genes": list(finding.get("support_genes") or []),
            "missing_support_genes": list(finding.get("missing_support_genes") or []),
            "support_gene_count": support_count,
            "min_support_genes": min_support,
            "required_support_gene_count": required_count,
            "support_pass": support_pass,
            "context_codes": sorted(context_codes),
            "context_support_fraction_of_top": round(float(context_support), 4),
            "top_reference_cancer_type": top,
            "top_is_context": top_is_context,
            "marker_context_support": round(float(marker_context_support), 4),
            "rare_marker_can_select": not blockers,
            "rare_marker_blocking_reasons": list(blockers),
            "rare_marker_complete_context_gated_axis": False,
            "strong_fusion_defined_rna_surrogate": (
                dict(strong_rna_surrogate) if strong_rna_surrogate else {}
            ),
            "fusion_defined_context_conflict": bool(
                fusion_defined_context_conflict
            ),
            "rare_marker_cross_lineage_marker_conflict": bool(
                cross_lineage_marker_conflict
            ),
            "mtc_neural_crest_context_conflict": bool(
                mtc_neural_crest_conflict
            ),
        }
    )
    if fusion_defined_context_conflict:
        hypothesis.details["fusion_defined_context_conflict_details"] = (
            dict(fusion_defined_context_conflict)
        )
    if cross_lineage_marker_conflict:
        hypothesis.details["rare_marker_cross_lineage_marker_conflict_details"] = (
            dict(cross_lineage_marker_conflict)
        )
    if mtc_neural_crest_conflict:
        hypothesis.details["mtc_neural_crest_context_conflict_details"] = (
            dict(mtc_neural_crest_conflict)
        )
    priority_class = 1
    priority_strength = marker_context_support
    complete_context_gated_marker_axis = bool(
        rule_promotes
        and not has_local_exact_support
        and required_count > 0
        and support_count >= required_count
        and marker_support >= 0.95
        and (top_is_context or context_support >= 0.90)
    )
    hypothesis.details["rare_marker_complete_context_gated_axis"] = (
        complete_context_gated_marker_axis
    )
    if (
        complete_context_gated_marker_axis
        and fusion_defined_code
        and bool(strong_rna_surrogate.get("strong"))
    ):
        priority_class = 3
        priority_strength = max(marker_context_support, marker_support)
    if fusion_defined_code and has_local_exact_support:
        priority_class = max(priority_class, 2)
        priority_strength = max(
            marker_context_support,
            0.5 * marker_context_support + 0.5 * hypothesis.fine_reference_support,
            priority_strength,
        )
    if (
        code == "NUTM"
        and fusion_defined_code
        and rule_promotes
        and not has_direct_fusion
        and bool(strong_rna_surrogate.get("strong"))
        and not blockers
    ):
        # NUTM1 is the curated discriminating RNA axis for NUT carcinoma
        # versus squamous/ADCC look-alikes. MYB alone is not an equivalent
        # ADCC anchor because NUT carcinoma can also express MYB.
        priority_class = 3
        priority_strength = max(priority_strength, marker_support)
        hypothesis.details["fusion_defined_rna_anchor"] = dict(strong_rna_surrogate)

    hypothesis.admit_adjudication_support(
        _ENTITY_CONSENSUS_MARKER_AXIS,
        marker_support,
        selector="rare_marker",
        blocking_reasons=blockers,
    )
    hypothesis.consider_for_report_label(
        selected_by="rare_marker",
        can_select=not blockers,
        blocking_reasons=blockers,
        priority=(priority_class, priority_strength),
    )


def _add_direct_fusion_features(
    hypotheses: dict[str, CancerTypeEvidence],
    fusion_scope_inference: Mapping[str, Any],
    analysis: Mapping[str, Any],
) -> None:
    code = _clean((fusion_scope_inference or {}).get("cancer_type"))
    if not code:
        return
    hypothesis = _hypothesis(hypotheses, code)
    hypothesis.add_source("direct_fusion")
    hypothesis.expression_reference_cancer_type = (
        hypothesis.expression_reference_cancer_type or _top_code(analysis)
    )
    hypothesis.reference_cancer_type = hypothesis.reference_cancer_type or _top_code(analysis)
    hypothesis.direct_fusion_support = 1.0
    hypothesis.basis = hypothesis.basis or fusion_scope_inference.get("basis") or ""
    hypothesis.confirmatory_tests = (
        hypothesis.confirmatory_tests
        or fusion_scope_inference.get("confirmatory_tests")
        or ""
    )
    hypothesis.caveat = hypothesis.caveat or fusion_scope_inference.get("caveat") or ""
    hypothesis.source = hypothesis.source or fusion_scope_inference.get("source") or ""
    hypothesis.details.update(
        {
            "fusion": fusion_scope_inference.get("fusion"),
            "expected_pair": fusion_scope_inference.get("expected_pair"),
        }
    )
    hypothesis.consider_for_report_label(
        selected_by="direct_fusion",
        can_select=True,
        blocking_reasons=(),
        priority=(3, 1.0),
    )
