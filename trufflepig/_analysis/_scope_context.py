"""Report-scope propagation and cancer-type context synchronization."""

from ..analyze import (
    cancer_type_context_from_analysis,
    cancer_type_tree_relationship,
)
from ..cancer_ontology import cancer_codes_entity_compatible
from ..reporting import cancer_code_display_name

from ._facade import main_attr
from ._constants import _LOGGER
from ._io_and_qc import (
    _has_operational_analysis_reference,
    _has_pan_cancer_expression_cohort,
    _is_defining_fusion_label,
    _is_registry_only_label,
    _registry_parent_analysis_scope,
)
from ._decomposition_purity import (
    _finalize_purity_for_final_call,
    _report_scope_cancer_type,
)


def _veto_local_reference_lineage_flip(
    analysis, df_expr, report_scope_cancer_type, rna_inferred_cancer_type, selected_scope
):
    """Veto a LOCAL-EXPRESSION-REFERENCE flip that crosses lineage against an agreeing
    bulk classifier + compartment_call.

    The deconvolved local-reference channel mis-rescues epithelial samples to sarcoma (the
    epithelial→sarcoma attractor was the original failure mode, but the same contract applies to
    most cross-lineage local-reference flips). Targeted, low-regression: only the
    ``local_expression_reference`` channel is vetoed (a fusion / marker / literature rescue is
    trusted), and only when the refined lineage disagrees with BOTH the bulk classifier's call AND
    the compartment_call top — two independent signals agreeing on the lineage outweigh a single
    deconvolved-reference flip.

    Carve-out: a flip INTO the **embryonal** lineage is exempt. Embryonal tumors
    (hepatoblastoma, neuroblastoma) systematically transcribe their solid tissue-of-origin program,
    so the bulk classifier AND compartment_call *both* (wrongly) agree on "solid" while the
    deconvolved local reference — which carries an actual embryonal reference profile — is the one
    signal that is right. Vetoing that flip would revert a correct rescue (HEPB→LIHC, NBL→PCPG) to a
    worse call, so embryonal targets are never vetoed.

    Returns the (possibly reverted) ``report_scope_cancer_type`` and records the veto on
    ``analysis``.
    """
    if not report_scope_cancer_type or report_scope_cancer_type == rna_inferred_cancer_type:
        return report_scope_cancer_type
    if (selected_scope or {}).get("selected_by") != "local_expression_reference":
        return report_scope_cancer_type
    try:
        from ..cancer_type_centroid import compartment_call
        from ..expression_decomposition import _group_to_mode
        from trufflepig.cancer_ontology import cancer_lineage_group
        from ..tumor_purity import _build_sample_tpm_by_symbol

        # Only treat the compartment as a corroborating signal when it ACTUALLY returned a
        # confident call: an abstention (compartment=None) or a near-tie (confident=False) is not
        # an independent signal, and mapping its empty/grazing label through _group_to_mode would
        # silently default to "solid" — making the veto fire as if two signals agreed when one was
        # simply absent. Leave comp=None in those cases so the `comp and …` guard below short-circuits.
        comp_call = compartment_call(_build_sample_tpm_by_symbol(df_expr))
        comp = (
            _group_to_mode(comp_call["compartment"])
            if comp_call.get("compartment") and comp_call.get("confident")
            else None
        )
        refined = _group_to_mode(cancer_lineage_group(report_scope_cancer_type) or "")
        pre = (_group_to_mode(cancer_lineage_group(rna_inferred_cancer_type) or "")
               if rna_inferred_cancer_type else None)
        # refined != "embryonal": a flip into the embryonal lineage is a legitimate rescue, not the
        # spurious sarcoma attractor this veto targets (see the carve-out in the docstring). Both the
        # bulk classifier and compartment_call systematically mis-read embryonal tumors as their
        # solid tissue-of-origin, so their "agreement" here is not two independent signals.
        if (
            comp
            and refined
            and pre
            and refined != comp
            and pre == comp
            and refined != "embryonal"
        ):
            veto_reason = (
                f"local_expression_reference cross-lineage flip ({pre} -> {refined}) "
                f"conflicts with the bulk classifier ({pre}) and compartment_call ({comp})"
            )
            analysis["cancer_type_evidence_vetoed"] = {
                "vetoed_call": report_scope_cancer_type,
                "kept_call": rna_inferred_cancer_type,
                "reason": veto_reason,
            }
            # _apply_cancer_type_evidence already wrote the vetoed selection into the analysis; revert
            # those analysis-level keys too, or downstream label helpers re-surface the vetoed SARC_* call.
            analysis["inferred_cancer_type"] = rna_inferred_cancer_type
            analysis["expression_reference_cancer_type"] = rna_inferred_cancer_type
            analysis.pop("primary_expression_context", None)
            cte = analysis.get("cancer_type_evidence")
            if isinstance(cte, dict):
                cte["selected"] = None
                graph = cte.get("staged_evidence_graph")
                if isinstance(graph, dict):
                    graph_selected = graph.get("selected")
                    if graph_selected:
                        graph["vetoed_selected"] = dict(graph_selected)
                    graph["selected"] = None
                    for channel in graph.get("channels") or []:
                        if not isinstance(channel, dict):
                            continue
                        if not channel.get("selects_report_label"):
                            continue
                        candidate = (
                            channel.get("candidate_code") or channel.get("code") or ""
                        )
                        if str(candidate) != str(report_scope_cancer_type):
                            continue
                        channel["selects_report_label"] = False
                        channel["status"] = "vetoed"
                        details = channel.get("details")
                        if not isinstance(details, dict):
                            details = {}
                            channel["details"] = details
                        details["veto_reason"] = veto_reason
            return None  # revert to the pre-evidence (bulk) call
    except Exception:  # noqa: BLE001 — refinement guard; never break the analysis
        main_attr("_LOGGER", _LOGGER).warning("local-reference lineage veto failed", exc_info=True)
    return report_scope_cancer_type


def _restore_report_scope_metadata(
    analysis,
    *,
    report_scope_cancer_type,
    report_scope_parent_cancer_type,
):
    """Restore whether the pre-adjudication call was explicitly report-scoped."""
    for key, value in (
        ("report_scope_cancer_type", report_scope_cancer_type),
        ("report_scope_parent_cancer_type", report_scope_parent_cancer_type),
    ):
        if value:
            analysis[key] = value
        else:
            analysis.pop(key, None)


def _propagate_report_scope_selection(
    analysis,
    df_expr,
    *,
    report_scope_cancer_type,
    selected_scope,
    rna_inferred_cancer_type,
    rna_inferred_cancer_name=None,
    analysis_cancer_type=None,
    fusion_scope_inference=None,
    rare_scope_inference=None,
    fine_scope_inference=None,
):
    """Apply one evidence-selected report scope to the shared analysis state."""

    selected_scope = selected_scope or {}
    reference_code = (
        selected_scope.get("reference_cancer_type")
        or rna_inferred_cancer_type
    )
    analysis["reference_cancer_type"] = reference_code
    analysis["expression_reference_cancer_type"] = (
        selected_scope.get("expression_reference_cancer_type")
        or reference_code
    )
    analysis["inferred_cancer_type"] = report_scope_cancer_type
    analysis["reference_cancer_name"] = cancer_code_display_name(
        reference_code,
        reference_code or rna_inferred_cancer_name,
    )
    analysis["report_scope_cancer_type"] = report_scope_cancer_type
    analysis["cancer_type"] = report_scope_cancer_type
    analysis["cancer_name"] = cancer_code_display_name(
        report_scope_cancer_type,
        report_scope_cancer_type,
    )
    # Candidate ranking may attach a disease-specific rescue to its temporary
    # winner.  Once integrated evidence selects an unrelated entity, that
    # rescue is useful provenance but must not continue to describe the final
    # report basis (for example, a basal-BRCA rescue on a final NUTM call).
    call_rescue = analysis.get("cancer_call_rescue") or {}
    rescue_code = str(call_rescue.get("recommended_code") or "").strip()
    if rescue_code and not cancer_codes_entity_compatible(
        report_scope_cancer_type,
        rescue_code,
    ):
        analysis["retained_cancer_call_rescue"] = call_rescue
        analysis.pop("cancer_call_rescue", None)
    # ``analyze_sample`` binds purity to the pre-evidence ranker winner.
    # Recompute it whenever an integrated selector changes the final entity.
    _finalize_purity_for_final_call(
        analysis,
        df_expr,
        report_scope_cancer_type,
    )
    if analysis_cancer_type:
        analysis["report_scope_parent_cancer_type"] = analysis_cancer_type
    elif fine_scope_inference and fine_scope_inference.get(
        "reference_cancer_type"
    ):
        analysis["report_scope_parent_cancer_type"] = fine_scope_inference[
            "reference_cancer_type"
        ]
    if fusion_scope_inference:
        analysis["fusion_report_scope_inference"] = fusion_scope_inference
    if rare_scope_inference:
        analysis["rare_report_scope_inference"] = rare_scope_inference
    else:
        analysis.pop("rare_report_scope_inference", None)
    if fine_scope_inference:
        analysis["fine_report_scope_inference"] = fine_scope_inference
    else:
        analysis.pop("fine_report_scope_inference", None)


def _synchronize_cancer_type_context(analysis, *, supplied_cancer_type):
    """Resolve tree roles, sanitize sibling references, and persist the result."""

    # Exclusions are derived state relative to the active report node. A
    # post-selection sibling change can make yesterday's excluded code today's
    # diagnosis, so retain only codes that are still siblings before rebuilding
    # context. New sibling exclusions from active reference/expression roles are
    # added by ``cancer_type_context_from_analysis`` below.
    report_code = str(
        analysis.get("report_scope_cancer_type")
        or analysis.get("cancer_type")
        or ""
    ).strip()
    excluded_values = analysis.get("excluded_sibling_cancer_type_contexts") or ()
    if isinstance(excluded_values, str):
        excluded_values = (excluded_values,)
    current_siblings = sorted(
        {
            str(code).strip()
            for code in excluded_values
            if str(code).strip()
            and cancer_type_tree_relationship(report_code, code) == "sibling"
        }
    )
    if current_siblings:
        analysis["excluded_sibling_cancer_type_contexts"] = current_siblings
    else:
        analysis.pop("excluded_sibling_cancer_type_contexts", None)

    context = cancer_type_context_from_analysis(
        analysis,
        supplied_cancer_type=supplied_cancer_type,
    )
    _apply_cancer_type_context_roles(analysis, context)
    context = cancer_type_context_from_analysis(
        analysis,
        supplied_cancer_type=supplied_cancer_type,
    )
    analysis["cancer_type_context"] = context.to_dict()
    return context


def _apply_cancer_type_evidence(
    analysis,
    df_expr,
    *,
    rna_inferred_cancer_type,
    fusion_scope_inference,
    report_scope_cancer_type,
    rare_scope_inference,
    fine_scope_inference,
    cancer_type_decision=None,
):
    """Run the unified cancer-type evidence selector and propagate its output.

    Returns ``(cancer_type_evidence, selected_scope, report_scope_cancer_type,
    rare_scope_inference, fine_scope_inference)``. Mutates ``analysis`` in
    place with ``cancer_type_evidence``, ``inferred_cancer_type``,
    ``expression_reference_cancer_type``, and ``primary_expression_context``
    keys when a selection is made.

    Lifted out of ``_analyze_body`` so the wiring contract has a small,
    testable surface — see ``tests/test_cancer_type_evidence.py``.
    """
    try:
        from ..cancer_type_evidence import select_report_scope_from_evidence
    except ImportError:
        main_attr("_LOGGER", _LOGGER).warning(
            "select_report_scope_from_evidence is unavailable; cancer-type "
            "evidence will not be computed",
            exc_info=True,
        )
        return (
            None,
            None,
            report_scope_cancer_type,
            rare_scope_inference,
            fine_scope_inference,
        )

    try:
        cancer_type_evidence = select_report_scope_from_evidence(
            df_expr,
            analysis,
            rare_marker_hypotheses=analysis.get("rare_marker_hypotheses"),
            fusion_scope_inference=fusion_scope_inference,
            cancer_type_decision=cancer_type_decision,
        )
    except (KeyError, ValueError, TypeError):
        main_attr("_LOGGER", _LOGGER).warning(
            "select_report_scope_from_evidence failed; cancer-type "
            "evidence will not be computed",
            exc_info=True,
        )
        return (
            None,
            None,
            report_scope_cancer_type,
            rare_scope_inference,
            fine_scope_inference,
        )

    analysis["cancer_type_evidence"] = cancer_type_evidence
    # Wiring point #2: expose the lineage-panel verdict as a
    # top-level analysis key so analysis-parameters.json carries
    # it for debugging and downstream consumers that don't dig
    # into cancer_type_evidence themselves.
    panel_evidence = (cancer_type_evidence or {}).get("lineage_panel_evidence")
    if panel_evidence is not None:
        analysis["lineage_panel_evidence"] = panel_evidence
    selected_scope = (cancer_type_evidence or {}).get("selected")
    if selected_scope and selected_scope.get("cancer_type"):
        # These report-basis slots describe the current winning selector, not
        # historical evidence. A second adjudication pass must not carry a
        # superseded rare/fine rationale into the new entity's narrative.
        rare_scope_inference = None
        fine_scope_inference = None
        analysis.pop("rare_report_scope_inference", None)
        analysis.pop("fine_report_scope_inference", None)
        analysis["inferred_cancer_type"] = selected_scope["cancer_type"]
        analysis["expression_reference_cancer_type"] = (
            selected_scope.get("expression_reference_cancer_type")
            or rna_inferred_cancer_type
        )
        analysis["primary_expression_context"] = (
            (cancer_type_evidence or {}).get("primary_expression_context")
        )
        selected_by = str(selected_scope.get("selected_by") or "")
        if selected_by not in {
            "primary_expression_match",
            "pan_cancer_signature_ranker",
        }:
            report_scope_cancer_type = selected_scope["cancer_type"]
            # Route by the winning selector, not by evidence-source
            # set-membership: multiple selectors can fire on the same
            # hypothesis (e.g. fine_reference + rare_marker both
            # contribute weight), and the prior set-membership check
            # would have routed a fine_reference-selected hypothesis
            # into ``rare_scope_inference`` purely because rare_marker
            # also appeared in the source list.
            if selected_by == "rare_marker":
                rare_scope_inference = selected_scope
            elif selected_by in ("fine_reference", "local_expression_reference"):
                fine_scope_inference = selected_scope
    return (
        cancer_type_evidence,
        selected_scope,
        report_scope_cancer_type,
        rare_scope_inference,
        fine_scope_inference,
    )


def _apply_cancer_type_context_roles(analysis, cancer_type_context):
    """Propagate resolved cancer-type roles to top-level analysis fields.

    The report label, broad fallback reference, and best expression reference
    are related but not interchangeable. Keeping them synchronized here avoids
    downstream modules re-deriving subtly different answers.
    """
    report_code = cancer_type_context.code_for("report")
    reference_code = (
        cancer_type_context.code_for("reference")
        or cancer_type_context.code_for("cohort")
        or report_code
    )
    parent_code = cancer_type_context.code_for("parent")
    expression_code = (
        cancer_type_context.code_for("expression")
        or reference_code
        or report_code
    )
    if cancer_type_context.requested_reference_code:
        analysis.setdefault(
            "requested_reference_cancer_type",
            cancer_type_context.requested_reference_code,
        )
    if cancer_type_context.requested_expression_code:
        analysis.setdefault(
            "requested_expression_reference_cancer_type",
            cancer_type_context.requested_expression_code,
        )
    if cancer_type_context.excluded_sibling_codes:
        analysis["excluded_sibling_cancer_type_contexts"] = list(
            cancer_type_context.excluded_sibling_codes
        )
    else:
        analysis.pop("excluded_sibling_cancer_type_contexts", None)
    if reference_code:
        analysis["reference_cancer_type"] = reference_code
        analysis["reference_cancer_name"] = cancer_code_display_name(
            reference_code,
            reference_code,
        )
        analysis["fallback_expression_reference_cancer_type"] = reference_code
    if parent_code:
        analysis["report_scope_parent_cancer_type"] = parent_code
    else:
        analysis.pop("report_scope_parent_cancer_type", None)
    if expression_code:
        analysis["expression_reference_cancer_type"] = expression_code
    if expression_code == report_code and expression_code == reference_code:
        role = "same_reference"
    elif expression_code == report_code and cancer_type_context.best_expression_direct:
        role = "report_label_exact"
    elif cancer_type_context.expression_relationship == "ancestor":
        role = "ancestor_fallback_reference"
    elif cancer_type_context.expression_relationship == "descendant":
        role = "descendant_expression_reference_only"
    elif cancer_type_context.expression_relationship == "independent":
        role = "independent_fallback_reference"
    else:
        role = "related_exact_reference"
    analysis["expression_reference_role"] = role
    analysis["expression_reference_is_direct"] = bool(
        cancer_type_context.best_expression_direct
    )
    analysis["cancer_type_tree_roles"] = {
        "report": {
            "code": report_code,
            "role": "diagnosis",
            "relationship": "same",
        },
        "reference": {
            "code": reference_code,
            "role": "analysis_context",
            "relationship": cancer_type_context.reference_relationship,
        },
        "expression": {
            "code": expression_code,
            "role": "expression_reference",
            "relationship": cancer_type_context.expression_relationship,
        },
        "excluded_siblings": list(cancer_type_context.excluded_sibling_codes),
    }


def _analysis_input_cancer_type(cancer_type):
    """Return (composition_scope, report_scope) for an analyze label.

    Three kinds of labels are distinguished:

    1. Plain pan-cancer expression-cohort code (TCGA-backed cohort, e.g.
       COAD, SARC) — constrains analysis directly.
       Returns ``(code, None)``.
    2. Registry child of an expression cohort (e.g. SARC_SYN → SARC) —
       analysis runs against the parent cohort, the child stays as the
       report label.  Returns ``(parent_code, child_code)``.
    3. Registry-only or local-reference-only labels without a pan-cancer
       cohort column (e.g. NUTM, OS) — stay report-only while the RNA
       classifier runs unconstrained for cross-checking.
       Returns ``(None, code)``.
    """
    if not cancer_type:
        return None, None
    from ..plot import resolve_cancer_type

    try:
        resolved = resolve_cancer_type(cancer_type)
    except ValueError:
        report_scope = _report_scope_cancer_type(cancer_type)
        if report_scope:
            return _registry_parent_analysis_scope(report_scope), report_scope
        raise

    # A typed own-cohort or member-union reference is operational in its own right. Check it before
    # following the registry parent; otherwise a concrete cohort such as COAD is incorrectly
    # promoted to its now-operational grouping parent CRC.
    if _has_pan_cancer_expression_cohort(resolved):
        return resolved, None

    parent = _registry_parent_analysis_scope(resolved)
    if parent:
        return parent, resolved
    if not _has_pan_cancer_expression_cohort(resolved):
        report_scope = _report_scope_cancer_type(resolved)
        if report_scope:
            parent = _registry_parent_analysis_scope(report_scope)
            if parent:
                return parent, report_scope
            if (
                main_attr("_has_operational_analysis_reference", _has_operational_analysis_reference)(resolved)
                and not _is_defining_fusion_label(resolved)
            ):
                return resolved, None
            return None, report_scope
    if _is_registry_only_label(resolved):
        return None, resolved
    return resolved, None


def _infer_registry_report_scope_from_rna(df_expr, analysis):
    """Infer rare non-TCGA report scopes from strong RNA surrogates.

    This is intentionally hypothesis-level. It lets expression-only runs
    surface NUT carcinoma when NUTM1 is ectopically expressed, but the
    report still keeps the TCGA-backed RNA classifier as a cross-check.
    """
    from ..rare_inference import infer_rare_cancer_report_scope_from_rna

    return infer_rare_cancer_report_scope_from_rna(df_expr, analysis)


def _analysis_constraints(
    cancer_type=None,
    sample_mode="auto",
    tumor_context="auto",
    site_hint=None,
    decomposition_templates=None,
    met_site=None,
    hla_types=None,
    variants=None,
):
    constraints = {}
    if cancer_type:
        constraints["cancer_type"] = cancer_type
    if sample_mode and sample_mode != "auto":
        constraints["sample_mode"] = sample_mode
    if tumor_context and tumor_context != "auto":
        constraints["tumor_context"] = tumor_context
    if site_hint:
        constraints["site_hint"] = site_hint
    if decomposition_templates:
        constraints["decomposition_templates"] = list(decomposition_templates)
    if met_site:
        constraints["met_site"] = met_site
    if hla_types:
        from ..hla import parse_hla_types

        parsed_hla = parse_hla_types(hla_types)
        if parsed_hla:
            constraints["hla_types"] = parsed_hla
            constraints["hla_types_raw"] = hla_types
    if variants:
        from ..variants import split_variant_inputs

        parsed_variants = split_variant_inputs(variants)
        if parsed_variants:
            constraints["variants"] = parsed_variants
    return constraints
