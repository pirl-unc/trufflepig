"""Metastatic-site inference, decomposition selection, and purity reconciliation."""

from ..analyze import (
    reconcile_decomposition_purity,
    should_adopt_decomposition_purity,
)
from ..decomposition import (
    decompose_identity_backgrounds,
    decompose_sample,
)
from ..reporting import resolved_subtype_code_for_analysis

from ._facade import main_attr
from ._constants import (
    _LOGGER,
    _MET_SITE_TISSUE_TO_HINT,
    _MET_TEMPLATE_TO_SITE_HINT,
    _TEMPLATE_PRIMARY_COMPATIBILITY,
    _WEAK_MET_SITE_WARNING,
)
from ._io_and_qc import (
    _has_operational_analysis_reference,
    _is_defining_fusion_label,
)
from ._display import _cancer_label


def _canonical_met_site_hint(value):
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return None
    if text in set(_MET_TEMPLATE_TO_SITE_HINT.values()):
        return text
    if text in {"cns", "central_nervous_system", "central_nervous"}:
        return "brain"
    return _MET_SITE_TISSUE_TO_HINT.get(text)


def _primary_site_hints_for_analysis(analysis=None, cancer_code=None):
    hints = {
        hint
        for hint in (
            _canonical_met_site_hint(tissue)
            for tissue in _primary_tissues_for_analysis(
                analysis=analysis,
                cancer_code=cancer_code,
            )
        )
        if hint
    }
    try:
        desc, _ = _analysis_primary_descriptor(
            analysis=analysis,
            cancer_code=cancer_code,
        )
    except Exception:
        desc = ""
    desc = str(desc or "").lower().replace("-", "_").replace(" ", "_")
    for template, site_hint in _MET_TEMPLATE_TO_SITE_HINT.items():
        keywords = _TEMPLATE_PRIMARY_COMPATIBILITY.get(template, ())
        if any(str(keyword).lower() in desc for keyword in keywords):
            hints.add(site_hint)
    return hints


def _primary_tissues_for_analysis(analysis=None, cancer_code=None):
    lookup_code = None
    if analysis is not None:
        try:
            lookup_code = resolved_subtype_code_for_analysis(analysis)
        except Exception:
            lookup_code = None
    lookup_code = lookup_code or str(cancer_code or "").strip() or None
    if not lookup_code:
        return []
    try:
        from ..decomposition.templates import get_template_host_tissues

        tissues = get_template_host_tissues("solid_primary", cancer_type=lookup_code)
        if tissues:
            return tissues
    except Exception:
        pass
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        match = reg[reg["code"].astype(str) == str(lookup_code)]
        if not match.empty:
            tissue = str(match.iloc[0].get("primary_tissue") or "").strip()
            if tissue and tissue.lower() != "nan":
                return [tissue]
    except Exception:
        pass
    return []


def _infer_likely_met_site_context(
    analysis,
    *,
    explicit_site_hint=None,
    explicit_met_site=None,
    tumor_context="auto",
    decomposition_templates=None,
):
    """Select an RNA background context from strong off-primary tissue signal.

    This is intentionally not a user constraint. It is a report/decomposition
    prior for cases like BLCA with a high liver residual program: strong host
    tissue evidence should make the liver-met model compete even if the user did
    not pass ``--site-hint liver``.
    """

    if not analysis or analysis.get("sample_mode") not in {None, "auto", "solid"}:
        return None
    if explicit_site_hint or explicit_met_site or decomposition_templates:
        return None
    if tumor_context == "primary":
        return None

    tissue_scores = list(analysis.get("tissue_scores") or [])
    if not tissue_scores:
        return None
    top_tissue, top_score, top_n = tissue_scores[0]
    top_tissue = str(top_tissue or "").strip()
    top_score = float(top_score or 0.0)
    site_hint = _MET_SITE_TISSUE_TO_HINT.get(top_tissue)
    if not site_hint or top_score < 0.90:
        return None

    cancer_code = str(analysis.get("cancer_type") or "").strip()
    primary_tissues = _primary_tissues_for_analysis(
        analysis=analysis,
        cancer_code=cancer_code,
    )
    if top_tissue in set(primary_tissues):
        return None
    if site_hint in _primary_site_hints_for_analysis(
        analysis=analysis,
        cancer_code=cancer_code,
    ):
        return None

    score_by_tissue = {
        str(tissue): float(score or 0.0) for tissue, score, _ in tissue_scores
    }
    primary_scores = [
        (tissue, score_by_tissue.get(tissue, 0.0)) for tissue in primary_tissues
    ]
    primary_tissue, primary_score = (
        max(primary_scores, key=lambda item: item[1])
        if primary_scores
        else ("", 0.0)
    )
    if top_score - primary_score < 0.10:
        return None

    return {
        "site": site_hint,
        "tissue": top_tissue,
        "score": top_score,
        "n_genes": int(top_n or 0),
        "primary_tissue": primary_tissue,
        "primary_tissue_score": float(primary_score),
        "basis": "strong_off_primary_host_tissue",
        "message": (
            f"Strong {top_tissue.replace('_', ' ')} host/background program "
            f"({top_score:.2f}) exceeds the expected primary-tissue program "
            f"{primary_tissue.replace('_', ' ') if primary_tissue else 'unknown'} "
            f"({primary_score:.2f}); the RNA model will use a "
            f"{site_hint.replace('_', ' ')} background for decomposition and "
            "target attribution. This does not establish the biopsy site or a "
            "metastatic site."
        ),
    }


def _site_evidence_supports_met_site(site_evidence):
    if not isinstance(site_evidence, dict):
        return None
    if "site_supported" in site_evidence:
        return bool(site_evidence.get("site_supported"))
    return None


def _decomposition_met_site_is_supported(decomp_result, *, analysis=None):
    template = str(getattr(decomp_result, "template", "") or "")
    if not template.startswith("met_"):
        return False
    # ``--met-site`` is specimen metadata, not an inference from the fit.  A
    # matching template therefore has a known host site even when its component
    # fit carries an over-explanation warning.  Keep mismatched templates
    # ineligible so explicit liver metadata cannot bless (for example) a bone
    # model.
    constraints = (analysis or {}).get("analysis_constraints") or {}
    explicit_met_site = _canonical_met_site_hint(constraints.get("met_site"))
    if explicit_met_site:
        return _MET_TEMPLATE_TO_SITE_HINT.get(template) == explicit_met_site
    site_evidence = getattr(decomp_result, "site_evidence", None)
    site_supported = _site_evidence_supports_met_site(site_evidence)
    warnings = getattr(decomp_result, "warnings", None) or []
    if any("No non-tumor components in template" in str(warning) for warning in warnings):
        return False
    explicit_site_context = (
        isinstance(site_evidence, dict) and site_evidence.get("basis") == "site_hint"
    )
    if site_supported is not None:
        if not site_supported or explicit_site_context:
            return site_supported
        overexplained = any(
            "overexplained by the fitted stromal/immune reference background"
            in str(warning)
            for warning in warnings
        )
        if overexplained:
            return False
        return True
    if any(_WEAK_MET_SITE_WARNING in str(warning) for warning in warnings):
        return False
    if (
        "Primary tissue support exceeds metastatic-site support" in warnings
        or (getattr(decomp_result, "template_site_factor", 0.0) or 0.0) < 0.75
        or (getattr(decomp_result, "template_tissue_score", 0.0) or 0.0) < 0.4
    ):
        return False
    return True


def _decomposition_met_site_can_propagate(decomp_result, *, analysis=None):
    """Whether a met template should act as a literal metastatic site.

    A primary-compatible template can be well-supported evidence for the
    background/site *fit* (for example GBM with a brain template) without being
    evidence of metastasis. Keep that propagation decision separate from the
    evidence-support decision used by report summaries.
    """
    if not _decomposition_met_site_is_supported(decomp_result, analysis=analysis):
        return False
    template = str(getattr(decomp_result, "template", "") or "")
    if analysis is not None and _template_primary_compatible(
        template,
        analysis=analysis,
        cancer_code=analysis.get("cancer_type"),
    ):
        return False
    return True


def _supported_decomposition_met_site(analysis):
    if not isinstance(analysis, dict):
        return None
    decomp_results = analysis.get("decomposition_results") or []
    if decomp_results:
        best = decomp_results[0]
        if _decomposition_met_site_can_propagate(best, analysis=analysis):
            return _MET_TEMPLATE_TO_SITE_HINT.get(str(getattr(best, "template", "")))
    decomposition = analysis.get("decomposition") or {}
    supported = decomposition.get("supported_met_site")
    return supported or None


def _effective_met_site_for_background(analysis):
    constraints = analysis.get("analysis_constraints") or {}
    return (
        constraints.get("met_site")
        or ((analysis.get("inferred_site_context") or {}).get("site"))
        or _supported_decomposition_met_site(analysis)
    )


def _decomposition_matches_report_reference(decomp_result, *, reference_code, report_code):
    """Whether a decomposition hypothesis is compatible with the report label."""
    code = str(getattr(decomp_result, "cancer_type", "") or "").strip()
    reference_code = str(reference_code or "").strip()
    report_code = str(report_code or "").strip()
    if not code:
        return False
    if code in {reference_code, report_code}:
        return True
    try:
        from ..analyze.cancer_type_context import registry_parent_code

        return bool(
            (report_code and registry_parent_code(report_code) == code)
            or (code and registry_parent_code(code) in {reference_code, report_code})
        )
    except Exception:
        return False


def _decomposition_is_acceptable_background_model(
    decomp_result,
    *,
    analysis=None,
    report_code=None,
):
    """Whether a model is eligible to drive purity and target subtraction.

    A metastatic template can fit an ordinary primary specimen simply because
    its extra host component absorbs expression.  Fit-derived site evidence is
    useful as a comparison, but it is not independent evidence that the sample
    came from that site.  Require an explicit/inferred site context (or an
    explicitly metastatic run) before such a template can become the selected
    model.  Primary-compatible templates remain eligible because they do not
    imply a metastatic site change.
    """
    template = str(getattr(decomp_result, "template", "") or "")
    if not template.startswith("met_"):
        return True
    if _template_primary_compatible(
        template,
        analysis=analysis,
        cancer_code=report_code or (analysis or {}).get("cancer_type"),
    ):
        return True
    analysis = analysis or {}
    constraints = analysis.get("analysis_constraints") or {}
    requested_templates = {
        str(value or "").strip()
        for value in (constraints.get("decomposition_templates") or [])
    }
    if template in requested_templates:
        return True
    if str(constraints.get("tumor_context") or "").strip().lower() == "met":
        return _decomposition_met_site_is_supported(
            decomp_result, analysis=analysis
        )

    template_site = _MET_TEMPLATE_TO_SITE_HINT.get(template)
    independent_sites = {
        site
        for site in (
            _canonical_met_site_hint(constraints.get("site_hint")),
            _canonical_met_site_hint(constraints.get("met_site")),
            _canonical_met_site_hint(
                (analysis.get("inferred_site_context") or {}).get("site")
            ),
        )
        if site
    }
    return bool(template_site and template_site in independent_sites)


def _prioritize_report_compatible_decomposition(
    decomp_results,
    *,
    reference_code,
    report_code,
    enabled,
    analysis=None,
):
    """Put the report-compatible decomposition first for target attribution.

    The decomposer scores fit hypotheses, not diagnoses. For a known supplied
    or refined report label, a discordant template can remain useful as an
    uncertainty signal, but it should not silently become the background model
    for target subtraction when a reference-compatible fit exists.
    """
    # Candidate-independent background models are deliberately ineligible
    # for purity, site, target attribution, and report display.  They share the
    # complete-beam transport so cancer-type decision logic can inspect them.
    decomp_results = [
        row
        for row in (decomp_results or ())
        if str(getattr(row, "model_role", "report_decomposition") or "")
        != "identity_background"
    ]
    if not decomp_results:
        return decomp_results
    reference_code = str(reference_code or "").strip()
    report_code = str(report_code or "").strip()
    if not enabled and not (reference_code or report_code):
        return decomp_results
    first = decomp_results[0]
    if _decomposition_matches_report_reference(
        first, reference_code=reference_code, report_code=report_code
    ) and _decomposition_is_acceptable_background_model(
        first, analysis=analysis, report_code=report_code
    ):
        return decomp_results
    compatible = [
        row
        for row in decomp_results
        if _decomposition_matches_report_reference(
            row, reference_code=reference_code, report_code=report_code
        )
        and _decomposition_is_acceptable_background_model(
            row, analysis=analysis, report_code=report_code
        )
    ]
    if not compatible:
        return decomp_results
    selected = max(compatible, key=lambda row: float(getattr(row, "score", 0.0) or 0.0))
    selected_code = str(getattr(selected, "cancer_type", "") or "").strip()
    if selected_code == reference_code and selected_code != report_code:
        warning = (
            "Selected fallback-reference decomposition for target/background "
            f"attribution; raw best fit was {first.cancer_type}/{first.template}"
        )
    else:
        warning = (
            "Selected report-compatible decomposition for target/background "
            f"attribution; raw best fit was {first.cancer_type}/{first.template}"
        )
    warnings = getattr(selected, "warnings", None)
    if isinstance(warnings, list) and warning not in warnings:
        warnings.append(warning)
    return [selected] + [row for row in decomp_results if row is not selected]


def _fit_report_scope_decompositions(
    df_expr,
    analysis,
    *,
    report_code,
    reference_code,
    sample_mode,
    tumor_context,
    explicit_site_hint,
    inferred_site_context,
    template_overrides,
    sample_context,
):
    """Fit the complete decomposition beam for one synchronized report scope."""

    candidate_codes = []
    reference_code = str(reference_code or "").strip()
    report_code = str(report_code or "").strip()
    if reference_code:
        candidate_codes.append(reference_code)

    expression_code = str(
        analysis.get("expression_reference_cancer_type") or ""
    ).strip()
    for code in (expression_code, report_code):
        if not code or code in candidate_codes or _is_defining_fusion_label(code):
            continue
        if main_attr("_has_operational_analysis_reference", _has_operational_analysis_reference)(code):
            candidate_codes.append(code)

    for row in analysis.get("candidate_trace") or []:
        code = str(row.get("code") or "").strip()
        if code and code not in candidate_codes:
            candidate_codes.append(code)

    inferred_site_context = inferred_site_context or {}
    decomposition_site_hint = explicit_site_hint or inferred_site_context.get("site")
    decomposition_tumor_context = (
        "met"
        if inferred_site_context
        and tumor_context == "auto"
        and not template_overrides
        else tumor_context
    )
    results = main_attr("decompose_sample", decompose_sample)(
        df_expr,
        cancer_types=candidate_codes or [report_code],
        top_k=None,
        sample_mode=sample_mode,
        tumor_context=decomposition_tumor_context,
        site_hint=decomposition_site_hint,
        templates=template_overrides or None,
        sample_context=sample_context,
        # Reuse the ranker trace, including the final entity's recomputed purity.
        # Missing explicitly requested entities are filled by decompose_sample.
        candidate_rows=analysis.get("candidate_trace"),
    )
    identity_results = main_attr("decompose_identity_backgrounds", decompose_identity_backgrounds)(
        df_expr,
        sample_mode=sample_mode,
        sample_context=sample_context,
    )
    results.extend(identity_results)
    return results, candidate_codes, {
        "site_hint": decomposition_site_hint,
        "tumor_context": decomposition_tumor_context,
        "identity_background_models": len(identity_results),
    }


def _attach_lineage_panel_decomposition_attribution(
    analysis,
    decomp_results,
):
    """Explain whether lineage-panel markers remain in the tumor residual.

    Candidate decomposition scores are not independent cancer-type votes: they
    reuse the ranker's support. Gene-level attribution is still valuable for a
    different question—whether a lineage program came from modeled host/TME
    background or remained in the tumor residual. Persist that distinction as
    post-selection corroboration only.
    """
    summary = analysis.get("lineage_panel_evidence") or {}
    top_panel = str(summary.get("top_panel") or "").strip()
    if not top_panel or not decomp_results:
        return None
    panel_evidence = next(
        (
            row
            for row in (summary.get("panels") or [])
            if str(row.get("panel_name") or "").strip() == top_panel
        ),
        None,
    )
    if panel_evidence is None:
        return None
    panel_code = str(panel_evidence.get("parent_cohort") or "").strip()
    decomposition = next(
        (
            row
            for row in decomp_results
            if str(getattr(row, "cancer_type", "") or "").strip() == panel_code
        ),
        None,
    )
    if decomposition is None:
        return None
    from ..lineage_panels import attribute_panel_markers_to_decomposition

    attribution = attribute_panel_markers_to_decomposition(
        panel_evidence,
        getattr(decomposition, "gene_attribution", None),
    )
    attribution["decomposition_cancer_type"] = str(
        getattr(decomposition, "cancer_type", "") or ""
    )
    attribution["decomposition_template"] = str(
        getattr(decomposition, "template", "") or ""
    )
    summary["decomposition_attribution"] = attribution
    evidence = analysis.get("cancer_type_evidence")
    if isinstance(evidence, dict):
        evidence["lineage_panel_evidence"] = summary
    analysis["lineage_panel_evidence"] = summary
    return attribution


def _reconcile_purity_after_decomposition(
    analysis, best_decomp, *, reference_cancer_code, effective_purity, run
):
    """Post-decomposition purity reconciliation, run once for the winning decomposition
    BEFORE ``_finalize_fused_purity``: adopt a valid decomposition purity, promote a
    lineage-panel override, then cap the interval by the modeled non-tumor mass.

    The decomposition's purity is only safe to adopt when its cancer_type matches the
    classifier or is a descendant of a deliberately broad classifier/report node, AND
    its template has non-tumor compartments
    (``should_adopt_decomposition_purity``): a template with no TME compartments trivially
    returns fraction=1.0 (everything maps to tumor by construction), which is not a purity
    measurement — the canonical failure case is a CRC sample the classifier scored at 36%
    (COAD) whose best-fit template was BRCA/solid_primary with "No non-tumor components",
    propagating fraction=100% as the headline purity.

    Mutates ``analysis["purity"]`` (and the winner's candidate_trace row, via
    ``_set_analysis_purity``) in place, and returns the possibly-updated
    ``effective_purity`` the caller threads onward.
    """
    # Snapshot the independent pre-decomposition estimate before any adoption.
    # The previous implementation captured it after ``_set_analysis_purity`` and
    # therefore logged the adopted 5% estimate as its own 5% comparator.
    classifier_purity = analysis.get("purity")
    classifier_purity_snapshot = (
        dict(classifier_purity) if isinstance(classifier_purity, dict) else {}
    )
    if should_adopt_decomposition_purity(reference_cancer_code, best_decomp):
        decomp_purity = best_decomp.purity_result
        if isinstance(decomp_purity, dict):
            # Reconcile a FRAGILE decomposition purity against the independent classifier
            # signals before adoption (policy chosen 2026-07-07): a fragile fit that disagrees
            # with every independent signal is rejected (keep the classifier purity); otherwise a
            # fragile fit is adopted with its interval widened to span the plausible template
            # range. A non-fragile fit is adopted unchanged (prior behavior). On "reject",
            # effective_purity stays the classifier purity (set by the caller), so the
            # lineage-panel override below never promotes the rejected fit.
            stability = (analysis.get("decomposition") or {}).get("purity_stability")
            action, reconciled = reconcile_decomposition_purity(
                classifier_purity_snapshot, decomp_purity, stability
            )
            if isinstance(analysis.get("decomposition"), dict):
                analysis["decomposition"]["purity_reconciliation"] = action
            if action != "reject":
                # Single source of truth: analysis['purity'] and the winner's candidate_trace row
                # become the same object, so the in-place lineage-panel override below stays in sync.
                effective_purity = reconciled
                _set_analysis_purity(analysis, effective_purity)

    # Propagate a lineage-panel purity override back into ``analysis["purity"]`` so every
    # downstream report is consistent (bug 2026-04-14: user saw 23% in the headline and 64%
    # in the decomposition-hypotheses table). When the decomposition's best hypothesis used a
    # lineage estimator we promote it and preserve the original estimate under an accurately
    # named pre-decomposition audit record.
    purity_source_best = (
        effective_purity.get("purity_source")
        if isinstance(effective_purity, dict)
        else None
    )
    if (
        purity_source_best in ("lineage_panel",)
        and isinstance(effective_purity, dict)
        and "overall_estimate" in effective_purity
    ):
        orig_purity = classifier_purity_snapshot
        analysis["purity"]["pre_decomposition_estimate"] = orig_purity.get(
            "overall_estimate"
        )
        analysis["purity"]["pre_decomposition_lower"] = orig_purity.get(
            "overall_lower"
        )
        analysis["purity"]["pre_decomposition_upper"] = orig_purity.get(
            "overall_upper"
        )
        analysis["purity"]["pre_decomposition_source"] = orig_purity.get(
            "purity_source"
        )
        analysis["purity"]["overall_estimate"] = effective_purity["overall_estimate"]
        analysis["purity"]["overall_lower"] = effective_purity.get(
            "overall_lower", effective_purity["overall_estimate"]
        )
        analysis["purity"]["overall_upper"] = effective_purity.get(
            "overall_upper", effective_purity["overall_estimate"]
        )
        analysis["purity"]["purity_source"] = purity_source_best
        analysis["purity"]["lineage_tumor_fraction"] = effective_purity.get(
            "lineage_tumor_fraction"
        )
        print(
            f"[analysis] Adopted lineage-panel purity "
            f"{analysis['purity']['overall_estimate']:.0%} "
            f"(pre-decomposition estimate was "
            f"{orig_purity.get('overall_estimate', 0):.0%})"
        )

    purity = analysis["purity"]
    if _constrain_purity_interval_with_decomposition(purity, best_decomp):
        interval_cap = purity.get("components", {}).get("decomposition_interval_cap", {})
        effective_purity = purity
        print(
            "[analysis] Purity upper bound constrained by decomposition: "
            f"{interval_cap.get('original_upper', 0):.0%} -> "
            f"{interval_cap.get('constrained_upper', 0):.0%}"
        )
        run.note_step(
            "purity_interval_refinement",
            outputs={
                "overall_estimate": purity.get("overall_estimate"),
                "overall_lower": purity.get("overall_lower"),
                "overall_upper": purity.get("overall_upper"),
                "decomposition_interval_cap": interval_cap,
            },
        )
    return effective_purity


def _finalize_fused_purity(analysis):
    """Final purity pass: preserve the primary interval + guard saturation.

    After every adoption/override/cap above has settled ``analysis["purity"]``, keep
    that integrated point and interval as the single primary estimate. Component
    disagreement remains audit metadata instead of being pooled a second time. A
    point numerically pinned to 100% may be replaced by a non-saturated physical
    decomposition residual, as in the rare-tumor saturation failure where identity
    and ESTIMATE maxed out while the residual still measured background.
    Grounded in the HCC1395×HPA in-silico mixture benchmark; see
    ``trufflepig.purity_integration.best_purity_estimate``. Callers run this BEFORE the
    ReportView freeze so every headline read (figure, brief, markdown) sees the same
    finalized number by construction. Mutates ``analysis["purity"]`` in place; any
    failure is swallowed (keep the pre-fusion purity) so it never aborts a finished run.
    """
    try:
        from ..purity_integration import best_purity_estimate

        final_purity = analysis.get("purity")
        if not isinstance(final_purity, dict):
            return
        stability = (analysis.get("decomposition") or {}).get("purity_stability")
        # Decomposition's independent physical cross-check is its RESIDUAL FRACTION — the mass
        # fraction of the tumor-specific residual after background subtraction (CLAUDE.md:
        # "the PRIMARY purity signal"). This is the independent PHYSICAL tumor-vs-background
        # reading, and it is what discriminates a genuinely-pure sample from a lineage-identity
        # artifact: for a rare tissue type (NUT carcinoma) whose lineage-identity genes and
        # ESTIMATE both saturate to 100%, the residual fraction stays ~0.55, exposing the
        # saturation. (The purity_stability hypothesis range mirrors the already-adopted overall
        # estimate, so it would echo the saturated 100% and defeat the guard — do NOT use it as
        # the decomposition point.)
        decomp_comp = (final_purity.get("components") or {}).get("decomposition") or {}
        resid = decomp_comp.get("residual_fraction")
        decomp_arg = None
        if isinstance(resid, (int, float)):
            decomp_arg = {
                "overall_estimate": float(resid),
                "fragile": bool((stability or {}).get("fragile")),
            }
        best = best_purity_estimate(final_purity, decomposition=decomp_arg)
        if best is None:
            return
        final_purity["pre_fusion_estimate"] = final_purity.get("overall_estimate")
        # Preserve the physical decomposition cap. When the adopted decomposition models
        # non-tumor mass, _constrain_purity_interval_with_decomposition may have already
        # capped overall_upper below 1.0 (purity cannot exceed 1 − modeled non-tumor mass).
        # The finalizer must not re-open that structural bound. Clamp the selected interval.
        decomp_cap = (
            (final_purity.get("components") or {}).get("decomposition_interval_cap") or {}
        ).get("constrained_upper")
        est, lo, up = _clamp_interval_to_cap(
            best["overall_estimate"],
            best["overall_lower"],
            best["overall_upper"],
            decomp_cap,
        )
        final_purity["overall_estimate"] = est
        final_purity["overall_lower"] = lo
        final_purity["overall_upper"] = up
        final_purity["best_integration"] = {
            "i2": best["i2"],
            "method_agreement": best["method_agreement"],
            "n_methods": best["n_methods"],
            "point_source": best["point_source"],
            "interval_source": best.get("interval_source"),
            "method_weights": best.get("method_weights", {}),
            "ceiling_excluded_methods": best.get(
                "ceiling_excluded_methods", []
            ),
        }
        if best["point_source"] == "desaturated_fusion":
            final_source = "background_residual"
            final_purity["purity_source"] = final_source
            components = final_purity.get("components") or {}
            integration = components.get("integration")
            if isinstance(integration, dict):
                integration["source"] = final_source
    except Exception:  # noqa: BLE001 - purity honesty pass must never abort a finished run
        main_attr("_LOGGER", _LOGGER).warning(
            "best_purity_estimate failed; keeping pre-fusion purity", exc_info=True
        )


def _clamp_interval_to_cap(estimate, lower, upper, cap):
    """Clamp a (point, lower, upper) purity interval so ``upper`` never exceeds ``cap``.

    ``cap`` is the physical decomposition ceiling written by
    ``_constrain_purity_interval_with_decomposition`` (purity cannot exceed
    ``1 − modeled non-tumor mass``). The random-effects fusion is unaware of it,
    so its pooled upper can widen back above the cap on method disagreement.
    A no-op when ``cap`` is absent/non-numeric. The point stays the best estimate
    but is pulled down to the ceiling if it (or the lower bound) somehow exceeds it,
    keeping ``lower ≤ estimate ≤ upper`` coherent.
    """
    estimate = float(estimate)
    lower = float(lower)
    upper = float(upper)
    if isinstance(cap, (int, float)):
        upper = min(upper, float(cap))
    if estimate > upper:
        estimate = upper
    if lower > upper:
        lower = upper
    return estimate, lower, upper


def _constrain_purity_interval_with_decomposition(purity, decomp_result):
    """Cap impossible 100% purity endpoints when TME is explicitly modeled."""

    if not isinstance(purity, dict) or decomp_result is None:
        return False
    try:
        estimate = float(purity.get("overall_estimate"))
        old_upper = float(purity.get("overall_upper"))
    except (TypeError, ValueError):
        return False
    if old_upper <= estimate:
        return False

    fractions = getattr(decomp_result, "fractions", None) or {}
    non_tumor_fraction = 0.0
    for component, value in fractions.items():
        if str(component) == "tumor":
            continue
        try:
            non_tumor_fraction += max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    if non_tumor_fraction < 0.05:
        return False

    # Conservative: require only half of the point-estimated non-tumor mass to
    # remain possible, rather than treating decomposition as an exact bound.
    min_non_tumor_floor = 0.5 * non_tumor_fraction
    capped_upper = max(estimate, min(old_upper, 1.0 - min_non_tumor_floor))
    if capped_upper >= old_upper - 1e-9:
        return False

    purity["overall_upper"] = float(capped_upper)
    components = purity.setdefault("components", {})
    if isinstance(components, dict):
        components["decomposition_interval_cap"] = {
            "original_upper": old_upper,
            "constrained_upper": float(capped_upper),
            "modeled_non_tumor_fraction": float(non_tumor_fraction),
            "minimum_non_tumor_floor": float(min_non_tumor_floor),
            "basis": "best_fit_decomposition_non_tumor_components",
        }
    return True


def _analysis_primary_descriptor(analysis=None, cancer_code=None):
    lookup_code = None
    if analysis is not None:
        try:
            lookup_code = resolved_subtype_code_for_analysis(analysis)
        except Exception:
            lookup_code = None
    lookup_code = lookup_code or str(cancer_code or "").strip() or None
    if not lookup_code:
        return "", None
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        match = reg[reg["code"] == lookup_code]
        if not match.empty:
            row = match.iloc[0]
            bits = [
                str(row.get("primary_tissue") or "").strip(),
                str(row.get("primary_template") or "").strip(),
            ]
            desc = " ".join(bit for bit in bits if bit and bit.lower() != "nan").lower()
            return desc, lookup_code
    except Exception:
        pass
    return str(lookup_code).lower(), lookup_code


def _template_primary_compatible(template_name, *, analysis=None, cancer_code=None):
    template_text = str(template_name or "").strip()
    if not template_text.startswith("met_"):
        return False
    site_hint = _MET_TEMPLATE_TO_SITE_HINT.get(template_text)
    if site_hint and site_hint in _primary_site_hints_for_analysis(
        analysis=analysis,
        cancer_code=cancer_code,
    ):
        return True
    desc, _ = _analysis_primary_descriptor(analysis=analysis, cancer_code=cancer_code)
    keywords = _TEMPLATE_PRIMARY_COMPATIBILITY.get(template_text, ())
    return any(keyword in desc for keyword in keywords)


def _template_site_display(template_name, *, analysis=None, cancer_code=None):
    mapping = {
        "met_adrenal": "adrenal",
        "met_bone": "bone",
        "met_brain": "brain",
        "met_liver": "liver",
        "met_lung": "lung",
        "met_lymph_node": "lymph node",
        "met_peritoneal": "peritoneal",
        "met_skin": "skin",
        "met_soft_tissue": "soft-tissue",
        "solid_primary": "primary site",
        "pure_population": "pure population",
        "heme_blood": "blood",
        "heme_marrow": "marrow",
        "heme_nodal": "lymphoid / nodal",
    }
    template_text = str(template_name or "").strip()
    base = mapping.get(template_text, template_text.replace("_", " "))
    if template_text == "solid_primary":
        return "primary site"
    if template_text.startswith("met_"):
        if _template_primary_compatible(
            template_text, analysis=analysis, cancer_code=cancer_code
        ):
            return f"primary-compatible {base} context"
        # These names identify the external normal-tissue reference used by the
        # RNA decomposition.  They are not observations of the patient's biopsy
        # site and must not read like a metastatic-site call.
        return f"external {base} reference context"
    return base


def _hypothesis_display_label(result, *, primary_code=None, analysis=None):
    cancer_code = str(getattr(result, "cancer_type", "") or "").strip()
    template = str(getattr(result, "template", "") or "").strip()
    if template.startswith("met_") and not _decomposition_met_site_is_supported(
        result, analysis=analysis
    ):
        cancer_label = _cancer_label(cancer_code)
        if primary_code and cancer_code == primary_code:
            return (
                f"{cancer_label} using an external tissue reference "
                "(site not resolved)"
            )
        return (
            f"{cancer_label} comparison using an external tissue reference "
            "(site not resolved)"
        )
    return _hypothesis_label(
        f"{cancer_code} / {template}",
        primary_code=primary_code,
        analysis=analysis,
    )


def _report_scope_cancer_type(cancer_type):
    """Resolve non-TCGA registry labels that should remain visible in reports."""
    text = str(cancer_type or "").strip()
    if not text:
        return None
    norm = text.lower().replace("-", " ").replace("_", " ").strip()
    aliases = {
        "nut": "NUTM",
        "nut carcinoma": "NUTM",
        "nut midline carcinoma": "NUTM",
        "nutm": "NUTM",
        "nutm1": "NUTM",
        "nutm1 rearranged carcinoma": "NUTM",
    }
    if norm in aliases:
        return aliases[norm]
    code = text.upper()
    try:
        from trufflepig.cancer_ontology import cancer_type_registry

        reg = cancer_type_registry()
        codes_by_upper = {
            str(reg_code).upper(): str(reg_code)
            for reg_code in reg["code"].dropna().astype(str)
        }
        if code in codes_by_upper:
            return codes_by_upper[code]
        match = reg[reg["name"].astype(str).str.lower() == norm]
        if not match.empty:
            return str(match.iloc[0]["code"])
    except Exception:
        return None
    return None


def _set_analysis_purity(analysis, purity, code=None):
    """Single source of truth for the winner's purity.

    Writes ``analysis['purity']`` and the matching ``candidate_trace`` row's ``purity_result`` to
    the SAME object in one step. The winner's purity lives in both places — ``analysis['purity']``
    is what reports read, and ``decompose_sample`` reuses the candidate row — so every write must
    update both or a later consumer reads a stale duplicate (the reroute-desync bug class). Routing
    all purity writes through here makes that impossible by construction. ``code`` selects the row
    (defaults to the current call); pass it explicitly when writing before ``cancer_type`` is set.
    """
    analysis["purity"] = purity
    target = str(code or analysis.get("cancer_type") or "")
    for row in analysis.get("candidate_trace") or []:
        if str(row.get("code")) == target:
            row["purity_result"] = purity
            break


def _finalize_purity_for_final_call(analysis, df_expr, final_code):
    """Recompute the WHOLE purity for the FINAL evidence-refined cancer type when it differs
    from the code the purity was originally computed for.

    ``analyze_sample`` binds purity (and its one decomposition, via ``finalize_winner_purity``)
    to the pre-evidence RANKING WINNER, which runs before the evidence selector. When the
    selector then refines the call to a DIFFERENT code, everything code/lineage-dependent —
    ``cancer_type``, ``lineage_compartment``, ``estimate_gated_for_lineage``, the gated
    ``overall_estimate``, integration source, the signature/reference purity, AND the
    decomposition — still describes the pre-evidence code (an ATRT scored as LGG got a
    solid-mode decomposition; a Sarcoma/Heme rescue still used ESTIMATE). This recomputes the
    full purity for ``final_code`` (explicit → trusted, no expression override) so the reported
    purity is consistent with the final call. No-op when they already agree; fully fallback-safe.

    This does NOT feed the cancer-TYPE call (``final_call`` is chosen upstream by the ranker +
    selector); it only makes the reported PURITY consistent with that call. Eliminating the
    recompute entirely — computing the decomposition once, directly for the final code — is
    redesign-doc Phase 4 Stage 4 (fold report-scope selection into the ranking so the winner
    already equals the final code), which changes what the selector reads and so is gated by the
    565-sample confusion eval; this function is the intermediate that keeps purity correct until
    then. Renamed from ``_reroute_decomposition_to_call`` (which misleadingly named a decomposition
    re-route for a full purity recompute).
    """
    try:
        purity = analysis.get("purity") or {}
        dc = (purity.get("components") or {}).get("decomposition") or {}
        if not final_code or not isinstance(dc, dict) or not dc.get("mode"):
            return
        # Recompute whenever the evidence-refined call differs from the code the purity was
        # actually computed for (``purity['cancer_type']``). Comparing the decomposition
        # ``dc['mode']`` instead is unsafe: the decomposition component may have ALREADY
        # lineage-overridden its mode to the refined lineage, so equal modes can still hide a
        # stale cancer_type / lineage_compartment / ESTIMATE-gating / signature+reference purity
        # (the report would say SARC while every other purity field came from the pre-evidence code).
        if str(final_code) == str(purity.get("cancer_type") or ""):
            return  # purity already computed for the final code → consistent
        from ..tumor_purity import estimate_tumor_purity

        # full recompute for the refined call → consistent gating / overall / compartment / decomposition
        # (the refined call can be a reference-free rare type; estimate_tumor_purity degrades gracefully)
        rerouted = estimate_tumor_purity(df_expr, cancer_type=final_code)
        # Single source of truth: write analysis['purity'] AND the refined call's candidate_trace row
        # together. ``decompose_sample`` is later handed ``candidate_rows`` and reuses that row's
        # ``purity_result``; left stale it would overwrite the rerouted purity and the report would
        # lose the refined lineage/gating. (cancer_type isn't set to final_code yet here → pass it.)
        _set_analysis_purity(analysis, rerouted, code=final_code)
    except Exception:  # noqa: BLE001 — reporting refinement; never break the analysis
        main_attr("_LOGGER", _LOGGER).warning("purity re-route to evidence call failed", exc_info=True)


def _hypothesis_label(text, *, primary_code=None, analysis=None):
    label = str(text or "").strip()
    if not label:
        return ""
    if " pattern" in label or "-like " in label:
        return label
    if " / " not in label:
        return _cancer_label(label)
    cancer_code, template = [part.strip() for part in label.split(" / ", 1)]
    cancer_label = _cancer_label(cancer_code)
    template_label = _template_site_display(
        template,
        analysis=analysis,
        cancer_code=primary_code or cancer_code,
    )
    if template_label == "primary-site-compatible context":
        if primary_code and cancer_code == primary_code:
            return f"{cancer_label} primary-site pattern"
        return f"{cancer_label}-like primary-site pattern"
    if template_label.endswith("context"):
        if primary_code and cancer_code == primary_code:
            return f"{cancer_label} {template_label}"
        return f"{cancer_label}-like {template_label}"
    if primary_code and cancer_code == primary_code:
        return f"{cancer_label} {template_label} pattern"
    return f"{cancer_label}-like {template_label} pattern"
