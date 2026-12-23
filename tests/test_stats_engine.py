"""Numerical contract for the deterministic statistics layer."""
import numpy as np
import pandas as pd
import pytest

from analyst.eval.data_gen import generate
from analyst.graph.state import Artifact, ExecutionOutcome
from analyst.stats.engine import evaluate_artifacts, evaluate_request


def test_one_proportion_wilson_interval_and_exact_test():
    evidence = evaluate_request("t1", {
        "id": "conversion_rate",
        "kind": "one_proportion",
        "groups": [{"label": "converted", "successes": 60, "n": 100}],
        "null_value": 0.5,
    })

    assert evidence.status == "computed"
    assert evidence.intervals[0].method == "Wilson score"
    assert evidence.intervals[0].estimate == pytest.approx(0.6)
    assert evidence.intervals[0].lower == pytest.approx(0.5020, abs=1e-3)
    assert evidence.intervals[0].upper == pytest.approx(0.6906, abs=1e-3)
    assert evidence.test.name == "exact binomial test"
    assert evidence.test.p_value == pytest.approx(0.05689, rel=1e-3)
    assert evidence.test.significant is False
    assert evidence.effects[0].name == "Cohen's h"


def test_two_proportion_newcombe_interval_effects_and_z_test():
    evidence = evaluate_request("t1", {
        "id": "defect_rates",
        "kind": "two_proportion",
        "groups": [
            {"label": "A", "successes": 30, "n": 100},
            {"label": "B", "successes": 20, "n": 100},
        ],
    })

    assert evidence.status == "computed"
    difference = next(i for i in evidence.intervals if i.parameter.startswith("rate_difference"))
    assert difference.method == "Newcombe-Wilson"
    assert difference.estimate == pytest.approx(0.1)
    assert difference.lower < 0 < difference.upper
    assert evidence.test.name == "two-proportion z-test"
    assert evidence.test.statistic == pytest.approx(1.633, rel=1e-3)
    assert evidence.test.p_value == pytest.approx(0.1025, rel=1e-3)
    effects = {effect.name: effect for effect in evidence.effects}
    assert effects["odds ratio"].value == pytest.approx(12 / 7, rel=1e-6)
    assert effects["Cohen's h"].interpretation == "small"


def test_two_proportion_uses_fisher_for_sparse_counts():
    evidence = evaluate_request("t1", {
        "id": "rare_event",
        "kind": "two_proportion",
        "groups": [
            {"label": "A", "successes": 1, "n": 20},
            {"label": "B", "successes": 5, "n": 20},
        ],
    })

    assert evidence.status == "computed"
    assert evidence.test.name == "Fisher exact test"
    assert any("expected cell is below 5" in warning for warning in evidence.warnings)


def test_two_mean_welch_interval_and_hedges_g():
    evidence = evaluate_request("t2", {
        "id": "duration_difference",
        "kind": "two_mean",
        "groups": [
            {"label": "new", "mean": 5.0, "std": 2.0, "n": 40},
            {"label": "old", "mean": 4.0, "std": 2.0, "n": 50},
        ],
    })

    assert evidence.status == "computed"
    difference = next(i for i in evidence.intervals if i.parameter.startswith("mean_difference"))
    assert difference.estimate == pytest.approx(1.0)
    assert difference.lower > 0
    assert evidence.test.name == "Welch's t-test"
    assert evidence.test.statistic == pytest.approx(2.357, rel=1e-3)
    assert evidence.test.p_value == pytest.approx(0.0208, rel=2e-2)
    hedges = next(effect for effect in evidence.effects if effect.name == "Hedges' g")
    assert hedges.value == pytest.approx(0.496, rel=1e-2)
    assert hedges.interpretation == "small"


def test_one_mean_t_interval_test_and_cohen_d():
    evidence = evaluate_request("t2", {
        "id": "mean_against_target",
        "kind": "one_mean",
        "groups": [{"label": "cycle_time", "mean": 12.0, "std": 4.0, "n": 64}],
        "null_value": 10.0,
    })

    assert evidence.status == "computed"
    assert evidence.intervals[0].method == "Student t"
    assert evidence.test.name == "one-sample t-test"
    assert evidence.test.statistic == pytest.approx(4.0)
    assert evidence.effects[0].name == "Cohen's d"
    assert evidence.effects[0].value == pytest.approx(0.5)
    assert "p=" in evidence.summary


def test_chi_square_and_cramers_v_with_assumption_warning():
    evidence = evaluate_request("t3", {
        "id": "operator_by_outcome",
        "kind": "chi_square",
        "rows": ["A", "B"],
        "columns": ["defect", "ok"],
        "counts": [[30, 20], [15, 35]],
    })

    assert evidence.status == "computed"
    assert evidence.test.name.startswith("Pearson chi-square")
    assert evidence.test.p_value < 0.01
    effect = evidence.effects[0]
    assert effect.name == "Cramer's V"
    assert 0.2 < effect.value < 0.4

    sparse = evaluate_request("t3", {
        "id": "sparse",
        "kind": "chi_square",
        "rows": ["A", "B"],
        "columns": ["yes", "no"],
        "counts": [[1, 9], [0, 10]],
    })
    assert any("expected cells are below 5" in warning for warning in sparse.warnings)


def test_invalid_request_is_visible_and_does_not_raise():
    evidence = evaluate_request("t1", {
        "id": "impossible_rate",
        "kind": "one_proportion",
        "groups": [{"label": "A", "successes": 11, "n": 10}],
    })

    assert evidence.status == "invalid"
    assert "successes cannot exceed n" in evidence.warnings[0]


def test_artifact_scanner_accepts_one_or_many_requests():
    artifact = Artifact(
        task_id="t1",
        code="",
        outcome=ExecutionOutcome(status="ok", result={
            "answer": "done",
            "statistical_tests": {
                "id": "mean_ci",
                "kind": "one_mean",
                "groups": [{"label": "duration", "mean": 4.2, "std": 1.1, "n": 80}],
            },
        }),
    )

    evidence = evaluate_artifacts({"t1": artifact})
    assert list(evidence) == ["t1:mean_ci"]
    assert evidence["t1:mean_ci"].intervals[0].method == "Student t"


def test_stratified_standardization_detects_simpson_reversal_and_runs_cmh():
    evidence = evaluate_request("t4", {
        "id": "simpson_adjustment",
        "kind": "stratified_proportion",
        "direction": "lower",
        "standardization": "pooled",
        "cells": [
            {"group": "A", "stratum": "low", "successes": 1, "n": 10},
            {"group": "A", "stratum": "high", "successes": 36, "n": 100},
            {"group": "B", "stratum": "low", "successes": 18, "n": 100},
            {"group": "B", "stratum": "high", "successes": 4, "n": 10},
        ],
    })

    assert evidence.status == "computed"
    assert evidence.diagnostics["crude_ranking"] == ["B", "A"]
    assert evidence.diagnostics["adjusted_ranking"] == ["A", "B"]
    assert evidence.diagnostics["simpson_reversal"] is True
    assert evidence.diagnostics["adjusted_rates"] == pytest.approx({"A": 0.23, "B": 0.29})
    assert evidence.test.name.startswith("Cochran-Mantel-Haenszel")
    effects = {effect.name: effect.value for effect in evidence.effects}
    assert effects["crude risk difference:A-B"] > 0
    assert effects["adjusted risk difference:A-B"] < 0
    assert effects["Mantel-Haenszel common odds ratio"] < 1
    assert "winner reversed" in evidence.summary
    assert any("Simpson's paradox" in warning for warning in evidence.warnings)


def test_stratified_request_rejects_missing_overlap_cell():
    evidence = evaluate_request("t4", {
        "id": "missing_support",
        "kind": "stratified_proportion",
        "cells": [
            {"group": "A", "stratum": "low", "successes": 1, "n": 10},
            {"group": "A", "stratum": "high", "successes": 4, "n": 10},
            {"group": "B", "stratum": "low", "successes": 2, "n": 10},
        ],
    })

    assert evidence.status == "invalid"
    assert "complete 2x2 grid" in evidence.warnings[0]


def test_stratified_custom_weights_are_normalized_and_direction_is_respected():
    evidence = evaluate_request("t4", {
        "id": "custom_target",
        "kind": "stratified_proportion",
        "direction": "higher",
        "standardization": "custom",
        "reference_weights": {"low": 8, "high": 2},
        "cells": [
            {"group": "A", "stratum": "low", "successes": 10, "n": 100},
            {"group": "A", "stratum": "high", "successes": 36, "n": 100},
            {"group": "B", "stratum": "low", "successes": 18, "n": 100},
            {"group": "B", "stratum": "high", "successes": 40, "n": 100},
        ],
    })

    assert evidence.status == "computed"
    assert evidence.diagnostics["reference_weights"] == {"low": 0.8, "high": 0.2}
    assert evidence.diagnostics["adjusted_rates"] == pytest.approx({"A": 0.152, "B": 0.224})
    assert evidence.diagnostics["adjusted_ranking"] == ["B", "A"]


def test_planted_shift_and_supplier_traps_are_corrected(tmp_path):
    data_dir = tmp_path / "sample"
    generate(data_dir, seed=7)

    work_orders = pd.read_csv(data_dir / "work_orders.csv")
    products = pd.read_csv(data_dir / "products.csv")
    defects = (
        pd.read_csv(data_dir / "defects.csv")
        .groupby("wo_id", as_index=False).defect_count.sum()
    )
    shift_rows = (
        work_orders
        .merge(products[["product_id", "complexity"]], on="product_id")
        .merge(defects, on="wo_id", how="left")
        .fillna({"defect_count": 0})
        .groupby(["shift", "complexity"], as_index=False)
        .agg(successes=("defect_count", "sum"), n=("qty_produced", "sum"))
    )
    shift = evaluate_request("shift", {
        "id": "shift_mix_adjusted",
        "kind": "stratified_proportion",
        "direction": "lower",
        "cells": [
            {
                "group": row.shift,
                "stratum": row.complexity,
                "successes": int(row.successes),
                "n": int(row.n),
            }
            for row in shift_rows.itertuples()
        ],
    })
    assert shift.diagnostics["crude_ranking"][0] == "night"
    assert shift.diagnostics["adjusted_ranking"] == ["day", "evening", "night"]
    assert shift.diagnostics["simpson_reversal"] is True

    lots = pd.read_csv(data_dir / "material_lots.csv")
    supplier_rows = (
        lots.groupby(["supplier_id", "material"], as_index=False)
        .agg(successes=("defective_units", "sum"), n=("units", "sum"))
    )
    supplier = evaluate_request("supplier", {
        "id": "supplier_mix_adjusted",
        "kind": "stratified_proportion",
        "direction": "lower",
        "cells": [
            {
                "group": row.supplier_id,
                "stratum": row.material,
                "successes": int(row.successes),
                "n": int(row.n),
            }
            for row in supplier_rows.itertuples()
        ],
    })
    assert supplier.diagnostics["crude_ranking"][0] == "S2"
    assert supplier.diagnostics["adjusted_ranking"][0] == "S1"
    assert supplier.diagnostics["simpson_reversal"] is True


def _artifact(task_id, *requests):
    return Artifact(task_id=task_id, code="", outcome=ExecutionOutcome(
        status="ok", result={"statistical_tests": list(requests)}))


def _rates(request_id, a, b, n=1000):
    return {"id": request_id, "kind": "two_proportion", "groups": [
        {"label": "a", "successes": a, "n": n}, {"label": "b", "successes": b, "n": n}]}


def test_two_by_two_cramers_v_matches_scipy():
    from scipy.stats.contingency import association

    counts = [[12, 188], [30, 180]]
    evidence = evaluate_request("t", {
        "kind": "chi_square", "rows": ["a", "b"], "columns": ["x", "y"], "counts": counts})
    assert evidence.effects[0].value == pytest.approx(association(np.array(counts)), abs=1e-9)
    assert "Yates" in evidence.test.name  # the p-value keeps its correction


def test_chi_square_rejects_rates_presented_as_counts():
    evidence = evaluate_request("t", {
        "kind": "chi_square", "rows": ["a", "b"], "columns": ["x", "y"],
        "counts": [[0.9, 0.1], [0.2, 0.8]]})
    assert evidence.status == "invalid"
    assert "whole-number counts" in evidence.warnings[0]


def test_zero_events_do_not_mean_zero_uncertainty():
    cells = [{"group": g, "stratum": s, "successes": k, "n": 25}
             for g, s, k in [("A", "x", 0), ("A", "y", 0), ("B", "x", 3), ("B", "y", 4)]]
    evidence = evaluate_request("t", {"kind": "stratified_proportion", "cells": cells})
    intervals = {i.parameter: i for i in evidence.intervals}
    assert intervals["adjusted_rate:A"].estimate == 0
    assert intervals["adjusted_rate:A"].upper > 0.05
    assert "Wilson" in intervals["adjusted_rate:A"].method
    assert "Wilson" not in intervals["adjusted_rate:B"].method
    difference = intervals["adjusted_rate_difference:A-B"]
    assert difference.upper - difference.estimate > (
        intervals["adjusted_rate:B"].estimate - intervals["adjusted_rate:B"].lower)
    assert any("no events" in warning for warning in evidence.warnings)


def test_holm_adjustment_matches_a_worked_example():
    from analyst.graph.state import HypothesisTest, StatisticalEvidence
    from analyst.stats.engine import adjust_for_multiplicity

    evidence = {
        str(index): StatisticalEvidence(
            task_id="t", request_id=str(index), kind="k", status="computed", sample_size=10,
            test=HypothesisTest(name="z", statistic=index, p_value=p, significant=p < 0.05))
        for index, p in enumerate([0.01, 0.04, 0.03, 0.005])
    }
    adjust_for_multiplicity(evidence)
    tests = [item.test for item in evidence.values()]
    assert [t.adjusted_p_value for t in tests] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert [t.significant_adjusted for t in tests] == [True, False, False, True]
    assert all(t.significant and t.family_size == 4 for t in tests)
    assert "exploratory" in evidence["1"].warnings[0] and not evidence["0"].warnings


def test_adjustment_counts_distinct_tests_across_tasks():
    alone = evaluate_artifacts({"t1": _artifact("t1", _rates("x", 20, 40))})
    assert alone["t1:x"].test.adjusted_p_value is None

    # t2 repeats its input's test: still one hypothesis
    repeated = evaluate_artifacts({"t1": _artifact("t1", _rates("x", 20, 40)),
                                   "t2": _artifact("t2", _rates("again", 20, 40))})
    assert repeated["t2:again"].test.adjusted_p_value is None

    several = evaluate_artifacts({"t1": _artifact("t1", _rates("x", 20, 40), _rates("x", 30, 31)),
                                  "t2": _artifact("t2", _rates("y", 10, 25))})
    assert set(several) == {"t1:x", "t1:x_2", "t2:y"}  # a repeated id hides nothing
    assert {item.test.family_size for item in several.values()} == {3}
