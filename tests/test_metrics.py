import numpy as np
import pytest
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

from evaluation.calibration import fit_temperature, rescale
from evaluation.many_draws import STATISTICS
from evaluation.metrics import (
    auprc,
    auroc,
    classification_metrics,
    expected_calibration_error,
    quadratic_kappa,
    risk_coverage,
    selective_metrics,
    youden_threshold,
)
from evaluation.results import METRICS
from evaluation.statistical_analysis import (
    bootstrap_ci,
    bootstrap_indices,
    delong_test,
    draw_copies,
    holm,
    judge_difference,
    mcnemar_test,
    one_per_patient,
)
from losses.label_space import VIEWS, aggregate


def binary_scores(n=300, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return rng.normal(y * shift, 1.0), y


def as_prob(score):
    p = 1 / (1 + np.exp(-score))
    return np.c_[1 - p, p]


def test_perfect_prediction():
    y = np.array([0, 1, 2, 3, 4, 2])
    m = classification_metrics(np.eye(5)[y], y)
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "auroc"):
        assert m[name] == pytest.approx(1.0)
    assert m["mae"] == 0 and m["ece"] == pytest.approx(0.0)


def test_fast_metrics_match_scikit_learn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 4, 60)
        prob = np.round(rng.dirichlet(np.ones(4), 60), 1)  # rounding creates ties
        assert quadratic_kappa(prob.argmax(1), y, 4) == pytest.approx(cohen_kappa_score(y, prob.argmax(1), weights="quadratic"))
        assert auroc(prob, y) == pytest.approx(np.mean([roc_auc_score(y == c, prob[:, c]) for c in range(4)]))
        assert auprc(prob, y) == pytest.approx(np.mean([average_precision_score(y == c, prob[:, c]) for c in range(4)]))
        binary = prob[:, :2] / np.maximum(prob[:, :2].sum(1, keepdims=True), 1e-9)
        assert auprc(binary, y % 2) == pytest.approx(average_precision_score(y % 2, binary[:, 1]))
    assert np.isnan(quadratic_kappa(np.ones(5, int), np.ones(5, int), 4))
    assert np.isnan(auroc(as_prob(np.arange(3.0)), np.zeros(3, int))) and np.isnan(auprc(as_prob(np.arange(3.0)), np.ones(3, int)))


def test_sensitivity_and_specificity_of_binary_task():
    prob = as_prob(np.array([-2.0, -1.0, 2.0, 1.0, -1.0]))
    m = classification_metrics(prob, np.array([0, 0, 0, 1, 1]))
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["sensitivity"] == pytest.approx(1 / 2)


def test_ece_of_a_known_case():
    confidence = np.array([0.95] * 10)
    correct = np.array([1] * 6 + [0] * 4)
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.35)


def test_risk_coverage_orders_by_uncertainty():
    coverage, risk = risk_coverage(np.array([0.1, 0.9, 0.5]), np.array([0, 1, 0]))
    assert coverage.tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3])
    perfect = selective_metrics(np.array([0.1, 0.9, 0.5]), np.array([0, 1, 0]))
    assert perfect["error_auroc"] == 1.0 and perfect["eaurc"] == pytest.approx(0.0)


def test_youden_threshold_separates_classes():
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    assert youden_threshold(p, np.array([0, 0, 0, 1, 1])) == pytest.approx(0.7)


def macular(correct, y, kind):
    """Five-class output that gives the probability ``correct`` to the right side of DME against no DME."""
    prob = np.full((len(y), 5), 0.0)
    prob[:, 0], prob[:, 2] = np.where(y == 1, 1 - correct, correct), np.where(y == 1, correct, 1 - correct)
    return {"dme_prob": prob} if kind == "softmax" else {"dme_alpha": 1 + 20 * prob, "dme_prob": prob}


@pytest.mark.parametrize("kind", ["softmax", "dirichlet"])
def test_temperature_of_a_model_that_is_right_about_every_validation_eye(kind):
    """Few easy eyes must not turn a softmax output into zeros and ones."""
    y = np.arange(34) % 2
    pred = macular(np.linspace(0.7, 0.95, 34), y, kind)
    tau = fit_temperature(pred, "dme", y, VIEWS["dme_binary"])
    assert 0.2 < tau < 1.0
    prob = aggregate(rescale(pred, "dme", tau)[0], VIEWS["dme_binary"])
    assert 1e-6 < prob.min() and len(np.unique(prob[:, 1].round(9))) > 15


def test_temperature_corrects_an_overconfident_model():
    rng = np.random.default_rng(6)
    logit = rng.normal(0, 1.5, 3000)
    y = (rng.random(3000) < 1 / (1 + np.exp(-logit))).astype(int)
    said = 1 / (1 + np.exp(-3 * logit))  # three times too confident
    pred = macular(np.where(y == 1, said, 1 - said), y, "softmax")
    assert fit_temperature(pred, "dme", y, VIEWS["dme_binary"]) == pytest.approx(3.0, rel=0.1)
    small = [fit_temperature({k: v[i : i + 40] for k, v in pred.items()}, "dme", y[i : i + 40], VIEWS["dme_binary"]) for i in range(0, 3000, 40)]
    assert 1.8 < np.median(small) < 3.0  # the prior holds 40 eyes back, but not much


def test_delong_auc_matches_sklearn_and_variance_matches_bootstrap():
    rng = np.random.default_rng(3)
    a, y = binary_scores(seed=3)
    b = a * 0.6 + rng.normal(0, 1, len(a))
    res = delong_test(a, b, y)
    assert res["auc_a"] == pytest.approx(roc_auc_score(y, a))
    assert res["auc_b"] == pytest.approx(roc_auc_score(y, b))
    deltas = []
    for _ in range(1500):
        i = rng.integers(0, len(y), len(y))
        deltas.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    se = (res["auc_a"] - res["auc_b"]) / res["z"]
    assert se == pytest.approx(np.std(deltas), rel=0.12)


def test_delong_is_calibrated_under_the_null():
    rng = np.random.default_rng(4)
    p_values = []
    for _ in range(400):
        y = rng.integers(0, 2, 120)
        base = rng.normal(y, 1)
        p_values.append(delong_test(base + rng.normal(0, 1, 120), base + rng.normal(0, 1, 120), y)["p"])
    assert 0.02 < np.mean(np.array(p_values) < 0.05) < 0.09


def test_identical_scores_give_p_one():
    a, y = binary_scores()
    assert delong_test(a, a, y)["p"] == 1.0
    assert mcnemar_test(np.array([True, False]), np.array([True, False]))["p"] == 1.0


def test_mcnemar_exact_value():
    a = np.array([True] * 8 + [False] * 1)
    b = ~a
    assert mcnemar_test(a, b)["p"] == pytest.approx(0.0390625)


def test_holm_reference_example():
    assert holm([0.01, 0.04, 0.03, 0.005]).tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_patient_bootstrap_is_wider_than_record_bootstrap():
    """Duplicated records inside a patient must not shrink the interval."""
    score, y = binary_scores(120)
    prob, y4 = as_prob(np.repeat(score, 4)), np.repeat(y, 4)
    auc = lambda p, t: roc_auc_score(t, p[:, 1]) if len(np.unique(t)) == 2 else np.nan
    by_patient = bootstrap_ci(prob, y4, np.repeat(np.arange(120), 4), auc, 400)
    by_record = bootstrap_ci(prob, y4, np.arange(480), auc, 400)
    assert by_patient["high"] - by_patient["low"] > 1.5 * (by_record["high"] - by_record["low"])


@pytest.mark.parametrize("k, rare", ((2, 0), (2, 1), (3, 2)))
def test_many_draws_equal_the_metrics_on_the_resampled_records(k, rare):
    rng, weights = np.random.default_rng(6), np.array([0.5, 0.5, -1.0])
    patient = rng.permutation(np.repeat([f"p{i}" for i in range(25)], 3))[:60]  # one to three records of a patient, in any order
    y, decision = rng.choice([c for c in range(k) if c != rare], 60), rng.integers(0, k, (60, 3))
    y[np.isin(patient, ["p3", "p8"])] = rare  # some samples miss this class
    prob = np.round(rng.dirichlet(np.ones(k), (60, 3)), 1)  # rounding creates ties
    samples = list(bootstrap_indices(patient, 200, seed=4))
    copies = np.concatenate(list(draw_copies(patient, 200, seed=4, at_once=70)))
    assert any((y[i] != rare).all() for i in samples)
    for name, prepare in STATISTICS.items():
        slow = [sum(w * METRICS[name](prob[i, m], decision[i, m], y[i]) for m, w in enumerate(weights)) for i in samples]
        assert prepare(weights, prob, decision, y, np.unique(patient, return_inverse=True)[1])(copies) == pytest.approx(np.array(slow), nan_ok=True), name


def test_interval_and_p_value_of_a_difference():
    draws = np.r_[np.linspace(0.01, 1, 98), -0.1, 0.0, np.nan]  # two of 100 defined samples are not above zero
    out = judge_difference(0.5, draws)
    assert out["difference"] == 0.5 and out["p"] == pytest.approx(2 * 3 / 101)
    assert (out["low"], out["high"]) == pytest.approx(tuple(np.quantile(draws[:-1], [0.025, 0.975])))
    assert judge_difference(0.0, np.full(50, 1e-17))["p"] == 1.0  # rounding errors are no difference


def test_one_per_patient_returns_each_patient_once():
    patients = np.array(["a", "a", "b", "c", "c", "c"])
    picked = one_per_patient(patients)
    assert sorted(patients[picked]) == ["a", "b", "c"]
