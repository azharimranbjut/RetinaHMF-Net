"""Statistics, tables and figures from the stored predictions of imitated runs with a known order."""
import os
import zlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from evaluation.metrics import auroc as make_tables_auroc
from evaluation.statistical_analysis import bootstrap_indices
from experiments import analyse, case_study, make_figures, make_tables
from experiments.run_experiments import CURVES, FRACTIONS, GROUPS, WITHOUT_ZERO, STARTS
from losses.label_space import VIEWS
from models.uncertainty_fusion import RULES, trust_factor
from utils.common import write_json
from utils.config import load_config

EYES, FOLDS = 120, 2
WIDE = np.arange(EYES) // 2 % 3 == 2
RNG = np.random.default_rng(3)
DR = RNG.integers(0, 3, EYES)
DME = ((DR > 0) & (RNG.random(EYES) < 0.6)).astype(int)
# Skill per run and task: the full model is best, fundus knows little about DME.
LIMIT = 0.3  # referral above this uncertainty; 0.1 more in the second fold
SKILL = {"retinahmf": (2.5, 2.5), "unimodal_fundus": (1.8, 0.1), "unimodal_oct": (0.3, 2.0), "fusion_concat": (1.2, 1.2)}


def opinion(y: np.ndarray, classes: int, skill: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = skill * np.eye(classes)[np.maximum(y, 0)] + rng.normal(size=(len(y), classes))
    prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return {"prob": prob, "decision": prob.argmax(1), "uncertainty": 1 - prob.max(1), "y": y, "conflict": 1 - prob.max(1),
            "contributions": np.tile([1.0, 2.0, 1.0, 0.0], (len(y), 1))}


def write(folder, name: str, rows: np.ndarray, tasks: dict[str, tuple[np.ndarray, int, float]], seed: int) -> None:
    arrays = {"rows": rows, "patient": rows // 2, "quality": np.full((len(rows), 2), 0.9)}
    for i, (task, (y, classes, skill)) in enumerate(tasks.items()):
        arrays |= {f"{task}_{k}": v for k, v in opinion(y, classes, skill, 1000 * seed + i).items()}
        p = arrays[f"{task}_prob"]
        # Fine classes before a calibration that changes nothing, evidence for DR only.
        fine = {5: lambda: p, 3: lambda: np.stack([p[:, 0], *[p[:, 1] / 3] * 3, p[:, 2]], 1),
                2: lambda: np.stack([p[:, 0], p[:, 1] / 2, p[:, 1] / 2, 0 * p[:, 0], 0 * p[:, 0]], 1)}[classes]()
        arrays[f"raw_{task}_{'alpha' if task == 'dr' else 'prob'}"] = fine * (5 / (1 - p.max(1, keepdims=True)) if task == "dr" else 1)  # uncertainty 1 - max p
    np.savez(folder / f"{name}.npz", **arrays)


def without_answer(file) -> None:
    """The DR answer of an OCT image if no OCT image ever had a DR grade."""
    arrays = dict(np.load(file))
    n = len(arrays["rows"])
    np.savez(file, **arrays | {"raw_dr_alpha": np.ones((n, 5)), "dr_prob": np.tile([0.2, 0.6, 0.2], (n, 1))})


def with_discount(file, trust: float = 0.8) -> None:
    """Answers from one image after the discount by a reliability, which is 0 where the modality never saw a label."""
    arrays = dict(np.load(file))
    for task in ("dr", "dme"):
        for key in ({f"raw_{task}_alpha", f"raw_{task}_prob"} & set(arrays)):
            total = arrays[key].sum(1, keepdims=True)
            known = np.ptp(arrays[key], axis=1).max() > 0
            arrays[key] = trust * arrays[key] + (1 - trust) * total / 5
            arrays[f"{task}_reliability"] = np.full((len(total), 2), trust if known else 0.0)
    np.savez(file, **arrays)


def add_reliability(folder, tasks: list[str]) -> None:
    """The reliability of a modality is low exactly where its own prediction is wrong, plus noise."""
    both = dict(np.load(folder / "paired__complete.npz"))
    alone = [np.load(folder / f"paired__{c}.npz") for c in ("missing_oct", "missing_fundus")]
    for task in tasks:
        view = VIEWS[{"dr": "dr_three", "dme": "dme_binary"}[task]]
        right = np.stack([analyse.before_calibration(a, task, view).argmax(1) == a[f"{task}_y"] for a in alone], 1)
        both[f"{task}_reliability"] = 0.3 + 0.5 * right + RNG.normal(scale=0.1, size=right.shape)
    np.savez(folder / "paired__complete.npz", **both)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("analysis")
    cfg = load_config(overrides={"paths.results": str(root / "runs"), "paths.manifest": str(root / "manifest.csv"), "data.folds": FOLDS})
    pd.DataFrame({
        "dataset": "paired", "split": "cv", "fold": np.arange(EYES) // 2 % FOLDS, "field": np.where(WIDE, "wide", ""), "patient_id": np.arange(EYES) // 2, "eye": np.where(np.arange(EYES) % 2, "L", "R"), "stratum": np.where(np.arange(EYES) < 10, "early", "mixed"),
        "fundus_path": "", "oct_paths": "", "fundus_index": np.arange(EYES), "oct_indices": "1|2", "dr": np.array(["0", "1|2|3", "4"])[DR], "dme": np.where(DME, "1|2", "0|3|4"),
    }).to_csv(root / "manifest.csv", index=False)
    write_json(root / "stage1_fundus.json", {"seconds": 60, "train_rows": 10, "backbone": "toy", "parameters_m": 1.0})
    names = {n for group in ("main", "unimodal", "fusion", "ablation", "mechanism", "balancing", "field", "length", "endtoend", "start", "published", "focus", "published_check") for n in GROUPS[group]}
    names |= {f"efficiency_{c}_{round(100 * f)}" for c in CURVES for f in FRACTIONS if f > 0 or c not in WITHOUT_ZERO} | {full for _, full in CURVES.values()}
    for name in sorted(names):
        number = zlib.crc32(name.encode())  # the toy data of a run stay the same when other runs are added
        skill = SKILL.get(name, (1.6, 1.6))
        wanted = {"single_task_dr": ["dr"], "single_task_dme": ["dme"]}.get(name, ["dr", "dme"])
        for seed in range(2):
            for fold in range(FOLDS):
                rows = np.flatnonzero(np.arange(EYES) // 2 % FOLDS == fold)
                folder = root / "runs" / name / f"seed{seed}" / f"fold{fold}"
                folder.mkdir(parents=True)
                tag = 100 * number + 10 * seed + fold
                # Only the conditions that the analysis reads for this run: writing all of them took most of the time.
                conditions = ["complete", *(analyse.CONDITIONS if name in (*analyse.ROBUSTNESS, analyse.SAME_PATIENTS) else ())] + ([f"rule_{r}" for r in RULES] if name in (analyse.FULL, analyse.UNPAIRED_ONLY) else [])
                conditions = [c for c in conditions if c != {"unimodal_fundus": "missing_fundus", "unimodal_oct": "missing_oct"}.get(name)]
                for i, condition in enumerate(conditions):
                    drop = 0.6 if condition != "complete" else 1.0
                    tasks = {"dr": (DR[rows], 3, drop * skill[0]), "dme": (DME[rows], 2, drop * skill[1])}
                    write(folder, f"paired__{condition}", rows, {t: tasks[t] for t in wanted}, tag + 7 * i)
                write(folder, "validation__complete", rows, {"dr": (DR[rows], 3, skill[0]), "dme": (DME[rows], 2, skill[1])}, tag + 5)
                if name == analyse.UNPAIRED_ONLY:
                    without_answer(folder / "paired__missing_fundus.npz")
                if name in (analyse.FULL, analyse.UNPAIRED_ONLY):
                    with_discount(folder / "paired__missing_oct.npz")
                    with_discount(folder / "paired__missing_fundus.npz")
                if name in (analyse.FULL, analyse.UNPAIRED_ONLY, analyse.SAME_PATIENTS):
                    add_reliability(folder, wanted)
                if name in (analyse.FULL, analyse.UNPAIRED_ONLY, *analyse.SOURCES):
                    clinic = np.arange(50)
                    write(folder, "ddr__complete", clinic, {"dr": (clinic % 5, 5, 2.0)}, tag)
                    write(folder, "ddr_ungradable__complete", clinic, {"dr": (np.full(50, -1), 5, 0.0)}, tag)
                    write(folder, "octdl__complete", clinic, {"dme": (clinic % 2, 2, 2.0)}, tag)
                    write(folder, "octdl_other__complete", clinic, {"dme": (np.full(50, -1), 2, 0.0)}, tag)
                    for modality, other in enumerate(("ddr_ungradable", "octdl_other")):  # only the score of their own modality is low
                        arrays = dict(np.load(folder / f"{other}__complete.npz"))
                        arrays["quality"][:, modality] = 0.1
                        np.savez(folder / f"{other}__complete.npz", **arrays)
                if name in (analyse.FULL, analyse.UNPAIRED_ONLY):
                    for one in ("ddr", "octdl", "octdl_other"):
                        with_discount(folder / f"{one}__complete.npz")
                write_json(folder / "metrics.json", {"operating_point": {t: {"refer_above": LIMIT + 0.1 * fold} for t in wanted}})
                write_json(folder / "training.json", {"seconds": 30.0, "parameters": {"fusion_m": 2.0}, "training_patients": {"paired": 20 - fold},
                                                      "reliability": {"patients": {"paired": 7 + fold}} if "retinahmf" in name else None})
    analyse.main(cfg, replicates=40, workers=2, paired_replicates=80)
    case_study.main(cfg, replicates=40)
    return cfg


def test_statistics_find_the_known_order(cfg, tmp_path):
    r = make_tables.Results(make_tables.resolve(cfg["paths"]["results"]).parent / "analysis")
    full, fundus = (r.row(n, "dme", "auroc") for n in ("retinahmf", "unimodal_fundus"))
    assert full["low"] > fundus["high"] and full["models"] == 2 and full["n"] == EYES - 10  # primary population only
    delta = r.differences[(r.differences["family"] == "modality") & (r.differences["b"] == "unimodal_fundus") & (r.differences["metric"] == "auroc") & (r.differences["task"] == "dme")].iloc[0]
    assert delta["low"] > 0 and delta["p"] <= delta["p_holm"] <= 1
    assert r.row("retinahmf", "dme", "auroc", population="diabetic")["n"] == int((DR[10:] > 0).sum())
    assert r.row("retinahmf", "dr", "qwk", "ddr", population="all")["models"] == 2 * FOLDS  # every seed and fold
    assert r.row("unimodal_oct", "dme", "auroc", condition="missing_oct") is None
    folder = make_tables.resolve(cfg["paths"]["results"]).parent / "analysis"
    reliability = pd.read_csv(folder / "reliability.csv").set_index("run")
    assert (reliability[reliability["cue"] == "reliability"]["estimate"] > 0.95).all()
    cues = reliability.set_index(["task", "modality", "cue"], append=True)[["estimate", "low", "high"]].unstack("cue")
    gap = cues.xs("confidence minus reliability", axis=1, level="cue")
    assert np.allclose(gap["estimate"], cues[("estimate", "confidence")] - cues[("estimate", "reliability")]) and (gap["low"] <= gap["high"]).all()
    count = reliability.groupby("run").size()
    assert count.to_dict() == {"retinahmf": 12, analyse.SAME_PATIENTS: 12, analyse.UNPAIRED_ONLY: 9}  # OCT knows nothing about DR in the last one
    without_pairs = r.differences[r.differences["family"].isin(analyse.DME_ONLY)]
    assert set(without_pairs["family"]) == set(analyse.DME_ONLY) and set(without_pairs["task"]) == {"dme"}
    evidence = pd.read_csv(folder / "evidence.csv")
    assert len(evidence) == 10 and np.allclose(evidence[["fundus_only", "oct_only", "shared", "synergy"]], [0.25, 0.5, 0.25, 0.0])
    ood = pd.read_csv(folder / "ood.csv")
    assert (ood[ood["cue"] == "uncertainty"]["estimate"] > 0.55).all() and (ood[ood["cue"] == "predicted quality"]["estimate"] == 1).all()


def test_holm_acts_inside_each_family_and_task_on_the_primary_metric():
    rows = [("a", "dr", True, 0.01), ("a", "dr", True, 0.04), ("a", "dr", False, 0.001), ("a", "dme", True, 0.03), ("b", "dr", True, 0.02)]
    table = analyse.correct(pd.DataFrame(rows, columns=["family", "task", "primary", "p"]))
    assert table["p_holm"].tolist() == pytest.approx([0.02, 0.04, np.nan, 0.03, 0.02], nan_ok=True)


def test_two_families_of_fusion_methods_are_also_corrected_together():
    p = {"fusion": [0.01, 0.2], "published models": [0.02], "modality": [0.001]}
    rows = [(family, task, True, value) for task in ("dr", "dme") for family, values in p.items() for value in values]
    table = analyse.correct(pd.DataFrame(rows, columns=["family", "task", "primary", "p"])).set_index("family")
    assert table.loc["published models", "p_holm"].tolist() == [0.02] * 2 and table.loc["published models", "p_joint"].tolist() == pytest.approx([0.04] * 2)
    assert table.loc["fusion", "p_joint"].tolist() == pytest.approx([0.03, 0.2] * 2) and table.loc["modality", "p_joint"].isna().all()


def test_published_models_are_tested_only_together(capsys):
    """With three instead of four models the correction would be weaker."""
    jobs = [(None, "fusion"), (None, "published models"), (None, "published models, missing_oct")]
    seeds = {analyse.FULL: [0, 1], "fusion_concat": [0], "published_edrl": [0, 1], "published_focus": [0, 1]}
    assert analyse.only_complete_families(jobs, seeds) == jobs and not capsys.readouterr().out
    assert analyse.only_complete_families(jobs, seeds | {"published_focus": [0]}) == jobs[:1]
    assert "published_focus" in capsys.readouterr().out
    jobs, seeds = [(None, "fusion"), (None, analyse.START), (None, analyse.EFFECT_OF_START)], {analyse.FULL: [0, 1], "start_retinal_10": [0, 1], "start_retinal_25": [0, 1]}
    assert analyse.only_complete_families(jobs, seeds) == jobs and analyse.only_complete_families(jobs, seeds | {"start_retinal_25": []}) == jobs[:1]


def test_differences_between_two_signs_rest_on_the_same_patients(cfg):
    folder = make_tables.resolve(cfg["paths"]["results"]).parent / "analysis"

    def again(first, second, positive, patient, folds):
        """Value, interval, and SD over the seeds with the AUROC of scikit-learn."""
        gap = lambda i: np.array([roc_auc_score(p[i], a[i]) - roc_auc_score(p[i], b[i]) for a, b, p in zip(first.T, second.T, positive.T)])
        seeds = gap(slice(None)).reshape(-1, folds).mean(1)
        return [seeds.mean(), *np.quantile([gap(i).mean() for i in bootstrap_indices(patient, 40)], [0.025, 0.975]), seeds.std(ddof=1)]

    ood = pd.read_csv(folder / "ood.csv").set_index(["run", "outside", "cue"])[["estimate", "low", "high", "sd"]]
    for run in (analyse.FULL, analyse.UNPAIRED_ONLY):
        for what, source, task, sets in (("ungradable fundus photographs", "unimodal_fundus", "dr", ("ddr", "ddr_ungradable")),
                                         ("OCT scans of other retinal diseases", "unimodal_oct", "dme", ("octdl", "octdl_other"))):
            alone, both = ([analyse.load(cfg, n, task, s, primary=False) for s in sets] for n in (source, run))
            doubt = [np.concatenate([p.extra["raw_uncertainty"] for p in pair]) for pair in (alone, both)]
            far = np.repeat([0, 1], [len(p.y) for p in both])[:, None].repeat(2 * FOLDS, 1)
            expected = again(*doubt, far, np.concatenate([p.patient for p in both]), FOLDS)
            assert ood.loc[(run, what, "single-modality entropy minus uncertainty")].tolist() == pytest.approx(expected)
    reliability = pd.read_csv(folder / "reliability.csv").set_index(["cue", "run", "task", "modality"])[["estimate", "low", "high", "sd"]]
    for (run, task, modality), row in reliability.loc["confidence minus reliability"].iterrows():
        both, alone = (analyse.load(cfg, run, task, condition=c) for c in ("complete", {"fundus": "missing_oct", "oct": "missing_fundus"}[modality]))
        trust, wrong = both.extra["reliability"][:, :, ("fundus", "oct").index(modality)], alone.raw.argmax(2) != both.y[:, None]
        assert row.tolist() == pytest.approx(again(-alone.raw.max(2), -trust, wrong, both.patient, 1))


def test_networks_with_other_seeds_get_no_difference(cfg, monkeypatch):
    monkeypatch.setattr("evaluation.results.finished_seeds", lambda cfg, name: [0] if name in analyse.SOURCES else [0, 1])
    assert {row["cue"] for row in analyse.out_of_scope(cfg, analyse.FULL, 5)} == {"uncertainty", "predicted quality"}


def test_the_discount_of_the_network_can_be_undone():
    evidence, trust = 5 * torch.rand(7, 5, generator=torch.Generator().manual_seed(0)), torch.linspace(0.1, 1, 7)[:, None]
    prob = lambda e: ((1 + e) / (1 + e).sum(1, keepdim=True)).numpy()
    np.testing.assert_allclose(analyse.without_discount(prob(evidence * trust_factor(evidence, trust)), trust.numpy(), np.full(5, 0.2)), prob(evidence), atol=1e-5)


def test_effect_of_the_discount_on_answers_from_one_image(cfg):
    folder = make_tables.resolve(cfg["paths"]["results"]).parent
    table = pd.read_csv(folder / "analysis" / "discount.csv").set_index(["run", "dataset", "modality", "task"])
    full = {("ddr", "fundus", "dr"), ("octdl", "oct", "dme"), *(("paired", m, t) for m in ("fundus", "oct") for t in ("dr", "dme"))}
    assert {k[1:] for k in table.index if k[0] == analyse.FULL} == full
    assert {k[1:] for k in table.index if k[0] == analyse.UNPAIRED_ONLY} == full - {("paired", "oct", "dr")}  # no OCT image had a DR grade
    assert np.allclose(table["mean_reliability"], 0.8) and np.allclose(table["estimate"], table["nll_without"] - table["nll_with"])
    expected = []
    for seed in range(2):
        for f in range(FOLDS):
            with np.load(folder / "runs" / "retinahmf" / f"seed{seed}" / f"fold{f}" / "ddr__complete.npz") as z:
                p = z["raw_dr_alpha"] / z["raw_dr_alpha"].sum(1, keepdims=True)
                expected.append(-np.log((p[np.arange(50), z["dr_y"]] - 0.04) / 0.8).mean())
    assert table.loc[(analyse.FULL, "ddr", "fundus", "dr"), "nll_without"] == pytest.approx(np.mean(expected))


def test_runs_with_other_seeds_are_reported():
    assert analyse.other_seeds({"retinahmf": [0, 1], "a": [0, 1], "b": [0], "not finished": []}) == ["b"]
    assert analyse.other_seeds({"retinahmf": [], "a": [0]}) == []


def test_runs_that_finish_during_the_analysis_are_reported(tmp_path):
    cfg = load_config(overrides={"paths.results": str(tmp_path), "data.folds": 2})
    write_json(tmp_path / "a" / "seed0" / "fold0" / "training.json", {})
    assert analyse.finished_meanwhile(cfg, {"a": [], "b": []}) == []  # a run counts when all of its folds have ended
    write_json(tmp_path / "a" / "seed0" / "fold1" / "training.json", {})
    assert analyse.finished_meanwhile(cfg, {"a": [], "b": []}) == ["a"] and analyse.finished_meanwhile(cfg, {"a": [0]}) == []


def test_tables_name_methods_with_fewer_seeds_and_runs_without_statistics(tmp_path, capsys):
    rows = [{"run": n, "set": "paired", "condition": "complete", "population": "primary", "task": "dr", "metric": "qwk", "models": k} for n, k in (("retinahmf", 3), ("fusion_concat", 1))]
    (tmp_path / "analysis").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "analysis" / "metrics.csv", index=False)
    r = make_tables.Results(tmp_path / "analysis")
    assert r.name("retinahmf") == "RetinaHMF-Net" and r.name("fusion_concat") == "Concatenation (1 of 3 seeds)" and not capsys.readouterr().out
    assert r.short(["retinahmf", "fusion_concat", "fusion_concat"]) == ". Not all seeds are finished: Concatenation, 100% of the pairs (1 of 3)"
    assert r.short(["retinahmf", "efficiency_concat_10"]) == ""  # a run without any result has an empty cell
    late = tmp_path / "runs" / "fusion_concat" / "seed1" / "fold0" / "training.json"
    write_json(late, {})
    os.utime(late, (2e9, 2e9))
    make_tables.Results(tmp_path / "analysis")
    assert "1 runs are newer" in capsys.readouterr().out


def test_other_decisions_of_the_analysis(cfg):
    folder = make_tables.resolve(cfg["paths"]["results"]).parent / "analysis"
    r, choices = make_tables.Results(folder), pd.read_csv(folder / "choices.csv").set_index(["run", "task", "metric"])
    for task, metric in (("dr", "qwk"), ("dme", "auroc")):
        row = choices.loc[("retinahmf", task, metric)]
        assert row["as_reported"] == pytest.approx(r.row("retinahmf", task, metric)["estimate"]) == pytest.approx(row["calibrated"])
        assert row["wide_field_eyes"] == pytest.approx(r.row("retinahmf", task, metric, population="wide")["estimate"]) and np.isnan(row["most_likely_class"])
    assert r.row("retinahmf", "dme", "auroc", population="wide")["n"] == WIDE[10:].sum()
    f1 = choices.loc[("retinahmf", "dme", "macro_f1")]
    assert f1["most_likely_class"] == pytest.approx(f1["as_reported"]) and np.isnan(f1["calibrated"])  # the toy runs decide at 0.5
    auroc, fold = [], np.arange(EYES) // 2 % FOLDS
    for seed in range(2):
        for f in range(FOLDS):
            with np.load(folder.parent / "runs" / "retinahmf" / f"seed{seed}" / f"fold{f}" / "paired__complete.npz") as z:
                keep = z["rows"] >= 10
                assert (fold[z["rows"]] == f).all()
                auroc.append(make_tables_auroc(z["dme_prob"][keep], z["dme_y"][keep]))
    assert choices.loc[("retinahmf", "dme", "auroc"), "mean_of_folds"] == pytest.approx(np.mean(auroc))
    cuts = r.row("retinahmf", "dr", "qwk", condition=analyse.LEVEL_CUTS)
    assert choices.loc[("retinahmf", "dr", "qwk"), analyse.LEVEL_CUTS] == pytest.approx(cuts["estimate"]) and choices[analyse.LEVEL_CUTS].notna().sum() == len(analyse.CHOICES)
    assert set(r.differences.loc[r.differences["family"] == analyse.DR_ONLY[1], "b"]) == {CURVES[c][1] for c in analyse.OTHER_FUSIONS}
    before = r.differences[r.differences["family"] == "before the calibration"]
    assert set(before["b"]) == set(analyse.OTHER_TRAINING) and set(before["metric"]) == {"nll"} and before["p_holm"].isna().all()
    tests = r.differences[r.differences["family"] == analyse.DR_ONLY[0]]
    assert set(zip(tests["b"], tests["condition_b"])) == {(analyse.FULL, "complete"), (analyse.FULL, analyse.LEVEL_CUTS), (analyse.UNPAIRED_ONLY, "complete")}
    assert set(tests["a"]) == {analyse.UNPAIRED_ONLY} and set(tests["condition_a"]) == {analyse.LEVEL_CUTS} and set(tests["metric"]) == {"qwk", "macro_f1"}
    situations = {(x["family"], x["condition_a"], x["a"], x["b"]) for _, x in r.differences.iterrows() if x["family"] in {f for f, *_ in analyse.SITUATION_PAIRS}}
    assert situations == set(analyse.SITUATION_PAIRS) and (r.differences["condition_a"] == r.differences["condition_b"])[r.differences["family"] == "training with single images"].all()
    tables = make_tables.situation_table(r), make_tables.unpaired_images_table(r)
    assert [len(t) for t in tables] == [len(analyse.SITUATION_PAIRS), len(analyse.UNPAIRED_IMAGES)] and all((t != "").all(axis=None) for t in tables)
    assert set(tables[1]["Paired patients"]) == {"10%", "25%", "50%", "100%"}
    assert set(tables[0]["First"]) == {"RetinaHMF-Net", "Concatenation", "RetinaHMF-Net without distillation"} and "RetinaHMF-Net without MMRD" in set(tables[0]["Second"])
    for family, pairs, table in (("fusion methods, fewer pairs", analyse.FEWER_PAIRS, make_tables.fewer_pairs_table(r)), ("gain of the pairs", analyse.GAIN_OF_PAIRS, make_tables.gain_table(r))):
        tests = r.differences[(r.differences["family"] == family) & (r.differences["metric"] == "qwk")]
        assert list(zip(tests["a"], tests["b"])) == pairs and [float(x.split()[0]) for x in table.iloc[:, 2]] == [round(x, 3) for x in tests["difference"]]
        assert (table != "").all(axis=None)
    assert make_tables.gain_table(r)["Paired patients"].tolist() == ["10%", "25%", "50%", "100%"] * 4
    few = make_tables.few_pairs_table(r)
    tests = r.differences[(r.differences["family"] == "end-to-end training on few pairs") & (r.differences["metric"] == "qwk")]
    assert list(zip(tests["a"], tests["b"])) == analyse.FEW_PAIRS and few.iloc[:, 1].tolist() == ["none"] * 3 + ["10%", "25%", "50%"]
    assert [float(x.split()[0]) for x in few.iloc[:, 2]] == [round(x, 3) for x in tests["difference"]] and (few != "").all(axis=None)  # one row for each first method
    start = make_tables.start_table(r)
    tests = r.differences[r.differences["family"].isin([analyse.START, analyse.EFFECT_OF_START]) & (r.differences["metric"] == "qwk")]
    assert list(zip(tests["family"], tests["a"], tests["b"])) == analyse.START_PAIRS and start["Paired patients"].tolist() == ["10%"] * 3 + ["25%"] * 3 + ["10%", "25%"]
    assert [float(x.split()[0]) for x in start["First minus second (DR)"]] == [round(x, 3) for x in tests["difference"]] and (start != "").all(axis=None)
    assert set(start["First"]) == {"RetinaHMF-Net", "End-to-end network from our encoders"} and start["Second"].nunique() == 4
    wide = r.differences[r.differences["family"] == "wide-field eyes"]
    assert set(zip(wide["a"], wide["b"])) == {("retinahmf", "unimodal_fundus"), ("retinahmf", "unimodal_oct"), (analyse.UNPAIRED_ONLY, "retinahmf")}
    assert set(r.differences.loc[r.differences["family"] == "field match", "b"]) == set(GROUPS["field"])
    assert set(r.differences.loc[r.differences["family"] == "training length", "a"]) == set(GROUPS["length"])


def test_gain_by_longer_training_is_a_difference_of_two_differences(cfg):
    r = make_tables.Results(make_tables.resolve(cfg["paths"]["results"]).parent / "analysis")
    rows = r.differences[r.differences["family"] == "gain by longer training"].set_index(["task", "metric"])
    assert set(rows.index) == {("dr", "qwk"), ("dr", "nll"), ("dme", "auroc"), ("dme", "nll")} and rows["p_holm"].isna().all()
    for (task, metric), row in rows.iterrows():
        value = {n: r.row(n, task, metric)["estimate"] for n in ("length_no_pairs", analyse.UNPAIRED_ONLY, "length_retinahmf", "retinahmf")}
        gain = value["length_no_pairs"] - value[analyse.UNPAIRED_ONLY] - (value["length_retinahmf"] - value["retinahmf"])
        assert row["difference"] == pytest.approx(-gain if metric == "nll" else gain) and row["low"] <= row["high"]


def test_cuts_between_the_dr_levels():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert analyse.best_cuts(np.array([0.1, 0.2, 0.9, 1.0, 1.01, 1.02]), y) == pytest.approx([0.55, 1.005])
    assert analyse.best_cuts(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0, 0, 2, 2])) == pytest.approx([1.5, 1.5])  # no NPDR


def test_validation_eyes_repair_a_network_that_never_answers_pdr(tmp_path):
    rng, n = np.random.default_rng(1), 200
    y, fold = rng.integers(0, 3, n), np.arange(n) // 2 % 2
    signal = np.clip(y / 2 + rng.normal(scale=0.08, size=n), 0.01, 0.99)
    prob = np.stack([1 - signal, 0.7 * signal, 0.3 * signal], 1)  # the right order, but PDR is never the most probable level
    pd.DataFrame({"stratum": "mixed", "field": "", "fold": fold}).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = load_config(overrides={"paths.results": str(tmp_path / "runs"), "paths.manifest": str(tmp_path / "manifest.csv"), "data.folds": 2})
    for f in range(2):
        folder = tmp_path / "runs" / "toy" / "seed0" / f"fold{f}"
        write_json(folder / "training.json", {})
        for file, rows in (("paired__complete", np.flatnonzero(fold == f)), ("validation__complete", np.flatnonzero(fold != f))):
            labels = y[rows] if file.startswith("paired") else np.where(rows < 4, -1, y[rows])  # some validation eyes have no grade
            np.savez(folder / f"{file}.npz", rows=rows, patient=rows // 2, dr_prob=prob[rows], raw_dr_prob=prob[rows], dr_y=labels,
                     dr_decision=prob[rows].argmax(1), dr_uncertainty=np.zeros(len(rows)))
    qwk = lambda condition: analyse.describe((cfg, "toy", "dr", "paired", condition, "primary", ("qwk",), 10))[0]["estimate"]
    assert qwk("complete") < 0.8 and qwk(analyse.LEVEL_CUTS) > 0.95
    pred = analyse.load(cfg, "toy", "dr")
    cut = analyse.with_level_cuts(cfg, "toy", pred)
    low, high = analyse.best_cuts(1.3 * signal[(fold == 0) & (np.arange(n) >= 4)], y[(fold == 0) & (np.arange(n) >= 4)])  # validation eyes of fold 1
    here = fold == 1
    assert (cut.decision[here, 0] == (1.3 * signal[here] > low).astype(int) + (1.3 * signal[here] > high)).all() and (cut.raw == pred.raw).all()


def test_case_study_counts_eyes_with_the_limit_of_their_own_fold(cfg):
    folder = make_tables.resolve(cfg["paths"]["results"]).parent
    table = pd.read_csv(folder / "analysis" / "case_counts.csv").set_index(["run", "task"])
    refer, wrong, missed, either = [], [], [], []
    for seed in range(2):
        for fold in range(FOLDS):
            with np.load(folder / "runs" / "retinahmf" / f"seed{seed}" / f"fold{fold}" / "paired__complete.npz") as z:
                primary, limit = z["rows"] >= 10, LIMIT + 0.1 * fold
                either.append(((z["dme_uncertainty"] > limit) | (z["dr_uncertainty"] > limit))[primary])
                refer.append((z["dme_uncertainty"] > LIMIT + 0.1 * fold)[primary])
                wrong.append((z["dme_decision"] != z["dme_y"])[primary])
                missed.append((z["dme_decision"] < z["dme_y"])[primary])
    refer, wrong, missed = (np.concatenate(x) for x in (refer, wrong, missed))
    row = table.loc[("retinahmf", "dme")]
    assert row["eyes"] == EYES - 10 and row["ill"] == DME[10:].sum()
    assert row["referred"] == refer.sum() / 2 and row["wrong"] == wrong.sum() / 2 and row["missed"] == missed.sum() / 2
    assert row["wrong_and_not_referred"] == (wrong & ~refer).sum() / 2 and row["wrong_and_referred"] + row["wrong_and_not_referred"] == row["wrong"]
    assert table.loc[("retinahmf", "either"), "referred"] == np.concatenate(either).sum() / 2 and table.loc[("retinahmf", "either"), "eyes"] == EYES - 10
    assert table.loc[("retinahmf", "either"), "wrong"] >= row["wrong"]
    gaps = pd.read_csv(folder / "analysis" / "case_differences.csv").set_index(["b", "task", "event"])
    assert set(gaps.index.get_level_values("b")) == set(table.index.get_level_values("run")) - {"retinahmf"}
    for (other, task, event), gap in gaps.iterrows():
        assert gap["difference"] == pytest.approx(table.loc[("retinahmf", task), event] - table.loc[(other, task), event])
        assert np.isfinite([gap["low"], gap["high"]]).all() and gap["low"] <= gap["high"], (other, task, event)
        if event in ("wrong", "referred"):  # with few replicates, the interval of a rare event may lie beside its value
            assert gap["low"] - 1e-9 <= gap["difference"] <= gap["high"] + 1e-9, (other, task, event)
    eyes = pd.read_csv(folder / "analysis" / "case_eyes.csv").set_index("rule")
    miss = eyes.loc["Least probable DME among the DME eyes"]
    prob = case_study.load(cfg, "retinahmf", "dme")
    assert miss["p_dme_both"] == pytest.approx(prob.ensemble(calibrated=True)[prob.y == 1, 1].min()) and miss["reference_dme"] == 1
    assert eyes.loc["DR level underestimated most", "reference_dr"] == 2 and eyes.loc["DR level overestimated most", "reference_dr"] == 0
    assert (eyes["referred"] >= eyes[["referred_dme", "referred_dr"]].max(axis=1)).all() and (eyes["referred"] <= eyes["referred_dme"] + eyes["referred_dr"]).all()


def test_intervals_of_the_case_study_resample_the_patients(monkeypatch):
    rng, patient = np.random.default_rng(0), np.repeat(np.arange(12), [1, 2, 3] * 4)
    wrong = {name: rng.random((len(patient), 3)) < share for name, share in (("a", 0.6), ("b", 0.3))}
    monkeypatch.setattr(case_study, "events", lambda cfg, name: {"dr": (SimpleNamespace(patient=patient), {"wrong": wrong[name]})})
    row, gap = case_study.differences({}, "a", "b", 200)[0], wrong["a"].mean(1) - wrong["b"].mean(1)
    draws = [len(gap) * gap[i].mean() for i in bootstrap_indices(patient, 200)]  # for a sample of the same size
    assert (row["difference"], row["low"], row["high"]) == pytest.approx((gap.sum(), *np.quantile(draws, [0.025, 0.975])))
    assert str(case_study.differences({}, "a", "a", 20)[0]["difference"]) == "0.0"


def test_encoders_are_scored_on_the_images_of_the_manifest(tmp_path):
    y = np.arange(60) % 5
    paths = np.array([f"ddr/{i}.jpg" for i in range(60)])
    pd.DataFrame({"split": ["test"] * 50, "fundus_path": paths[:50], "oct_paths": ""}).to_csv(tmp_path / "manifest.csv", index=False)
    wrong_after_50 = np.where(np.arange(60) < 50, y, (y + 2) % 5)  # images that were taken out of the test set later
    np.savez(
        tmp_path / "stage1_fundus_toy.npz", dataset=np.array(["ddr"] * 60), patient=np.arange(60), fundus_path=paths, oct_paths=np.array([""] * 60),
        dr_prob=0.6 * np.eye(5)[wrong_after_50] + 0.08, dr_labels=np.eye(5)[y], dme_prob=np.full((60, 5), 0.2), dme_labels=np.ones((60, 5)),
    )
    write_json(tmp_path / "stage1_fundus_toy.json", {"backbone": "resnet50.a1_in1k"})
    cfg = load_config(overrides={"paths.results": str(tmp_path / "runs"), "paths.manifest": str(tmp_path / "manifest.csv")})
    rows = analyse.encoder_tests(cfg, 10)
    assert {r["metric"] for r in rows} == set(analyse.EXTERNAL_METRICS) and all(r["n"] == 50 and r["set"] == "ddr" for r in rows)
    assert next(r["estimate"] for r in rows if r["metric"] == "qwk") == 1.0
    table = make_tables.encoder_table(cfg, pd.DataFrame(rows))
    assert table.loc[0, "Encoder"] == "ResNet-50" and table.loc[0, "Task"] == "DR, 5 grades" and table.loc[0, "QWK"] == "1.000 [1.000, 1.000]"


def test_every_table_is_written(cfg):
    folder = make_tables.resolve(cfg["paths"]["results"]).parent / "tables"
    folder.mkdir(exist_ok=True)
    (folder / "99_earlier.csv").touch()
    make_tables.main(cfg)
    assert not (folder / "99_earlier.csv").exists()
    everything = pd.read_csv(folder / "04_all_methods.csv").set_index("Method")
    assert len(everything) == len(GROUPS["fusion"]) + len(analyse.PUBLISHED) + len(analyse.CONVENTIONAL) + 6 and everything.notna().all(axis=None)
    fusion = pd.read_csv(folder / "06_fusion.csv")
    assert (fusion.set_index("Method")["DME AUROC"] == everything["DME AUROC"].reindex(fusion["Method"])).all()
    assert len(fusion) == 1 + len(GROUPS["fusion"]) + len(analyse.CONVENTIONAL) + 2 and fusion.iloc[0]["Method"] == "RetinaHMF-Net"
    published, tests = pd.read_csv(folder / "06b_published.csv"), pd.read_csv(folder / "06d_published_tests.csv")
    names = [make_tables.NAMES[n] for n in (analyse.FULL, "fusion_concat", *analyse.PUBLISHED)]
    assert published["Method"].tolist() == [*names, *(make_tables.NAMES[n] for n in analyse.PUBLISHED_CHECKS), *names] and published.notna().all(axis=None)
    assert (published.iloc[: len(names)].set_index("Method")["DR QWK"] == everything["DR QWK"].reindex(names)).all()
    main = pd.read_csv(folder / "06c_published_differences.csv")
    assert main["Method"].tolist() == [names[0], *names[2:]] and main.iloc[1:].notna().all(axis=None)
    assert len(tests) == len(analyse.PUBLISHED_PAIRS) and tests.notna().all(axis=None)
    assert len(tests) == len(tests.drop_duplicates(["Paired patients", "Images", "First", "Second"])) and set(tests["Second"]) == set(names[2:])
    settings = pd.read_csv(folder / "03e_published.csv")
    assert {name for row in settings["Model"] for name in row.split(", ")} == {n.split(",")[0] for n in names[2:]} and settings.notna().all(axis=None)
    efficiency = pd.read_csv(folder / "11_efficiency.csv")
    assert len(efficiency) == 2 * len(CURVES) and efficiency["0% pairs"].isna().sum() == 2 * len(WITHOUT_ZERO)
    cuts = pd.read_csv(folder / "11b_level_cuts.csv")
    assert len(cuts) == 2 * len(CURVES) and (cuts[cuts["DR level"] == "Most probable"]["100% pairs"].to_numpy() == efficiency[efficiency["Metric"] == "DR QWK"]["100% pairs"].to_numpy()).all()
    assert pd.read_csv(folder / "11c_level_cuts_tests.csv")["First"].unique().tolist() == [f"{n}, no paired training eyes, fitted cuts" for n in ("RetinaHMF-Net", "Product of experts", "Concatenation", "Multimodal transformer")]
    assert len(pd.read_csv(folder / "12_rules.csv")) == 1 + len(RULES)
    assert not [c for c in pd.read_csv(folder / "12b_rules_no_pairs.csv").columns if "DR" in c]
    calibration = pd.read_csv(folder / "10b_calibration_dme.csv", dtype=str)
    assert not calibration["ECE"].str.contains("[", regex=False).any() and calibration["NLL"].str.contains("[", regex=False).all()
    assert len(calibration) == len(analyse.CALIBRATION_RUNS) and calibration[["ECE, uncalibrated", "NLL, uncalibrated"]].notna().all(axis=None)
    details = pd.read_csv(folder / "07e_ablation_nll.csv")
    assert len(details) == 1 + len(GROUPS["ablation"]) + len(GROUPS["mechanism"]) and details.iloc[1:].notna().all(axis=None)
    unpaired = pd.read_csv(folder / "13_unpaired_vs_paired.csv")
    assert (unpaired["Metric"] == "NLL, uncalibrated").sum() == 2 * len(analyse.OTHER_TRAINING) and not unpaired["Second"].str.contains("uncalibrated").any()
    longer = pd.read_csv(folder / "20b_longer_without_pairs.csv")
    assert set(longer["Second"]) == {"RetinaHMF-Net", make_tables.NAMES["length_retinahmf"], "Gain by longer training, RetinaHMF-Net"}
    assert (longer["First"] == "Gain by longer training, no paired eyes").sum() == 4 and len(pd.read_csv(folder / "14d_discount.csv")) == 11
    families, tested = pd.read_csv(folder / "16b_test_families.csv"), pd.read_csv(folder.parent / "analysis" / "comparisons.csv").dropna(subset="p_holm")
    assert set(tested["family"]) == set(make_tables.FAMILIES) and len(families) == len(make_tables.FAMILIES)
    assert sum(int(c.split(" of ")[1]) for c in families[["DR", "DME"]].stack().dropna()) == len(tested)
    marks = {family: planned for family, (_, planned) in make_tables.FAMILIES.items()}
    later = {family for family, *_ in analyse.SITUATION_PAIRS} | {"unpaired images in stage 3", "fusion methods, fewer pairs", "gain of the pairs", "longer training without pairs", analyse.DR_ONLY[1]}
    assert {family for family, planned in marks.items() if planned == "no"} == later
    assert {family for family, planned in marks.items() if planned not in ("yes", "no")} == {analyse.DR_ONLY[0], "end-to-end training on few pairs", "wide-field eyes", "field match", "mechanism", analyse.START, analyse.EFFECT_OF_START} | {family for family, *_ in analyse.PUBLISHED_PAIRS} | {"published models against one image"}
    referral = pd.read_csv(folder / "21b_referral_differences.csv")
    row = {"b": "unimodal_oct", "task": "dr", "event": "wrong", "difference": 0.0, "low": -1.04, "high": 0.0}
    assert make_tables.referral_differences(pd.DataFrame([row])).iloc[0, -1] == "0.0 [-1.0, 0.0]"
    assert len(referral) == 3 * 4 and referral["Answer"].tolist()[:3] == ["DR", "DME", "At least one"] and len(pd.read_csv(folder / "21_referral.csv")) == 3 * 5
    length = pd.read_csv(folder / "20_training_length.csv").set_index("Method")
    longer, usual, gain = (float(length.loc["Fundus only", c].split()[0]) for c in ("DR QWK, longer", "DR QWK, usual", "Difference (DR)"))
    assert len(length) == len(GROUPS["length"]) and gain == pytest.approx(longer - usual, abs=0.0011) and "2400 instead of 800" in (folder / "20_training_length.tex").read_text(encoding="utf-8")
    gains = {"20_training_length": 2, "18_field_match": 2, "12_rules": 0, "12b_rules_no_pairs": 1, "11e_gain_of_pairs": 1, "13d_unpaired_images": 2, "07e_ablation_nll": 2}
    for name, count in gains.items():  # the text names some of these differences
        columns = pd.read_csv(folder / f"{name}.csv").filter(like="NLL gain")
        assert columns.shape[1] == count and columns.iloc[1:].notna().all(axis=None), name
    caption = (folder / "11_efficiency.tex").read_text(encoding="utf-8")
    assert r"10, 25, 50, and 100\% of the pairs are 27, 27, 27, and 27 patients, of whom 7 to 8, 7 to 8, 7 to 8, and 7 to 8 teach" in caption
    long, short = ((folder / f"{name}.tex").read_text(encoding="utf-8") for name in ("13_unpaired_vs_paired", "16b_test_families"))
    assert r"\caption[]{(continued).}" in long and long.count(r" \\*") == make_tables.LAST_ROWS - 1 and r" \\*" not in short
    assert len(pd.read_csv(folder / "18_field_match.csv")) == len(GROUPS["field"]) and len(pd.read_csv(folder / "19_choices.csv")) == 3 * len(analyse.CHOICES)
    assert {"05g_wide_field_dr.csv", "05h_wide_field_dme.csv", "05i_wide_field_tests.csv"} <= {p.name for p in folder.glob("*.csv")}
    assert not [c for p in folder.glob("*.csv") for c in pd.read_csv(p, nrows=0).columns if "_" in c]  # words, no keys
    text = (folder / "tables.md").read_text(encoding="utf-8")
    assert "nan" not in text.lower().replace("finance", "") and r"\begin{tabular}" in (folder / "06_fusion.tex").read_text(encoding="utf-8")
    assert not {n for group in GROUPS.values() for n in group if not n.startswith(("efficiency_", "start_")) and not n.endswith("_10")} - set(make_tables.NAMES)
    assert set(make_tables.START_NAMES) == set(STARTS)
    assert set(RULES) == set(make_tables.RULE_NAMES)
    assert max(map(len, [*make_tables.NAMES.values(), *make_tables.CURVE_NAMES.values()])) < 48  # a longer name makes the whole table small


def test_dataset_table_counts_every_class_once(tmp_path):
    rows = [("ddr", "train", "0", ""), ("ddr", "val", "4", ""), ("ddr", "fuse", "0", ""), ("ddr", "test", "4", ""), ("ddr", "test", "4", ""), ("ddr", "ood", "", ""), ("ddr", "dev", "0", ""),
            ("paired", "cv", "1|2|3", "1|2"), ("paired", "cv", "0", "0|3|4"), ("paired", "cv", "", "0|3|4")]
    pd.DataFrame(rows, columns=["dataset", "split", "dr", "dme"]).assign(patient_id="7").to_csv(tmp_path / "manifest.csv", index=False)
    table = make_tables.dataset_table(load_config(overrides={"paths.manifest": str(tmp_path / "manifest.csv")}))
    assert table.values.tolist() == [
        ["DDR", "n/a", "DR 0/4", "1/1", "1/0", "0/2"], ["", "", "out of scope", "", "", "1"],
        ["OCT-AND-EYE-FUNDUS", "1", "DR 0/1-3", "", "other folds", "1/1"], ["", "", "no DME/DME", "", "other folds", "2/1"],
    ]


def test_analysis_files_become_readable_tables():
    row = {"task": "dme", "patches": "oct", "test": "insertion", "method": "integrated gradients", "eyes": 172, "area": 0.71234, "estimate": 0.1, "low": -0.05, "high": 0.25,
           "p": 0.0004, "only_a": np.nan}
    table = make_tables.readable(pd.DataFrame([row]), "Advantage over random", digits=2)
    assert table.iloc[0].to_dict() == {
        "Task": "DME", "Patches of": "OCT", "Test": "Insertion", "Explanation": "Integrated gradients", "Eyes": "172", "Area under the curve": "0.71",
        "Advantage over random": "0.10 [-0.05, 0.25]", "p": "<0.001", "Right: full model only": "",
    }
    assert make_tables.readable(pd.DataFrame()).empty


def test_evidence_function_table_shows_mean_and_range():
    rows = pd.DataFrame({"evidence": ["Exponential"] * 2 + ["Softplus"] * 2, "steps": 800, "run": [0, 1] * 2, "ddr_qwk": [0.9, 0.8, 0.7, 0.6], "ddr_auroc": 0.7, "mmrdr_oct_auroc": 0.5, "ddr_reliability": [0.9, 0.7, np.nan, np.nan]})
    table = make_tables.evidence_function_table(rows).set_index(["Images", "Evidence"])
    assert table.loc[("DDR", "Exponential"), "QWK"] == "0.850 (0.800-0.900)" and table.loc[("MMRDR (OCT)", "Softplus"), "AUROC"] == "0.500 (0.500-0.500)"
    assert len(table) == 4 and table.loc[("MMRDR (OCT)", "Softplus"), "QWK"] == ""
    assert table.loc[("DDR", "Exponential"), "Mean reliability"] == "0.800 (0.700-0.900)" and table.loc[("DDR", "Softplus"), "Mean reliability"] == ""


def test_every_figure_is_drawn(cfg):
    root = make_tables.resolve(cfg["paths"]["results"]).parent
    (root / "audit").mkdir(exist_ok=True)
    pd.DataFrame([
        {"dataset": d, "population": p, "label": label, "images": 90, "cue": f"{k} background, {s}", "estimate": e, "low": e - 0.1, "high": e + 0.1}
        for d, p, k in (("paired", "all", "fundus"), ("paired", "mixed block", "oct"), ("paired", "wide-field eyes", "oct"), ("octdl", "all", "oct"))
        for label in ("any DR", "DME", "wide-field camera") for s, e in (("as published", 0.85), ("harmonised", 0.6))
    ]).to_csv(root / "audit" / "shortcuts.csv", index=False)
    assert set(make_figures.main(cfg)) == set(make_figures.FIGURES)
    for name in make_figures.FIGURES:
        assert (root / "figures" / f"{name}.pdf").stat().st_size > 5000
    r = make_tables.Results(root / "analysis")
    labels = {text.get_text() for text in make_figures.fusion_differences(cfg, r).axes[0].get_yticklabels()}
    assert {make_tables.NAMES[n] for n in (*analyse.SOURCES, *analyse.WEIGHTS, *GROUPS["fusion"], *analyse.PUBLISHED, *analyse.CONVENTIONAL)} <= labels
    drawn = [{line.get_label() for line in ax.get_lines()} for draw in (make_figures.efficiency, make_figures.fusion_efficiency) for ax in draw(cfg, r).findobj(make_figures.plt.Axes)]
    assert len(drawn) == 4 and set(make_tables.CURVE_NAMES.values()) <= set().union(*drawn)  # every curve, in one of the two figures
