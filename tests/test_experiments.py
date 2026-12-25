"""The experiment grid, the pooling of cross-validation folds, late fusion and the dataset audit."""
import importlib.util
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import auroc, classification_metrics, negative_log_likelihood
from evaluation.results import METRICS, compare, finished_seeds, load, summarise
from experiments import late_fusion, reproduce
from experiments.analyse import LENGTH_PAIRS
from experiments.reproduce import STEPS
from experiments.run_experiments import CURVES, FRACTIONS, GROUPS, WITHOUT_ZERO
from preprocessing.audit_datasets import audit
from training.objective import Objective
from utils.common import write_json
from utils.config import apply_overrides, load_config


@pytest.mark.parametrize("group", GROUPS)
def test_every_run_is_a_valid_configuration(group):
    """A typo in the grid would otherwise surface hours into a run."""
    cfg = load_config()
    for overrides in GROUPS[group].values():
        run = apply_overrides(cfg, overrides)
        Objective(run, tuple(run["model"]["tasks"]))
        assert run["train"]["encoder"] == "finetune" or run["model"]["fusion"] != "early"


def test_one_group_holds_all_runs_that_need_the_whole_gpu():
    cfg = load_config()
    pixels = {name for group in GROUPS.values() for name, overrides in group.items() if apply_overrides(cfg, overrides)["train"]["encoder"] == "finetune"}
    assert pixels == set(GROUPS["endtoend"]) | {n for n in GROUPS["start"] if "frozen" not in n} and len(pixels) == 9


def test_the_networks_from_the_retinal_encoders_differ_only_in_what_their_names_say():
    cfg, every = load_config(), GROUPS["endtoend"] | GROUPS["start"]
    for share in (10, 25):
        flat = {n: {f"{a}.{b}": v for a, part in apply_overrides(cfg, every[n]).items() if isinstance(part, dict) for b, v in part.items()}
                for n in (f"efficiency_endtoend_{share}", *(f"start_retinal{k}_{share}" for k in ("", "_small_rate", "_frozen")))}
        earlier, start, *others = flat.values()
        assert {k for k in start if start[k] != earlier[k]} == {"model.init"}
        assert [{k for k in start if start[k] != o[k]} for o in others] == [{"train.lr_encoder"}, {"train.encoder"}]


def test_comparison_methods_get_the_same_labels():
    """Only the network after the encoders may differ, except in the two rows that say so."""
    network = {"model.fusion", "model.evidential", "model.split", "loss.kd", "loss.quality"}
    for name, overrides in GROUPS["fusion"].items():
        assert set(overrides) - network == ({"train.subset_training"} if name.endswith("joint_only") else set()), name
    for name, overrides in (GROUPS["published"] | GROUPS["focus"] | GROUPS["published_check"]).items():
        classes = {"train.partitions"} if "eyemost" in name else set()  # its label loss scores the only classes that the model has
        assert set(overrides) - network == classes | ({"train.paired_fraction"} if name.endswith("_10") else {"train.steps"} if name.endswith("_longer") else set()), name


def test_a_longer_training_changes_nothing_else():
    cfg, every = load_config(), {name: overrides for group in GROUPS.values() for name, overrides in group.items()}
    for longer, usual in (LENGTH_PAIRS | {"check_eyemost_longer": "published_eyemost", "check_eyemost_summed_longer": "check_eyemost_summed"}).items():
        a, b = (apply_overrides(cfg, every[n]) for n in (longer, usual))
        assert a["train"].pop("steps") == 3 * b["train"].pop("steps"), longer
        a["train"].pop("save_checkpoint"), b["train"].pop("save_checkpoint"), a.pop("evaluation"), b.pop("evaluation")  # what is tested and kept may differ
        assert a == b, longer


def test_run_names_are_unique_and_curves_are_complete():
    names = [name for group in GROUPS.values() for name in group]
    assert len(names) == len(set(names))
    for label, (_, full) in CURVES.items():
        expected = [f"efficiency_{label}_{round(100 * f)}" for f in FRACTIONS if f > 0 or label not in WITHOUT_ZERO]
        assert set(expected + [full]) <= set(names)


def test_every_step_of_the_study_exists():
    cfg, known = load_config(), {name for group in GROUPS.values() for name in group}
    for _, command, _ in STEPS:
        assert importlib.util.find_spec(command[0]) is not None, command
        if "--only" in command:
            assert set(command[command.index("--only") + 1 :]) <= known
        if "--set" in command:
            apply_overrides(cfg, dict(x.split("=", 1) for x in command[command.index("--set") + 1 :]))  # refuses unknown keys
    assert len({name for name, _, _ in STEPS}) == len(STEPS)


def test_a_repetition_goes_on_where_it_was_interrupted(monkeypatch, tmp_path):
    started, broken = [], {"b"}

    def process(command):
        started.append(command[3])
        if command[3] not in broken:
            (tmp_path / command[3]).touch()
        return subprocess.CompletedProcess(command, int(command[3] in broken))

    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce, "STEPS", [("first", ["a"], "a"), ("second", ["b"], "b"), ("third", ["c"], "c"), ("quick", ["d"], None)])
    monkeypatch.setattr(reproduce.subprocess, "run", process)
    for name in "abc":  # everything was finished once
        (tmp_path / name).touch()
    monkeypatch.setattr("sys.argv", ["reproduce", "--start", "first"])
    with pytest.raises(SystemExit, match="second"):
        reproduce.main()
    broken.clear()
    monkeypatch.setattr("sys.argv", ["reproduce"])
    reproduce.main()
    assert started == ["a", "b", "b", "c", "d"]


def write_run(cfg, name, seed, skill, n=200):
    """Five folds of 40 eyes; both eyes of a patient share a fold. Every fold has another temperature."""
    rng = np.random.default_rng(100 + seed)
    y_all = np.random.default_rng(0).integers(0, 2, n)
    folder = cfg["paths"]["results"]
    for fold in range(5):
        rows = np.flatnonzero(np.arange(n) // 2 % 5 == fold)
        y = y_all[rows]
        p = 1 / (1 + np.exp(-(skill * (2 * y - 1) + rng.normal(size=len(rows)))))
        out = f"{folder}/{name}/seed{seed}/fold{fold}"
        write_json(__import__("pathlib").Path(out) / "training.json", {})
        scaled = p ** (1 / (1 + fold)) / (p ** (1 / (1 + fold)) + (1 - p) ** (1 / (1 + fold)))
        for file, prob in (("paired__complete", scaled), ("duke__complete", scaled)):
            np.savez(f"{out}/{file}.npz", rows=rows if file.startswith("paired") else np.arange(len(rows)), patient=rows // 2,
                     dme_prob=np.c_[1 - prob, prob], dme_decision=(prob >= 0.4).astype(int), dme_uncertainty=prob * (1 - prob),
                     dme_y=y, dme_conflict=prob, raw_dme_prob=np.c_[1 - p, p])


@pytest.fixture()
def cfg(tmp_path):
    strata = ["early" if i < 20 else "mixed" for i in range(200)]
    pd.DataFrame({"stratum": strata, "field": "", "fold": [i // 2 % 5 for i in range(200)]}).to_csv(tmp_path / "manifest.csv", index=False)
    cfg = load_config(overrides={"paths.results": str(tmp_path / "runs"), "paths.manifest": str(tmp_path / "manifest.csv")})
    for seed in (0, 1):
        write_run(cfg, "good", seed, 1.5)
        write_run(cfg, "weak", seed, 0.2)
    write_run(cfg, "good", 7, 1.5)
    (tmp_path / "runs" / "good" / "seed7" / "fold3" / "training.json").unlink()  # interrupted seed
    return cfg


def test_folds_are_pooled_to_one_prediction_per_eye(cfg):
    assert finished_seeds(cfg, "good") == [0, 1]
    pooled = load(cfg, "good", "dme", primary=False)
    assert pooled.prob.shape == (200, 2, 2) and pooled.rows.tolist() == list(range(200))
    assert (pooled.y == np.random.default_rng(0).integers(0, 2, 200)).all()
    assert load(cfg, "good", "dme").rows.tolist() == list(range(20, 200))  # default: primary population only
    assert load(cfg, "good", "dme", "duke", primary=False).prob.shape == (40, 10, 2)  # external: seeds times folds
    assert load(cfg, "good", "dr") is None and load(cfg, "missing", "dme") is None


def test_summary_and_comparison(cfg):
    good, weak = load(cfg, "good", "dme"), load(cfg, "weak", "dme")
    out = summarise(good, ["auroc", "nll"], 200)
    assert out["auroc"]["low"] < out["auroc"]["estimate"] < out["auroc"]["high"]
    better, worse = compare(good, weak, ["nll", "auroc"], 200), compare(weak, good, ["auroc"], 200)
    assert better["nll"]["low"] > 0 and better["auroc"]["low"] > 0 and worse["auroc"]["high"] < 0
    same = compare(good, good, ["auroc", "nll"], 200)
    assert all(v["difference"] == 0 and v["p"] == 1.0 for v in same.values())


def test_ranks_are_taken_before_the_calibration(cfg):
    """The temperature of a fold changes the order of eyes from different folds, so it reaches ECE, Brier score and NLL only."""
    good = load(cfg, "good", "dme")
    mean = lambda metric, prob: np.mean([metric(prob[:, m], good.y) for m in range(prob.shape[1])])
    assert mean(auroc, good.prob) != pytest.approx(mean(auroc, good.raw))
    out = summarise(good, ["auroc", "nll", "ece"], 20)
    assert out["auroc"]["estimate"] == pytest.approx(mean(auroc, good.raw)) and out["nll"]["estimate"] == pytest.approx(mean(negative_log_likelihood, good.prob))
    assert np.isnan([out["ece"]["low"], out["ece"]["high"]]).all() and not np.isnan(out["ece"]["estimate"])
    weak = load(cfg, "weak", "dme")
    gap = compare(good, weak, ["auroc", "nll"], 20)
    assert gap["auroc"]["difference"] == pytest.approx(mean(auroc, good.raw) - mean(auroc, weak.raw))
    assert gap["nll"]["difference"] == pytest.approx(mean(negative_log_likelihood, weak.prob) - mean(negative_log_likelihood, good.prob))
    assert (good.decision == (good.prob[:, :, 1] >= 0.4)).all()  # DME keeps the threshold that was fitted after the calibration


def test_dr_decision_is_the_most_likely_class_before_the_calibration(cfg, tmp_path):
    for fold in range(5):
        rows = np.flatnonzero(np.arange(200) // 2 % 5 == fold)
        out, repeat = tmp_path / "runs" / "three" / "seed0" / f"fold{fold}", lambda values: np.tile(values, (len(rows), 1))
        write_json(out / "training.json", {})
        np.savez(out / "paired__complete.npz", rows=rows, patient=rows // 2, dr_prob=repeat([0.5, 0.4, 0.1]), dr_decision=np.zeros(len(rows), int),
                 dr_uncertainty=np.zeros(len(rows)), dr_y=np.ones(len(rows), int), raw_dr_alpha=repeat([2.5, 1.0, 1.0, 1.0, 1.0]))
    pred = load(cfg, "three", "dr")
    assert np.allclose(pred.raw, np.array([2.5, 3.0, 1.0]) / 6.5) and (pred.decision == 1).all()


def test_the_spread_of_a_set_with_one_modality_is_over_the_seeds(cfg):
    duke = load(cfg, "good", "dme", "duke", primary=False)
    single = [auroc(duke.raw[:, m], duke.y) for m in range(10)]
    assert summarise(duke, ["auroc"], 10)["auroc"]["sd"] == pytest.approx(np.std([np.mean(single[:5]), np.mean(single[5:])], ddof=1))


def test_late_fusion_trusts_the_informative_modality(cfg, tmp_path):
    runs = tmp_path / "runs"
    for name, source in (("unimodal_fundus", "weak"), ("unimodal_oct", "good")):
        for seed in (0, 1):
            for fold in range(5):
                out = runs / name / f"seed{seed}" / f"fold{fold}"
                out.mkdir(parents=True)
                test, validation = (runs / source / f"seed{seed}" / f"fold{f}" / "paired__complete.npz" for f in (fold, (fold + 1) % 5))
                for path, target in ((test, "paired__complete.npz"), (validation, "validation__complete.npz")):
                    with np.load(path) as file:  # the probabilities before the temperature are less sharp here
                        healthy, ill = np.sqrt(file["dme_prob"]).T
                        fine = np.stack([healthy, ill / 2, ill / 2, 0 * ill, 0 * ill], 1)
                        np.savez(out / target, **{k: v for k, v in file.items() if not k.startswith("raw")}, raw_dme_alpha=30 * fine)
                write_json(out / "training.json", {})
        only = "paired__missing_oct.npz" if name == "unimodal_fundus" else "paired__missing_fundus.npz"
        for complete in (runs / name).rglob("paired__complete.npz"):
            shutil.copy(complete, complete.with_name(only))
    late_fusion.main(cfg)
    with np.load(runs / "fusion_fixed_weight" / "seed0" / "fold0" / "validation__complete.npz") as pooled:
        assert (pooled["rows"] // 2 % 5 == 1).all() and pooled["raw_dme_prob"].shape == (40, 2)  # the cuts between the DR levels need the validation eyes
    single, weak, oct_model = (load(cfg, n, "dme") for n in ("fusion_best_single", "unimodal_fundus", "unimodal_oct"))
    assert np.allclose(single.prob, oct_model.prob)  # the weak modality is never chosen
    alone = load(cfg, "fusion_best_single", "dme", condition="missing_oct")
    assert np.allclose(alone.prob, weak.prob) and np.allclose(alone.raw, weak.raw)
    raw = np.sqrt(oct_model.prob)
    assert np.allclose(single.raw, raw / raw.sum(2, keepdims=True))  # the same choice before the temperature
    nll = [summarise(load(cfg, n, "dme"), ["nll"], 50)["nll"]["estimate"] for n in ("fusion_fixed_weight", "unimodal_fundus")]
    assert nll[0] < nll[1]


def test_result_metrics_agree_with_the_run_report():
    rng = np.random.default_rng(2)
    y, prob = rng.integers(0, 3, 90), rng.dirichlet(np.ones(3), 90)
    reference = classification_metrics(prob, y)
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "qwk", "auroc", "auprc", "ece", "brier", "nll"):
        assert METRICS[name](prob, prob.argmax(1), y) == pytest.approx(reference[name]), name
    y, prob = y % 2, rng.dirichlet(np.ones(2), 90)
    reference, decision = classification_metrics(prob, y, threshold=0.3), (prob[:, 1] >= 0.3).astype(int)
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "sensitivity", "specificity", "auroc"):
        assert METRICS[name](prob, decision, y) == pytest.approx(reference[name]), name


def test_audit_detects_leaking_patients_and_images(tmp_path):
    base = dict(dataset="a", role="fundus", split="train", fold="", patient_id="1", eye="L", fundus_path="x", oct_paths="",
                dr="0", dme="", fundus_index="0", oct_indices="", fundus_hash="h1", oct_hash="")
    clean = pd.DataFrame([base, base | {"patient_id": "2", "split": "test", "fundus_hash": "h2", "dr": "1|2|3"}])
    assert audit(clean, tmp_path / "clean")
    assert not audit(pd.concat([clean, pd.DataFrame([base | {"split": "test", "fundus_hash": "h3"}])]), tmp_path / "patient")
    assert not audit(pd.concat([clean, pd.DataFrame([base | {"split": "test", "patient_id": "9"}])]), tmp_path / "image")
