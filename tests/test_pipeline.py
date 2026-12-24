"""End-to-end run on synthetic images: raw files -> cache -> all three stages -> locked test -> explanations."""
import numpy as np
import pytest
import torch

from evaluation.calibration import rescale
from experiments.run_experiments import REPORTED
from explainability import explain
from losses.label_space import VIEWS, aggregate
from models.build import build_model
from models.uncertainty_fusion import RULES
from tests.conftest import DEVICE
from training.engine import fit, make_streams
from training.retina_dataset import PixelSource, RetinaStore
from training.train_multimodal import run, run_folder
from utils.common import read_json, seed_everything
from utils.config import apply_overrides


@pytest.fixture(scope="module")
def trained(cfg, store, tokens):
    return run(apply_overrides(cfg, {"train.save_checkpoint": True, "evaluation.rules": True}), "toy", store, tokens)


def test_cached_tokens_match_the_live_encoder(cfg, store, tokens):
    from models.build import stage1_encoder

    index = store.fundus_index[store.select("paired", "test")[:8]]
    image, _ = PixelSource(cfg, DEVICE).load("fundus", index, None)
    with torch.no_grad():
        live = stage1_encoder(cfg, "fundus").to(DEVICE, memory_format=torch.channels_last).eval()(image)
    cached, quality = tokens.load("fundus", index, None)
    assert (cached - live).norm() / live.norm() < 0.05  # 16-bit storage and autocast
    assert (quality == 1).all()
    with pytest.raises(KeyError):  # stage-1 images are not cached: their tokens would be in-sample
        tokens.load("fundus", store.fundus_index[store.select("fundus", "train")[:4]], np.random.default_rng(0))
    for kind in ("fundus", "oct"):
        assert set(store.table["split"][tokens.unpaired_rows(store, kind)]) == {"fuse"}


def test_full_pipeline_learns(cfg, stage_one, trained):
    """All stages run, the model beats chance clearly, and every robustness file is written."""
    assert stage_one["fundus"]["best"] > 0.6 and stage_one["oct"]["best"] > 0.8
    results, paired = trained, trained["sets"]["paired"]
    assert paired["complete"]["dr"]["qwk"] > 0.5
    assert paired["complete"]["dme"]["auroc"] > 0.8
    assert len(paired) == 9 + len(RULES) and len(list(run_folder(cfg, "toy").glob("paired__rule_*.npz"))) == len(RULES)
    assert paired["rule_no_conflict"]["dme"]["mean_uncertainty"] <= paired["complete"]["dme"]["mean_uncertainty"]
    assert results["sets"]["external"]["complete"]["dr"]["n"] == 34  # 3 of the 20 patients are outside the primary population
    assert results["sets"]["fundus_only"]["complete"]["dr"]["view"] == "dr_five"
    assert paired["missing_fundus"]["dr"]["mean_uncertainty"] > paired["complete"]["dr"]["mean_uncertainty"]
    learned = read_json(run_folder(cfg, "toy") / "training.json")["reliability"]
    assert np.isfinite([learned["first_loss"], learned["last_loss"]]).all() and learned["patients"]["paired"] > 0
    with np.load(run_folder(cfg, "toy") / "paired__complete.npz") as saved:  # the calibration can be repeated without training
        fine, _ = rescale({"dr_alpha": saved["raw_dr_alpha"]}, "dr", results["operating_point"]["dr"]["temperature"])
        assert np.allclose(aggregate(fine, VIEWS["dr_three"]), saved["dr_prob"])


def test_labels_of_the_patients_kept_for_the_reliability_reach_nothing_else(cfg, tokens):
    short, states = apply_overrides(cfg, {"train.steps": 12, "train.validate_every": 12, "train.reliability_steps": 12}), []
    for changed in (False, True):
        data = RetinaStore(cfg)
        data.use_fold(0, 5)
        if changed:
            rows = np.unique(np.concatenate([s.rows for s in make_streams(short, data, tokens, 0, reliability=True)]))
            for labels in data.labels.values():
                labels[rows] = np.roll(labels[rows], 1, axis=1)
        seed_everything(0)
        states.append(fit(short, data, build_model(short, tokens.dims), tokens, log=lambda _: None)[0].state_dict())
    gap = {name: (states[0][name].float() - states[1][name].float()).abs().max().item() for name in states[0]}
    assert max(v for k, v in gap.items() if ".reliability." not in k) < 1e-4 < min(max(v for k, v in gap.items() if f"tasks.{t}.reliability." in k) for t in ("dr", "dme"))


def test_reliability_can_be_learned_together_with_the_evidence(cfg, store, tokens):
    """The ablation in which the same patients teach both: one step of training, no second one."""
    together = apply_overrides(cfg, {"train.steps": 12, "train.validate_every": 12, "train.reliability_share": 0.0})
    model = build_model(together, tokens.dims).to(DEVICE)
    before = {k: v.clone() for k, v in model.fusion.reliability_heads().state_dict().items()}
    fitted, info = fit(together, store, model, tokens, log=lambda _: None)
    after = fitted.fusion.reliability_heads().state_dict()
    assert info["reliability"] is None and fitted.fusion.discount
    assert all((after[k] - v).abs().max() > 1e-5 for k, v in before.items() if k.endswith("weight"))


@pytest.mark.skipif(DEVICE.type != "cuda", reason="only operations of a GPU can be recorded")
@pytest.mark.parametrize("fusion", ["evidence", "concat", "cross_attention", "transformer", "dempster", "eyemost", "imdr", "edrl"])
def test_recorded_steps_train_the_same_network(cfg, store, tokens, fusion):
    """They must repeat the random numbers of the dropout too; another seed shows how much those matter."""
    states = []
    for record, seed in ((False, 0), (True, 0), (True, 1)):
        short = apply_overrides(cfg, {"train.steps": 40, "train.validate_every": 40, "train.reliability_steps": 20, "model.dropout": 0.2,
                                      "model.fusion": fusion, "train.record": record} | (REPORTED if fusion == "eyemost" else {}))
        seed_everything(0)
        model = build_model(short, tokens.dims)
        start = {name: x.clone().to(DEVICE) for name, x in model.state_dict().items()}
        torch.cuda.manual_seed(seed)
        states.append(fit(short, store, model, tokens, log=lambda _: None)[0].state_dict())
    gap = [max((states[0][name].float() - other[name].float()).abs().max().item() for name in states[0]) for other in (*states[1:], start)]
    assert gap[0] < (0.02 * gap[2] if fusion == "eyemost" else 0.2 * gap[1]), gap  # EyeMoSt+ draws no random numbers, so its own training is the measure


def test_explanations_are_consistent_and_faithful(cfg, store, trained):
    source = PixelSource(cfg, DEVICE)
    store.use_fold(0, 5)
    model, rows = explain.load_model(cfg, "toy", DEVICE), store.select("paired", "test")[:12]
    batch, target = store.batch(rows, source), torch.ones(12, dtype=torch.long, device=DEVICE)

    with np.load(run_folder(cfg, "toy") / "paired__complete.npz") as saved, torch.no_grad():
        cached = dict(zip(saved["rows"].tolist(), saved["dme_uncertainty"]))
        live = model(batch).tasks["dme"].full.uncertainty.cpu().numpy()
    assert np.corrcoef(live, [cached[r] for r in rows])[0, 1] > 0.9  # live encoders give what the cached tokens gave

    attribution = explain.integrated_gradients(model, batch, "oct", "dme", target, 64)
    with torch.no_grad():
        gap = [explain.log_odds(model(batch | {"oct": x}), "dme", target) for x in (batch["oct"], explain.blur(batch["oct"]))]
    assert torch.allclose(attribution.flatten(1).sum(1), gap[0] - gap[1], atol=0.15)

    score = attribution.sum(-3).abs().flatten(0, 1)
    score = torch.nn.functional.adaptive_avg_pool2d(score, 3).flatten(1).view(*batch["slice_mask"].shape, 9)
    deleted, inserted = (explain.curve(model, batch, "oct", score, "dme", target, insert) for insert in (False, True))
    assert torch.allclose(deleted[:, 0], inserted[:, -1]) and torch.allclose(deleted[:, -1], inserted[:, 0])

    areas, eyes = explain.explain_fold(cfg, "toy", store, source, steps=8, batch_size=16)
    table = explain.summarise(areas, 50).set_index(["task", "modality", "test", "method"])
    assert table.loc[("dme", "oct", "insertion", "integrated gradients"), "better_than_random"] > 0
    assert table.loc[("dme", "oct", "insertion", "random"), "better_than_random"] == 0
    cases = explain.choose(eyes)
    assert len({case["row"] for _, case in cases}) == len(cases) >= 3
    shown = explain.most_faithful(table.reset_index())
    assert set(shown) == {(t, k) for t in ("dr", "dme") for k in ("fundus", "oct")} and set(shown.values()) <= set(explain.METHODS[:3])
    assert len(explain.draw(cases, store, source, shown).axes) == 5 * len(cases)

    sets = ("toy_fundus", "test", "fundus", "dr"), ("toy_oct_centre", "test", "oct", "dme")
    single = explain.printable_cases(cfg, "toy", store, source, shown, 8, 16, sets)
    assert [c["label"] for _, c in single[::3]] == [2, 1] and all(np.isfinite(c["map"]).all() for _, c in single)
    low, high = (np.dot(c["prob"], range(3)) - c["label"] for _, c in single[1:3])
    assert low <= 0 <= high
    assert len(explain.draw_printable(single, store, source).axes) == 18


def test_fine_tuning_from_pixels_runs(cfg, store, stage_one):
    short = apply_overrides(cfg, {"train.encoder": "finetune", "train.steps": 4, "train.balance": "pcgrad", "data.batch_paired": 4,
                                  "data.batch_fundus": 2, "data.batch_oct": 2, "evaluation.sets": cfg["evaluation"]["sets"][1:2]})
    results = run(short, "toy_finetune", store)
    assert np.isfinite(results["sets"]["external"]["complete"]["dr"]["accuracy"])
