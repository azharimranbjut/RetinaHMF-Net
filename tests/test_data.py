"""Reading, batching, corrupting and splitting the data."""
import numpy as np
import pytest
import torch

from tests.conftest import DEVICE
from training.engine import make_streams, supervised_modalities
from training.retina_dataset import PixelSource, RetinaStore, concat_batches
from training.transforms import SEEN, UNSEEN
from utils.config import apply_overrides, resolve


def run_folder_tokens(cfg):
    return resolve(cfg["paths"]["cache"]) / "tokens_fundus.npz"


def test_batches_respect_modality_and_labels(cfg, store):
    source, rng = PixelSource(cfg, DEVICE), np.random.default_rng(0)
    parts = [store.batch(store.select(role, "train")[:5], source, rng) for role in ("paired", "fundus", "oct")]
    batch = concat_batches(parts)
    assert batch["available"].cpu().tolist() == [[1, 1]] * 5 + [[1, 0]] * 5 + [[0, 1]] * 5
    assert batch["oct"].shape[1] == max(p["oct"].shape[1] for p in parts)
    assert batch["fundus"][10:].abs().sum() == 0 and batch["oct"][5:10].abs().sum() == 0
    assert (batch["dr"][10:] == 1).all()     # OCT-only rows carry no DR label
    assert (batch["dr"][5:10].sum(1) == 1).all()  # unpaired fundus rows carry an exact grade
    assert ((batch["quality"] >= 0) & (batch["quality"] <= 1)).all()


@pytest.mark.parametrize("kind", ["fundus", "oct"])
def test_corruptions_change_the_image_and_grow_with_severity(cfg, store, kind):
    rows = store.select("paired", "test")[:6]
    index = store.fundus_index[rows] if kind == "fundus" else np.array([store.oct_indices[r][0] for r in rows])
    clean, _ = PixelSource(cfg, DEVICE).load(kind, index, None)
    raw = torch.from_numpy(np.asarray(PixelSource(cfg, DEVICE).images[kind][index]))
    raw = raw.permute(0, 3, 1, 2) if kind == "fundus" else raw[:, None]
    for name in SEEN[kind] + UNSEEN[kind]:
        change = [
            (PixelSource(cfg, DEVICE, seed=1).augmenter.degraded(raw, kind, s, (name,)) - clean).abs().mean().item() for s in (0.2, 0.9)
        ]
        assert 0 < change[0] < change[1], name


def test_wide_field_photographs_exist_in_two_versions(cfg, store, tokens):
    wide = (store.table["field"] == "wide").to_numpy()
    matched, whole = store.fundus_versions["matched"], store.fundus_versions["whole"]
    assert wide.any() and (store.table["role"][wide] == "paired").all()
    assert (matched[wide] != whole[wide]).all() and (matched[~wide] == whole[~wide]).all()
    data, rows, source = RetinaStore(cfg), np.flatnonzero(wide)[:4], PixelSource(cfg, DEVICE)
    shown = {}
    for version in ("whole", "matched"):
        data.use_photographs(version)
        shown[version] = data.batch(rows, source)["fundus"]
        assert torch.isfinite(data.batch(rows, tokens)["fundus"]).all()  # both versions have tokens
        with np.load(run_folder_tokens(cfg)) as info:
            assert (info["views"][data.fundus_index[store.select("paired", "train")]] == cfg["tokens"]["views_paired"]).all()
    assert (shown["matched"] - shown["whole"]).abs().mean() > 0.05


def test_folds_partition_the_paired_patients(cfg):
    data = RetinaStore(cfg)
    tested = []
    for fold in range(5):
        data.use_fold(fold, 5)
        parts = {s: set(data.patient[data.select("paired", s)]) for s in ("train", "val", "test")}
        assert not (parts["train"] & parts["val"] or parts["train"] & parts["test"] or parts["val"] & parts["test"])
        assert min(len(p) for p in parts.values()) > 0
        tested.append(data.select("paired", "test"))
    every = np.concatenate(tested)
    assert len(every) == len(set(every)) == 200  # each paired eye is tested exactly once
    assert (data.table["split"][data.table["fold"] == ""] == data.fixed_split[data.table["fold"] == ""]).all()


@pytest.mark.parametrize("overrides", [{}, {"train.pairing": False}, {"train.paired_fraction": 0.5}, {"train.unpaired": False}])
def test_patients_of_the_reliability_never_train_the_network(cfg, store, overrides):
    source, run = PixelSource(cfg, DEVICE), apply_overrides(cfg, overrides)
    network, reliability = (make_streams(run, store, source, 0, reliability=part) for part in (False, True))
    everyone = make_streams(apply_overrides(run, {"train.reliability_share": 0.0}), store, source, 0)
    patients = lambda streams: set(store.patient[np.concatenate([s.rows for s in streams])])
    assert not patients(network) & patients(reliability) and patients(network) | patients(reliability) == patients(everyone)
    for a, b, both in zip(network, reliability, everyone):
        assert a.name == b.name == both.name and set(a.rows) | set(b.rows) == set(both.rows)
        for dataset in np.unique(store.table["dataset"].to_numpy()[both.rows]):  # a quarter of every dataset, not of the sum
            count = [len(np.unique(store.patient[s.rows[store.table["dataset"].to_numpy()[s.rows] == dataset]])) for s in (b, both)]
            assert count[0] == round(0.25 * count[1])
    # A network without a learned reliability has no use for these patients and learns from all of them.
    for other in ({"model.fusion": "concat"}, {"model.reliability": False}):
        assert patients(make_streams(apply_overrides(run, other), store, source, 0)) == patients(everyone)


def test_pairing_can_be_removed_without_changing_the_eyes(cfg, store):
    """Control experiment: the same images and labels, but never two images of one eye together."""
    source = PixelSource(cfg, DEVICE)
    pairs = make_streams(cfg, store, source, 0)
    separate = make_streams(apply_overrides(cfg, {"train.pairing": False}), store, source, 0)
    assert [s.name for s in separate] == ["separate_fundus", "separate_oct", "fundus", "oct"]
    assert [s.weight for s in separate] == [0.5, 0.5, 1.0, 1.0]  # the two images of an eye share the weight of its label
    for s in separate[:2]:
        assert set(s.rows) == set(pairs[0].rows)
    primary, every = (make_streams(apply_overrides(cfg, {"train.reliability_share": 0.0} | x), store, source, 0)[0].rows for x in ({"train.primary_pairs_only": True}, {}))
    assert store.primary[primary].all() and set(primary) < set(every)
    batch = concat_batches([store.batch(next(iter(s.sampler)), source, np.random.default_rng(0), modalities=s.modalities) for s in separate])
    assert batch["available"].sum(1).max() == 1
    tasks = ("dr", "dme")
    # With the pairing removed OCT still learns DR from the labels of those eyes, but nothing is learned jointly.
    assert supervised_modalities(store, separate, tasks) == {"dr": (True, True, False), "dme": (True, True, False)}
    assert supervised_modalities(store, pairs, tasks) == {"dr": (True, True, True), "dme": (True, True, True)}
    assert supervised_modalities(store, separate[2:], tasks) == {"dr": (True, False, False), "dme": (True, True, False)}
    # Paired eyes only say "DME" or "no DME", so a loss for exact labels never trains the joint or the fundus DME answer.
    assert supervised_modalities(store, pairs, tasks, exact_only=True) == {"dr": (True, True, True), "dme": (False, True, False)}
