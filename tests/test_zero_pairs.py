"""The central claim in miniature: fusion of both images without a single training pair."""
import numpy as np
import pytest

from experiments.evidence_function import VARIANTS, HeldOutTokens, compare
from tests.conftest import DEVICE
from training.train_multimodal import run
from utils.config import apply_overrides


@pytest.mark.parametrize("fusion", ["evidence", "product"])
def test_training_without_any_pair_still_fuses_both_images(cfg, store, tokens, fusion):
    zero = apply_overrides(cfg, {
        "train.paired_fraction": 0.0, "model.fusion": fusion, "model.evidential": fusion == "evidence",
        "model.split": fusion == "evidence", "evaluation.calibrate": False,
    })
    paired = run(zero, f"toy_zero_{fusion}", store, tokens)["sets"]["paired"]
    assert paired["complete"]["dr"]["qwk"] > 0.4 and paired["complete"]["dme"]["auroc"] > 0.75
    # OCT never saw a DR label, so without the fundus image there is nothing to say about DR.
    assert paired["missing_fundus"]["dr"]["auroc"] == pytest.approx(0.5, abs=1e-6)


def test_the_evidence_function_is_compared_on_unpaired_patients_outside_the_training(cfg, store, tokens):
    source = HeldOutTokens(cfg, DEVICE, store)
    used = np.concatenate([source.unpaired_rows(store, role) for role in ("fundus", "oct")])
    assert len(source.held) and not set(store.patient[source.held]) & set(store.patient[used])
    assert set(store.table["split"].iloc[source.held]) == {"fuse"} and (store.table["role"].iloc[source.held] != "paired").all()
    short = apply_overrides(cfg, {"train.steps": 20})
    table = compare(short, store, source, 1, sets=(("toy_fundus", "dr", "dr_five"), ("toy_oct_four", "dme", "oct_four")))
    assert list(table["evidence"]) == list(VARIANTS) and list(table["steps"]) == [20, 60, 20, 60, 20, 20, 60]
    trust = table.set_index("evidence").pop("toy_fundus_reliability")
    softmax = trust.index.str.contains("softmax")
    assert trust[softmax].isna().all() and trust[~softmax].between(0, 1, inclusive="neither").all()  # that of the image that is there
    assert np.isfinite(table.loc[:, ~table.columns.str.contains("evidence|_reliability")].to_numpy(float)).all()
