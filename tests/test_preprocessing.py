"""Dataset adapters, duplicate handling, harmonisation and the shortcut audit on small fake files."""

import cv2
import numpy as np
import pandas as pd
import pytest

from preprocessing import build_manifest as bm
from preprocessing.audit_shortcuts import audit as shortcut_audit
from preprocessing.audit_shortcuts import cues
from preprocessing.build_cache import HIDDEN_COPIES, build, drop_copies, drop_hidden_copies, separate_lookalikes
from preprocessing.images import OCT_SIZE, average_hash, blank_white_padding, prepare_fundus, prepare_oct
from preprocessing.measure_field import ORDINARY, SIDE, measure


def picture(seed: int, size: int = 64) -> np.ndarray:
    return cv2.GaussianBlur(np.random.default_rng(seed).integers(0, 255, (size, size, 3), np.uint8), (0, 0), 4)


def jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


def store(path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg(image))


# ---------------------------------------------------------------- adapters


def write_paired_set(raw, eyes: dict) -> None:
    root, tables = raw / "paired" / "main", {"EYE FUNDUS": [], "OCT": []}
    for name, (folder, dme, dr) in eyes.items():
        store(root / folder / f"{folder}1" / f"{name}.jpg", picture(len(tables[folder])))
        tables[folder].append(f"{name} ,{dme},{dr},,jpg")  # the published names end with a blank
    for folder, lines in tables.items():
        (root / f"{folder}.csv").write_text("\n".join(["Name,DME,DR,Size,Format", *lines]))


def test_paired_adapter_keeps_true_pairs_and_honest_labels(tmp_path):
    eyes = {
        "1201_OD_f_1": ("EYE FUNDUS", 0, "0"), "1201_OD_o_1": ("OCT", 0, "0"), "1201_OD_f_2": ("OCT", 0, "0"),  # wrong letter
        "1960_OI_f_2": ("EYE FUNDUS", 1, "NPDR"), "1960_OI_f_1": ("EYE FUNDUS", 1, "NPDR"), "1960_OI_o_1": ("OCT", 1, "NPDR"),
        "1970_od_f_1": ("EYE FUNDUS", 1, "PDR"), "1970_od_o_1": ("OCT", 1, "PDR"),
        "1980_OD_f_1": ("EYE FUNDUS", 0, "-"), "1980_OD_o_1": ("OCT", 0, "0"),  # grade unknown in one table
        "1990_OD_f_1": ("EYE FUNDUS", 0, "0"), "1991_OD_o_1": ("OCT", 1, "PDR"),  # no partner
    }
    for i in range(6):  # enough patients for five folds
        eyes |= {f"{1300 + i}_OD_f_1": ("EYE FUNDUS", 0, "0"), f"{1300 + i}_OD_o_1": ("OCT", 0, "0")}
    eyes |= {"2051_OD_f_1": ("EYE FUNDUS", 0, "0"), "2051_OD_o_1": ("OCT", 0, "0")}
    write_paired_set(tmp_path, eyes)
    root = tmp_path / "paired" / "main" / "OCT" / "OCT1"
    (root / "2051_OD_o_1.jpg").write_bytes((root / "1300_OD_o_1.jpg").read_bytes())  # which of the two pairs is real?
    table = bm.paired(tmp_path).set_index("patient_id")
    assert len(table) == 9 and not {"1990", "1991", "1300", "2051"} & set(table.index)
    assert table.at["1201", "oct_paths"].count("|") == 1 and "/OCT/" in table.at["1201", "oct_paths"]
    assert table.at["1960", "fundus_path"].endswith("1960_OI_f_1.jpg") and table.at["1960", "eye"] == "L"
    assert table.loc[["1201", "1960", "1970", "1980"], "dr"].tolist() == ["0", "1|2|3", "4", ""]
    assert table.loc[["1201", "1960"], "dme"].tolist() == ["0|3|4", "1|2"]
    assert table.loc[["1201", "1960"], "stratum"].tolist() == ["early", "mixed"]
    assert table.loc[["1201", "1960", "1970", "1980"], "field"].tolist() == ["", "", "", "wide"]
    assert set(table["fold"]) == {"0", "1", "2", "3", "4"}


def test_kermany_selection_removes_copies_and_limits_patients(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")

    def shard(name: str, scans: list[tuple[str, int, int]]) -> None:
        rows = [{"image": {"bytes": jpeg(picture(seed)), "path": path}, "label": label} for path, label, seed in scans]
        (tmp_path / "data").mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / "data" / name)

    many = [(f"DME-1-{i}.jpeg", 1, i) for i in range(1, 41)]
    shard("train-0.parquet", many + [("CNV-2-1.jpeg", 0, 100), ("CNV-2-2.jpeg", 0, 100), ("NORMAL-3-1.jpeg", 3, 200)])
    shard("train-1.parquet", [("CNV-4-1.jpeg", 0, 200), ("DRUSEN-5-1.jpeg", 2, 300), ("DRUSEN-6-1.jpeg", 2, 400)])
    shard("test-0.parquet", [("NORMAL-7-1.jpeg", 3, 300), ("NORMAL-6-1.jpeg", 3, 500)])
    chosen = bm.unpack_kermany(tmp_path)
    train = chosen[chosen["part"] == "train"]
    kept = train[train["patient_id"] == "1"]["name"].str.extract(r"-(\d+)\.")[0].astype(int)
    assert len(kept) == bm.KERMANY_LIMIT and np.diff(np.sort(kept)).max() == 4  # spread evenly over 40 scans
    # one copy of patient 2 stays; 3 and 4 share an image with different labels; 5 and 6 occur in the test set
    assert set(train["patient_id"]) == {"1", "2"} and (train["patient_id"] == "2").sum() == 1
    assert len(chosen[chosen["part"] == "test"]) == 2
    for row in chosen.itertuples():
        assert (tmp_path / "images" / row.part / row.name).exists()
    assert bm.unpack_kermany(tmp_path)["name"].tolist() == chosen["name"].tolist()  # second call reads the stored choice


def test_split_keeps_patients_together_and_labels_balanced():
    table = pd.DataFrame({"patient_id": np.repeat(np.arange(300).astype(str), 2), "dr": np.repeat(["0", "4", "4"], 200), "dme": ""})
    split = bm.split_patients(table, bm.SHARES)
    assert split.groupby(table["patient_id"]).nunique().max() == 1
    share = pd.crosstab(table["dr"], split, normalize="index")
    assert np.allclose(share[list(bm.SHARES)], list(bm.SHARES.values()), atol=0.02)


# ---------------------------------------------------------------- copies


def test_only_training_copies_are_dropped():
    def row(split, mark, dr="0", dataset="a"):
        return {"dataset": dataset, "split": split, "fundus_hash": mark, "oct_hash": "", "oct_indices": "", "dr": dr, "dme": ""}

    table = pd.DataFrame([
        row("train", "x"), row("test", "x"),            # copy of a test image
        row("train", "y"), row("fuse", "y"),            # harmless repetition: one stays
        row("train", "z", "1"), row("val", "z", "2"),   # contradictory labels: both go
        row("test", "w"), row("test", "w"),             # published test sets keep harmless copies
        row("train", "v"),
        row("external", "u", "0"), row("ood", "u", ""),  # one image, two diagnoses: useless as a reference
        row("train", "t", "3"), row("test", "t", "4"),  # the test image stays even if a training label disagrees
    ])
    assert drop_copies(table).index.tolist() == [1, 2, 6, 7, 8, 12]


def test_known_hidden_copies_are_dropped():
    paths = {"octdl": "octdl/OCTDL/DME/{}.jpg", "ddr": "ddr/DR_grading/test/{}.jpg"}
    rows = [{"dataset": d, "split": "test", "fundus_path": "", "oct_paths": paths["octdl"].format(n)}
            for d, n in (("octdl", "dme_2707950_2"), ("octdl", "dme_1_1"), ("other", "dme_2707950_2"))]
    rows += [{"dataset": "ddr", "split": "test", "fundus_path": paths["ddr"].format(n), "oct_paths": ""} for n in ("007-2865-100", "007-2865-101")]
    assert drop_hidden_copies(pd.DataFrame(rows)).index.tolist() == [1, 2, 4]
    assert all(len(set(names)) == len(names) for names in HIDDEN_COPIES.values())


def test_lookalikes_need_equal_pixels():
    a, b = picture(1), picture(2)
    marks = separate_lookalikes(np.stack([a, a, b, picture(3)]), ["m", "m", "m", "n"])
    assert marks[0] == marks[1] != marks[2] and marks[3] == "n"
    assert average_hash(a) != average_hash(b)


# ---------------------------------------------------------------- harmonisation and shortcuts


def scan(rng: np.random.Generator, black: float) -> np.ndarray:
    """A bright band on a noisy background with the given black level."""
    image = rng.normal(black, 2, (200, 300))
    image[80:120] = 170 + rng.normal(0, 10, (40, 300))
    return np.clip(image, 0, 255).astype(np.uint8)


def test_black_level_disappears_and_layers_stay():
    rng = np.random.default_rng(0)
    dark, grey = prepare_oct(scan(rng, 4)), prepare_oct(scan(rng, 40))
    assert dark.shape == (OCT_SIZE, OCT_SIZE)
    for image in (dark, grey):
        assert image[:60].mean() < 6 and image[110:145].mean() > 180
    assert abs(float(dark.mean()) - float(grey.mean())) < 4
    blank = np.zeros((50, 50), np.uint8)
    assert prepare_oct(blank).max() == 0


def test_white_padding_goes_and_a_saturated_layer_stays():
    image = scan(np.random.default_rng(0), 10)
    padded = image.copy()
    for x in range(300):  # wedge of a tilted scan
        padded[: max(1, 14 - x // 20), x] = 255
    padded[150:, 298:] = 255                              # upright strip
    assert abs(blank_white_padding(padded).astype(int) - image).mean() < 1.5
    layer = image.copy()
    layer[100:103, 260:] = 255                            # bright layer that leaves the image on the right
    assert (blank_white_padding(layer) == layer).all()


def test_text_and_notch_outside_the_aperture_are_removed():
    image = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(image, (200, 200), 195, (180, 90, 40), -1)
    marked = image.copy()
    cv2.putText(marked, "47", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.rectangle(marked, (330, 330), (350, 350), (180, 90, 40), -1)
    difference = np.abs(prepare_fundus(image).astype(int) - prepare_fundus(marked).astype(int))
    assert difference.mean() < 0.5


def test_wide_field_photographs_are_brought_to_the_scale_of_the_others(tmp_path):
    """Two spots mark disc and fovea; the wide-field photograph shows them closer together."""
    def eye(distance: float) -> np.ndarray:
        image = np.zeros((500, 500, 3), np.uint8)
        cv2.circle(image, (250, 250), 249, (90, 50, 30), -1)
        for side in (-1, 1):
            cv2.circle(image, (round(250 + side * distance * 250), 250), 8, (255, 255, 255), -1)
        return image

    def measured(image: np.ndarray) -> float:
        columns = np.flatnonzero(image[len(image) // 2].max(1) > 200)
        gap = np.argmax(np.diff(columns))
        return (columns[gap + 1 :].mean() - columns[: gap + 1].mean()) / len(image)

    rows = []
    for name, distance, field in (("a", 0.162, "wide"), ("b", 0.368, ""), ("c", 0.162, "wide")):
        store(tmp_path / "raw" / f"{name}.jpg", eye(distance))
        rows.append(dict.fromkeys(bm.COLUMNS, "") | dict(dataset="toy", role="fundus", split="external", patient_id=name, fundus_path=f"{name}.jpg", field=field, dr="0"))
    pd.DataFrame(rows).to_csv(tmp_path / "raw.csv", index=False)
    table = build(tmp_path / "raw.csv", tmp_path / "manifest.csv", tmp_path / "cache", tmp_path / "raw", workers=2)
    images = np.load(tmp_path / "cache" / "fundus.npy")
    assert table["fundus_index"].tolist() == ["0", "1", "2"] and table["fundus_whole_index"].tolist() == ["3", "1", "4"] and len(images) == 5
    assert [measured(images[i]) for i in range(5)] == pytest.approx([0.368, 0.368, 0.368, 0.162, 0.162], abs=0.01)


@pytest.mark.parametrize("eye, side", [("L", 1), ("R", -1), ("", 1), ("", -1)])
def test_disc_and_fovea_are_found(eye, side):
    """A bright and a dark spot; if the eye is unknown, the place of the disc tells it."""
    image = np.full((SIDE, SIDE, 3), (150, 90, 50), np.uint8)
    disc, fovea = (250 - side * 90, 255), (250 + side * 90, 265)
    cv2.circle(image, disc, 28, (250, 230, 160), -1)
    cv2.circle(image, fovea, 26, (110, 55, 35), -1)
    places = measure(cv2.GaussianBlur(image, (0, 0), 5), eye, *ORDINARY)
    assert places[2] == pytest.approx(np.hypot(180, 10) / SIDE, abs=0.01)
    assert np.allclose(places[:2], (disc, fovea), atol=5)


def test_shortcut_audit_finds_a_planted_cue(tmp_path):
    """One camera marks the aperture and saw the diseased eyes: visible as published, gone after harmonisation."""
    rng, rows = np.random.default_rng(1), []
    for i in range(100):
        label, image = i % 2, np.zeros((200, 200, 3), np.uint8)
        cv2.circle(image, (100, 100), 97, tuple(int(v) for v in rng.integers(60, 200, 3)), -1)
        if label:
            cv2.rectangle(image, (168, 168), (180, 180), (200, 200, 200), -1)
        store(tmp_path / "raw" / f"{i}.jpg", image)
        rows.append(dict.fromkeys(bm.COLUMNS, "") | dict(
            dataset="toy", role="fundus", split="external", patient_id=str(i), fundus_path=f"{i}.jpg", dr=str(3 * label),
        ))
    pd.DataFrame(rows).to_csv(tmp_path / "raw.csv", index=False)
    table = build(tmp_path / "raw.csv", tmp_path / "manifest.csv", tmp_path / "cache", tmp_path / "raw", workers=4)
    result = shortcut_audit(table, tmp_path / "raw", tmp_path / "cache").set_index("cue")["estimate"]
    assert result["fundus background, as published"] > 0.95 and "fundus tones, harmonised" not in result
    assert abs(result["fundus background, harmonised"] - 0.5) < 0.2
    assert abs(result["fundus image size"] - 0.5) < 0.01


def test_white_padding_counts_as_a_mark_of_the_published_scans(tmp_path):
    """The harmonisation removes it, so the state before must still contain it."""
    image = scan(np.random.default_rng(3), 10)
    image[:14] = 255
    store(tmp_path / "scan.png", image)
    found = cues(tmp_path / "scan.png", prepare_oct(image), "oct")
    assert found["oct background, as published"][0] > 200 and found["oct background, harmonised"][0] < 10  # brightness at the top


def test_shortcut_audit_measures_the_kind_of_camera(tmp_path):
    """Wide-field photographs are redder and show most of the diseased eyes."""
    rng, rows = np.random.default_rng(2), []
    for i in range(160):
        wide, ill = i % 2, rng.random() < (0.7 if i % 2 else 0.2)
        image = picture(i, 120) // 3 + np.array([20, 40, 90 + 50 * wide], np.uint8)  # OpenCV stores blue first
        inside = cv2.circle(np.zeros((120, 120), np.uint8), (60, 60), 59, 1, -1)
        store(tmp_path / "raw" / f"{i}.jpg", image * inside[..., None])
        rows.append(dict.fromkeys(bm.COLUMNS, "") | dict(
            dataset="toy", role="paired", split="external", stratum="mixed", field="wide" if wide else "", patient_id=str(i),
            fundus_path=f"{i}.jpg", oct_paths=f"{i}.jpg", dr="4" if ill else "0", dme="0|3|4",
        ))
    pd.DataFrame(rows).to_csv(tmp_path / "raw.csv", index=False)
    table = build(tmp_path / "raw.csv", tmp_path / "manifest.csv", tmp_path / "cache", tmp_path / "raw", workers=4)
    result = shortcut_audit(table, tmp_path / "raw", tmp_path / "cache").set_index(["label", "population", "cue"])["estimate"]
    wide, ill = np.arange(160) % 2 == 1, table["dr"].to_numpy() == "4"
    exact = 0.5 * (1 + wide[ill].mean() - wide[~ill].mean())  # AUROC of a cue with two values
    assert exact > 0.65 and result["any DR", "mixed block", "kind of camera"] == pytest.approx(exact)
    assert ("any DR", "wide-field eyes", "kind of camera") not in result.index and ("any DR", "wide-field eyes", "patient number") in result.index
    assert result["wide-field camera", "mixed block", "fundus tones, harmonised"] > 0.95
