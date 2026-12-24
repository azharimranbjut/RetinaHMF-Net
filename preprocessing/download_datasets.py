"""Download the public datasets and ImageNet weights used in the paper.

    python -I run.py preprocessing.download_datasets --list
    python -I run.py preprocessing.download_datasets
    python -I run.py preprocessing.download_datasets --only paired idrid

Every source was reachable without an account on 23 December 2026. Files are stored as
published in <paths.raw>/<name>/. A run that is interrupted continues where it stopped.
Check the licences (--list) before you pass any image on.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import requests

from utils.common import write_json
from utils.config import config_from_args, resolve

BLOCK = 1 << 20
TRIES = 10


def digest_of(path: Path, algorithm: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def download(url: str, target: Path, size: int | None = None, digest: str | None = None) -> Path:
    """Fetch one file, resume a partial one, and check its size and ``algorithm:hex`` digest."""
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial_file = target.with_name(target.name + ".part")
    for attempt in range(TRIES):
        start = partial_file.stat().st_size if partial_file.exists() else 0
        if size is not None and start == size:
            break
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-"} if start else {}, stream=True, timeout=60) as reply:
                reply.raise_for_status()
                with open(partial_file, "ab" if reply.status_code == 206 else "wb") as out:
                    for block in reply.iter_content(BLOCK):
                        out.write(block)
            if size is None or partial_file.stat().st_size == size:
                break
        except requests.RequestException as error:
            print(f"{target.name}: {type(error).__name__}, attempt {attempt + 1} of {TRIES}", flush=True)
        time.sleep(min(60, 2**attempt))
    else:
        raise OSError(f"{url} could not be downloaded completely")
    if digest:
        algorithm, expected = digest.split(":")
        if digest_of(partial_file, algorithm) != expected:
            partial_file.unlink()
            raise OSError(f"{target.name}: wrong {algorithm} checksum, the file was discarded")
    return partial_file.replace(target)


def extract(archive: zipfile.ZipFile, folder: Path, wanted: Callable[[str], bool] = lambda name: True) -> int:
    """Unpack regular files that stay inside ``folder``; returns how many were wanted."""
    root, count = folder.resolve(), 0
    for member in archive.infolist():
        if member.is_dir() or "__MACOSX" in member.filename or not wanted(member.filename):
            continue
        target = (root / member.filename).resolve()
        if not target.is_relative_to(root):
            raise OSError(f"unsafe path in archive: {member.filename}")
        count += 1
        if target.exists() and target.stat().st_size == member.file_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, open(target, "wb") as out:
            shutil.copyfileobj(source, out, BLOCK)
    return count


def fetch_zip(folder: Path, url: str, size: int | None = None, digest: str | None = None) -> None:
    archive = download(url, folder.parent / "_archives" / f"{folder.name}.zip", size, digest)
    with zipfile.ZipFile(archive) as z:
        extract(z, folder)
    archive.unlink()


def fetch_files(folder: Path, files: dict[str, tuple[str, int, str]]) -> None:
    for name, (url, size, digest) in files.items():
        if name.endswith(".zip"):
            fetch_zip(folder, url, size, digest)
        else:
            download(url, folder / name, size, digest)


def fetch_hub(folder: Path, repo: str, revision: str, patterns: list[str]) -> None:
    """Files of a Hugging Face dataset; the hub limits anonymous requests, so wait and go on."""
    from huggingface_hub import snapshot_download

    for attempt in range(4 * TRIES):
        try:
            snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=patterns, local_dir=folder, max_workers=8)
            return
        except Exception as error:  # the hub, its storage service and the disk raise different ones
            print(f"{folder.name}: {type(error).__name__}, attempt {attempt + 1}, waiting", flush=True)
            time.sleep(60)
    raise OSError(f"{repo} could not be downloaded completely")


class RemoteParts(io.RawIOBase):
    """Read-only file made of consecutive parts on a web server that supports byte ranges."""

    def __init__(self, parts: list[tuple[str, int]]) -> None:
        self.parts, self.position = parts, 0
        self.size = sum(size for _, size in parts)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        return self.position

    def tell(self) -> int:
        return self.position

    def readinto(self, buffer) -> int:
        start = self.position
        for url, size in self.parts:
            if start < size:
                break
            start -= size
        else:
            return 0
        stop = min(start + len(buffer), size)
        for attempt in range(TRIES):
            try:
                reply = requests.get(url, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=120)
                reply.raise_for_status()
                if reply.status_code == 206 and len(reply.content) == stop - start:
                    break
            except requests.RequestException:
                pass
            time.sleep(min(60, 2**attempt))
        else:
            raise OSError(f"byte range of {url} could not be read")
        buffer[: stop - start] = reply.content
        self.position += stop - start
        return stop - start


def fetch_from_split_zip(folder: Path, parts: list[tuple[str, int]], keep: str, expected: int) -> None:
    """Take one folder out of a large archive without downloading the rest of it."""
    with zipfile.ZipFile(io.BufferedReader(RemoteParts(parts), 32 * BLOCK)) as z:
        count = extract(z, folder, lambda name: keep in name)
    if count != expected:
        raise OSError(f"{keep}: found {count} files instead of {expected}")


def fetch_weights(folder: Path, names: list[str]) -> None:
    """ImageNet weights go to the Hugging Face cache, where timm looks for them."""
    import timm

    for name in names:
        timm.create_model(name, pretrained=True)


@dataclass(frozen=True)
class Source:
    title: str
    gigabytes: float
    licence: str
    page: str
    fetch: Callable[[Path], None]


ZENODO = "https://zenodo.org/api/records/{}/files/{}/content"
FIGSHARE = "https://ndownloader.figshare.com/files/{}"
MMRDR_PARTS = (55763483, 55763486, 55763489, 55763492, 55763495, 55763474, 55763480, 55763477, 55763465)

SOURCES: dict[str, Source] = {
    "weights": Source(
        "ImageNet weights: ConvNeXt-T, Swin-T, ResNet-50, EfficientNet-B3 (timm)", 0.38, "Apache-2.0 / MIT",
        "https://huggingface.co/timm",
        partial(fetch_weights, names=[
            "convnext_tiny.fb_in22k_ft_in1k", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "resnet50.a1_in1k",
            "efficientnet_b3.ra2_in1k",
        ]),
    ),
    "paired": Source(
        "OCT-AND-EYE-FUNDUS-DATASET: fundus and OCT of the same eyes, three DR levels, DME", 0.50,
        "no licence file; the owner allows academic use with attribution (GitHub issue 2)",
        "https://github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET",
        partial(fetch_zip, url="https://codeload.github.com/Traslational-Visual-Health-Laboratory/OCT-AND-EYE-FUNDUS-DATASET/zip/229af71ef8458bbe790ff13a0472e2884248114e"),
    ),
    "idrid": Source(
        "IDRiD disease grading: fundus, five DR grades, DME risk", 0.21, "CC BY 4.0", "https://doi.org/10.5281/zenodo.17219542",
        partial(
            fetch_zip, url=ZENODO.format(17219542, "B.%20Disease%20Grading.zip"), size=212405123,
            digest="md5:b9239a4b956021a1cf0225522f11f58f",
        ),
    ),
    "octdl": Source(
        "OCTDL: OCT, seven disease groups with patient numbers", 0.40, "CC BY 4.0", "https://doi.org/10.17632/sncdhf53xc.4",
        partial(fetch_files, files={
            "OCTDL_labels.csv": (ZENODO.format(10839556, "OCTDL_labels.csv"), 109541, "md5:2fced789038c6ca83283066c2f8ad289"),
            "OCTDL.zip": (ZENODO.format(10839556, "OCTDL.zip"), 398564236, "md5:dec9766fc916202c45a333c4f5a09576"),
        }),
    ),
    "duke": Source(
        "Duke 2014 (Srinivasan): OCT volumes of 45 patients, normal / dry AMD / DME", 0.63, "research use only, do not pass on",
        "https://people.duke.edu/~sf59/Srinivasan_BOE_2014_dataset.htm",
        partial(fetch_zip, url="https://people.duke.edu/~sf59/Datasets/2014_BOE_Srinivasan.zip", size=626449114),
    ),
    "deepdrid": Source(
        "DeepDRiD: fundus, five DR grades and image quality, two views per eye", 1.42, "CC BY-SA 4.0",
        "https://github.com/deepdrdoc/DeepDRiD",
        partial(fetch_zip, url="https://codeload.github.com/deepdrdoc/DeepDRiD/zip/56d8af71319803150d0e7b90533e0918c7bf85ee"),
    ),
    "mmrdr_oct": Source(
        "MMRDR, OCT part only: three DME classes", 1.53, "CC BY 4.0", "https://doi.org/10.6084/m9.figshare.29423747",
        partial(
            fetch_from_split_zip, keep="MMRDR-OCT/", expected=2939,
            parts=[(FIGSHARE.format(i), 2097152000 if i != 55763465 else 1833101731) for i in MMRDR_PARTS],
        ),
    ),
    "kermany": Source(
        "OCT2017 (Kermany), version 3: OCT, normal / DME / CNV / drusen", 6.67, "CC BY 4.0",
        "https://doi.org/10.17632/rscbjbr9sj.3",
        partial(
            fetch_hub, repo="zacharielegault/Kermany2017-OCT", revision="a3e2648ca05c3351b300f2afb82166aa9b6399f3",
            patterns=["data/*.parquet"],
        ),
    ),
    "ddr": Source(
        "DDR grading: fundus, five DR grades and ungradable", 14.18, "CC BY-NC-SA 4.0", "https://github.com/nkicsl/DDR-dataset",
        partial(
            fetch_hub, repo="ctmedtech/DDR-dataset", revision="50541319cfcdc963e3edc8b15508bc822d6b3ab5",
            patterns=["DR_grading/*"],
        ),
    ),
}


def fetch(name: str, raw: Path) -> str:
    source, folder = SOURCES[name], raw / name
    done = folder / "SOURCE.json"
    if done.exists():
        return f"{name}: already complete"
    started = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    source.fetch(folder)
    write_json(done, {
        "title": source.title, "licence": source.licence, "page": source.page, "downloaded": time.strftime("%Y-%m-%d"),
    })
    return f"{name}: complete after {(time.time() - started) / 60:.1f} min"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=list(SOURCES), choices=list(SOURCES), metavar="NAME")
    parser.add_argument("--parallel", type=int, default=3, help="sources fetched at the same time")
    parser.add_argument("--list", action="store_true", help="show sources, sizes and licences")
    args, cfg = config_from_args(parser)
    raw = resolve(cfg["paths"]["raw"])
    if args.list:
        for name in args.only:
            s, state = SOURCES[name], "complete" if (raw / name / "SOURCE.json").exists() else "missing"
            print(f"{name:10s} {s.gigabytes:6.2f} GB  {state:8s} {s.title}\n{'':31s}{s.licence} | {s.page}")
        return
    failed = []
    with ThreadPoolExecutor(args.parallel) as pool:
        for name, job in [(name, pool.submit(fetch, name, raw)) for name in args.only]:
            try:
                print(job.result(), flush=True)
            except Exception as error:  # one unreachable host must not stop the other downloads
                failed.append(name)
                print(f"{name}: FAILED, {type(error).__name__}: {error}", flush=True)
    if failed:
        raise SystemExit(f"run the command again for: {' '.join(failed)}")


if __name__ == "__main__":
    main()
