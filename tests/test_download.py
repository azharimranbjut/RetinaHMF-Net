"""Resuming, checking and unpacking downloads, tested against a local web server."""
import hashlib
import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from preprocessing import download_datasets as dl

BODY = bytes(range(256)) * 4096


@pytest.fixture
def server(monkeypatch):
    """Serves files from a dictionary with byte ranges; can break off the first reply."""
    files, state = {"/file.bin": BODY}, {"break_after": 0, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body, asked = files[self.path], self.headers.get("Range")
            state["requests"].append(asked)
            start, stop = 0, len(body)
            if asked:
                first, last = re.fullmatch(r"bytes=(\d+)-(\d*)", asked).groups()
                start, stop = int(first), int(last) + 1 if last else len(body)
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(stop - start))
            self.end_headers()
            if state["break_after"]:
                stop, state["break_after"] = start + state["break_after"], 0
                self.close_connection = True
            self.wfile.write(body[start:stop])

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(dl, "BLOCK", 1 << 16)  # a break loses the unfinished block only
    yield f"http://127.0.0.1:{httpd.server_port}", files, state
    httpd.shutdown()


def test_broken_download_is_resumed(server, tmp_path):
    url, _, state = server
    state["break_after"] = 300_000
    target = dl.download(url + "/file.bin", tmp_path / "file.bin", len(BODY), "md5:" + hashlib.md5(BODY).hexdigest())
    assert target.read_bytes() == BODY
    first, second = state["requests"]
    assert first is None and int(second.removeprefix("bytes=").rstrip("-")) > 0  # continues where the first one ended


def test_wrong_checksum_is_refused(server, tmp_path):
    with pytest.raises(OSError, match="checksum"):
        dl.download(server[0] + "/file.bin", tmp_path / "file.bin", len(BODY), "sha256:" + "0" * 64)
    assert list(tmp_path.iterdir()) == []


def zipped(names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for i, name in enumerate(names):
            z.writestr(name, bytes([i]) * 50_000)
    return buffer.getvalue()


def test_archive_cannot_write_outside_its_folder(tmp_path):
    with zipfile.ZipFile(io.BytesIO(zipped(["ok.txt", "../evil.txt"]))) as z, pytest.raises(OSError, match="unsafe"):
        dl.extract(z, tmp_path / "data")
    assert not (tmp_path / "evil.txt").exists()


def test_one_folder_is_taken_out_of_a_split_archive(server, tmp_path):
    url, files, _ = server
    whole = zipped(["set/CFP/a.jpg", "set/OCT/b.jpg", "set/OCT/c.jpg", "set/UWF/d.jpg"])
    cuts = [0, len(whole) // 3, len(whole) // 2, len(whole)]
    parts = []
    for i, (start, stop) in enumerate(zip(cuts, cuts[1:])):
        files[f"/part{i}"] = whole[start:stop]
        parts.append((f"{url}/part{i}", stop - start))
    dl.fetch_from_split_zip(tmp_path, parts, keep="set/OCT/", expected=2)
    assert sorted(p.name for p in tmp_path.rglob("*.jpg")) == ["b.jpg", "c.jpg"]
    assert (tmp_path / "set/OCT/c.jpg").read_bytes() == bytes([2]) * 50_000
