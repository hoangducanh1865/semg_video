"""Download a dataset into <datasets_dir>/<name>/ keeping the layout of its official source, throttled for Google Drive.

Sources:
  hf:<repo_id>[@<revision>]   every file of a Hugging Face dataset repo, same relative paths (= `hf download`)
  urls:<file>                  one URL per line; saved under the URL path after --strip_prefix
  csv:<file>@<base_url>        official file index with columns key,bytes[,sha256] (e.g. EMG-1 index/<ds>/files.csv);
                               fetches <base_url>/<key> to <out>/<key> and checks the sha256 when given

Google Drive accepts at most 750 GB of uploads per account per day (~8.7 MB/s), and Colab's DriveFS queues writes it has
not uploaded yet on the local disk, so a faster download only fills that disk: --mib_s caps the total rate (default 8).
Files are written as <path>.part and renamed when complete and of the expected size; re-running skips finished files and
resumes .part files (HTTP Range). --include / --exclude are glob patterns on the relative path.

Usage:
  python scripts/data/download.py hf:long2333/EgoMyo --out /content/drive/MyDrive/it/fpt/work/data/datasets/egomyo
  python scripts/data/download.py urls:actionsense_urls.txt --strip_prefix https://data.csail.mit.edu/ActionNet/ \
      --out .../datasets/actionsense
Token for gated/private HF repos: HF_TOKEN env (not needed for the public datasets used here).
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def wait_for_disk(min_free_gib: float, path: str = "/"):
    """DriveFS stages every write on the VM disk until it is uploaded: pause while that disk is nearly full."""
    import shutil
    warned = False
    while shutil.disk_usage(path).free < min_free_gib * 2**30:
        if not warned:
            print(f"{time.strftime('%H:%M:%S')} local disk < {min_free_gib} GiB free, waiting for DriveFS to upload",
                  flush=True)
            warned = True
        time.sleep(60)


class Throttle:
    """Shared token bucket over all workers (bytes per second)."""

    def __init__(self, rate: float):
        self.rate, self.lock, self.t, self.allow = rate, threading.Lock(), time.time(), 0.0

    def take(self, n: int):
        with self.lock:
            now = time.time()
            self.allow = min(self.allow + (now - self.t) * self.rate, self.rate)  # at most 1 s of burst
            self.t = now
            self.allow -= n
            wait = -self.allow / self.rate if self.allow < 0 else 0
        if wait:
            time.sleep(wait)


def hf_files(spec: str) -> list[tuple[str, str, int]]:
    from huggingface_hub import HfApi
    repo, _, rev = spec.partition("@")
    rev = rev or HfApi().dataset_info(repo).sha  # pin the revision for the whole run
    out = []
    for f in HfApi().list_repo_tree(repo, repo_type="dataset", revision=rev, recursive=True):
        if hasattr(f, "size"):
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(f.path)}"
            out.append((f.path, url, f.size))
    print(f"hf:{repo}@{rev}: {len(out)} files, {sum(s for *_, s in out) / 2**30:.1f} GiB", flush=True)
    return out


def url_files(listfile: str, strip: str) -> list[tuple[str, str, int]]:
    out = []
    for url in open(listfile).read().split():
        rel = urllib.parse.unquote(url[len(strip):] if strip and url.startswith(strip) else url.rsplit("/", 1)[-1])
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "semg-video-downloader/1.0"}), timeout=60)
        out.append((rel, url, int(head.headers.get("Content-Length", -1))))
    print(f"urls:{listfile}: {len(out)} files, {sum(max(s, 0) for *_, s in out) / 2**30:.1f} GiB", flush=True)
    return out


def csv_files(spec: str) -> list[tuple[str, str, int]]:
    import csv
    path, _, base = spec.partition("@")
    out = []
    for r in csv.DictReader(open(path)):
        out.append((r["key"], f"{base.rstrip('/')}/{urllib.parse.quote(r['key'])}", int(r["bytes"])))
        if r.get("sha256"):
            SHA[r["key"]] = r["sha256"]
    print(f"csv:{path}: {len(out)} files, {sum(s for *_, s in out) / 2**30:.1f} GiB", flush=True)
    return out


SHA: dict[str, str] = {}
MIN_FREE = 20.0  # GiB, set from --min_free_gib


def sha_ok(path: Path, rel: str) -> bool:
    if rel not in SHA:
        return True
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest() == SHA[rel]


def fetch(rel: str, url: str, size: int, out: Path, th: Throttle, headers: dict) -> int:
    dst = out / rel
    if dst.exists() and (size < 0 or dst.stat().st_size == size):
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    wait_for_disk(MIN_FREE)
    part = dst.with_name(dst.name + ".part")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if size >= 0 and have > size:
            part.unlink()
            have = 0
        try:
            req = urllib.request.Request(url, headers={**headers, **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored Range: start over
                    f.truncate(0)
                n = 0
                while chunk := r.read(1 << 20):
                    th.take(len(chunk))
                    n += 1
                    if n % 256 == 0:
                        wait_for_disk(MIN_FREE)
                    f.write(chunk)
            if size < 0 or part.stat().st_size == size:
                if not sha_ok(part, rel):  # corrupt: drop it and fetch again
                    print(f"sha256 mismatch {rel}", flush=True)
                    part.unlink()
                    continue
                os.replace(part, dst)
                return dst.stat().st_size
        except Exception as e:  # network hiccup: back off and resume from the .part
            print(f"retry {attempt + 1} {rel}: {repr(e)[:120]}", flush=True)
            time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"failed: {rel}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mib_s", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--include", nargs="*", default=["*"])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--strip_prefix", default="")
    ap.add_argument("--min_free_gib", type=float, default=20.0, help="pause while the VM disk has less free space")
    ap.add_argument("--order", choices=["small_first", "listed"], default="small_first")
    a = ap.parse_args()
    global MIN_FREE
    MIN_FREE = a.min_free_gib
    kind, _, spec = a.source.partition(":")
    files = {"hf": hf_files, "csv": csv_files}.get(kind, lambda s: url_files(s, a.strip_prefix))(spec)
    files = [f for f in files if any(fnmatch.fnmatch(f[0], p) for p in a.include)
             and not any(fnmatch.fnmatch(f[0], p) for p in a.exclude)]
    if a.order == "small_first":  # metadata/annotations land first, so manifests can be built early
        files.sort(key=lambda f: f[2])
    todo = [f for f in files if not ((a.out / f[0]).exists() and (f[2] < 0 or (a.out / f[0]).stat().st_size == f[2]))]
    total = sum(max(s, 0) for *_, s in todo)
    print(f"{len(files)} selected, {len(todo)} to fetch, {total / 2**30:.1f} GiB at <= {a.mib_s} MiB/s "
          f"(~{total / (a.mib_s * 2**20) / 3600:.1f} h)", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    th, headers = Throttle(a.mib_s * 2**20), {"User-Agent": "semg-video-downloader/1.0"}
    if kind == "hf" and os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, n in enumerate(ex.map(lambda f: fetch(*f, a.out, th, headers), todo), 1):
            done += n
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} {i}/{len(todo)} files, {done / 2**30:.1f}/{total / 2**30:.1f} GiB, "
                      f"{done / max(el, 1) / 2**20:.1f} MiB/s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
