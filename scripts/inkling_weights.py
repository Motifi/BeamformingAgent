"""Fetch the pinned prequantized Inkling Mini snapshot and verify every shard."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import time
WEIGHTS = Path(".research/pretrained/inkling-2-mini-nf4")
REPO = "unsloth/Inkling-2-Mini-unsloth-bnb-4bit"
REVISION = "22035f8bf3fd71a588d78591f8b3ec45c0994524"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
SHARDS = {
    "model-00001-of-00004.safetensors": (4945807927, "ba8704bba1086d9da835d1e6ddf5ccce1bd758fd7a0b88cd104b7fbbb548c49c"),
    "model-00002-of-00004.safetensors": (4883474608, "67880236511b26a355935a83dfb1b29327dcd349ff4fec90037baf17321920aa"),
    "model-00003-of-00004.safetensors": (4167751714, "2a4ca677d64d782d0659fea8fe12350a35162e44401d7b6ca394e0cbbd1816af"),
    "model-00004-of-00004.safetensors": (1563074760, "02006901cb82631c5fab255eb792f21123a73e5c25860d073bc631153b22eaae"),
}
METADATA = {
    "config.json": "99a6b81ff859848267215f29844b5faea69029c25d1cd33b353cf9fe007cf30e",
    "model.safetensors.index.json": "62ca8ed1f4b5e47e7d2b0871183ceeb9967175fabb78d18c39fbeddfb583bcda",
}


def _sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory):
    hashes = {}
    for name, digest in METADATA.items():
        if _sha256(directory / name) != digest:
            raise ValueError(f"Pinned metadata SHA-256 differs for {directory / name}")
        hashes[name] = digest
    for name, (size, digest) in SHARDS.items():
        path = directory / name
        if path.stat().st_size != size or _sha256(path) != digest:
            raise ValueError(f"Published SHA-256 differs for {path}")
        hashes[name] = digest
    return hashes


def _curl(url, path, interval=None):
    cmd = ["curl", "-fLsS", "--connect-timeout", "20", "--max-time", "150",
           "--output", str(path), "--write-out", "%{http_code}"]
    if interval is not None:
        cmd += ["--range", interval]
        url += "?bytes=" + interval
    result = subprocess.run([*cmd, url], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout == ("200" if interval is None else "206")


def download(directory, workers, chunk_mib=16):
    directory.mkdir(parents=True, exist_ok=True)
    for name in METADATA:
        path = directory / name
        if not path.exists():
            partial = path.with_suffix(".partial")
            if not _curl(URL + name, partial):
                raise OSError(f"Could not download {name}")
            partial.replace(path)

    chunk = chunk_mib << 20
    jobs = []
    pending = {}
    for name, (size, digest) in SHARDS.items():
        target = directory / name
        if target.exists():
            if target.stat().st_size != size or _sha256(target) != digest:
                raise ValueError(f"Published SHA-256 differs for {target}")
            continue
        parts = directory / (name + ".parts")
        parts.mkdir(exist_ok=True)
        pieces = [(name, start, min(start + chunk, size), parts / f"{start}.bin")
                  for start in range(0, size, chunk)]
        pending[name] = pieces
        jobs.extend(pieces)

    def fetch(job):
        name, start, stop, path = job
        if not path.exists() or path.stat().st_size != stop - start:
            partial = path.with_suffix(".partial")
            for attempt in range(5):
                if _curl(URL + name, partial, f"{start}-{stop - 1}") and partial.stat().st_size == stop - start:
                    partial.replace(path)
                    break
                if attempt == 4:
                    raise OSError(f"Could not download {name} at bytes {start}–{stop - 1}")
                time.sleep(2**attempt)
        return stop - start

    print(f"{len(jobs)} ranges, {sum(stop - start for _, start, stop, _ in jobs):,} shard bytes", flush=True)
    total = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for count, downloaded in enumerate(executor.map(fetch, jobs), 1):
            total += downloaded
            if count % 16 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} ranges ready, {total:,} bytes", flush=True)
    for name, pieces in pending.items():
        target = directory / name
        partial = target.with_suffix(".partial")
        with partial.open("wb") as f:
            for _, _, _, path in pieces:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, f, 1 << 20)
        if _sha256(partial) != SHARDS[name][1]:
            raise ValueError(f"Published SHA-256 differs for {partial}")
        partial.replace(target)
        for _, _, _, path in pieces:
            path.unlink()
        pieces[0][3].parent.rmdir()
        print(f"Verified {name}", flush=True)
    return verify(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1:
        parser.error("--workers and --chunk-mib must be positive")
    print(verify(args.weights) if args.verify_only else download(args.weights, args.workers, args.chunk_mib))
