"""Check the release ZIPs without extracting anything to disk."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def check(path, info):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if path.stat().st_size != info["bytes"] or digest.hexdigest() != info["sha256"]:
        raise ValueError(f"size or digest mismatch in {path}")
    with zipfile.ZipFile(path) as archive:
        if path.name == "insertion-traces.zip":
            rows = json.loads(archive.read("index.json"))
            if rows != json.loads((DATA / "insertion_index.json").read_text(encoding="utf8")):
                raise ValueError("index mismatch")
            for row in rows:
                with np.load(io.BytesIO(archive.read(row["name"] + "/trajectory.npz")), allow_pickle=False) as data:
                    for key in ("trace", "wire_centers", "wire_quaternions", "phase"):
                        if len(data[key]) != row["frames"]:
                            raise ValueError(f"bad frame count in {row['name']}/{key}")
            print(path.name, len(rows), "traces verified")
        else:
            if archive.read("commands.npz") != (DATA / (path.stem + ".npz")).read_bytes():
                raise ValueError("commands mismatch")
            for view in ("global_rgb", "wrist_rgb"):
                for i in range(0, 563, 32):
                    frames = np.load(io.BytesIO(archive.read(f"{view}/{i:04d}.npy")), allow_pickle=False)
                    if frames.shape != (min(32, 563-i), 384, 384, 3) or frames.dtype != np.uint8:
                        raise ValueError(f"invalid RGB block {view}/{i}")
            print(path.name, "563 frame pairs verified")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    for name, info in json.loads((DATA / "downloads.json").read_text(encoding="utf8")).items():
        check(folder / name, info)
