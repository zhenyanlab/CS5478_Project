"""Check the delivered archive against the list of replayed positive trajectories."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from natural_impacts import write


def package(out):
    items = json.loads((out/"expanded_manifest.json").read_text())
    counts = Counter()
    distinct_actions = 0
    files = [out/"bc845_manifest.json", out/"expanded_manifest.json",
             out/"bc845_train.json", out/"expanded_train.json"]
    for row in items:
        file = out/"data"/f"{row['group']}.npz"
        with np.load(file, allow_pickle=False) as z:
            np.testing.assert_array_equal(row["names"], z["names"])
            frames, indices = z["frames"], z["indices"]
            assert frames.shape[1:] == (256,256,3) and frames.dtype == np.uint8
            assert (frames.max(axis=(1,2,3))>0).all()
            n = int(z["lengths"].sum())
            assert indices.shape == (n,8) and indices.min()>=0 and indices.max()<len(frames)
            target = z["y"]
            assert z["robot"].shape == (n,8,54) and np.isfinite(z["robot"]).all()
            assert target.shape == (n,3) and np.isfinite(target).all() and (abs(target)<=1).all()
            assert ((z["grasp_ms"]+19)//20 == z["lengths"]).all()
            counts.update(z["lengths"].tolist())
            distinct_actions += len({seq.tobytes() for seq in np.split(target,np.cumsum(z["lengths"])[:-1])})
            files.append(file)
    assert len({r["group"] for r in items}) == len(items)
    archive = out/"verified_catches.zip"
    with ZipFile(archive,"w",compression=ZIP_STORED) as bundle:
        for f in files:
            bundle.write(f,f.relative_to(out))
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None
    write(out/"archive.json",dict(scenes=len(items),trajectories=sum(counts.values()),lengths=dict(counts),
          distinct_command_sequences_within_scenes=distinct_actions,bytes=archive.stat().st_size,
          sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
