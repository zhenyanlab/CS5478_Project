from whole58 import Path, load256, read, rollout, st, torch, WholeHistory256, save
import sys
import numpy as np

if __name__ == "__main__":
    root, run = map(Path, sys.argv[1:3])
    example = read(root / "fresh58/frozen.json")[0]
    path = root / "fresh58/test" / str(example["group"])
    case = read(path / "cases.json")[example["id"]]
    torch.set_num_threads(1)
    st.base = st.make_cylinder_sim()[0]
    metrics, _ = rollout(st.base, path, case, load256(run / "direct.pt"), opening=10,
                         record_path=run / "rollout.npz", sensor_cls=WholeHistory256)
    with np.load(run / "rollout.npz") as log:
        assert len(log["actions"]) and np.isfinite(log["actions"]).all()
        assert metrics["ground"] == bool(log["post"][:, 1].any())
        held = len(log["post"]) >= 6000 and log["post"][-6000:, 3].all()
        assert metrics["caught"] == bool(held and not metrics["ground"])
    record = dict(case=example, metrics=metrics)
    save(run / "inference.json", record)
    print(record)
