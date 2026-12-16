"""Inference-only RGB ablation of V119. Use new random draws and untouched expert scoring."""
import sys
from pathlib import Path

import eval114 as env
from predict114 import Catch, np, torch
from verify119 import SHA, sha, read
from pack_position_data import write

sim = env.e.sim


class NoPixels:
    """Replace pixels just before calling the one loaded TorchScript policy."""

    def __init__(self, policy):
        self.policy = policy
        self.log = []
        self.states = []

    def __call__(self, rgb, state, step):
        if tuple(rgb.shape) != (1, 8, 256, 256, 3) or rgb.dtype != torch.uint8:
            raise ValueError('Invalid camera input')
        if state.shape != (1, 8, 54) or step.item() != len(self.log):
            raise ValueError('Unexpected state or control index')
        masked = torch.zeros_like(rgb)
        # Check both sides of the mask on every call, including after contact.
        before, after = int(rgb.numpy().max()), int(masked.numpy().max())
        if before == 0 or after != 0:
            raise RuntimeError('Camera or masking failure')
        self.log.append((int(step.item()), before, after))
        self.states.append(state[0].numpy().copy())
        return self.policy(masked, state, step)


def setup(lock, weights):
    sim.init(lock)
    sim.model = Catch(weights)
    sim.model.model = NoPixels(sim.model.model)


def run_blind(snaps, tick, arr):
    gate = sim.model.model
    gate.log.clear()
    gate.states.clear()
    outcome = env.e.closed_loop(snaps, tick, arr)
    arr['rgb_audit'] = np.asarray(gate.log, dtype=np.int32)
    arr['robot_history'] = np.stack(gate.states)
    assert len(gate.log) == len(arr['model_actions']) + outcome['extra']
    return outcome


def case(job):
    return env.e.f.case(job, run_model=run_blind, check_expert=env.e.expert_ok,
                        extra_trial=env.wrist114.trial)


def main(out):
    pt = out.parent / 'catch.pt'
    if sha(pt) != SHA or read(pt.parent / 'results.json')['model'] != SHA:
        raise ValueError('Wrong V119 policy or baseline')
    out.mkdir(exist_ok=False, parents=True)
    write(out / 'protocol.json', dict(weights=SHA, rgb='zero before every forward',
          observed='8 x 54 robot state + control tick', count=512,
          reference=sha(pt.parent / 'results.json'), evaluator=sha(Path(__file__))))
    env.e.f.main(out / 'eval', pt, 512, worker=case, setup=setup)
    batch, = (out / 'eval').glob('*/results.json')
    (out / 'results.json').write_bytes(batch.read_bytes())


if __name__ == '__main__':
    main(Path(sys.argv[1]))
