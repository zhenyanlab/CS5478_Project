"""Record the first bilateral contact and one full second of subsequent physics.
Outcome samples are separate from pre-action observations and expert targets.
"""
import numpy as np
from moving_dataset import carry, st
from post_loss import recovery_opening

HOLD_STEPS = 50
SUBSTEPS = 10
DT_MS = 2


def record_outcome(sim, actions, expected, contacts, before=None, on_frame=None, *, settling=None):
    """Advance an independent release snapshot without rewinding a command.

    Frames start at the exact catch substep, even when not on a control tick.
    The original last command finishes, then the normal carry controller holds
    the hand at its current anchor. No retry or filtering if contact is lost.
    """
    if not np.isclose(sim.model.opt.timestep, .002):
        raise ValueError("Expected 2 ms physics steps")
    expected = np.asarray(expected)
    event = len(expected)
    if not event or not expected[-1,3] or expected[:-1,3].any() or expected[:,1].any():
        raise ValueError("Expected first airborne catch at the last recorded contact")
    if len(actions) != (event + SUBSTEPS - 1) // SUBSTEPS:
        raise ValueError("Action count does not match the recorded event")
    rows, poses, widths, controls = [], [], [], []
    fingers = sim.model.jnt_qposadr[sim.ids.finger_jnt]
    end = event + HOLD_STEPS * SUBSTEPS
    def step(b):
        if len(rows) >= end:
            return
        rows.append(contacts(b))
        widths.append(1000*b.data.qpos[fingers].sum())
        k = len(rows) - event
        if k >= 0 and k % SUBSTEPS == 0:
            poses.append(b.data.qpos.copy())
            if on_frame is not None:
                on_frame(b)
    with recovery_opening(10):
        for j, u in enumerate(actions):
            if before is not None:
                before(sim, j)
            st.step_legal(sim, u, after_substep=step)
    if not np.array_equal(rows[:event], expected):
        raise ValueError("Contact replay diverged from the expert trace")
    anchor = sim.data.xpos[sim.ids.hand_body].copy()
    for j in range(HOLD_STEPS):
        if settling is not None and j==len(settling):
            anchor=sim.data.xpos[sim.ids.hand_body].copy()
        cmd=settling[j] if settling is not None and j<len(settling) else carry(sim, anchor)
        controls.append(st.step_legal(sim, cmd, after_substep=step))
    if len(poses) != HOLD_STEPS+1 or len(rows) != end:
        raise RuntimeError("Incomplete post-catch recording")
    return dict(outcome_qpos=np.asarray(poses),
                outcome_ms=DT_MS*(event + SUBSTEPS*np.arange(HOLD_STEPS+1)),
                outcome_contacts=np.asarray(rows[event-1:],dtype=np.int16),
                outcome_actions=np.asarray(controls),
                outcome_action_ms=DT_MS*SUBSTEPS*(len(actions)+np.arange(HOLD_STEPS)),
                trace_width_mm=np.asarray(widths))
