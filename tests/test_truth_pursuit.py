import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from diagnose_truth_pursuit import rank_branch
import diagnose_truth_pursuit as experiment


def test_airborne_grasp_beats_closer_miss_and_ground_contact():
    free = [0, 0, 0, 0]
    catch = [2, 0, 0, 1]
    ground = [2, 1, 0, 1]
    assert rank_branch([catch], .2) > rank_branch([free, catch], 0)
    assert rank_branch([free, catch], .2) > rank_branch([free], 0)
    assert rank_branch([free], 0) > rank_branch([ground, catch], 0)


def test_forecast_steps_do_not_count_as_observed_contacts(monkeypatch):
    class Scene:
        steps = 0

    def step(scene, command, after_substep):
        scene.steps += 1
        after_substep(scene)

    def policy(scene, j):
        forecast = Scene()
        for _ in range(5):
            experiment.st.step_legal(forecast, None, lambda s: experiment.contact_row(s))
        return np.zeros(7)

    monkeypatch.setattr(experiment.st, "step_legal", step)
    monkeypatch.setattr(experiment, "contact_row", lambda s: [0, 0, 0, int(s.steps == 2)])
    caught, actions, rows = experiment.run_observed(Scene(), policy)
    assert caught and len(actions) == 2 and rows[:, 3].tolist() == [0, 1]
