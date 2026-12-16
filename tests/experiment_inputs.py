"""Optional local inputs for the post-V119 experiment suite."""
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "heavy61_delivery"


def requires_archive(folder):
    # A partial archive must fail its integrity checks, not skip individual files.
    return pytest.mark.skipif(
        not (DATA / folder).is_dir(),
        reason=f"Requires the local experiment archive results/heavy61_delivery/{folder}",
    )


requires_panda = pytest.mark.skipif(
    not (ROOT / "mujoco_menagerie/franka_emika_panda/panda.xml").is_file(),
    reason="Requires the external MuJoCo Menagerie Panda model",
)
