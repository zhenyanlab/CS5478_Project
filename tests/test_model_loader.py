"""Real MJCF load/step regression, including non-ASCII Windows paths."""

import mujoco
import os
import pytest

from envs.simulation.model_loader import load_xml_model


@pytest.mark.parametrize("folder", ["ascii", "中文场景"])
def test_load_scene_with_relative_include(tmp_path, folder):
    directory = tmp_path / folder
    directory.mkdir()
    (directory / "body.xml").write_text(
        '<mujocoinclude><body pos="0 0 1"><freejoint/>'
        '<geom type="sphere" size="0.1"/></body></mujocoinclude>',
        encoding="utf-8",
    )
    scene = directory / "scene.xml"
    scene.write_text(
        '<mujoco><worldbody><include file="body.xml"/></worldbody></mujoco>',
        encoding="utf-8",
    )
    model = load_xml_model(scene)
    data = mujoco.MjData(model)
    z0 = float(data.qpos[2])
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert data.time > 0
    assert data.qpos[2] < z0


def test_missing_scene_fails(tmp_path):
    with pytest.raises(ValueError):
        load_xml_model(tmp_path / "missing.xml")


@pytest.mark.skipif(os.name != "nt", reason="Windows Unicode fallback")
def test_unicode_directory_without_short_names(tmp_path, monkeypatch):
    from envs.simulation import model_loader
    directory = tmp_path / "中文模型"
    nested = directory / "scenes"
    nested.mkdir(parents=True)
    body = directory / "body.xml"
    body.write_text('<mujocoinclude><body pos="0 0 1"><freejoint/>'
                    '<geom type="sphere" size="0.1"/></body></mujocoinclude>', encoding="utf-8")
    scene = nested / "scene.xml"
    scene.write_text('<mujoco><worldbody><include file="../body.xml"/></worldbody></mujoco>', encoding="utf-8")
    monkeypatch.setattr(model_loader, "_short_path", lambda path: path)
    model = load_xml_model(scene)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    assert data.time > 0
    assert body.is_file() and scene.is_file()


def test_virtual_files_keep_mesh_directory_and_implicit_name(tmp_path):
    from envs.simulation.model_loader import _load_virtual_files
    directory = tmp_path / "模型"
    mesh_dir = directory / "meshes"
    mesh_dir.mkdir(parents=True)
    (mesh_dir / "tetra.obj").write_text(
        'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n'
        'f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n', encoding="ascii")
    scene = directory / "scene.xml"
    scene.write_text('<mujoco><compiler meshdir="meshes"/>'
                     '<asset><mesh file="tetra.obj"/></asset>'
                     '<worldbody><geom type="mesh" mesh="tetra"/></worldbody></mujoco>', encoding="utf-8")
    model = _load_virtual_files(scene)
    assert model.nmesh == 1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "tetra") == 0
