"""Load MJCF through an ASCII short path when Windows MuJoCo needs it."""

from __future__ import annotations

import os
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco


def _short_path(path: str) -> str:
    import ctypes
    from ctypes import wintypes

    get_short_path = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    get_short_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_short_path.restype = wintypes.DWORD
    size = get_short_path(path, None, 0)
    if size:
        buffer = ctypes.create_unicode_buffer(size)
        written = get_short_path(path, buffer, size)
        if 0 < written < size and buffer.value.isascii():
            path = buffer.value
    return path


def load_xml_model(path: str | Path) -> mujoco.MjModel:
    path = Path(path).absolute()
    if os.name != "nt" or str(path).isascii() or not path.exists():
        return mujoco.MjModel.from_xml_path(str(path))
    short = _short_path(str(path))
    if short.isascii():
        return mujoco.MjModel.from_xml_path(short)

    return _load_virtual_files(path)


def _load_virtual_files(path: Path) -> mujoco.MjModel:
    """Read MJCF dependencies with Python's Unicode-aware file APIs.

    Give MuJoCo ASCII virtual filenames; no junctions, cwd changes, or copies
    into protected Windows directories are needed.
    """
    documents = {}
    assets = {}

    def name(p):
        return hashlib.sha256(str(p).encode("utf-8")).hexdigest() + p.suffix

    def visit(p):
        p = p.resolve()
        if p in documents:
            return
        tree = ET.parse(p)
        documents[p] = tree
        for include in tree.iter("include"):
            visit(p.parent / include.attrib["file"])

    path = path.resolve()
    visit(path)
    compiler = {}
    for tree in documents.values():
        for element in tree.iter("compiler"):
            compiler.update(element.attrib)

    for source, tree in documents.items():
        for element in tree.iter():
            if element.tag == "compiler":
                for key in ("assetdir", "meshdir", "texturedir"):
                    element.attrib.pop(key, None)
            reference = element.get("file")
            if reference is None:
                continue
            if element.tag == "include":
                dependency = (source.parent / reference).resolve()
            else:
                if element.tag in ("mesh", "texture", "hfield", "skin", "model") and element.get("name") is None:
                    element.set("name", Path(reference).stem)
                directory = compiler.get("texturedir" if element.tag == "texture" else "meshdir",
                                         compiler.get("assetdir", ""))
                dependency = (path.parent / directory / reference).resolve()
                assets[name(dependency)] = dependency.read_bytes()
            element.set("file", name(dependency))
    for source, tree in documents.items():
        if source != path:
            assets[name(source)] = ET.tostring(tree.getroot(), encoding="utf-8")
    return mujoco.MjModel.from_xml_string(ET.tostring(documents[path].getroot(), encoding="unicode"), assets=assets)
