"""The Metal modules must switch themselves off when torch cannot build them.

`torch.mps.compile_shader` does not exist in older torch, and `setup.cfg`
allows torch >= 1.6. Every `_metal_*` module is checked, so a module added
later is covered without editing this file.
"""
import importlib
import pkgutil

import pytest
import torch

import nitorch.core
import nitorch.spatial


def _metal_modules():
    names = []
    for package in (nitorch.core, nitorch.spatial):
        for info in pkgutil.iter_modules(package.__path__):
            if info.name.startswith('_metal_'):
                names.append(f'{package.__name__}.{info.name}')
    return sorted(names)


@pytest.mark.parametrize('name', _metal_modules())
def test_module_is_disabled_without_compile_shader(name, monkeypatch):
    module = importlib.import_module(name)
    monkeypatch.delattr(torch.mps, 'compile_shader', raising=False)
    try:
        importlib.reload(module)
        assert module.ENABLED is False
    finally:
        monkeypatch.undo()
        importlib.reload(module)
