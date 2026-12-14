"""The `isolated_registry` fixture, as in Halo's tests/cpu/environments/conftest.py (the image ships no tests)."""
import pytest

from halo.environments.registry import _environment_registry


@pytest.fixture
def isolated_registry():
    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
