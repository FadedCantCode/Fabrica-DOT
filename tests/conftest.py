"""Shared test fixtures.

`api/index.py` is the whole app in one file (it is deployed to Vercel as a single
serverless function). We load it by path so the tests do not depend on `api` being an
importable package, and so importing it has no network side effects — Redis is only
touched inside functions, never at module load.
"""
import importlib.util
import os

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_INDEX = os.path.join(_HERE, os.pardir, "api", "index.py")


@pytest.fixture(scope="session")
def dot():
    spec = importlib.util.spec_from_file_location("dot_index", _INDEX)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
