"""Shared test helpers."""

import os

import pytest

# Enable the ``pytester`` fixture so we can run the judge_check pytest plugin
# inside an isolated sub-instance of pytest.
pytest_plugins = ["pytester"]

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


@pytest.fixture
def fixtures_dir():
    return FIXTURES


def fixture_path(name):
    return os.path.join(FIXTURES, name)
