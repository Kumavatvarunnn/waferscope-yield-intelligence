import pytest

from waferscope.data.synthetic_fab import generate_fab
from waferscope.pipeline import synthetic_workspace


@pytest.fixture(scope="session")
def fab():
    return generate_fab()


@pytest.fixture(scope="session")
def workspace():
    return synthetic_workspace()
