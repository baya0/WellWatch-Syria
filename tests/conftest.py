from pathlib import Path

import pytest

from wellwatch import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "hasakeh.yaml")


@pytest.fixture(scope="session")
def offline_ee():
    """Earth Engine with the algorithm list bundled in the client, and no network.

    Graphs can be built and serialised, which catches wrong method and argument
    names, but nothing can be computed. The EE client tests itself the same way.
    """
    ee = pytest.importorskip("ee")
    from ee import apitestcase

    ee.Reset()
    ee.data._install_cloud_api_resource = lambda: None
    ee.data.getAlgorithms = apitestcase.GetAlgorithms
    ee.data.computeValue = lambda _: {"value": "fake"}
    ee.deprecation._FetchDataCatalogStac = lambda: {}
    ee.Initialize(None, "", project="wellwatch-tests")
    yield ee
    ee.Reset()
