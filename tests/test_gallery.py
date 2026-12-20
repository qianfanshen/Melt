"""The forward and wet gallery entry points must use identical inputs."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from examples.forward.run import ROOT, scene
from examples.wet_gallery import scene as wet_scene
from heat_mpm.gallery import moist_air_scene
from heat_mpm.moist_air import AirConfig


@pytest.mark.parametrize("name", ["butter", "coffee"])
def test_forward_presets(name):
    original = scene(name, legacy=True)
    baseline = deepcopy(original)
    cfg = moist_air_scene(name, original)
    cfg["moist_air"] = asdict(AirConfig(**cfg["moist_air"]))
    assert cfg == scene(name) == wet_scene(name, ROOT, gallery=True)
    assert original == baseline
    assert not ({"gas", "evaporation", "infiltration"} & cfg.keys())
    air = cfg["moist_air"]
    assert air["backend"] == "auto" and air["interface"] == "exterior"
    assert air["evaporation"] and air["cells"] == 32
    if name == "butter":
        assert air.get("horizontal_diffusivity", 0) == 0
        assert air["relative_humidity"] == 0.65
        assert cfg["boundary_conditions"]["sdf_collider"]["temperature"] == 372
    else:
        assert air["horizontal_diffusivity"] == 0.0006
        assert air["mass_transfer"] == 0.0125 and air["relative_humidity"] == 0.5
    air["evaporation"] = False
    assert cfg == scene(name, evaporation=False)
    with pytest.raises(ValueError, match="baseline"):
        moist_air_scene(name, cfg)


@pytest.mark.parametrize("name", ["coffee", "butter"])
def test_overrides_are_local(name):
    cfg = scene(name, evaporation=False, backend="cpu")
    assert cfg == wet_scene(name, ROOT, gallery=True, evaporation=False, backend="cpu")
    assert cfg["moist_air"]["backend"] == "cpu"
    assert not cfg["moist_air"]["evaporation"]
    assert scene(name)["moist_air"]["evaporation"]
    with pytest.raises(ValueError, match="Air options"):
        scene(name, legacy=True, backend="cuda")
