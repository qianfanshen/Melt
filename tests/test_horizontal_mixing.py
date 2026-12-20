"""Conservative XY transport and separate volume diagnostics for the coffee shot."""

import numpy as np
import pytest

from examples.forward.coffee_steam import optical_density
from heat_mpm.moist_air import AirConfig, MoistAir


@pytest.mark.parametrize("diffusion", [-1.0, np.inf, np.nan])
def test_invalid_diffusion(diffusion):
    with pytest.raises(ValueError, match="horizontal_diffusivity"):
        AirConfig(horizontal_diffusivity=diffusion)


def test_extra_diffusion_keeps_water_and_heat_in_the_same_layer():
    # Use a time step large enough to require CFL subcycling.
    air = MoistAir(AirConfig(cells=7, diffusivity=0, gravity=0, horizontal_diffusivity=0.03), 0.07)
    air.water.fill(0)
    air.heat.fill(0)
    air.water[3, 3, 3] = 1e-8
    air.heat[3, 3, 3] = 0.04
    before = air.state.sum(axis=(0, 1))
    air.advance(0.01)
    np.testing.assert_allclose(air.state.sum(axis=(0, 1)), before, rtol=2e-14)
    assert air.water.min() >= 0 and air.heat.min() >= 0
    assert air.water[3, 2, 3] == pytest.approx(air.water[2, 3, 3], abs=1e-20)
    assert 0 < air.water[3, 3, 3] < 1e-8
    assert not air.water[:, :, :3].any() and not air.water[:, :, 4:].any()


def test_spread_is_an_optical_option():
    mist = np.zeros((32,) * 3)
    assert not optical_density(mist, 1 / 32, 0.4).any()
    mist[16, 16, 8:28] = 0.003
    mist[23, 18, 14] = 0.004
    original = mist.copy()
    raw = optical_density(mist, 1 / 32, 0.4, spread=False)
    spread = optical_density(mist, 1 / 32, 0.4, spread_gain=1.0)
    default = optical_density(mist, 1 / 32, 0.4)
    np.testing.assert_array_equal(original, mist)
    np.testing.assert_allclose(spread.sum((0, 1)), raw.sum((0, 1)), rtol=2e-6)
    assert spread.min() >= 0
    assert not default[:, :, :12].any()
    assert not default[:4, :, :20].any()
    assert 0 < default[9, 16, 14] < default[16, 16, 14]
    assert raw[9, 16, 14] == 0
    assert default[9, 16, 14] > spread[9, 16, 14]
