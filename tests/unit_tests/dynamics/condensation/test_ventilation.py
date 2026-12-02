"""exemplifies and does basic tests of ventilation logic in condensation/evaporation"""

import pytest
import numpy as np

from PySDM import Formulae, Particulator
from PySDM.environments import Parcel
from PySDM.formulae import _choices
from PySDM.physics import drop_growth, ventilation, terminal_velocity, si
from PySDM.dynamics import Condensation, AmbientThermodynamics
from PySDM.products import AmbientRelativeHumidity
from PySDM.backends.impl_numba.test_helpers import scipy_ode_condensation_solver

INITIAL_DROPLET_MASS = 1 * si.ug
DRY_VOLUME = 1 * si.nm**3


def _make_particulator(backend):
    return Particulator(
        attributes={
            "multiplicity": np.ones(1),
            "signed water mass": np.asarray([INITIAL_DROPLET_MASS]),
            "dry volume": np.asarray([DRY_VOLUME]),
            "kappa times dry volume": 0.5 * np.asarray([DRY_VOLUME]),
        },
        products=(AmbientRelativeHumidity(name="RH"),),
        n_sd=1,
        environment=Parcel(
            dt=1 * si.s,
            mass_of_dry_air=1 * si.mg,
            p0=1000 * si.hPa,
            initial_water_vapour_mixing_ratio=6.66 * si.g / si.kg,
            T0=285 * si.K,
            w=1 * si.m / si.s,
            backend=backend,
        ),
        dynamics=(
            AmbientThermodynamics(),
            Condensation(),
        ),
    )


@pytest.mark.parametrize(
    "var_ventilation",
    [v for v in _choices(ventilation) if v != ventilation.Neglect.__name__],
)
@pytest.mark.parametrize("var_drop_growth", list(_choices(drop_growth)))
@pytest.mark.parametrize(
    "var_terminal_velocity", [v for v in _choices(terminal_velocity) if v != "Null"]
)
@pytest.mark.parametrize("scipy_solver", (True, False))
def test_ventilation(
    backend_class,
    var_ventilation,
    var_drop_growth,
    var_terminal_velocity,
    scipy_solver,
):
    """tests checking effects of ventilation in a simplistic
    single-[super]droplet adiabatic parcel simulation set up to
    trigger evaporation of a large droplet in subsaturated air"""

    # arrange
    particulators = {
        key: _make_particulator(
            backend_class(
                formulae=Formulae(
                    ventilation=key,
                    drop_growth=var_drop_growth,
                    terminal_velocity=var_terminal_velocity,
                )
            )
        )
        for key in [var_ventilation, ventilation.Neglect.__name__]
    }

    if scipy_solver:
        if backend_class.__name__ != "Numba":
            pytest.skip("SciPy solver works only for Numba backend")
        for particulator in particulators.values():
            scipy_ode_condensation_solver.patch_particulator(particulator)

    # act
    for particulator in particulators.values():
        particulator.advance(n_steps=1)
        assert 0.75 < particulator.products["RH"].get()[0] < 0.8

    # assert
    mass_ratios = {
        key: particulator.attributes["signed water mass"].to_ndarray()
        / INITIAL_DROPLET_MASS
        for key, particulator in particulators.items()
    }
    min_value = 0.91 if var_ventilation == "PowerSeries" else 0.93
    assert min_value < mass_ratios[var_ventilation] < mass_ratios["Neglect"] < 1
