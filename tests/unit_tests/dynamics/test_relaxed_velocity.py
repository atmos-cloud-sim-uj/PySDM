"""
Test `PySDM.dynamics.RelaxedVelocity` dynamic
"""

import numpy as np
import pytest

from PySDM import Particulator, Formulae
from PySDM.dynamics import RelaxedVelocity
from PySDM.environments.box import Box
from PySDM.physics import si


@pytest.fixture(
    name="default_attributes",
    params=(
        pytest.param(
            {
                "multiplicity": np.array([1, 2, 3, 4]),
                "volume": np.array(
                    [
                        1 * si.mm**3,
                        0.1 * si.mm**3,
                        1 * si.mm**3,
                        0.05 * si.mm**3,
                    ]
                ),
            },
            id="",
        ),
    ),
)
def default_attributes_fixture(request):
    return request.param


@pytest.fixture(
    name="constant_timescale",
    params=(True, False),
)
def constant_timescale_fixture(request):
    return request.param


def test_small_timescale(default_attributes, constant_timescale, backend_class):
    """
    When the fall velocity is initialized to 0 and relaxation is very quick,
    the velocity should quickly approach the terminal velocity
    """
    default_attributes["relative fall momentum"] = np.zeros_like(
        default_attributes["multiplicity"]
    )

    particulator = Particulator(
        requested_attributes=("relative fall velocity", "terminal velocity"),
        environment=Box(
            dt=1, dv=1, backend=backend_class(Formulae(terminal_velocity="RogersYau"))
        ),
        attributes=default_attributes,
        products=(),
        dynamics=(RelaxedVelocity(c=1e-12, constant=constant_timescale),),
        n_sd=len(default_attributes["multiplicity"]),
    )

    particulator.advance(1)

    assert np.allclose(
        particulator.attributes["relative fall velocity"].to_ndarray(),
        particulator.attributes["terminal velocity"].to_ndarray(),
    )


def test_large_timescale(default_attributes, constant_timescale, backend_class):
    """
    When the fall velocity is initialized to 0 and relaxation is very slow,
    the velocity should remain 0
    """
    default_attributes["relative fall momentum"] = np.zeros_like(
        default_attributes["multiplicity"]
    )

    particulator = Particulator(
        attributes=default_attributes,
        products=(),
        n_sd=len(default_attributes["multiplicity"]),
        environment=Box(
            dt=1, dv=1, backend=backend_class(Formulae(terminal_velocity="RogersYau"))
        ),
        dynamics=(RelaxedVelocity(c=1e15, constant=constant_timescale),),
        requested_attributes=("relative fall velocity", "terminal velocity"),
    )

    particulator.advance(100)

    assert np.allclose(
        particulator.attributes["relative fall velocity"].to_ndarray(),
        np.zeros_like(default_attributes["multiplicity"]),
    )


def test_behavior(default_attributes, constant_timescale, backend_class):
    """
    The fall velocity should approach the terminal velocity exponentially
    """
    default_attributes["relative fall momentum"] = np.zeros_like(
        default_attributes["multiplicity"]
    )

    particulator = Particulator(
        attributes=default_attributes,
        products=(),
        n_sd=len(default_attributes["multiplicity"]),
        environment=Box(
            dt=1, dv=1, backend=backend_class(Formulae(terminal_velocity="RogersYau"))
        ),
        dynamics=(RelaxedVelocity(c=100, constant=constant_timescale),),
        requested_attributes=("relative fall velocity", "terminal velocity"),
    )

    particulator.advance(1)
    delta_v1 = (
        particulator.attributes["terminal velocity"].to_ndarray()
        - particulator.attributes["relative fall velocity"].to_ndarray()
    )

    particulator.advance(1)
    delta_v2 = (
        particulator.attributes["terminal velocity"].to_ndarray()
        - particulator.attributes["relative fall velocity"].to_ndarray()
    )

    particulator.advance(1)
    delta_v3 = (
        particulator.attributes["terminal velocity"].to_ndarray()
        - particulator.attributes["relative fall velocity"].to_ndarray()
    )

    # for an exponential decay, the ratio should be roughly constant using constant timesteps
    assert (np.abs(delta_v1 / delta_v2 - delta_v2 / delta_v3) < 0.01).all()


@pytest.mark.parametrize("c", [0.1, 10])
def test_timescale(default_attributes, c, constant_timescale, backend_instance):
    """
    The non-constant timescale should be proportional to the sqrt of the radius. The
    proportionality constant should be the parameter for the dynamic.

    The constant timescale should be constant.
    """
    dyn = RelaxedVelocity(c=c, constant=constant_timescale)

    default_attributes["relative fall momentum"] = np.zeros_like(
        default_attributes["multiplicity"]
    )

    particulator = Particulator(
        attributes=default_attributes,
        products=(),
        n_sd=len(default_attributes["multiplicity"]),
        environment=Box(dt=1, dv=1, backend=backend_instance),
        dynamics=(dyn,),
    )
    sqrt_radius_attr = particulator.get_attribute("square root of radius")

    tau_storage = particulator.Storage.empty(
        default_attributes["multiplicity"].shape, dtype=float
    )
    dyn.calculate_tau(tau_storage, sqrt_radius_attr.get())

    # expected_c should be whatever c was set to in the dynamic
    if not constant_timescale:
        expected_c = tau_storage.to_ndarray() / sqrt_radius_attr.get().to_ndarray()
    else:
        expected_c = tau_storage.to_ndarray()

    assert np.allclose(expected_c, c)
