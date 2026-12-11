# pylint: disable=missing-module-docstring,missing-class-docstring,missing-function-docstring
import inspect
import sys
from collections import namedtuple

import numpy as np
import pytest

from PySDM import Particulator, products
from PySDM.backends import CPU
from PySDM.environments import Box
from PySDM.products import (
    ActivatedEffectiveRadius,
    ActivatedMeanRadius,
    ActivatedParticleConcentration,
    ActivatedParticleSpecificConcentration,
    AqueousMassSpectrum,
    AqueousMoleFraction,
    AreaStandardDeviation,
    DynamicWallTime,
    FlowVelocityComponent,
    FreezableSpecificConcentration,
    FrozenParticleConcentration,
    FrozenParticleSpecificConcentration,
    GaseousMoleFraction,
    MeanVolumeRadius,
    NumberSizeSpectrum,
    ParcelLiquidWaterPath,
    ParticleSizeSpectrumPerMassOfDryAir,
    ParticleSizeSpectrumPerVolume,
    ParticleVolumeVersusRadiusLogarithmSpectrum,
    RadiusBinnedNumberAveragedTerminalVelocity,
    RadiusStandardDeviation,
    TotalDryMassMixingRatio,
    VolumeStandardDeviation,
)
from PySDM.products.impl import Product, RateProduct, register_product

_ARGUMENTS = {
    AqueousMassSpectrum: {"key": "S_VI", "dry_radius_bins_edges": (0, np.inf)},
    AqueousMoleFraction: {"key": "S_VI"},
    TotalDryMassMixingRatio: {"density": 1},
    ParticleSizeSpectrumPerMassOfDryAir: {"radius_bins_edges": (0, np.inf)},
    GaseousMoleFraction: {"key": "O3"},
    FreezableSpecificConcentration: {"temperature_bins_edges": (0, 300)},
    DynamicWallTime: {"dynamic": "Condensation"},
    ParticleSizeSpectrumPerVolume: {"radius_bins_edges": (0, np.inf)},
    ParticleVolumeVersusRadiusLogarithmSpectrum: {"radius_bins_edges": (0, np.inf)},
    RadiusBinnedNumberAveragedTerminalVelocity: {"radius_bin_edges": (0, np.inf)},
    FlowVelocityComponent: {"component": 0},
    FrozenParticleConcentration: {"count_unactivated": True, "count_activated": True},
    FrozenParticleSpecificConcentration: {
        "count_unactivated": True,
        "count_activated": True,
    },
    NumberSizeSpectrum: {"radius_bins_edges": (0, np.inf)},
    ActivatedMeanRadius: {"count_activated": True, "count_unactivated": False},
    ActivatedParticleConcentration: {
        "count_activated": True,
        "count_unactivated": False,
    },
    ActivatedParticleSpecificConcentration: {
        "count_activated": True,
        "count_unactivated": False,
    },
    MeanVolumeRadius: {"count_activated": True, "count_unactivated": False},
    RadiusStandardDeviation: {"count_activated": True, "count_unactivated": False},
    AreaStandardDeviation: {"count_activated": True, "count_unactivated": False},
    VolumeStandardDeviation: {"count_activated": True, "count_unactivated": False},
    ActivatedEffectiveRadius: {"count_activated": True, "count_unactivated": False},
    ParcelLiquidWaterPath: {"count_activated": True, "count_unactivated": False},
}


@pytest.fixture(
    params=(
        pytest.param(p[1], id=p[0])
        for p in inspect.getmembers(sys.modules[products.__name__], inspect.isclass)
    ),
    name="product",
)
def product_fixture(request):
    return request.param


class TestProducts:
    @staticmethod
    def test_instantiate_all(product):
        product(**(_ARGUMENTS[product] if product in _ARGUMENTS else {}))

    @staticmethod
    def test_unit_conversion():
        # arrange
        class SUT(Product):
            def __init__(self, unit="m"):
                super().__init__(unit=unit)

            def _impl(self, **kwargs):
                return 1

        sut = SUT(unit="mm")

        # act
        value = sut.get()

        # assert
        assert value == 1e3

    @staticmethod
    def test_rate_product(backend_instance_with_jax):
        # arrange
        n_steps = 10
        dt = 44
        dv = 123
        rhod = 1.11
        count = 666
        size = 1

        class SUT(RateProduct):
            def __init__(self, unit="s^-1"):
                super().__init__(unit=unit, name=None, counter="", dynamic=None)

        backend = backend_instance_with_jax
        sut = SUT()
        sut.buffer = np.empty(size)
        sut.particulator = namedtuple("_", ("dt", "mesh", "environment"))(
            dt=dt,
            mesh=namedtuple("Mesh", ("dv",))(dv=dv),
            environment={"rhod": backend.Storage.from_ndarray(np.asarray([rhod]))},
        )

        def set_and_notify():
            sut.counter = backend.Storage.from_ndarray(np.full(size, count))
            for _ in range(n_steps):
                sut.notify()

        # act
        set_and_notify()
        value1 = sut.get()
        set_and_notify()
        value2 = sut.get()

        # assert
        np.testing.assert_allclose(value1, count / n_steps / dt / dv / rhod)
        np.testing.assert_allclose(value2, count / n_steps / dt / dv / rhod)

    @staticmethod
    def test_rate_product_repeated_get_preserves_value_until_notify(
        backend_instance_with_jax,
    ):
        # arrange
        n_steps = 4
        dt = 10
        dv = 5
        rhod = 1.2
        count = 120
        size = 1

        class SUT(RateProduct):
            def __init__(self, unit="s^-1"):
                super().__init__(unit=unit, name=None, counter="", dynamic=None)

        backend = backend_instance_with_jax
        sut = SUT()
        sut.buffer = np.empty(size)
        sut.particulator = namedtuple("_", ("dt", "mesh", "environment"))(
            dt=dt,
            mesh=namedtuple("Mesh", ("dv",))(dv=dv),
            environment={"rhod": backend.Storage.from_ndarray(np.asarray([rhod]))},
        )
        sut.counter = backend.Storage.from_ndarray(np.full(size, count))
        for _ in range(n_steps):
            sut.notify()

        # act: multiple exporters calling get() at the same output step
        first_export = sut.get()
        second_export = sut.get()

        # subsequent step should reset accumulated count and average only new steps
        sut.counter = backend.Storage.from_ndarray(np.full(size, count * 2))
        sut.notify()
        next_step_export = sut.get()

        # assert
        expected = count / n_steps / dt / dv / rhod
        assert not np.shares_memory(first_export, second_export)
        assert not np.shares_memory(first_export, next_step_export)
        assert not np.shares_memory(second_export, next_step_export)
        assert not np.shares_memory(first_export, sut.counter_value)
        assert not np.shares_memory(first_export, sut.buffer)
        assert not np.shares_memory(second_export, sut.counter_value)
        assert not np.shares_memory(second_export, sut.buffer)
        np.testing.assert_allclose(first_export, expected)
        np.testing.assert_allclose(second_export, expected)
        np.testing.assert_allclose(next_step_export, (count * 2) / 1 / dt / dv / rhod)

    @staticmethod
    def test_register_can_be_called_twice_on_r_eff():
        # arrange
        sut = products.EffectiveRadius()
        env = Box(dt=0, dv=0, backend=CPU())
        particulator = Particulator(
            n_sd=1,
            environment=env,
            attributes={"multiplicity": np.ones(1), "water mass": np.full(1, np.nan)},
        )
        sut.register(particulator)

        # act
        sut.register(particulator)

    @staticmethod
    def test_register_product_make_product_instances_reusable():
        # arrange
        name = "prod"

        @register_product()
        class Prod(Product):
            def __init__(self, unit="m"):
                super().__init__(unit=unit, name=name)

            def _impl(self, **_):
                pass

        product = Prod()
        kwargs = {
            "n_sd": 0,
            "environment": Box(dt=0, dv=0, backend=CPU()),
            "attributes": {
                "multiplicity": np.ones(1),
                "water mass": np.full(1, np.nan),
            },
        }
        particulators = (
            Particulator(**kwargs),
            Particulator(**kwargs),
        )

        # act
        for particulator in particulators:
            particulator._register_product(product=product, buffer=None)

        # assert
        assert product.particulator is None
        for particulator in particulators:
            assert particulator.products[name] is not product
