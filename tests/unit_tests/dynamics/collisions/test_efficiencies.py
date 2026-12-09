# pylint: disable=missing-module-docstring,missing-class-docstring,missing-function-docstring
from matplotlib import pyplot
import numpy as np
import pytest

from PySDM import Formulae, Particulator
from PySDM.backends import CPU
from PySDM.dynamics.collisions.breakup_efficiencies import ConstEb
from PySDM.dynamics.collisions.breakup_fragmentations import AlwaysN
from PySDM.dynamics.collisions.coalescence_efficiencies import (
    Berry1967,
    ConstEc,
    LowList1982Ec,
    SpecifiedEff,
    Straub2010Ec,
)
from PySDM.dynamics.collisions.collision_kernels import ConstantK, Geometric
from PySDM.dynamics import Coalescence, Collision
from PySDM.environments import Box
from PySDM.physics import si
from PySDM.products import CoalescenceRatePerGridbox


class TestEfficiencies:
    @staticmethod
    @pytest.mark.parametrize(
        "efficiency",
        [
            Berry1967(),
            ConstEc(Ec=0.5),
            SpecifiedEff(A=0.8, B=0.6),
            Straub2010Ec(),
            LowList1982Ec(),
            ConstEb(Eb=0.3),
        ],
    )
    def test_efficiency_fn_call(efficiency, backend_class=CPU):
        # arrange
        volume = np.asarray([440.0 * si.um**3, 6660.0 * si.um**3])
        particulator = Particulator(
            n_sd=volume.size,
            environment=Box(dv=None, dt=np.nan, backend=backend_class()),
            attributes={"volume": volume, "multiplicity": np.ones_like(volume)},
            dynamics=(
                Coalescence(
                    coalescence_efficiency=efficiency,
                    collision_kernel=Geometric(),
                ),
            ),
        )
        sut = particulator.dynamics["Collision"].compute_coalescence_efficiency

        eff = particulator.PairwiseStorage.from_ndarray(np.asarray([-1.0]))
        is_first_in_pair = particulator.PairIndicator(length=volume.size)
        is_first_in_pair.indicator = particulator.Storage.from_ndarray(
            np.asarray([True, False])
        )

        # act
        sut(eff, is_first_in_pair)
        values = eff.to_ndarray()

        # Assert
        assert np.min(values) >= 0
        assert np.max(values) <= 1

    @staticmethod
    @pytest.mark.parametrize(
        "efficiency",
        (Straub2010Ec(),),
    )
    def test_efficiency_dist(efficiency, backend_class=CPU, plot=False):
        # arrange
        n_per = 20
        n_sd = 2

        drop_size_L_diam = np.linspace(0.01, 0.5, n_per) * si.cm
        drop_size_S_diam = np.linspace(0.01, 0.2, n_per) * si.cm

        particulator = Particulator(
            n_sd=n_sd,
            environment=Box(dv=None, dt=np.nan, backend=backend_class()),
            attributes={
                "volume": np.full(shape=n_sd, fill_value=np.nan),
                "multiplicity": np.ones(n_sd),
            },
            dynamics=(
                Coalescence(
                    coalescence_efficiency=efficiency,
                    collision_kernel=Geometric(),
                ),
            ),
        )
        sut = particulator.dynamics["Collision"].compute_coalescence_efficiency

        eff = particulator.PairwiseStorage.from_ndarray(np.asarray([-1.0]))
        is_first_in_pair = particulator.PairIndicator(length=n_sd)
        is_first_in_pair.indicator = particulator.Storage.from_ndarray(
            np.asarray([True, False])
        )

        radius_to_mass = particulator.formulae.particle_shape_and_density.radius_to_mass

        # act
        res = np.full(shape=(n_per, n_per), fill_value=np.nan)
        for i in range(n_per):
            for j in range(n_per):
                if drop_size_L_diam[i] >= drop_size_S_diam[j]:
                    particulator.attributes["water mass"].data.data[:] = np.asarray(
                        [
                            radius_to_mass(drop_size_S_diam[j] / 2),
                            radius_to_mass(drop_size_L_diam[i] / 2),
                        ]
                    )
                    particulator.attributes.mark_updated("water mass")
                    sut(eff, is_first_in_pair)
                    (res[i, j],) = eff.data

        # plot
        pyplot.colorbar(
            pyplot.contourf(
                *np.meshgrid(drop_size_L_diam, drop_size_S_diam),
                res.T,
                levels=np.linspace(0.0, 1.0, 11),
                cmap="jet",
            )
        )

        if plot:
            pyplot.show()
        else:
            pyplot.clf()

        # assert
        assert np.nanmax(res) <= 1
        assert np.nanmin(res) >= 0

    @staticmethod
    @pytest.mark.parametrize("Ec", (0.0, 0.25, 0.5, 1.0))
    def test_coalescence_efficiency_used_without_breakup(Ec, backend_class=CPU):
        """with breakup disabled, a fraction Ec of colliding pairs should coalesce"""
        # arrange
        n_sd = 2000
        multiplicity = 5000
        particulator = Particulator(
            n_sd=n_sd,
            environment=Box(dv=1 * si.m**3, dt=1 * si.s, backend=backend_class()),
            attributes={
                "volume": np.full(n_sd, 100 * si.um**3),
                "multiplicity": np.full(n_sd, multiplicity),
            },
            dynamics=(
                Coalescence(
                    # probability of collision for each candidate pair just below 1
                    collision_kernel=ConstantK(a=1e-1 * si.cm**3 / si.s),
                    coalescence_efficiency=ConstEc(Ec=Ec),
                ),
            ),
        )

        # act
        particulator.advance(1)

        # assert
        n_pairs = n_sd // 2
        n_coalesced_pairs = (
            n_sd * multiplicity
            - particulator.attributes["multiplicity"].to_ndarray().sum()
        ) / multiplicity
        np.testing.assert_allclose(n_coalesced_pairs / n_pairs, Ec, atol=0.05)

    @staticmethod
    @pytest.mark.parametrize(
        "kernel_efficiency, Ec", ((1.0, 1.0), (0.5, 1.0), (1.0, 0.5), (0.5, 0.5))
    )
    @pytest.mark.parametrize("enable_breakup", (False, True))
    def test_kernel_and_coalescence_efficiencies_combine_multiplicatively(
        kernel_efficiency, Ec, enable_breakup, backend_class=CPU
    ):
        """kernel collection_efficiency acts as the collision efficiency and Ec is
        applied on top of it, with or without breakup (Eb=0 here)"""
        # arrange
        n_sd = 2**16
        radius = np.where(np.arange(n_sd) % 2, 10 * si.um, 400 * si.um)
        kernel = Geometric(collection_efficiency=kernel_efficiency)
        if enable_breakup:
            dynamic = Collision(
                collision_kernel=kernel,
                coalescence_efficiency=ConstEc(Ec=Ec),
                breakup_efficiency=ConstEb(Eb=0),
                fragmentation_function=AlwaysN(n=1),
                adaptive=False,
            )
        else:
            dynamic = Coalescence(
                collision_kernel=kernel,
                coalescence_efficiency=ConstEc(Ec=Ec),
                adaptive=False,
            )

        def coalescence_rate(dyn):
            particulator = Particulator(
                n_sd=n_sd,
                environment=Box(
                    dv=n_sd * 2.5 * si.m**3,
                    dt=1 * si.s,
                    backend=backend_class(formulae=Formulae(seed=44)),
                ),
                dynamics=(dyn,),
                attributes={
                    "volume": 4 / 3 * np.pi * radius**3,
                    "multiplicity": np.full(n_sd, 10**6),
                },
                products=(CoalescenceRatePerGridbox(name="cor"),),
            )
            particulator.environment["rhod"] = 1
            particulator.advance(1)
            return particulator.products["cor"].get()[0]

        # act
        reference = coalescence_rate(
            Coalescence(collision_kernel=Geometric(), adaptive=False)
        )
        actual = coalescence_rate(dynamic)

        # assert
        np.testing.assert_allclose(actual / reference, kernel_efficiency * Ec, rtol=0.1)
