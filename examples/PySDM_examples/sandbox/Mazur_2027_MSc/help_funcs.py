import numpy as np
import matplotlib.pyplot as plt
from PySDM import products, Particulator, Formulae
from PySDM_examples.featured.Arabas_et_al_2025.run_simulation import update_thermo
from PySDM.backends import Numba
from PySDM_examples.sandbox.Abade_and_Albuquerque_2024.sampling import sampling_new
from PySDM.physics import si
from PySDM_examples.featured.Arabas_et_al_2025.commons import FREEZING_CONSTANTS
from PySDM.environments import Box
from PySDM.dynamics import Freezing
from PySDM.initialisation.spectra import Lognormal


def run_simulation(particulator, T0, T_end, cooling_rate):
    dt = particulator.dt
    n_steps = int(np.ceil((T0 - T_end) / (cooling_rate * dt)))

    temperatures = [particulator.products["T"].get()[0]]
    frozen_fractions = [0.0]

    event_temperatures = np.full(particulator.n_sd, np.nan)

    signed_mass = particulator.attributes["signed water mass"].to_ndarray()
    frozen_before = signed_mass < 0

    for step in range(n_steps):
        T_now = T0 - (step + 1) * dt * cooling_rate
        update_thermo(particulator.environment, T=T_now)
        particulator.advance(1)

        signed_mass = particulator.attributes["signed water mass"].to_ndarray()
        frozen_now = signed_mass < 0

        just_frozen = frozen_now & ~frozen_before
        event_temperatures[just_frozen] = T_now
        frozen_before = frozen_now.copy()

        T = particulator.products["T"].get()[0]
        qi = particulator.products["ice water content"].get()[0]
        q_total = particulator.products["total water content"].get()[0]

        temperatures.append(T)
        frozen_fractions.append(qi / q_total if q_total > 0 else 0.0)

    return np.asarray(temperatures), np.asarray(frozen_fractions), event_temperatures


def make_particulator_case(
    *,
    singular,
    seed,
    T0,
    n_sd=1000,
    freezing_inp_frac=0.5,
    freezing_inp_dry_radius=10.0 * si.um,
    inp_surface_sigma=2.5,
    dt=1.0 * si.s,
    dv=1.0 * si.m**3,
    number_concentration=100 / si.l,
    collision=None,
):
    formulae_case = Formulae(
        seed=seed,
        constants={
            **FREEZING_CONSTANTS["dust"],
        },
        freezing_temperature_spectrum="Niemand_et_al_2012",
        heterogeneous_ice_nucleation_rate="ABIFM",
        particle_shape_and_density="MixedPhaseSpheres",
    )
    backend_case = Numba(formulae=formulae_case)

    attributes = {}
    A_sd = sampling_new(
        n_sd=n_sd,
        freezing_inp_frac=freezing_inp_frac,
        rng=np.random.default_rng(seed),
        singular=singular,
        freezing_inp_dry_radius=freezing_inp_dry_radius,
        attributes=attributes,
        formulae=formulae_case,
        inp_surface_sigma=inp_surface_sigma,
    )

    rho_air = 1000 * si.hPa / formulae_case.constants.Rd / (300 * si.K)
    if singular:
        attributes["immersed surface area"] = np.nan_to_num(
            A_sd.copy(),
            nan=0.0,
        )
    attributes["multiplicity"] = np.full(
        n_sd,
        number_concentration * dv / n_sd * rho_air / formulae_case.constants.rho_STP,
    )
    attributes["signed water mass"] = np.full(
        n_sd,
        1.0 * si.ug,
    )

    environment = Box(dt=dt, dv=dv, backend=backend_case)
    environment["T"] = T0
    update_thermo(environment, T=T0)
    environment["RH"] = 1.2
    environment["rhod"] = rho_air
    dynamics = (
        Freezing(immersion_freezing="singular" if singular else "time-dependent"),
    )

    if collision is not None:
        dynamics += (collision,)

    output_products = (
        products.Time(name="time"),
        products.AmbientTemperature(name="T"),
        products.IceWaterContent(name="ice water content"),
        products.CloudWaterContent(name="total water content"),
    )

    return Particulator(
        n_sd=n_sd,
        attributes=attributes,
        environment=environment,
        dynamics=dynamics,
        products=output_products,
        requested_attributes=(
            "radius",
            "multiplicity",
            *(() if singular else ("temperature of last freezing",)),
        ),
    )


def rmse_between_curves(T_sing, f_sing, T_td, f_td, Tmin=238, Tmax=264):
    T_grid = np.linspace(Tmin, Tmax, 300)

    f_sing_grid = np.interp(
        T_grid,
        (T_sing / si.K)[::-1],
        f_sing[::-1],
    )
    f_td_grid = np.interp(
        T_grid,
        (T_td / si.K)[::-1],
        f_td[::-1],
    )

    return np.sqrt(np.mean((f_sing_grid - f_td_grid) ** 2))


def draw_background(fig, ax, area, temperature, joint_pdf):
    plot = ax.pcolormesh(
        area / si.um**2,
        temperature / si.K,
        joint_pdf * si.um**2 * si.K,
        shading="auto",
        cmap="viridis",
    )
    ax.set(
        xscale="log",
        xlabel="Immersed INP surface area [µm²]",
        ylabel="Freezing temperature [K]",
        title="Joint surface-area and freezing-temperature distribution",
    )
    fig.colorbar(plot, ax=ax, label="Joint probability density [µm⁻² K⁻¹]")


def draw_freezing_distribution(
    fig,
    area,
    temperature,
    joint_pdf,
    subplot_spec=None,
):
    area_um2 = np.asarray(area) / si.um**2
    temperature_K = np.asarray(temperature) / si.K
    pdf = np.asarray(joint_pdf) * si.um**2 * si.K

    if pdf.shape != (len(temperature_K), len(area_um2)):
        raise ValueError("joint_pdf musi mieć kształt " "(len(temperature), len(area))")

    # Teoretyczne rozkłady brzegowe.
    pdf_area = np.trapezoid(
        pdf,
        x=temperature_K,
        axis=0,
    )
    pdf_temperature = np.trapezoid(
        pdf,
        x=area_um2,
        axis=1,
    )

    grid_kwargs = {
        "height_ratios": (1, 4),
        "width_ratios": (4, 1.2, 0.15),
        "hspace": 0.04,
        "wspace": 0.06,
    }

    if subplot_spec is None:
        grid = fig.add_gridspec(2, 3, **grid_kwargs)
    else:
        grid = subplot_spec.subgridspec(2, 3, **grid_kwargs)

    ax_main = fig.add_subplot(grid[1, 0])
    ax_area = fig.add_subplot(
        grid[0, 0],
        sharex=ax_main,
    )
    ax_temperature = fig.add_subplot(
        grid[1, 1],
        sharey=ax_main,
    )
    ax_colorbar = fig.add_subplot(grid[1, 2])

    mesh = ax_main.pcolormesh(
        area_um2,
        temperature_K,
        pdf,
        shading="auto",
        cmap="viridis",
    )
    ax_main.set(
        xscale="log",
        xlabel="Immersed INP surface area [µm²]",
        ylabel="Freezing temperature [K]",
    )

    ax_area.plot(
        area_um2,
        pdf_area,
        color="tab:blue",
        label="Theoretical",
    )
    ax_area.set_ylabel("Density [µm⁻²]")
    ax_area.tick_params(labelbottom=False)

    ax_temperature.plot(
        pdf_temperature,
        temperature_K,
        color="tab:orange",
        label="Theoretical",
    )
    ax_temperature.set_xlabel("Density [K⁻¹]")
    ax_temperature.tick_params(labelleft=False)

    fig.colorbar(
        mesh,
        cax=ax_colorbar,
        label="Joint density [µm⁻² K⁻¹]",
    )

    return ax_main, ax_area, ax_temperature


def make_freezing_frame(
    particulator,
    area,
    temperature,
    T0,
    cooling_rate,
    singular,
    *,
    freezing_inp_dry_radius=10 * si.um,
    inp_surface_sigma=2.5,
):
    # Teoretyczny rozkład obliczamy tylko raz.
    A, T = np.meshgrid(area, temperature)

    freezing_pdf = particulator.formulae.freezing_temperature_spectrum.pdf(
        T=T,
        A_insol=A,
    )

    surface_median = particulator.formulae.trivia.sphere_surface(
        diameter=2 * freezing_inp_dry_radius
    )
    surface_spectrum = Lognormal(
        norm_factor=1,
        m_mode=surface_median,
        s_geom=inp_surface_sigma,
    )

    joint_pdf = freezing_pdf * surface_spectrum.pdf(A)

    T_homogeneous = 235 * si.K
    dt = particulator.dt
    current_step = 0
    T_now = T0

    signed_mass = particulator.attributes["signed water mass"].to_ndarray()

    A_sd = particulator.attributes["immersed surface area"].to_ndarray()

    if singular:
        T_freeze_sd = particulator.attributes["freezing temperature"].to_ndarray()
        last_freezing_temperature = None
        valid = (A_sd > 0) & (T_freeze_sd > T_homogeneous)
    else:
        T_freeze_sd = None
        last_freezing_temperature = particulator.attributes[
            "temperature of last freezing"
        ].to_ndarray()
        valid = A_sd > 0

    frozen = (signed_mass < 0) & valid
    unfrozen = (signed_mass >= 0) & valid
    frozen_before = frozen.copy()

    history = []
    event_temperatures = []
    event_multiplicities = []
    initial_multiplicity = particulator.attributes["multiplicity"].to_ndarray()

    total_inp_multiplicity = initial_multiplicity[valid].sum()

    def save_state():
        history.append(
            {
                "step": current_step,
                "temperature": T_now,
                "frozen": frozen.copy(),
                "last_freezing_temperature": (
                    None if singular else last_freezing_temperature.copy()
                ),
                "freezing_temperature": (T_freeze_sd.copy() if singular else None),
                "immersed_surface_area": A_sd.copy(),
                "multiplicity": (
                    particulator.attributes["multiplicity"].to_ndarray().copy()
                ),
            }
        )

    save_state()

    def plot_func(i, subplot_spec=None, panel_title=None):
        nonlocal current_step, T_now
        nonlocal signed_mass, A_sd, T_freeze_sd
        nonlocal last_freezing_temperature
        nonlocal valid, frozen, unfrozen, frozen_before

        while current_step < i:
            T_now = T0 - (current_step + 1) * dt * cooling_rate
            update_thermo(
                particulator.environment,
                T=T_now,
            )
            particulator.advance(1)

            signed_mass = particulator.attributes["signed water mass"].to_ndarray()

            A_sd = particulator.attributes["immersed surface area"].to_ndarray()

            if singular:
                T_freeze_sd = particulator.attributes[
                    "freezing temperature"
                ].to_ndarray()
                valid = (A_sd > 0) & (T_freeze_sd > T_homogeneous)
            else:
                last_freezing_temperature = particulator.attributes[
                    "temperature of last freezing"
                ].to_ndarray()
                valid = A_sd > 0

            frozen = (signed_mass < 0) & valid
            unfrozen = (signed_mass >= 0) & valid
            just_frozen = frozen & ~frozen_before

            if np.any(just_frozen):
                if singular:
                    temperatures_of_events = np.full(
                        just_frozen.sum(),
                        T_now / si.K,
                    )
                else:
                    temperatures_of_events = (
                        last_freezing_temperature[just_frozen] / si.K
                    )

                multiplicity_at_event = particulator.attributes[
                    "multiplicity"
                ].to_ndarray()

                event_temperatures.extend(temperatures_of_events)
                event_multiplicities.extend(multiplicity_at_event[just_frozen])

            frozen_before = frozen.copy()
            current_step += 1
            save_state()

        if singular:
            y_unfrozen = T_freeze_sd[unfrozen] / si.K
            y_frozen = T_freeze_sd[frozen] / si.K
            default_title = "Singular freezing"
        else:
            y_unfrozen = np.full(
                unfrozen.sum(),
                T_now / si.K,
            )
            y_frozen = last_freezing_temperature[frozen] / si.K
            default_title = "Time-dependent freezing"

        if subplot_spec is None:
            fig = plt.figure(figsize=(11, 7))
        else:
            fig = subplot_spec.get_gridspec().figure

        ax, ax_area, ax_temperature = draw_freezing_distribution(
            fig,
            area,
            temperature,
            joint_pdf,
            subplot_spec=subplot_spec,
        )
        ax.scatter(
            A_sd[unfrozen] / si.um**2,
            y_unfrozen,
            color="mediumseagreen",
            s=14,
            alpha=0.7,
            label="Liquid super-droplets",
        )
        ax.scatter(
            A_sd[frozen] / si.um**2,
            y_frozen,
            color="crimson",
            s=14,
            alpha=0.85,
            label="Frozen super-droplets",
        )
        ax.axhline(
            T_now / si.K,
            color="white",
            linestyle="--",
            linewidth=1.2,
        )
        ax.legend(loc="upper left")
        multiplicity_now = particulator.attributes["multiplicity"].to_ndarray()

        has_inp = (
            (A_sd > 0) & (multiplicity_now > 0) & (A_sd >= area[0]) & (A_sd <= area[-1])
        )

        if np.any(has_inp):
            ax_area.hist(
                A_sd[has_inp] / si.um**2,
                bins=np.geomspace(
                    area[0] / si.um**2,
                    area[-1] / si.um**2,
                    45,
                ),
                weights=multiplicity_now[has_inp],
                density=True,
                histtype="step",
                color="white",
                linewidth=1.5,
                label="Simulated",
            )
            ax_area.legend(loc="upper right")
        if event_temperatures:
            T_events = np.asarray(event_temperatures)
            weights = np.asarray(event_multiplicities)

            in_range = (
                np.isfinite(T_events)
                & (weights > 0)
                & (T_events >= temperature[0] / si.K)
                & (T_events <= temperature[-1] / si.K)
            )

            if np.any(in_range):
                T_bins = np.linspace(
                    temperature[0] / si.K,
                    temperature[-1] / si.K,
                    45,
                )

                counts, _ = np.histogram(
                    T_events[in_range],
                    bins=T_bins,
                    weights=weights[in_range],
                )
                observed_density = counts / total_inp_multiplicity / np.diff(T_bins)

                ax_temperature.stairs(
                    observed_density,
                    T_bins,
                    orientation="horizontal",
                    color="white",
                    linewidth=1.5,
                    label="Simulated",
                )
                ax_temperature.legend(loc="upper right")

        ax_area.set_title(default_title if panel_title is None else panel_title)
        return fig

    plot_func.history = history
    plot_func.event_temperatures = event_temperatures
    plot_func.event_multiplicities = event_multiplicities
    return plot_func


def collect_freezing_history(
    particulator,
    n_steps,
    T0,
    cooling_rate,
    singular,
):
    """Wykonuje symulację i zapisuje stan początkowy oraz każdy kolejny krok."""
    T_homogeneous = 235 * si.K

    def snapshot(step, T_now):
        attributes = particulator.attributes

        frame = {
            "step": step,
            "temperature": T_now,
            "signed_water_mass": attributes["signed water mass"].to_ndarray().copy(),
            "immersed_surface_area": attributes["immersed surface area"]
            .to_ndarray()
            .copy(),
            "multiplicity": attributes["multiplicity"].to_ndarray().copy(),
        }

        temperature_attribute = (
            "freezing temperature" if singular else "temperature of last freezing"
        )
        frame["freezing_temperature"] = (
            attributes[temperature_attribute].to_ndarray().copy()
        )

        return frame

    frames = [snapshot(step=0, T_now=T0)]

    initial = frames[0]
    initial_valid = (initial["immersed_surface_area"] > 0) & (
        initial["multiplicity"] > 0
    )
    if singular:
        initial_valid &= initial["freezing_temperature"] > T_homogeneous

    total_inp_multiplicity = initial["multiplicity"][initial_valid].sum()

    if total_inp_multiplicity <= 0:
        raise ValueError("Brak kropli z INP o dodatniej multiplicity")

    for step in range(1, n_steps + 1):
        T_now = T0 - step * particulator.dt * cooling_rate

        update_thermo(
            particulator.environment,
            T=T_now,
        )
        particulator.advance(1)

        frames.append(snapshot(step=step, T_now=T_now))

    return {
        "frames": frames,
        "singular": singular,
        "total_inp_multiplicity": total_inp_multiplicity,
        "T_homogeneous": T_homogeneous,
    }


def make_freezingwithcollisions_history_plot(
    history,
    area,
    temperature,
    formulae,
    *,
    freezing_inp_dry_radius=10 * si.um,
    inp_surface_sigma=2.5,
):
    """Zwraca funkcję rysującą klatkę i, bez zmieniania symulacji."""
    A, T = np.meshgrid(area, temperature)

    freezing_pdf = formulae.freezing_temperature_spectrum.pdf(
        T=T,
        A_insol=A,
    )

    surface_median = formulae.trivia.sphere_surface(
        diameter=2 * freezing_inp_dry_radius
    )
    surface_spectrum = Lognormal(
        norm_factor=1,
        m_mode=surface_median,
        s_geom=inp_surface_sigma,
    )
    joint_pdf = freezing_pdf * surface_spectrum.pdf(A)
    singular = history["singular"]
    total_inp_multiplicity = history["total_inp_multiplicity"]
    T_homogeneous = history["T_homogeneous"]
    area_bins = np.geomspace(
        area[0] / si.um**2,
        area[-1] / si.um**2,
        45,
    )
    T_bins = np.linspace(
        temperature[0] / si.K,
        temperature[-1] / si.K,
        45,
    )

    def plot_func(i, subplot_spec=None, panel_title=None):
        frame = history["frames"][i]
        T_now = frame["temperature"]
        A_sd = frame["immersed_surface_area"]
        signed_mass = frame["signed_water_mass"]
        multiplicity = frame["multiplicity"]
        freezing_temperature = frame["freezing_temperature"]

        valid = (A_sd > 0) & (multiplicity > 0)
        if singular:
            valid &= freezing_temperature > T_homogeneous

        frozen = valid & (signed_mass < 0)
        unfrozen = valid & (signed_mass >= 0)

        if singular:
            y_unfrozen = freezing_temperature[unfrozen] / si.K
            default_title = "Singular freezing + collisions"
        else:
            y_unfrozen = np.full(
                np.count_nonzero(unfrozen),
                T_now / si.K,
            )
            default_title = "Time-dependent freezing + collisions"

        if subplot_spec is None:
            fig = plt.figure(figsize=(11, 7))
        else:
            fig = subplot_spec.get_gridspec().figure

        ax, ax_area, ax_temperature = draw_freezing_distribution(
            fig,
            area,
            temperature,
            joint_pdf,
            subplot_spec=subplot_spec,
        )

        ax.scatter(
            A_sd[unfrozen] / si.um**2,
            y_unfrozen,
            color="mediumseagreen",
            s=14,
            alpha=0.7,
            label="Liquid super-droplets",
        )
        ax.scatter(
            A_sd[frozen] / si.um**2,
            freezing_temperature[frozen] / si.K,
            color="crimson",
            s=14,
            alpha=0.85,
            label="Frozen super-droplets",
        )
        ax.axhline(
            T_now / si.K,
            color="white",
            linestyle="--",
            linewidth=1.2,
        )
        ax.legend(loc="upper left")
        area_mask = valid & (A_sd >= area[0]) & (A_sd <= area[-1])
        if np.any(area_mask):
            ax_area.hist(
                A_sd[area_mask] / si.um**2,
                bins=area_bins,
                weights=multiplicity[area_mask],
                density=True,
                histtype="step",
                color="white",
                linewidth=1.5,
                label="Simulated",
            )
            ax_area.legend(loc="upper right")
        T_frozen = freezing_temperature[frozen] / si.K
        frozen_weights = multiplicity[frozen]
        in_range = (
            np.isfinite(T_frozen) & (T_frozen >= T_bins[0]) & (T_frozen <= T_bins[-1])
        )
        if np.any(in_range):
            counts, _ = np.histogram(
                T_frozen[in_range],
                bins=T_bins,
                weights=frozen_weights[in_range],
            )
            observed_density = counts / total_inp_multiplicity / np.diff(T_bins)
            ax_temperature.stairs(
                observed_density,
                T_bins,
                orientation="horizontal",
                color="white",
                linewidth=1.5,
                label="Currently frozen",
            )
            ax_temperature.legend(loc="upper right")
        ax_area.set_title(default_title if panel_title is None else panel_title)
        return fig

    return plot_func
