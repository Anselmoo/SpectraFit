"""Seed proposals: peak starts recorded as typed spec patches.

``propose`` turns a peak list into patches; ``apply_patches`` applies them to a template. The rules
pinned here: a patch changes only a start value, clipped into the template's bounds; fixed
parameters and background components are never touched; template peaks are paired with the found
peaks by sorted centre; ``amplitude`` is the height of the peak (spectrafit-core's Gaussian and
Lorentzian evaluate to ``amplitude`` at the centre), so the proposed start evaluates to about the
smoothed height. The recovery test checks the basin, not the coverage, on the 1-6 peak suites at SNR
20 and 50: a seeded fit reaches the optimum a truth-started fit reaches. The coverage of those
truth-started fits is not tested in this module.
"""

import math

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.seed import (
    AddPeak,
    PeakFinding,
    SeedError,
    SeedProposal,
    SetStart,
    SpecPatch,
    apply_patches,
    find_peaks,
    propose,
)
from spectrafit.fitting.seed_step import ApplyPatch, SeedPeaks
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    LorentzianPeak,
    ParameterSpec,
    component_parameters,
    get,
    parameter_specs,
    qualified,
)
from spectrafit.synthetic import PeakSuite, peak_suite, replicate_seed

type Vector = npt.NDArray[np.float64]

X = np.linspace(0.0, 100.0, 1001)
SPEC = ParameterSpec


def two_peaks(seed_value: int = 1) -> Vector:
    """Two Gaussians of height 80 and 50 (sigma 3) on a level of 5, with noise of SD 1.

    Args:
        seed_value (int): Seed of the noise.

    Returns:
        Vector: The values on `X`.
    """
    rng = np.random.default_rng(seed_value)
    y = 5.0 + rng.normal(0.0, 1.0, X.size)
    y += 80.0 * np.exp(-0.5 * ((X - 30.0) / 3.0) ** 2)
    y += 50.0 * np.exp(-0.5 * ((X - 70.0) / 3.0) ** 2)
    return y


def peak(
    kind: type[GaussianPeak] | type[LorentzianPeak], cid: str, at: float, **fixed: bool
) -> GaussianPeak | LorentzianPeak:
    """Build a template peak with bounds; ``fixed`` names the parameters that do not vary.

    Args:
        kind (type[GaussianPeak] | type[LorentzianPeak]): The line shape.
        cid (str): Component id.
        at (float): Start centre.
        **fixed (bool): Parameter name to the vary flag, for example ``sigma=False``.

    Returns:
        GaussianPeak | LorentzianPeak: The component.
    """
    return kind(
        id=cid,
        amplitude=SPEC(value=1.0, min=0.0, max=500.0, vary=fixed.get("amplitude", True)),
        center=SPEC(value=at, min=0.0, max=100.0, vary=fixed.get("center", True)),
        sigma=SPEC(value=1.0, min=0.1, max=20.0, vary=fixed.get("sigma", True)),
    )


def template() -> FitModel:
    """Build a template listed in reverse centre order: a Lorentzian at 80, a Gaussian at 20.

    Returns:
        FitModel: Two peaks and a free level.
    """
    return FitModel(
        components=(
            peak(LorentzianPeak, "late", 80.0),
            peak(GaussianPeak, "early", 20.0),
            ConstantBackground(id="level", c=SPEC(value=3.0)),
        )
    )


def start_values(model: FitModel) -> dict[str, float]:
    """Give every start value by qualified name.

    Args:
        model (FitModel): The model.

    Returns:
        dict[str, float]: Qualified name to start value.
    """
    return {name: spec.value for name, spec in parameter_specs(model)}


def test_template_peaks_are_paired_with_found_peaks_by_sorted_centre() -> None:
    y = two_peaks()
    proposal = propose(X, y, template=template())
    model = apply_patches(template(), proposal.patches)
    early = get(model, "early", GaussianPeak)
    late = get(model, "late", LorentzianPeak)
    assert early.center.value == pytest.approx(30.0, abs=0.5)
    assert late.center.value == pytest.approx(70.0, abs=0.5)
    assert early.amplitude.value == pytest.approx(80.0, rel=0.1)
    assert late.amplitude.value == pytest.approx(50.0, rel=0.1)
    assert early.sigma.value == pytest.approx(3.0, rel=0.2)
    assert late.sigma.value == pytest.approx(3.0 * math.sqrt(2.0 * math.log(2.0)), rel=0.2)


def test_only_start_values_change_bounds_vary_and_the_background_stay() -> None:
    base = template()
    model = apply_patches(base, propose(X, two_peaks(), template=base).patches)
    for name, before in parameter_specs(base):
        after = dict(parameter_specs(model))[name]
        assert (after.min, after.max, after.vary) == (before.min, before.max, before.vary), name
    assert get(model, "level", ConstantBackground) == get(base, "level", ConstantBackground)
    assert [c.id for c in model.components] == [c.id for c in base.components]


def test_a_fixed_parameter_gets_no_patch_and_keeps_its_start() -> None:
    base = FitModel(
        components=(
            peak(GaussianPeak, "a", 20.0, sigma=False),
            peak(GaussianPeak, "b", 80.0),
        )
    )
    proposal = propose(X, two_peaks(), template=base)
    targets = {(p.component, p.parameter) for p in proposal.patches if isinstance(p, SetStart)}
    assert ("a", "sigma") not in targets
    assert {("a", "amplitude"), ("a", "center"), ("b", "sigma")} <= targets
    assert (
        get(apply_patches(base, proposal.patches), "a", GaussianPeak).sigma
        == get(base, "a", GaussianPeak).sigma
    )


def test_a_value_is_clipped_into_the_template_bounds() -> None:
    narrow = GaussianPeak(
        id="a",
        amplitude=SPEC(value=1.0, min=0.0, max=60.0),
        center=SPEC(value=20.0, min=0.0, max=100.0),
        sigma=SPEC(value=1.0, min=0.1, max=2.0),
    )
    base = FitModel(components=(narrow,))
    proposal = propose(X, two_peaks(), template=base, finding=PeakFinding(max_peaks=1))
    fitted = get(apply_patches(base, proposal.patches), "a", GaussianPeak)
    assert fitted.amplitude.value == 60.0
    assert fitted.sigma.value == 2.0
    assert 0.0 <= fitted.center.value <= 100.0


def test_only_the_most_prominent_peaks_are_used_when_there_are_more_than_template_peaks() -> None:
    base = FitModel(components=(peak(GaussianPeak, "only", 50.0),))
    model = apply_patches(base, propose(X, two_peaks(), template=base).patches)
    assert get(model, "only", GaussianPeak).center.value == pytest.approx(30.0, abs=0.5)


def test_too_few_peaks_is_a_seed_error_with_a_next_step() -> None:
    base = FitModel(
        components=(
            peak(GaussianPeak, "a", 10.0),
            peak(GaussianPeak, "b", 50.0),
            peak(GaussianPeak, "c", 90.0),
        )
    )
    with pytest.raises(SeedError) as caught:
        propose(X, two_peaks(), template=base)
    assert "2" in caught.value.problem
    assert "3" in caught.value.problem
    assert caught.value.next_step


def test_a_peak_with_every_parameter_fixed_is_not_a_varying_peak() -> None:
    frozen = peak(GaussianPeak, "frozen", 50.0, amplitude=False, center=False, sigma=False)
    base = FitModel(
        components=(frozen, peak(GaussianPeak, "a", 10.0), peak(GaussianPeak, "b", 90.0))
    )
    proposal = propose(X, two_peaks(), template=base)
    assert all(isinstance(p, SetStart) and p.component != "frozen" for p in proposal.patches)


def test_a_template_without_a_varying_peak_is_refused() -> None:
    base = FitModel(components=(ConstantBackground(id="level", c=SPEC(value=1.0)),))
    with pytest.raises(SeedError) as caught:
        propose(X, two_peaks(), template=base)
    assert caught.value.next_step


def test_no_peak_is_a_seed_error_and_a_flat_item_is_too() -> None:
    noise = np.random.default_rng(9).normal(0.0, 1.0, X.size)
    with pytest.raises(SeedError):
        propose(X, noise)
    with pytest.raises(SeedError):
        propose(X, np.full(X.size, 4.0), template=template())


def test_without_a_template_each_found_peak_becomes_a_new_component() -> None:
    proposal = propose(X, two_peaks())
    assert all(isinstance(p, AddPeak) for p in proposal.patches)
    ids = [p.peak.id for p in proposal.patches if isinstance(p, AddPeak)]
    assert len(ids) == len(set(ids)) == 2
    model = apply_patches(None, proposal.patches)
    assert [c.kind for c in model.components] == ["gaussian", "gaussian"]
    first = get(model, ids[0], GaussianPeak)
    assert first.center.value == pytest.approx(30.0, abs=0.5)
    assert first.center.min == X[0]
    assert first.center.max == X[-1]
    assert first.amplitude.min == 0.0
    sigma_floor = first.sigma.min
    assert sigma_floor is not None
    assert 0.0 < sigma_floor < X[1] - X[0]


def test_a_lorentzian_start_uses_the_half_width_at_half_maximum() -> None:
    gauss = apply_patches(None, propose(X, two_peaks()).patches)
    lorentz = apply_patches(None, propose(X, two_peaks(), peak_kind="lorentzian").patches)
    assert [c.kind for c in lorentz.components] == ["lorentzian", "lorentzian"]
    for g, lo in zip(gauss.components, lorentz.components, strict=True):
        assert isinstance(g, GaussianPeak)
        assert isinstance(lo, LorentzianPeak)
        assert lo.sigma.value == pytest.approx(g.sigma.value * math.sqrt(2.0 * math.log(2.0)))
        assert lo.amplitude.value == g.amplitude.value
        assert lo.center.value == g.center.value


@pytest.mark.parametrize("kind", ["gaussian", "lorentzian"])
def test_the_proposed_peak_evaluates_to_the_smoothed_height_at_its_centre(kind: str) -> None:
    """The amplitude is the height: both core shapes evaluate to ``amplitude`` at the centre."""
    rng = np.random.default_rng(21)
    shape = np.exp(-0.5 * ((X - 41.0) / 3.0) ** 2)
    y = 40.0 * shape + rng.normal(0.0, 0.5, X.size)
    proposal = propose(X, y, peak_kind="gaussian" if kind == "gaussian" else "lorentzian")
    model = apply_patches(None, proposal.patches)
    (found,) = proposal.peaks.peaks
    values = CoreEngine().evaluate(
        model,
        FitData(x=(found.center,) * 2, y=(0.0, 0.0), axis_unit="1", value_unit="1"),
        start_values(model),
    )
    assert values[0] == pytest.approx(found.height, rel=1e-9)
    assert values[0] == pytest.approx(40.0, rel=0.1)


def test_the_proposal_is_a_frozen_value_that_round_trips() -> None:
    proposal = propose(X, two_peaks(), template=template())
    assert isinstance(proposal, SeedProposal)
    assert SeedProposal.model_validate_json(proposal.model_dump_json()) == proposal
    with pytest.raises(ValidationError):
        proposal.patches = ()  # ty: ignore[invalid-assignment]  # a frozen model refuses the write
    assert proposal.peaks == find_peaks(X, two_peaks())


def set_start(component: str, parameter: str, spec: ParameterSpec) -> SetStart:
    """Build a `SetStart`.

    Args:
        component (str): Component id.
        parameter (str): Parameter name.
        spec (ParameterSpec): The new spec.

    Returns:
        SetStart: The patch.
    """
    return SetStart(op="set_start", component=component, parameter=parameter, spec=spec)


def test_apply_patches_without_patches_returns_the_model() -> None:
    assert apply_patches(template(), ()) == template()


def test_a_set_start_may_change_the_value_only() -> None:
    base = template()
    old = get(base, "early", GaussianPeak).center
    model = apply_patches(
        base, (set_start("early", "center", SPEC(value=33.0, min=old.min, max=old.max)),)
    )
    assert get(model, "early", GaussianPeak).center.value == 33.0


@pytest.mark.parametrize(
    "spec",
    [
        SPEC(value=33.0, min=1.0, max=100.0),
        SPEC(value=33.0, min=0.0, max=90.0),
        SPEC(value=33.0, min=0.0, max=100.0, vary=False),
        SPEC(value=33.0),
    ],
    ids=["lower_bound", "upper_bound", "vary", "unbounded"],
)
def test_a_set_start_that_changes_a_bound_or_the_vary_flag_is_refused(spec: ParameterSpec) -> None:
    with pytest.raises(SeedError) as caught:
        apply_patches(template(), (set_start("early", "center", spec),))
    assert caught.value.next_step


def test_a_set_start_on_a_fixed_parameter_is_refused() -> None:
    base = FitModel(components=(peak(GaussianPeak, "a", 20.0, sigma=False),))
    fixed = get(base, "a", GaussianPeak).sigma
    with pytest.raises(SeedError):
        apply_patches(
            base,
            (set_start("a", "sigma", SPEC(value=2.0, min=fixed.min, max=fixed.max, vary=False)),),
        )


@pytest.mark.parametrize(
    ("component", "parameter"),
    [("nobody", "center"), ("early", "width"), ("early", "kind"), ("early", "id")],
)
def test_an_unknown_component_or_parameter_is_a_seed_error(component: str, parameter: str) -> None:
    with pytest.raises(SeedError):
        apply_patches(template(), (set_start(component, parameter, SPEC(value=1.0)),))


def test_a_set_start_without_a_model_is_a_seed_error() -> None:
    with pytest.raises(SeedError):
        apply_patches(None, (set_start("a", "center", SPEC(value=1.0)),))


def test_an_added_peak_with_a_taken_id_is_refused() -> None:
    added = AddPeak(op="add_peak", peak=peak(GaussianPeak, "early", 10.0))
    with pytest.raises(SeedError) as caught:
        apply_patches(template(), (added,))
    assert caught.value.next_step
    twice = AddPeak(op="add_peak", peak=peak(GaussianPeak, "new", 10.0))
    with pytest.raises(SeedError):
        apply_patches(None, (twice, twice))


def test_an_empty_result_is_a_seed_error() -> None:
    with pytest.raises(SeedError):
        apply_patches(None, ())


def test_patches_apply_in_order_and_may_build_on_an_added_peak() -> None:
    added = AddPeak(op="add_peak", peak=peak(GaussianPeak, "new", 10.0))
    bounds = get(FitModel(components=(added.peak,)), "new", GaussianPeak).center
    patches: tuple[SpecPatch, ...] = (
        added,
        set_start("new", "center", SPEC(value=44.0, min=bounds.min, max=bounds.max)),
    )
    model = apply_patches(template(), patches)
    assert [c.id for c in model.components] == ["late", "early", "level", "new"]
    assert get(model, "new", GaussianPeak).center.value == 44.0


def test_a_patch_is_a_discriminated_frozen_value() -> None:
    added = AddPeak(op="add_peak", peak=peak(LorentzianPeak, "new", 10.0))
    proposal = SeedProposal(patches=(added,), peaks=find_peaks(X, two_peaks()))
    assert SeedProposal.model_validate_json(proposal.model_dump_json()).patches == (added,)
    with pytest.raises(ValidationError):
        SetStart.model_validate({"op": "set_start", "component": "a", "parameter": "b"})
    with pytest.raises(ValidationError):
        added.op = "set_start"  # ty: ignore[invalid-assignment]  # a frozen model refuses the write


BASE_SEED = 7_000
REPLICATES = 20
SUITES = tuple((n_peaks, snr) for n_peaks in range(1, 7) for snr in (20.0, 50.0))


def start_template(n_peaks: int, x_hi: float) -> FitModel:
    """Build n Gaussians with arbitrary start values and the bounds of the scenarios.

    Args:
        n_peaks (int): Number of peaks.
        x_hi (float): Upper end of the axis.

    Returns:
        FitModel: The template.
    """
    return FitModel(
        components=tuple(
            GaussianPeak(
                id=f"p{k + 1}",
                amplitude=SPEC(value=1.0, min=0.0),
                center=SPEC(value=x_hi * (k + 1) / (n_peaks + 1), min=0.0, max=x_hi),
                sigma=SPEC(value=1.0, min=0.1),
            )
            for k in range(n_peaks)
        )
    )


@pytest.mark.parametrize(("n_peaks", "snr"), SUITES)
def test_a_seeded_fit_reaches_the_optimum_a_truth_started_fit_reaches(
    n_peaks: int, snr: float
) -> None:
    """In at least 19 of 20 replicates the centres agree to a tenth of their stderr.

    Not coverage (that is about 68 % per peak by construction) but the basin: the seed is good
    enough that the fit ends where a fit started on the truth ends, and both are near the truth.
    """
    agreed = 0
    for replicate in range(REPLICATES):
        signal = peak_suite(
            PeakSuite(n_peaks=n_peaks, snr=snr),
            seed=replicate_seed(BASE_SEED, n_peaks * 100 + int(snr), replicate),
        )
        data = FitData(
            x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
        )
        x = np.asarray(signal.axis)
        seeded = apply_patches(
            start_template(n_peaks, float(x[-1])),
            propose(
                x, np.asarray(signal.values), template=start_template(n_peaks, float(x[-1]))
            ).patches,
        )
        from_seed = fit_spectrum(FitRequest(model=seeded, data=data))
        from_truth = fit_spectrum(FitRequest(model=signal.spec.model, data=data))
        assert from_truth.outcome.success
        if not from_seed.outcome.success:
            continue
        close = True
        for k in range(n_peaks):
            name = qualified(get(seeded, f"p{k + 1}", GaussianPeak), "center")
            a = next(p for p in from_seed.outcome.parameters if p.name == name)
            b = next(p for p in from_truth.outcome.parameters if p.name == name)
            assert b.engine_sigma is not None
            assert (
                abs(b.value - dict(parameter_specs(signal.spec.model))[name].value)
                <= 6.0 * b.engine_sigma
            )
            close = close and abs(a.value - b.value) <= 0.1 * b.engine_sigma
        agreed += close
    assert agreed >= 19, f"{agreed} of {REPLICATES} seeded fits reached the truth-started optimum"


def test_the_template_parameters_are_the_three_peak_parameters() -> None:
    """The patches need amplitude, center and sigma on both shapes."""
    for kind in (GaussianPeak, LorentzianPeak):
        names = [name for name, _ in component_parameters(peak(kind, "c", 1.0))]
        assert names == ["amplitude", "center", "sigma"]


def test_too_few_peaks_names_the_field_of_finding_and_the_way_by_hand() -> None:
    base = FitModel(components=tuple(peak(GaussianPeak, name, 50.0) for name in ("a", "b", "c")))
    with pytest.raises(SeedError) as caught:
        propose(X, two_peaks(), template=base)
    assert "prominence_sigma in finding" in caught.value.next_step
    assert "start values by hand" in caught.value.next_step


def test_no_peak_names_the_field_of_finding_and_the_way_by_hand() -> None:
    with pytest.raises(SeedError) as caught:
        propose(X, np.full(X.size, 4.0) + 0.01 * np.random.default_rng(9).normal(0.0, 1.0, X.size))
    assert "prominence_sigma in finding" in caught.value.next_step
    assert "by hand" in caught.value.next_step


def test_an_axis_out_of_order_asks_for_the_right_column_before_sorting() -> None:
    with pytest.raises(SeedError) as caught:
        propose(X[::-1], two_peaks())
    advice = caught.value.next_step
    assert "axis_index" in advice
    assert advice.index("axis_index") < advice.index("sort")


def test_the_seeding_descriptions_fit_both_doors_and_say_what_to_pass_on() -> None:
    assert "fit_apply_patch" in SeedPeaks.summary
    assert "sf fit apply-patch" in SeedPeaks.summary
    assert "list under 'patches'" in ApplyPatch.summary
