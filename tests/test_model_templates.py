"""Spin-orbit templates, the template library and value sources.

The Ti 2p doublet refits the synthetic doublet of `spectrafit.synthetic` (two untied Gaussians,
the generator's own truth) within the bands on bias and coverage:
N = 1000 seeded spectra, as in `tests/test_engine_recovery.py`. Quantification is covered in
`tests/test_quantification.py`.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError

from spectrafit.assess import PublishedValue, compare_with_literature
from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.fitting._core import _MODEL_TYPES, CoreEngine
from spectrafit.fitting.linearisation import TAU_DEFAULT
from spectrafit.model.components import (
    AreaRatioTie,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
    ParamRef,
    apply_ties,
    component_by_id,
    get,
    parameter_specs,
    qualified,
)
from spectrafit.model.mossbauer import Doublet, Sextet
from spectrafit.model.templates import (
    SPIN_ORBIT_DEGENERACY,
    ComponentOrigin,
    Multiplet,
    MultipletLine,
    ParameterSource,
    SourcedSpec,
    SourcedValue,
    Template,
    TemplateError,
    TemplateNameClashError,
    TemplateNotFoundError,
    ValueSource,
    module_templates,
    multiplet_template,
    resolve_template,
    save_template,
    spin_orbit_doublet,
    template_entries,
)
from spectrafit.model.templates.library import MAX_TEMPLATE_BYTES
from spectrafit.model.templates.multiplet import Orbital
from spectrafit.model.templates.techniques import (
    POWDER_RULE,
    _level,
    _site_template,
)
from spectrafit.model.templates.ti_2p import START_VALUE, TI_2P_OXIDE
from spectrafit.synthetic.scenarios import XpsDoublet, xps_doublet

_SOURCE = ValueSource(citation="test value")
SHIPPED = (
    "alpha_iron_sextet",
    "cu_k_alpha",
    "cu_k_edge",
    "fe57_doublet",
    "rixs_loss_cut",
    "ti_2p_oxide",
)
"""The names of the shipped templates, sorted as the listing gives them."""
_TRUTH_DOUBLET = XpsDoublet(
    splitting=5.7, area_ratio=2.0, main_center=458.5, main_height=100.0, width=0.8
)


def _name(model: FitModel, ref: ParamRef) -> str:
    return qualified(component_by_id(model, ref.id), ref.param)


def _with_background(template: Template) -> FitModel:
    bg = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
    return FitModel(components=(bg, *template.model.components), ties=template.model.ties)


def _major(model: FitModel) -> GaussianPeak:
    return get(model, "ti2p_major", GaussianPeak)


def _minor(model: FitModel) -> GaussianPeak:
    return get(model, "ti2p_minor", GaussianPeak)


def _doublet(*, orbital: Orbital = "p", splitting: float = 5.7, source: bool = True) -> Template:
    return spin_orbit_doublet(
        name="test_doublet",
        description="a test doublet",
        id="ti2p",
        kernel="gaussian",
        orbital=orbital,
        center=SourcedSpec(spec=ParameterSpec(value=458.5), source=_SOURCE),
        amplitude=SourcedSpec(spec=ParameterSpec(value=80.0, min=0.0), source=_SOURCE),
        sigma=SourcedSpec(spec=ParameterSpec(value=0.7, min=0.05), source=_SOURCE),
        splitting=SourcedValue(value=splitting, source=_SOURCE),
        origin_source=_SOURCE if source else None,
    )


class _Stats(BaseModel):
    """Recovery and coverage of one parameter over an ensemble."""

    model_config = ConfigDict(frozen=True)

    name: str
    sd: float
    bias: float
    relative_bias: float
    coverage_68: float
    coverage_95: float
    pull_sd: float


def _stats(name: str, true: float, estimates: list[float], errors: list[float]) -> _Stats:
    e = np.asarray(estimates)
    pull = (e - true) / np.asarray(errors)
    bias = float(np.mean(e)) - true
    return _Stats(
        name=name,
        sd=float(np.std(e, ddof=1)),
        bias=bias,
        relative_bias=bias / true,
        coverage_68=float(np.mean(np.abs(pull) <= 1.0)),
        coverage_95=float(np.mean(np.abs(pull) <= 1.959964)),
        pull_sd=float(np.std(pull, ddof=1)),
    )


def _ensemble(n: int) -> tuple[list[_Stats], float, float]:
    """Refit the shipped Ti 2p template to n noisy copies of the synthetic doublet.

    Args:
        n (int): Number of spectra.

    Returns:
        tuple[list[_Stats], float, float]: Stats of the free parameters, the largest relative
            deviation of the fitted area ratio from 1:2, and the largest predicted decrease of
            the stationarity check, which must stay at most its tolerance in every fit.
    """
    signal = xps_doublet(_TRUTH_DOUBLET, seed=0)
    clean, sigma = np.asarray(signal.clean), np.asarray(signal.sigma)
    model = _with_background(TI_2P_OXIDE)
    major = _major(model).ref
    refs = {
        "bg": get(model, "bg", ConstantBackground).ref.c,
        "amplitude": major.amplitude,
        "center": major.center,
        "sigma": major.sigma,
    }
    true = {"bg": 5.0, "amplitude": 100.0, "center": 458.5, "sigma": 0.8}
    estimates: dict[str, list[float]] = {key: [] for key in refs}
    errors: dict[str, list[float]] = {key: [] for key in refs}
    worst_ratio, worst_decrease = 0.0, 0.0
    for seed in range(n):
        y = clean + sigma * np.random.default_rng([2026, 11, 23, seed]).standard_normal(clean.size)
        data = FitData(
            x=signal.axis, y=tuple(y.tolist()), sigma=signal.sigma, axis_unit="1", value_unit="1"
        )
        result = fit_spectrum(FitRequest(model=model, data=data))
        outcome = result.outcome
        assert outcome.success, (seed, outcome.message)
        stationarity = result.stationarity
        assert stationarity.passed, (seed, stationarity.predicted_decrease, stationarity.tau)
        assert stationarity.predicted_decrease <= stationarity.tau, seed
        worst_decrease = max(worst_decrease, stationarity.predicted_decrease)
        cells = {cell.name: cell for cell in outcome.parameters}
        for key, ref in refs.items():
            cell = cells[_name(model, ref)]
            assert cell.engine_sigma is not None, (seed, key)
            estimates[key].append(cell.value)
            errors[key].append(cell.engine_sigma)
        minor = _minor(model).ref
        area = {
            peak: cells[_name(model, r.amplitude)].value * cells[_name(model, r.sigma)].value
            for peak, r in (("major", major), ("minor", minor))
        }
        worst_ratio = max(worst_ratio, abs(area["minor"] / area["major"] - 0.5) / 0.5)
    stats = [_stats(key, true[key], estimates[key], errors[key]) for key in refs]
    return stats, worst_ratio, worst_decrease


def test_the_ti_2p_template_refits_a_synthetic_doublet_within_the_release_bands() -> None:
    n = 10_000 if os.environ.get("SPECTRAFIT_FULL_COVERAGE") == "1" else 1000
    stats, worst_ratio, worst_decrease = _ensemble(n)
    for s in stats:
        assert abs(s.bias) <= 0.1 * s.sd, s
        assert abs(s.relative_bias) <= 0.01, s
        assert 0.64 <= s.coverage_68 <= 0.73, s
        assert 0.93 <= s.coverage_95 <= 0.97, s
        assert 0.90 <= s.pull_sd <= 1.10, s
    # A tie, not a penalty: the area ratio is 1:2 to rounding in every fit.
    assert worst_ratio <= 1e-12
    assert worst_decrease <= TAU_DEFAULT


def test_the_ti_2p_template_has_a_fixed_splitting_and_a_one_to_two_area_ratio() -> None:
    model = TI_2P_OXIDE.model
    major, minor = _major(model), _minor(model)
    tied = apply_ties(model, {name: spec.value for name, spec in parameter_specs(model)})
    splitting = tied[_name(model, minor.ref.center)] - tied[_name(model, major.ref.center)]
    assert splitting == pytest.approx(5.7, abs=1e-12)
    area_minor = tied[_name(model, minor.ref.amplitude)] * tied[_name(model, minor.ref.sigma)]
    area_major = tied[_name(model, major.ref.amplitude)] * tied[_name(model, major.ref.sigma)]
    assert area_minor / area_major == 0.5
    assert not any(spec.vary for spec in (minor.amplitude, minor.center, minor.sigma))


def test_a_tied_template_fit_is_stationary() -> None:
    signal = xps_doublet(_TRUTH_DOUBLET, seed=4)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=_with_background(TI_2P_OXIDE), data=data))
    assert result.outcome.success
    assert result.stationarity.passed


def test_a_doublet_on_a_kinetic_energy_axis_takes_a_negative_splitting() -> None:
    signal = xps_doublet(_TRUTH_DOUBLET, seed=5)
    x = np.asarray(signal.axis)
    kinetic = 1486.6 - x
    order = np.argsort(kinetic)
    data = FitData(
        x=tuple(kinetic[order].tolist()),
        y=tuple(np.asarray(signal.values)[order].tolist()),
        sigma=tuple(np.asarray(signal.sigma)[order].tolist()),
        axis_unit="1",
        value_unit="1",
    )
    template = spin_orbit_doublet(
        name="ti_2p_kinetic",
        description="Ti 2p on a kinetic-energy axis",
        id="ti2p",
        kernel="gaussian",
        orbital="p",
        center=SourcedSpec(spec=ParameterSpec(value=1486.6 - 458.4), source=_SOURCE),
        amplitude=SourcedSpec(spec=ParameterSpec(value=80.0, min=0.0), source=_SOURCE),
        sigma=SourcedSpec(spec=ParameterSpec(value=0.7, min=0.05), source=_SOURCE),
        splitting=SourcedValue(value=-5.7, source=_SOURCE),
        origin_source=None,
    )
    model = _with_background(template)
    outcome = CoreEngine().solve(FitRequest(model=model, data=data))
    values = {cell.name: cell.value for cell in outcome.parameters}
    assert outcome.success
    assert values[_name(model, _major(model).ref.center)] == pytest.approx(1486.6 - 458.5, abs=0.02)
    assert values[_name(model, _major(model).ref.amplitude)] == pytest.approx(100.0, rel=0.03)


def test_a_doublet_lowers_to_plain_peaks_and_ties() -> None:
    model = TI_2P_OXIDE.model
    assert [type(c) for c in model.components] == [GaussianPeak, GaussianPeak]
    assert {c.kind for c in model.components} <= set(_MODEL_TYPES)
    assert [tie.kind for tie in model.ties] == ["offset", "ratio", "area_ratio"]


@pytest.mark.parametrize(
    ("orbital", "ratio"),
    [("p", 0.5), pytest.param("d", 4 / 6, id="d-4/6"), pytest.param("f", 6 / 8, id="f-6/8")],
)
def test_the_doublet_area_ratio_is_the_degeneracy_ratio(orbital: Orbital, ratio: float) -> None:
    tie = _doublet(orbital=orbital).model.ties[2]
    assert isinstance(tie, AreaRatioTie)
    assert tie.factor == ratio
    assert dict(SPIN_ORBIT_DEGENERACY) == {"p": (2, 4), "d": (4, 6), "f": (6, 8)}


@settings(deadline=None, max_examples=50)
@given(
    offsets=st.lists(st.floats(-20.0, 20.0), min_size=1, max_size=4),
    ratios=st.lists(st.floats(0.05, 5.0), min_size=4, max_size=4),
)
def test_a_multiplet_lowers_every_line_to_three_ties(
    offsets: list[float], ratios: list[float]
) -> None:
    lines = tuple(
        MultipletLine(
            suffix=f"l{k}",
            offset=SourcedValue(value=offset, source=_SOURCE),
            area_ratio=SourcedValue(value=ratio, source=_SOURCE),
        )
        for k, (offset, ratio) in enumerate(zip(offsets, ratios, strict=False))
    )
    template = multiplet_template(
        Multiplet(
            name="multi",
            description="a multiplet",
            id="m",
            kernel="lorentzian",
            center=SourcedSpec(spec=ParameterSpec(value=700.0), source=_SOURCE),
            amplitude=SourcedSpec(spec=ParameterSpec(value=10.0), source=_SOURCE),
            sigma=SourcedSpec(spec=ParameterSpec(value=1.5), source=_SOURCE),
            lines=lines,
            origin="data",
        )
    )
    model = template.model
    assert len(model.components) == len(lines) + 1
    assert len(model.ties) == 3 * len(lines)
    assert template.tie_sources[0::3] == tuple(line.offset.source for line in lines)
    assert {c.kind for c in model.components} == {"lorentzian"}


def test_every_shipped_template_value_has_a_source() -> None:
    shipped = module_templates()
    assert shipped
    assert len({t.name for t in shipped}) == len(shipped)
    for template in shipped:
        revalidated = Template.model_validate(template.model_dump())
        assert revalidated == template
        for component in template.model.components:
            for name in type(component).model_fields:
                if isinstance(getattr(component, name), ParameterSpec):
                    ref = ParamRef(kind=component.kind, id=component.id, param=name)
                    assert template.source_of(ref).citation
        assert all(
            origin.source is not None
            for origin in template.origins
            if origin.origin == "literature"
        )


def test_a_template_without_a_source_for_a_value_is_refused() -> None:
    template = TI_2P_OXIDE
    with pytest.raises(ValidationError, match="needs exactly one source"):
        Template(
            name=template.name,
            description=template.description,
            model=template.model,
            parameter_sources=template.parameter_sources[1:],
            tie_sources=template.tie_sources,
            origins=template.origins,
        )
    with pytest.raises(ValidationError, match="ties need as many sources"):
        Template(
            name=template.name,
            description=template.description,
            model=template.model,
            parameter_sources=template.parameter_sources,
            tie_sources=template.tie_sources[:-1],
            origins=template.origins,
        )
    minor = _minor(template.model)
    with pytest.raises(ValidationError, match="is tied"):
        Template(
            name=template.name,
            description=template.description,
            model=template.model,
            parameter_sources=(
                *template.parameter_sources,
                ParameterSource(parameter=minor.ref.center, source=_SOURCE),
            ),
            tie_sources=template.tie_sources,
            origins=template.origins,
        )
    with pytest.raises(ValidationError):
        ValueSource(citation="")


def test_a_template_needs_an_origin_per_component_in_model_order() -> None:
    template = TI_2P_OXIDE
    with pytest.raises(ValidationError, match="origins must name"):
        Template.model_validate(template.model_dump() | {"origins": template.origins[::-1]})


def test_a_literature_component_without_a_source_fails_validation() -> None:
    with pytest.raises(ValidationError, match="no source"):
        ComponentOrigin(component="ti2p_major", origin="literature")
    assert ComponentOrigin(component="ti2p_major", origin="data").source is None
    template = TI_2P_OXIDE
    origins = tuple(
        {"component": o.component, "origin": "literature", "source": None} for o in template.origins
    )
    with pytest.raises(ValidationError, match="no source"):
        Template.model_validate(template.model_dump() | {"origins": origins})
    found = _doublet(source=False)
    assert {o.origin for o in found.origins} == {"data"}


def test_the_comparison_lists_ours_against_published_per_quantity() -> None:
    signal = xps_doublet(_TRUTH_DOUBLET, seed=8)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    model = _with_background(TI_2P_OXIDE)
    result = fit_spectrum(FitRequest(model=model, data=data))
    major, minor = _major(model).ref, _minor(model).ref
    source = TI_2P_OXIDE.source_of(major.center)
    published = (
        PublishedValue(parameter=major.center, value=458.5, sigma=0.1, source=source),
        PublishedValue(parameter=minor.center, value=464.2, source=source),
    )
    comparison = compare_with_literature(result, published, template=TI_2P_OXIDE)
    cells = {cell.name: cell for cell in result.outcome.parameters}
    first, second = comparison.rows
    ours = cells[_name(model, major.center)]
    assert (first.parameter, first.ours, first.published) == (major.center, ours.value, 458.5)
    assert first.basis == "found_in_data"
    shown = result.sigmas.of(ours.name).shown
    assert shown is not None
    assert first.ours_sigma == shown
    assert first.combined_sigma == pytest.approx(math.hypot(shown, 0.1), rel=1e-15)
    assert first.combined_sigma is not None
    assert first.z == pytest.approx((ours.value - 458.5) / first.combined_sigma, rel=1e-15)
    assert second.basis == "taken_from_literature"
    assert (first.held_by_t0, second.held_by_t0) == (False, False)
    assert (second.combined_sigma, second.z) == (None, None)
    assert second.difference == pytest.approx(cells[_name(model, minor.center)].value - 464.2)
    assert comparison.found_in_data == (first,)
    assert comparison.taken_from_literature == (second,)
    assert comparison.held_not_from_literature == ()


def test_a_value_the_user_holds_is_not_labelled_as_taken_from_the_literature() -> None:
    signal = xps_doublet(_TRUTH_DOUBLET, seed=9)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    template_model = _with_background(TI_2P_OXIDE)
    major_center = _major(template_model).ref.center
    source = TI_2P_OXIDE.source_of(major_center)
    published = (PublishedValue(parameter=major_center, value=458.5, source=source),)
    for held_at in (458.3, 458.5):
        specs = {"center": ParameterSpec(value=held_at, vary=False)}
        held = FitModel(
            components=tuple(
                c.model_copy(update=specs) if c.id == "ti2p_major" else c
                for c in template_model.components
            ),
            ties=template_model.ties,
        )
        result = fit_spectrum(FitRequest(model=held, data=data))
        row = compare_with_literature(result, published, template=TI_2P_OXIDE).rows[0]
        assert row.ours == held_at
        assert row.basis == "held_not_from_literature", held_at


def test_a_tied_value_of_a_data_template_is_not_labelled_as_taken_from_the_literature() -> None:
    template = _doublet(source=False)
    signal = xps_doublet(_TRUTH_DOUBLET, seed=10)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=_with_background(template), data=data))
    minor = _minor(template.model).ref
    published = (PublishedValue(parameter=minor.center, value=464.2, source=_SOURCE),)
    row = compare_with_literature(result, published, template=template).rows[0]
    assert row.basis == "held_not_from_literature"


def _basis_of(
    model: FitModel, template: Template, refs: tuple[ParamRef, ...], seed: int
) -> list[str]:
    """Fit ``model`` to a synthetic doublet and list the basis of one row per ref.

    Args:
        model (FitModel): The model to fit.
        template (Template): The template the comparison names.
        refs (tuple[ParamRef, ...]): The parameters given a published value.
        seed (int): The synthetic data seed.

    Returns:
        list[str]: The basis of each row, in the order of ``refs``.
    """
    signal = xps_doublet(_TRUTH_DOUBLET, seed=seed)
    data = FitData(
        x=signal.axis, y=signal.values, sigma=signal.sigma, axis_unit="1", value_unit="1"
    )
    result = fit_spectrum(FitRequest(model=model, data=data))
    published = tuple(PublishedValue(parameter=ref, value=1.0, source=_SOURCE) for ref in refs)
    return [row.basis for row in compare_with_literature(result, published, template=template).rows]


def _minor_refs() -> tuple[ParamRef, ...]:
    minor = _minor(TI_2P_OXIDE.model).ref
    return (minor.amplitude, minor.center, minor.sigma)


def test_the_unchanged_template_ties_are_taken_from_the_literature() -> None:
    bases = _basis_of(_with_background(TI_2P_OXIDE), TI_2P_OXIDE, _minor_refs(), seed=11)
    assert bases == ["taken_from_literature"] * 3


def test_a_template_tie_removed_but_its_placeholder_kept_is_not_taken_from_the_literature() -> None:
    bg = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
    untied = FitModel(components=(bg, *TI_2P_OXIDE.model.components))
    placeholders = [spec for _, spec in parameter_specs(untied) if not spec.vary]
    assert len(placeholders) == 3
    bases = _basis_of(untied, TI_2P_OXIDE, _minor_refs(), seed=12)
    assert bases == ["held_not_from_literature"] * 3


def test_a_changed_area_ratio_is_not_taken_from_the_literature_but_the_other_ties_are() -> None:
    ties = tuple(
        tie.model_copy(update={"factor": 0.4}) if isinstance(tie, AreaRatioTie) else tie
        for tie in TI_2P_OXIDE.model.ties
    )
    assert ties != TI_2P_OXIDE.model.ties
    bg = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
    changed = FitModel(components=(bg, *TI_2P_OXIDE.model.components), ties=ties)
    bases = _basis_of(changed, TI_2P_OXIDE, _minor_refs(), seed=13)
    assert bases == ["held_not_from_literature", "taken_from_literature", "taken_from_literature"]


def test_a_constant_the_template_holds_is_taken_from_the_literature_only_at_its_value() -> None:
    major = _major(TI_2P_OXIDE.model)
    held_sigma = major.sigma.model_copy(update={"vary": False})
    components = tuple(
        c.model_copy(update={"sigma": held_sigma}) if c.id == major.id else c
        for c in TI_2P_OXIDE.model.components
    )
    template = Template.model_validate(
        TI_2P_OXIDE.model_dump()
        | {"model": FitModel(components=components, ties=TI_2P_OXIDE.model.ties)}
    )
    bg = ConstantBackground(id="bg", c=ParameterSpec(value=1.0))
    same = FitModel(components=(bg, *template.model.components), ties=template.model.ties)
    other_sigma = held_sigma.model_copy(update={"value": held_sigma.value + 0.1})
    other = FitModel(
        components=(
            bg,
            *(
                c.model_copy(update={"sigma": other_sigma}) if c.id == major.id else c
                for c in template.model.components
            ),
        ),
        ties=template.model.ties,
    )
    refs = (major.ref.sigma,)
    assert _basis_of(same, template, refs, seed=14) == ["taken_from_literature"]
    assert _basis_of(other, template, refs, seed=14) == ["held_not_from_literature"]


def test_a_module_template_resolves_by_name_without_copying(tmp_path: Path) -> None:
    assert resolve_template("ti_2p_oxide") is TI_2P_OXIDE
    assert resolve_template("module:ti_2p_oxide", user_dir=tmp_path) is TI_2P_OXIDE
    assert [e.qualified for e in template_entries()] == [f"module:{n}" for n in SHIPPED]


def test_a_user_template_resolves_by_name_from_a_second_project(tmp_path: Path) -> None:
    user_dir = tmp_path / "user-templates"
    user_dir.mkdir()
    first_project, second_project = tmp_path / "project-a", tmp_path / "project-b"
    first_project.mkdir()
    second_project.mkdir()
    template = _doublet()
    path = save_template(template, user_dir)
    assert path == user_dir / "test_doublet.template.json"
    cwd = Path.cwd()
    try:
        os.chdir(second_project)
        found = resolve_template("test_doublet", user_dir=user_dir)
    finally:
        os.chdir(cwd)
    assert found == template
    assert resolve_template("user:test_doublet", user_dir=user_dir) == template
    assert [e.qualified for e in template_entries(user_dir)] == [
        *(f"module:{n}" for n in SHIPPED),
        "user:test_doublet",
    ]


def test_a_name_in_both_places_must_be_qualified(tmp_path: Path) -> None:
    save_template(TI_2P_OXIDE, tmp_path)
    with pytest.raises(TemplateNameClashError, match="module:ti_2p_oxide or user:ti_2p_oxide"):
        resolve_template("ti_2p_oxide", user_dir=tmp_path)
    assert resolve_template("module:ti_2p_oxide", user_dir=tmp_path) is TI_2P_OXIDE
    assert resolve_template("user:ti_2p_oxide", user_dir=tmp_path) == TI_2P_OXIDE


def test_an_unknown_or_malformed_name_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TemplateNotFoundError):
        resolve_template("no_such_template", user_dir=tmp_path)
    with pytest.raises(TemplateNotFoundError):
        resolve_template("user:ti_2p_oxide")
    for bad in ("../ti_2p_oxide", "Ti", "a/b", "", "x" * 65):
        with pytest.raises(TemplateError, match="not a template name"):
            resolve_template(bad, user_dir=tmp_path)


def test_saving_refuses_to_overwrite_and_reading_refuses_links(tmp_path: Path) -> None:
    template = _doublet()
    save_template(template, tmp_path)
    with pytest.raises(TemplateError, match="replace=True"):
        save_template(template, tmp_path)
    save_template(template, tmp_path, replace=True)
    with pytest.raises(TemplateError, match="does not exist"):
        save_template(template, tmp_path / "missing")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "linked.template.json").write_text("{}")
    (tmp_path / "linked.template.json").symlink_to(elsewhere / "linked.template.json")
    with pytest.raises(TemplateError, match="not a regular file"):
        resolve_template("linked", user_dir=tmp_path)


def test_a_user_file_must_hold_a_valid_template_of_its_name(tmp_path: Path) -> None:
    (tmp_path / "broken.template.json").write_text('{"format": "other"}')
    with pytest.raises(TemplateError, match="not a valid template"):
        resolve_template("broken", user_dir=tmp_path)
    renamed = tmp_path / "renamed.template.json"
    renamed.write_bytes(save_template(_doublet(), tmp_path).read_bytes())
    with pytest.raises(TemplateError, match="holds the template test_doublet"):
        resolve_template("renamed", user_dir=tmp_path)
    assert [e.name for e in template_entries(tmp_path)] == [*SHIPPED, "test_doublet"]


def _sources(template: Template) -> dict[str, dict[str, ValueSource]]:
    """Give the source of every value of a template.

    Returns:
        dict[str, dict[str, ValueSource]]: The sources by component and parameter.
    """
    return {
        component.id: {
            name: template.source_of(ParamRef(kind=component.kind, id=component.id, param=name))
            for name in type(component).model_fields
            if isinstance(getattr(component, name), ParameterSpec)
        }
        for component in template.model.components
    }


def test_a_published_sextet_cites_its_source_for_the_line_positions_only() -> None:
    """Depths and widths of a published site are start values or the powder rule, never cited."""
    site = Sextet(id="s", isomer_shift=0.1, hyperfine_field=30.0, linewidth=0.4, depth=2e4)
    template = _site_template("a_sextet", "one site", site, _SOURCE)
    first = {"amplitude": START_VALUE, "center": _SOURCE, "sigma": START_VALUE}
    others = {"amplitude": POWDER_RULE, "center": _SOURCE, "sigma": POWDER_RULE}
    assert _sources(template) == {
        "s_1": first,
        **{f"s_{line}": others for line in range(2, 7)},
        "baseline": {"c": START_VALUE},
    }
    assert [(o.component, o.origin, o.source) for o in template.origins] == [
        *((f"s_{line}", "literature", _SOURCE) for line in range(1, 7)),
        ("baseline", "data", None),
    ]
    level = get(template.model, "baseline", ConstantBackground)
    assert level.c.value == 1_000_000.0


def test_a_doublet_without_a_source_claims_none() -> None:
    site = Doublet(id="d", isomer_shift=0.3, quadrupole_splitting=0.6, linewidth=0.3, depth=1e4)
    template = _site_template("a_doublet", "one site", site, None)
    assert _sources(template) == {
        "d_1": dict.fromkeys(("amplitude", "center", "sigma"), START_VALUE),
        "d_2": {"amplitude": POWDER_RULE, "center": START_VALUE, "sigma": POWDER_RULE},
        "baseline": {"c": START_VALUE},
    }
    assert [(o.component, o.origin, o.source) for o in template.origins] == [
        (name, "data", None) for name in ("d_1", "d_2", "baseline")
    ]


def test_the_constant_of_a_shipped_template_is_called_level() -> None:
    """A user reads the fitted background as ``level.c`` in every template that has one."""
    assert _level(2.5) == ConstantBackground(id="level", c=ParameterSpec(value=2.5))
    for name in ("cu_k_edge", "cu_k_alpha", "rixs_loss_cut"):
        assert get(resolve_template(name).model, "level", ConstantBackground).id == "level"


def test_a_saved_template_is_an_indented_json_file_a_person_can_read(tmp_path: Path) -> None:
    text = save_template(_doublet(), tmp_path).read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n"
    assert text.splitlines()[1] == '  "format": "spectrafit-template/1",'


def test_a_template_file_of_exactly_the_largest_size_is_read(tmp_path: Path) -> None:
    template = _doublet()
    path = save_template(template, tmp_path)
    path.write_bytes(path.read_bytes().ljust(MAX_TEMPLATE_BYTES))
    assert resolve_template("test_doublet", user_dir=tmp_path) == template
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(TemplateError) as caught:
        resolve_template("test_doublet", user_dir=tmp_path)
    assert caught.value.problem == "the user template test_doublet is larger than 1000000 bytes"
    assert caught.value.next_step == "save the template again with save_template"


def test_saving_never_writes_through_a_link_or_onto_a_folder(tmp_path: Path) -> None:
    """The link points to a good file outside; ``replace`` must not change that file."""
    template, name = _doublet(), "test_doublet.template.json"
    user_dir, outside = tmp_path / "user", tmp_path / "outside.json"
    user_dir.mkdir()
    outside.write_text("kept")
    (user_dir / name).symlink_to(outside)
    for replace in (False, True):
        with pytest.raises(TemplateError) as caught:
            save_template(template, user_dir, replace=replace)
        assert caught.value.problem == "the user template test_doublet is not a regular file"
        assert caught.value.next_step == "remove the link or folder first"
    assert outside.read_text() == "kept"
    assert (user_dir / name).is_symlink()
    (user_dir / name).unlink()
    (user_dir / name).mkdir()
    with pytest.raises(TemplateError, match="is not a regular file"):
        save_template(template, user_dir, replace=True)
    assert [entry.name for entry in user_dir.iterdir()] == [name]


def test_refused_template_files_say_what_to_do(tmp_path: Path) -> None:
    template = _doublet()
    path = save_template(template, tmp_path)
    (tmp_path / "broken.template.json").write_text('{"format": "other"}')
    (tmp_path / "renamed.template.json").write_bytes(path.read_bytes())
    (tmp_path / "linked.template.json").symlink_to(path)
    steps = {
        "broken": "save the template again with save_template",
        "renamed": "rename the file to the template name",
        "linked": "replace the link or folder by the template file",
    }
    for name, step in steps.items():
        with pytest.raises(TemplateError) as caught:
            resolve_template(name, user_dir=tmp_path)
        assert caught.value.next_step == step
    with pytest.raises(TemplateError) as caught:
        save_template(template, tmp_path)
    assert caught.value.problem == "a user template test_doublet exists"
    assert caught.value.next_step == "pass replace=True to overwrite it"
    with pytest.raises(TemplateError) as caught:
        save_template(template, tmp_path / "missing")
    assert caught.value.problem == "the user template directory does not exist"
    assert caught.value.next_step == "create the directory first"
