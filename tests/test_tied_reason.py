"""A parameter that follows another one says ``tied`` where a set one says ``fixed``.

Why the fit did not vary a parameter, and what each place says of it (``-`` is no reason stated):

| parameter                    | engine, T0, policy | profile | rows, stored, CSV | text           |
| ---------------------------- | ------------------ | ------- | ----------------- | -------------- |
| its value was set            | fixed              | fixed   | -                 | fixed          |
| follows another parameter    | tied               | tied    | tied              | tied to <name> |
| follows a measured condition | tied               | -       | -                 | tied           |

None of them shows an error bar, and the engine states no reason where it gives a tied
parameter an error of its own, which no place shows. (A joint fit has no profile and no rows.)

The digest of a fit covers the word. A result stored before `ModelledResult` 2-0-2 says ``fixed``
for all three: the second half shows that it is still read under its id, that it no longer comes out
of a replay, and that no door takes a fit whose words somebody changed.
"""

import csv
import hashlib
import io
import re
from pathlib import Path
from typing import Final

import pytest
from jsonschema import Draft202012Validator
from pydantic import JsonValue, TypeAdapter
from tests import make_model_1_project as parent
from tests.batch_fixtures import spectrum
from tests.longhand_project import run_file
from tests.test_condition_sigma import CENTER, _fit, _spectra
from tests.test_joint_doors import MODEL as JOINT_MODEL
from tests.test_joint_doors import PEAK as JOINT_PEAK
from tests.test_joint_doors import _store
from tests.test_replay_artefact_fits import _small

import spectrafit as sf
from spectrafit.assess.lenses.correlation import fit_correlation
from spectrafit.assess.profile import profile_likelihood, profile_notes
from spectrafit.fitting import FitRequest, FitResult, fit_spectrum, modelled_result
from spectrafit.fitting.batch import BatchItem, results_csv, run_batch
from spectrafit.fitting.sigma_policy import parameter_text, tied_parameters
from spectrafit.fitting.types import ConditionTie
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    ParamRef,
    RatioTie,
    qualified,
    tied_names,
)
from spectrafit.modules.mossbauer_sites import _Combination
from spectrafit.project import REGISTRY, export_parameters_csv
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import (
    result_digest,
    result_digest_of_body,
)
from spectrafit.project.recipe import LineageError
from spectrafit.project.replay_artefact import (
    VALUES_DIGEST_FORMAT,
    ReplayArtefactError,
    _check_final_digest,
    _compare_final,
    _Final,
    body_digest,
    values_digest,
)
from spectrafit.project.session import ProjectSession
from spectrafit.project.step_list import ExpectedAnswer
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, OperationRef
from spectrafit.project.uncertainty import (
    NoSigma,
    NoSigmaReason,
    Uncertainty,
    UncertaintyResult,
    as_interval_estimate,
)
from spectrafit.report.build import build_report
from spectrafit.report.longhand.export import LonghandRefusedError
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import VerificationRefusedError
from spectrafit.schema import canonical_json, dump_body
from spectrafit.steps.paths import ProjectPath


def _held(value: float) -> ParameterSpec:
    return ParameterSpec(value=value, vary=False)


def _ref(component: str, parameter: str) -> ParamRef:
    return ParamRef(kind="gaussian", id=component, param=parameter)


def _ties(source: str, target: str, delta: float) -> tuple[OffsetTie | RatioTie, ...]:
    """Tie every parameter of one peak to another one.

    Args:
        source (str): Id of the free peak.
        target (str): Id of the peak that follows it.
        delta (float): The distance of the two.

    Returns:
        tuple[OffsetTie | RatioTie, ...]: Three ties.
    """
    return (
        RatioTie(target=_ref(target, "amplitude"), source=_ref(source, "amplitude"), factor=0.05),
        OffsetTie(target=_ref(target, "center"), source=_ref(source, "center"), delta=delta),
        RatioTie(target=_ref(target, "sigma"), source=_ref(source, "sigma"), factor=1.0),
    )


def _names(peak: GaussianPeak) -> tuple[str, str, str]:
    """Name the parameters of a peak as a fit names them.

    Returns:
        tuple[str, str, str]: Height, position and width.
    """
    return (qualified(peak, "amplitude"), qualified(peak, "center"), qualified(peak, "sigma"))


LEADER: Final = GaussianPeak(
    id="a",
    amplitude=ParameterSpec(value=1.0, min=0.0),
    center=ParameterSpec(value=0.2),
    sigma=ParameterSpec(value=0.8, min=0.05),
)
FOLLOWER: Final = GaussianPeak(id="b", amplitude=_held(0.05), center=_held(1.6), sigma=_held(0.8))
LEVEL: Final = ConstantBackground(id="bg", c=_held(0.5))
FREE: Final = _names(LEADER)
TIED: Final = _names(FOLLOWER)
SET: Final = qualified(LEVEL, "c")
FOLLOWS: Final = dict(zip(TIED, FREE, strict=True))
MODEL: Final = FitModel(
    components=(LEADER, FOLLOWER, LEVEL),
    ties=_ties("a", "b", 1.4),
)


@pytest.fixture(scope="module", params=[True, False], ids=["with-sigma", "without-sigma"])
def fit(request: pytest.FixtureRequest) -> FitResult:
    """Fit a seeded spectrum with a peak that follows another one and a background that was set.

    Returns:
        FitResult: The fit.
    """
    data = spectrum(0, with_sigma=bool(request.param))
    return fit_spectrum(FitRequest(model=MODEL, data=data))


def _reason(sigma: Uncertainty) -> NoSigmaReason | None:
    return sigma.reason if isinstance(sigma, NoSigma) else None


def _reasons(result: UncertaintyResult) -> dict[str, NoSigmaReason | None]:
    return {row.name: _reason(row.sigma) for row in result.parameters}


def _expected() -> dict[str, NoSigmaReason | None]:
    """Give each parameter of `MODEL` the reason T0, the policy and a profile state.

    Returns:
        dict[str, NoSigmaReason | None]: The reason by name, None for a free parameter.
    """
    expected: dict[str, NoSigmaReason | None] = {SET: "fixed"}
    for free, tied in zip(FREE, TIED, strict=True):
        expected[free] = None
        expected[tied] = "tied"
    return expected


EXPECTED: Final = _expected()


def test_the_names_of_the_tied_parameters_are_the_targets_of_the_ties() -> None:
    assert tied_names(MODEL) == frozenset(TIED)
    assert tied_names(MODEL.model_copy(update={"ties": ()})) == frozenset()


def test_the_covariance_the_profile_and_the_policy_tell_tied_from_fixed(fit: FitResult) -> None:
    assert _reasons(fit.uncertainty) == EXPECTED
    assert {entry.name: entry.sigma_withheld for entry in fit.sigmas.parameters} == EXPECTED
    assert _reasons(profile_likelihood(fit)) == EXPECTED
    robust = {entry.name: entry.robust for entry in fit.sigmas.parameters}
    if fit.request.data.sigma is None:
        assert {n: r.sigma_withheld for n, r in robust.items() if r is not None} == EXPECTED


def test_a_tied_parameter_neither_loses_nor_gains_an_error_bar(fit: FitResult) -> None:
    """The engine gives it one. No place shows it, and the engine alone states no reason then."""
    engine = {p.name: p.engine_sigma for p in fit.outcome.parameters}
    assert all(engine[name] is not None for name in TIED)
    assert {m.name: m.reason for m in fit.outcome.missing_sigma} == {SET: "fixed"}
    assert {entry.name for entry in fit.sigmas.parameters if entry.shown is not None} == {*FREE}


def test_the_engine_says_tied_where_the_source_has_no_error() -> None:
    """The free peak is on noise that is no peak at all, so its amplitude ends on the bound."""
    data = spectrum(0).model_copy(update={"y": (0.5,) * len(spectrum(0).x)})
    outcome = fit_spectrum(FitRequest(model=MODEL, data=data)).outcome
    without = {p.name for p in outcome.parameters if p.engine_sigma is None}
    told = {m.name: m.reason for m in outcome.missing_sigma}
    assert told.keys() == without
    assert {*TIED} & without
    assert {told[name] for name in {*TIED} & without} == {"tied"}
    assert told[SET] == "fixed"


def test_the_tables_and_the_stored_result_state_tied_and_leave_fixed_out(fit: FitResult) -> None:
    """``vary`` is false for both; only the parameter that follows another one has a reason."""
    shown = {name: reason for name, reason in EXPECTED.items() if reason == "tied"}
    report = build_report(fit, title="t")
    assert {r.name: r.sigma_withheld for r in report.parameters if r.sigma_withheld} == shown
    texts = {row.name: row.text for row in report.parameters}
    for name, source in FOLLOWS.items():
        assert texts[name].endswith(f"(\u03c3 not available: tied to {source})")
    assert texts[SET].endswith("(\u03c3 not available: fixed)")
    stored = _stored(fit)
    assert {p.name: p.sigma_withheld for p in stored.parameters if p.sigma_withheld} == shown
    table = run_batch((BatchItem(label="x", data=fit.request.data),), MODEL)
    for text in (results_csv(table), export_parameters_csv(stored)):
        rows = [r for r in csv.DictReader(io.StringIO(text)) if r["name"] in EXPECTED]
        assert {r["name"]: r["sigma_withheld"] for r in rows if r["sigma_withheld"]} == shown
        assert len(rows) == len(EXPECTED)


def test_a_tied_parameter_is_no_gap_in_what_the_fit_states(fit: FitResult) -> None:
    """No interval, no missing sigma in the correlation and no missing profile is reported."""
    profile = profile_likelihood(fit)
    for result in (fit.uncertainty, profile):
        assert [row.name for row in as_interval_estimate(result, 0.6827).parameters] == [*FREE]
    correlation = fit_correlation(fit)
    assert correlation.flags == ()
    assert {entry.name: entry.reason for entry in correlation.no_sigma} == {
        name: reason for name, reason in EXPECTED.items() if reason is not None
    }
    notes = profile_notes(fit.uncertainty, (fit.uncertainty, profile), {}, fit.warnings)
    assert [name for name, _ in notes.intervals if name in EXPECTED] == [*FREE]


def test_a_parameter_that_follows_a_condition_is_tied() -> None:
    """Every spectrum has its own copy; none names a parameter of the model that it follows."""
    joint = _fit(_spectra(0.012))
    copies = [entry for entry in joint.sigmas.parameters if entry.name.endswith(".center")]
    told = {entry.name: entry.sigma_withheld for entry in copies}
    assert CENTER not in told
    assert [*told.values()].count("tied") == len(told) - [*told.values()].count(None)
    assert "tied" in told.values()
    assert tied_parameters(joint) == {}
    entry = next(entry for entry in copies if entry.sigma_withheld == "tied")
    assert parameter_text(1.0, entry, "eV") == "1 eV (\u03c3 not available: tied)"


def test_the_reading_of_a_site_judges_a_tied_number_as_before() -> None:
    """Both words count as a number without an error, so no limit of a site moves."""
    assert _Combination(value=1.0, sigma=NoSigma(reason="fixed")).error == 0.0
    assert _Combination(value=1.0, sigma=NoSigma(reason="tied")).error == 0.0
    assert _Combination(value=1.0, sigma=NoSigma(reason="at_bound")).error is None


_JSON: Final[TypeAdapter[dict[str, JsonValue]]] = TypeAdapter(dict[str, JsonValue])
_HISTORY: Final = Path(__file__).parent / "golden" / "schema_history"


def _stored(fit: FitResult) -> ModelledResult:
    return modelled_result(
        fit,
        parents=("sha256:" + "1" * 64,),
        operation=OperationRef(name="fit", digest="sha256:" + "0" * 64),
        parent_conditions=((),),
    )


def _before(document: ModelledResult) -> dict[str, JsonValue]:
    """Write a result as the version before wrote it, checked by the schema of that version.

    Args:
        document (ModelledResult): A result made now.

    Returns:
        dict[str, JsonValue]: Its body with ``fixed`` for every tied parameter.
    """
    text = canonical_json(dump_body(document)).decode()
    text = re.sub(r',"sigma_withheld":"tied"', "", text)
    text = re.sub(r'"reason":"tied"', '"reason":"fixed"', text)
    assert "tied" not in text
    body = _JSON.validate_json(text)
    schema = _JSON.validate_json((_HISTORY / "modelled_result-2-0-1.schema.json").read_bytes())
    Draft202012Validator(schema).validate(_envelope(body))
    return body


def _envelope(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"doc_type": "modelled_result", "schema_version": "2-0-1", "body": body}


def test_the_word_changes_the_digests_of_a_fit_with_a_tie(fit: FitResult) -> None:
    now = _stored(fit)
    then = ModelledResult.model_validate(_before(now))
    assert content_hash(then) != content_hash(now)
    assert result_digest(then) != result_digest(now)
    assert values_digest(then) != values_digest(now)
    assert {p.name for p in then.parameters if p.sigma_withheld} == set()


def test_a_fit_without_a_tie_keeps_the_digests_it_always_had() -> None:
    """The preimage is written out here: the tag, the type and the body, with nothing changed."""
    untied = MODEL.model_copy(update={"ties": ()})
    made = _stored(fit_spectrum(FitRequest(model=untied, data=spectrum(0))))
    assert {p.name for p in made.parameters if p.sigma_withheld} == set()
    then = ModelledResult.model_validate(_before(made))
    body = b"modelled_result\n" + canonical_json(dump_body(made))
    expected = "sha256:" + hashlib.sha256(b"spectrafit/result/v1\n" + body).hexdigest()
    assert result_digest(made) == result_digest(then) == expected
    assert values_digest(made) == values_digest(then)


def test_every_reason_counts_for_the_answer() -> None:
    """No two words for a missing sigma are one word for a digest, in either list of a fit."""

    def digests(uncertain: str, withheld: str | None) -> tuple[str, str]:
        row: dict[str, JsonValue] = {
            "name": "x",
            "sigma": {"kind": "no_sigma", "reason": uncertain},
        }
        parameter: dict[str, JsonValue] = {"name": "x", "value": 1.0}
        if withheld is not None:
            parameter["sigma_withheld"] = withheld
        body: dict[str, JsonValue] = {
            "parameters": [parameter],
            "uncertainty": [{"method": "t0_covariance", "parameters": [row]}],
        }
        kind = "modelled_result"
        return result_digest_of_body(kind, body), body_digest(kind, body)

    words = ("fixed", "tied", "at_bound", "no_covariance", "rank_deficient")
    made = [digests(one, other) for one in words for other in (None, *words)]
    assert len({result for result, _ in made}) == len(made)
    assert len({values for _, values in made}) == len(made)


SATELLITE: Final = GaussianPeak(
    id="s", amplitude=_held(0.1), center=_held(7123.0), sigma=_held(1.8)
)
PROFILED: Final = next(
    qualified(peak, "center") for peak in parent.MODEL.components if isinstance(peak, GaussianPeak)
)
PROJECT_MODEL: Final = FitModel(
    components=(
        *parent.MODEL.components,
        SATELLITE,
    ),
    ties=_ties("g", "s", 4.5),
)
OFFSET: Final = ConstantBackground(id="held", c=_held(0.0))
HELD_MODEL: Final = PROJECT_MODEL.model_copy(
    update={"components": (*PROJECT_MODEL.components, OFFSET)}
)
"""The same with one parameter that was set, so a fit of it has both words."""
FOLLOWERS: Final = _names(SATELLITE)
HELD: Final = qualified(OFFSET, "c")


def _source() -> LonghandSource:
    return LonghandSource.model_validate({"path": parent.DATA, "options": parent.OPTIONS})


def _put(store: ObjectStore, made: ModelledResult) -> str:
    """Store a result in the place of the one made now, as the version before stored it.

    Args:
        store (ObjectStore): The store, which holds ``made``.
        made (ModelledResult): The result made now.

    Returns:
        str: The content id of the older one, the only one left.
    """
    body = _before(made)
    content_id = content_hash(ModelledResult.model_validate(body))
    path = store.object_path(content_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(_envelope(body)))
    store.object_path(content_hash(made)).unlink()
    return content_id


@pytest.fixture(params=[(), (PROFILED,)], ids=["plain", "profile"])
def old(tmp_path: Path, request: pytest.FixtureRequest) -> tuple[ProjectSession, str]:
    """Commit a tied fit and leave it as the version before stored it.

    Returns:
        tuple[ProjectSession, str]: The project, opened again, and the id of the fit.
    """
    (tmp_path / "data").mkdir()
    (tmp_path / parent.DATA).write_text(parent.data_file(), encoding="ascii", newline="\n")
    sf.init_project(tmp_path)
    session = sf.open_project(tmp_path)
    path = ProjectPath.model_validate(parent.DATA)
    (raw,) = sf.read(path=path, options=parent.OPTIONS, project=session).content_ids
    made = sf.fit(source=raw, model=PROJECT_MODEL, project=session, profile=request.param)
    assert made.result_id is not None
    sf.commit(target=made.result_id, project=session)
    stored = session.store.fetch(made.result_id, REGISTRY)
    assert isinstance(stored, ModelledResult)
    assert {p.name for p in stored.parameters if p.sigma_withheld == "tied"} == {*_names(SATELLITE)}
    return sf.open_project(tmp_path), _put(session.store, stored)


def test_a_result_stored_before_reads_unchanged(old: tuple[ProjectSession, str]) -> None:
    session, target = old
    document = session.store.fetch(target, REGISTRY)
    assert isinstance(document, ModelledResult)
    assert content_hash(document) == target
    assert not [p.name for p in document.parameters if p.sigma_withheld]
    assert result_digest(document) == session.store.stored_answer(target)


def test_a_result_stored_before_does_not_come_out_of_a_replay(
    old: tuple[ProjectSession, str],
) -> None:
    """The replay says ``tied``, so it is another answer. The stored fit stays as it is."""
    session, target = old
    ids = session.store.ids()
    with pytest.raises(LineageError, match="not_reproducible"):
        sf.commit(target=target, project=session)
    assert session.runs.entries()[-1].status == "not_reproducible"
    assert session.store.ids() == ids
    assert content_hash(session.store.fetch(target, REGISTRY)) == target


def test_neither_a_check_file_nor_a_script_is_written_for_a_result_stored_before(
    old: tuple[ProjectSession, str],
) -> None:
    """The fit of today is not the stored one, so neither would ever reach its digest."""
    session, target = old
    refused = "not the one the stored result was made"
    with pytest.raises(VerificationRefusedError, match=refused):
        sf.close_report(target=target, sources=(_source(),), model=PROJECT_MODEL, project=session)
    with pytest.raises(LonghandRefusedError, match=f"{refused}|profile"):
        sf.export_longhand(
            target=target, sources=(_source(),), model=PROJECT_MODEL, project=session
        )


def test_a_fit_with_a_tie_is_committed_verified_and_exported_with_its_own_digest(
    tmp_path: Path,
) -> None:
    """What a user gets by making the check file and the script of an alpha again."""
    session, raw = _project(tmp_path)
    made = _committed(session, raw, PROJECT_MODEL)
    target, answer = content_hash(made), result_digest(made)
    assert "tied" in {p.sigma_withheld for p in made.parameters}
    closed = sf.close_report(
        target=target, sources=(_source(),), model=PROJECT_MODEL, project=session
    )
    script = tmp_path / next(f.path for f in closed.files if f.path.endswith(".py"))
    assert answer in script.read_text(encoding="utf-8")
    ran = run_file(script)
    assert ran.returncode == 0, ran.stderr
    text = sf.export_longhand(
        target=target, sources=(_source(),), model=PROJECT_MODEL, project=session
    )
    (tmp_path / "longhand").mkdir(exist_ok=True)
    longhand = tmp_path / "longhand" / text.file_name
    longhand.write_text(text.text, encoding="utf-8")
    again = run_file(longhand)
    assert again.returncode == 0, again.stderr
    assert answer in again.stdout


def test_a_joint_fit_stored_before_is_read_and_does_not_come_out_of_a_replay(
    tmp_path: Path,
) -> None:
    """The position in each spectrum follows the field, so the stored fit said ``fixed`` for it."""
    sf.init_project(tmp_path)
    session = sf.open_project(tmp_path)
    sources = tuple(_store(session, (0.01, 0.02, 0.01)).values())
    center = qualified(JOINT_PEAK, "center")
    made = sf.joint(
        sources=sources,
        model=JOINT_MODEL,
        condition_ties=(ConditionTie(parameter=center, condition="field"),),
        project=session,
    )
    assert made.result_id is not None
    sf.commit(target=made.result_id, project=session)
    stored = session.store.fetch(made.result_id, REGISTRY)
    assert isinstance(stored, ModelledResult)
    assert len([p.name for p in stored.parameters if p.sigma_withheld == "tied"]) == 2
    target = _put(session.store, stored)
    assert target != made.result_id
    again = sf.open_project(tmp_path)
    then = again.store.fetch(target, REGISTRY)
    assert content_hash(then) == target
    assert result_digest(then) != result_digest(stored)
    assert values_digest(then) != values_digest(stored)
    with pytest.raises(LineageError, match="not_reproducible"):
        sf.commit(target=target, project=again)


def _reworded(body: dict[str, JsonValue], stated: dict[str, str], t0: dict[str, str]) -> None:
    """Write other reasons into the body of a stored fit, as somebody with an editor would.

    Args:
        body (dict[str, JsonValue]): The body; changed in place.
        stated (dict[str, str]): The word of ``parameters`` by name; ``fixed`` leaves it out.
        t0 (dict[str, str]): The word of the uncertainty results by name.
    """
    for row in _objects(body["parameters"]):
        if (word := stated.get(str(row["name"]))) is not None:
            row.pop("sigma_withheld", None)
            if word != "fixed":
                row["sigma_withheld"] = word
    for result in _objects(body["uncertainty"]):
        for row in _objects(result["parameters"]):
            if (word := t0.get(str(row["name"]))) is not None:
                row["sigma"] = {"kind": "no_sigma", "reason": word}


_OBJECTS: Final[TypeAdapter[list[dict[str, JsonValue]]]] = TypeAdapter(list[dict[str, JsonValue]])


def _objects(value: JsonValue) -> list[dict[str, JsonValue]]:
    """Take a list of objects of a body, the same ones and no copies.

    Returns:
        list[dict[str, JsonValue]]: The objects.
    """
    assert isinstance(value, list)
    found = [entry for entry in value if isinstance(entry, dict)]
    assert _OBJECTS.validate_python(found) == found
    return found


_SWAPPED: Final = {HELD: "tied", **dict.fromkeys(FOLLOWERS, "fixed")}
_ONE_LEFT: Final = {FOLLOWERS[0]: "fixed"}
_WORDS: Final[dict[str, tuple[dict[str, str], dict[str, str]]]] = {
    "swapped": (_SWAPPED, _SWAPPED),
    "one of three told as before": (_ONE_LEFT, _ONE_LEFT),
    "the set one tied too": ({HELD: "tied"}, {HELD: "tied"}),
    "only the parameters told as before": (dict.fromkeys(FOLLOWERS, "fixed"), {}),
    "only the uncertainty told as before": ({}, dict.fromkeys(FOLLOWERS, "fixed")),
}
"""Edits of the words alone, no number: the word per parameter in the two lists of a fit."""


def _project(folder: Path) -> tuple[ProjectSession, str]:
    """Make a project and read its raw signal.

    Returns:
        tuple[ProjectSession, str]: The session and the content id of the signal.
    """
    (folder / "data").mkdir(parents=True)
    (folder / parent.DATA).write_text(parent.data_file(), encoding="ascii", newline="\n")
    sf.init_project(folder)
    session = sf.open_project(folder)
    path = ProjectPath.model_validate(parent.DATA)
    (raw,) = sf.read(path=path, options=parent.OPTIONS, project=session).content_ids
    return session, raw


def _committed(session: ProjectSession, raw: str, model: FitModel) -> ModelledResult:
    made = sf.fit(source=raw, model=model, project=session)
    assert made.result_id is not None
    sf.commit(target=made.result_id, project=session)
    stored = session.store.fetch(made.result_id, REGISTRY)
    assert isinstance(stored, ModelledResult)
    return stored


def _edited(made: ModelledResult, *words: dict[str, str]) -> ModelledResult:
    body = _JSON.validate_json(canonical_json(dump_body(made)))
    _reworded(body, *words)
    return ModelledResult.model_validate(body)


def _refused_everywhere(session: ProjectSession, edited: ModelledResult, model: FitModel) -> None:
    """Require that neither a commit nor a report takes a stored fit for the one it is not."""
    target = session.store.put(edited)
    with pytest.raises(LineageError, match="not_reproducible"):
        sf.commit(target=target, project=session)
    with pytest.raises(VerificationRefusedError, match="not the one the stored result was made"):
        sf.close_report(target=target, sources=(_source(),), model=model, project=session)
    assert session.runs.entries()[-1].status == "not_reproducible"


def test_a_stored_fit_with_other_words_is_refused_at_every_door(tmp_path: Path) -> None:
    """The numbers are all as they were; the digest alone tells that a word was changed."""
    session, raw = _project(tmp_path)
    made = _committed(session, raw, HELD_MODEL)
    for name, words in _WORDS.items():
        edited = _edited(made, *words)
        assert result_digest(edited) != result_digest(made), name
        _refused_everywhere(session, edited, HELD_MODEL)


def test_a_stored_fit_without_a_tie_that_says_tied_is_refused(tmp_path: Path) -> None:
    session, raw = _project(tmp_path)
    model = parent.MODEL.model_copy(update={"components": (*parent.MODEL.components, OFFSET)})
    made = _committed(session, raw, model)
    _refused_everywhere(session, _edited(made, {HELD: "tied"}, {HELD: "tied"}), model)


def test_an_older_fit_with_another_value_is_refused(old: tuple[ProjectSession, str]) -> None:
    """One digit at the end of a value is enough."""
    session, target = old
    document = session.store.fetch(target, REGISTRY)
    assert isinstance(document, ModelledResult)
    first, *others = document.parameters
    assert first.value is not None
    moved = first.model_copy(update={"value": first.value * (1.0 + 1e-15)})
    changed = document.model_copy(update={"parameters": (moved, *others)})
    assert changed.parameters[0].value != first.value
    _refused_everywhere(session, changed, PROJECT_MODEL)


def test_a_fit_is_not_committed_by_the_id_of_its_older_words(tmp_path: Path) -> None:
    """No fit is made again to look for it: the line of the fit records another id."""
    session, raw = _project(tmp_path)
    made = sf.fit(source=raw, model=PROJECT_MODEL, project=session)
    assert made.result_id is not None
    document = session.fetch(made.result_id)
    assert isinstance(document, ModelledResult)
    target = content_hash(ModelledResult.model_validate(_before(document)))
    with pytest.raises(LineageError, match="of the operation log records it") as told:
        sf.commit(target=target, project=sf.open_project(tmp_path))
    assert told.value.skipped == ()


def _frozen(document: ModelledResult) -> ExpectedAnswer:
    """Freeze a fit as the answer of a step list, written on another platform.

    Returns:
        ExpectedAnswer: The answer, whose last digest is that of its body.
    """
    whole = _JSON.validate_json(canonical_json(dump_body(document)))
    body = {key: value for key, value in whole.items() if key not in {"parents", "operation"}}
    digest = body_digest("modelled_result", body)
    return ExpectedAnswer(
        digest_format=VALUES_DIGEST_FORMAT,
        platform_class="there",
        roots=(digest,),
        steps=(digest,),
        final_doc_type="modelled_result",
        final_body=body,
    )


def _against_frozen(made: ModelledResult, frozen: ModelledResult, platform: str) -> _Final:
    """Compare a fit with the frozen answer of a step list that another platform wrote.

    Returns:
        _Final: The comparison.
    """
    return _compare_final(_small(), _frozen(frozen), made, platform)


@pytest.mark.parametrize(
    ("factor", "pointer"),
    [(1.0 + 1e-14, None), (1.01, "/parameters/0/value")],
    ids=["within the tolerance", "beyond the tolerance"],
)
def test_an_answer_is_compared_by_its_numbers_on_another_platform(
    fit: FitResult, factor: float, pointer: str | None
) -> None:
    made = _stored(fit)
    first, *others = made.parameters
    assert first.value is not None
    moved = first.model_copy(update={"value": first.value * factor})
    frozen = made.model_copy(update={"parameters": (moved, *others)})
    assert values_digest(frozen) != values_digest(made)
    found = _against_frozen(made, frozen, "here")
    assert (found.mismatch is None) is (pointer is None)
    assert (None if found.cross_class is None else found.cross_class.pointer) == pointer


@pytest.mark.parametrize("platform", ["here", "there"])
def test_a_frozen_answer_with_other_words_is_a_mismatch(fit: FitResult, platform: str) -> None:
    """With the tolerance of another platform too: a word has none."""
    made = _stored(fit)
    assert _against_frozen(made, made, platform).mismatch is None
    older = ModelledResult.model_validate(_before(made))
    edited = _edited(made, {TIED[0]: "fixed"}, {TIED[0]: "fixed"})
    for frozen in (older, edited):
        found = _against_frozen(made, frozen, platform)
        assert found.mismatch is not None
        assert (found.cross_class is None) is (platform == "there")


def test_a_step_list_whose_words_were_changed_alone_is_refused(fit: FitResult) -> None:
    """The digest beside the body still is that of the right words, and it now tells the two."""
    made = _stored(fit)
    answer = _frozen(made)
    changed = _frozen(_edited(made, {TIED[0]: "fixed"}, {TIED[0]: "fixed"}))
    _check_final_digest(_small().model_copy(update={"expected": answer}))
    damaged = answer.model_copy(update={"final_body": changed.final_body})
    with pytest.raises(ReplayArtefactError, match="not the digest of its final body"):
        _check_final_digest(_small().model_copy(update={"expected": damaged}))
