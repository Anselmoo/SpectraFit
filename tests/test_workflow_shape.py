"""The guards of the three workflow files, so that none of them is removed unseen.

`tools.check_workflows` holds every workflow to general rules. The guards here belong to these three
files alone: which tag releases, what stands between a build and an upload, and which jobs block a
merge. Each case of `PLANTED` takes one guard away and must be named.
"""

import re
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, ConfigDict, Field

from tools.check_workflows import FOLDER, NAMED, PUBLISH, read_yaml

REPO: Final = Path(__file__).resolve().parents[1]
ARTIFACT: Final = "${{ needs.build.outputs.artifact-id }}"
APPROVED: Final = 'uv run python -m tools.compare_package {}--commit "$GITHUB_SHA" dist'
"""How a build is compared with its commit; the option names the rule for the version."""
RULES: Final = {"release.yml": "", "testpypi-dev.yml": "--development "}
DIGESTS: Final = "sha256sum dist/* | tee SHA256SUMS"
BETWEEN: Final = {
    "release.yml": (
        """\
set -euo pipefail
for index in testpypi pypi; do
  state=0
  uv run python -m tools.index_state compare --index "$index" dist || state=$?
  case "$state" in
    0) echo "$index holds these files already." ;;
    3) echo "$index lacks files of this version, and holds no other ones." ;;
    *) exit "$state" ;;
  esac
done
""",
        DIGESTS,
    ),
    "testpypi-dev.yml": (
        """\
set -euo pipefail
state=0
uv run python -m tools.index_state compare --index testpypi dist || state=$?
case "$state" in
  0) echo "TestPyPI holds these files already." ;;
  3) echo "TestPyPI lacks files of this version, and holds no other ones." ;;
  *) exit "$state" ;;
esac
""",
        DIGESTS,
    ),
}
"""The only scripts that may run between the comparison with the commit and the storing. They read
the built files and write none of them; another step, or another word in one, has to be named."""

METADATA: Final = "uv run poe check-metadata"
UPLOADER: Final = {
    "7245906fb61fa33a13554f9d5fb856fe61758086": {"twine": "7.0.0", "packaging": "26.2"},
}
"""What the pinned upload action installs, by its commit: ``requirements/runtime.txt`` there. With a
new pin read that file again, and give the task ``check-metadata`` the same versions."""

COMPARE: Final = "sha256sum --check --strict SHA256SUMS"
ON_MAIN: Final = "git merge-base --is-ancestor HEAD origin/main"
UPLOADS: Final = {
    "release.yml": {"publish-testpypi": "testpypi", "publish-pypi": "pypi"},
    "testpypi-dev.yml": {"publish": "testpypi-dev"},
}
"""The environment of every job that uploads, by file."""


class _Environment(BaseModel):
    """The environment of a job.

    Attributes:
        name (str): Its name.
    """

    model_config = ConfigDict(extra="ignore")

    name: str = ""


class _Matrix(BaseModel):
    """The matrix of a job.

    Attributes:
        part (tuple[str, ...]): The parts of the tests.
    """

    model_config = ConfigDict(extra="ignore")

    part: tuple[str, ...] = ()


class _Strategy(BaseModel):
    """The strategy of a job.

    Attributes:
        matrix (_Matrix): Its matrix.
    """

    model_config = ConfigDict(extra="ignore")

    matrix: _Matrix = _Matrix()


class _Step(BaseModel):
    """One step.

    Attributes:
        id (str): Its id.
        uses (str): The action.
        run (str): The script.
        condition (str | None): When it runs.
        ignored (str): Whether its failure is ignored.
        inputs (dict[str, str]): What the action gets.
        shell (str): The program that runs the script, if the step names one.
        env (dict[str, str]): The variables of the step.
    """

    model_config = ConfigDict(extra="ignore")

    id: str = ""
    uses: str = ""
    run: str = ""
    condition: str | None = Field(default=None, alias="if")
    ignored: str = Field(default="false", alias="continue-on-error")
    inputs: dict[str, str] = Field(default={}, alias="with")
    shell: str = ""
    env: dict[str, str] = {}


class _Job(BaseModel):
    """One job.

    Attributes:
        needs (str | tuple[str, ...]): The jobs before it.
        condition (str | None): When it runs.
        ignored (str): Whether its failure is ignored.
        environment (_Environment): Its environment.
        outputs (dict[str, str]): What it hands on.
        strategy (_Strategy): Its strategy.
        steps (tuple[_Step, ...]): Its steps.
    """

    model_config = ConfigDict(extra="ignore")

    needs: str | tuple[str, ...] = ()
    condition: str | None = Field(default=None, alias="if")
    ignored: str = Field(default="false", alias="continue-on-error")
    environment: _Environment = _Environment()
    outputs: dict[str, str] = {}
    strategy: _Strategy = _Strategy()
    steps: tuple[_Step, ...]

    def after(self) -> set[str]:
        """Name the jobs before this one.

        Returns:
            set[str]: The names.
        """
        return {self.needs} if isinstance(self.needs, str) else set(self.needs)


class _File(BaseModel):
    """One workflow file.

    Attributes:
        on (dict[str, str | dict[str, tuple[str, ...]]]): What starts it.
        jobs (dict[str, _Job]): Its jobs.
    """

    model_config = ConfigDict(extra="ignore")

    on: dict[str, str | dict[str, tuple[str, ...]]]
    jobs: dict[str, _Job]


def _upload_faults(name: str, jobs: Mapping[str, _Job]) -> Iterator[str]:
    """Check the environments, where the files of an upload come from and that they are compared.

    Yields:
        str: One name per guard that is gone.
    """
    uploading = {
        job: found.environment.name
        for job, found in jobs.items()
        if any(step.uses.startswith(PUBLISH) for step in found.steps)
    }
    if uploading != UPLOADS[name]:
        yield "environment"
    for job in uploading:
        done = [step.run or step.uses.partition("@")[0] for step in jobs[job].steps]
        if done != ["actions/download-artifact", COMPARE, PUBLISH]:
            yield "comparison before the upload"
    stored = [step for step in jobs["build"].steps if "/upload-artifact@" in step.uses]
    if [step.id for step in stored] != ["artifact"] or jobs["build"].outputs.get(
        "artifact-id"
    ) != "${{ steps.artifact.outputs.artifact-id }}":
        yield "artifact of the build"
    for job in jobs.values():
        fetched = [step.inputs for step in job.steps if "/download-artifact@" in step.uses]
        if any(inputs != {"artifact-ids": ARTIFACT} for inputs in fetched):
            yield "download"
        if fetched and "build" not in job.after():
            yield "download without the build"


def _commit_faults(name: str, steps: tuple[_Step, ...]) -> Iterator[str]:
    """Check that the built files are compared with the commit, and stored as they were compared.

    Yields:
        str: One name for each of the two guards that is gone.
    """
    wanted = APPROVED.format(RULES[name])
    places = [index for index, step in enumerate(steps) if step == _Step(run=wanted)]
    build = [index for index, step in enumerate(steps) if "uv build" in step.run]
    stored = [index for index, step in enumerate(steps) if "/upload-artifact@" in step.uses]
    if not places or not build or not stored or not build[-1] < places[0] < stored[0]:
        yield "comparison with the commit"
    elif steps[places[0] + 1 : stored[0]] != tuple(_Step(run=run) for run in BETWEEN[name]):
        yield "step between the comparison and the storing"


def _metadata_faults(steps: tuple[_Step, ...], condition: str | None = None) -> Iterator[str]:
    """Check that the program that uploads reads the metadata of the built files before the upload.

    Args:
        steps (tuple[_Step, ...]): The steps of the job that builds.
        condition (str | None): The only condition the check may have.

    Yields:
        str: One name when that guard is gone.
    """
    build = [index for index, step in enumerate(steps) if "uv build" in step.run]
    wanted = _Step.model_validate({"run": METADATA, "if": condition})
    if not build or wanted not in steps[build[-1] + 1 :]:
        yield "metadata before the upload"


def _wheel_faults(steps: tuple[_Step, ...]) -> Iterator[str]:
    """Check that the wheel that is tested was compared with the commit right after its build.

    Yields:
        str: One name when that guard is gone.
    """
    build = [index for index, step in enumerate(steps) if "uv build" in step.run]
    wanted = {"run": APPROVED.format(""), "if": "runner.os == 'Linux'"}
    if len(build) != 1 or steps[build[0] + 1 : build[0] + 2] != (_Step.model_validate(wanted),):
        yield "comparison of the tested wheel"


def _release_faults(release: _File) -> Iterator[str]:
    """Check what starts a release and what stands before its build and its upload to PyPI.

    Yields:
        str: One name per guard that is gone.
    """
    if release.on != {"push": {"tags": ("v2.*",)}}:
        yield "tag"
    if "check-testpypi" not in release.jobs["publish-pypi"].after():
        yield "installation before PyPI"
    if release.jobs["publish-pypi"].condition is not None:
        yield "installation before PyPI"
    steps = release.jobs["build"].steps
    guard = [
        index
        for index, step in enumerate(steps)
        if f"if ! {ON_MAIN}; then" in step.run
        and "exit 1" in step.run
        and step.condition is None
        and step.ignored == "false"
    ]
    build = [index for index, step in enumerate(steps) if "uv build" in step.run]
    if not guard or not build or guard[0] > build[0]:
        yield "tag on main"


def _test_faults(jobs: Mapping[str, _Job]) -> Iterator[str]:
    """Check the parts of the tests and what the closing job waits for.

    Yields:
        str: One name per guard that is gone.
    """
    for job in jobs.values():
        counts = {
            int(count)
            for step in job.steps
            for count in re.findall(r"tools\.suite_parts (\d+)", step.run)
        }
        parts = [int(part) for part in job.strategy.matrix.part]
        if (counts or parts) and (counts != {len(parts)} or parts != [*range(1, len(parts) + 1)]):
            yield "parts"
    closing = jobs["all-checks"]
    blocking = {name for name, job in jobs.items() if job.ignored == "false"} - {"all-checks"}
    if closing.after() != blocking or closing.condition != "always()":
        yield "closing job"


def _faults(texts: Mapping[str, str]) -> list[str]:
    """Name every guard that is gone from the three files.

    Returns:
        list[str]: The names; empty when all are there.
    """
    files = {name: _File.model_validate(read_yaml(text)) for name, text in texts.items()}
    uploads = [fault for name in UPLOADS for fault in _upload_faults(name, files[name].jobs)]
    commits = [
        fault for name in RULES for fault in _commit_faults(name, files[name].jobs["build"].steps)
    ]
    return [
        *commits,
        *_release_faults(files["release.yml"]),
        *_test_faults(files["tests.yml"].jobs),
        *_wheel_faults(files["tests.yml"].jobs["wheel"].steps),
        *(f for name in RULES for f in _metadata_faults(files[name].jobs["build"].steps)),
        *_metadata_faults(files["tests.yml"].jobs["wheel"].steps, "runner.os == 'Linux'"),
        *uploads,
    ]


@pytest.fixture(scope="module")
def texts() -> dict[str, str]:
    """Read the three files.

    Returns:
        dict[str, str]: The content by name.
    """
    return {name: (REPO / FOLDER / name).read_text(encoding="utf-8") for name in NAMED}


@pytest.mark.structural
def test_the_three_files_hold_every_guard(texts: dict[str, str]) -> None:
    assert _faults(texts) == []


BY_NUMBER: Final = f"artifact-ids: {ARTIFACT}"

STORE: Final = "      - id: artifact\n"
NOT_BETWEEN: Final = "step between the comparison and the storing"

PLANTED: Final = (
    ("release.yml", 'tags: ["v2.*"]', 'tags: ["v*"]', "tag"),
    ("release.yml", 'tags: ["v2.*"]', 'tags: ["v2.*"]\n    branches: [main]', "tag"),
    ("release.yml", "name: testpypi\n", "name: pypi\n", "environment"),
    (
        "release.yml",
        "    environment:\n      name: pypi\n",
        "    x:\n      name: pypi\n",
        "environment",
    ),
    ("testpypi-dev.yml", "name: testpypi-dev\n", "name: testpypi\n", "environment"),
    ("release.yml", "[build, check-testpypi]", "[build]", "installation before PyPI"),
    (
        "release.yml",
        "needs: [build, check-testpypi]",
        "needs: [build, check-testpypi]\n    if: always()",
        "installation before PyPI",
    ),
    ("release.yml", BY_NUMBER, "name: distributions", "download"),
    ("release.yml", f"run: {COMPARE}", "run: ", "comparison before the upload"),
    ("testpypi-dev.yml", f"        run: {COMPARE}\n", "", "comparison before the upload"),
    ("release.yml", BY_NUMBER, f"{BY_NUMBER}\n          name: distributions", "download"),
    ("testpypi-dev.yml", BY_NUMBER, "pattern: dist*", "download"),
    ("testpypi-dev.yml", "needs: build\n", "needs: resolve\n", "download without the build"),
    ("release.yml", "- id: artifact\n", "- id: other\n", "artifact of the build"),
    ("release.yml", APPROVED.format(""), "true", "comparison with the commit"),
    (
        "release.yml",
        "        run: " + APPROVED.format(""),
        "        if: false\n        run: " + APPROVED.format(""),
        "comparison with the commit",
    ),
    (
        "testpypi-dev.yml",
        "        run: " + APPROVED.format("--development "),
        "        continue-on-error: true\n        run: " + APPROVED.format("--development "),
        "comparison with the commit",
    ),
    (
        "testpypi-dev.yml",
        "tools.compare_package --development",
        "tools.compare_package",
        "comparison with the commit",
    ),
    (
        "testpypi-dev.yml",
        "      - id: artifact\n",
        "      - run: uv build\n      - id: artifact\n",
        "comparison with the commit",
    ),
    ("release.yml", STORE, f"      - run: cp LICENSE dist/x\n{STORE}", NOT_BETWEEN),
    ("testpypi-dev.yml", STORE, f"      - run: cp LICENSE dist/x\n{STORE}", NOT_BETWEEN),
    ("release.yml", STORE, f"      - uses: some/action@v1\n{STORE}", NOT_BETWEEN),
    ("release.yml", "| tee SHA256SUMS", "| tee SHA256SUMS dist/x", NOT_BETWEEN),
    ("testpypi-dev.yml", 'echo "TestPyPI holds', 'touch dist/x; echo "TestPyPI holds', NOT_BETWEEN),
    (
        "release.yml",
        "      - name: Write the SHA-256",
        "      - run: uv version 2.0.0a9\n      - name: Write the SHA-256",
        NOT_BETWEEN,
    ),
    ("tests.yml", APPROVED.format(""), "true", "comparison of the tested wheel"),
    (
        "tests.yml",
        f"        if: runner.os == 'Linux'\n        run: {APPROVED.format('')}",
        f"        if: false\n        run: {APPROVED.format('')}",
        "comparison of the tested wheel",
    ),
    (
        "tests.yml",
        "      - name: The files must hold what this commit holds\n",
        "      - run: cp LICENSE x\n      - name: The files must hold what this commit holds\n",
        "comparison of the tested wheel",
    ),
    ("release.yml", METADATA, "true", "metadata before the upload"),
    ("testpypi-dev.yml", METADATA, f"{METADATA} || true", "metadata before the upload"),
    (
        "release.yml",
        f"        run: {METADATA}",
        f"        continue-on-error: true\n        run: {METADATA}",
        "metadata before the upload",
    ),
    ("tests.yml", METADATA, "true", "metadata before the upload"),
    (
        "release.yml",
        f"        run: {METADATA}",
        f'        shell: "true {{0}}"\n        run: {METADATA}',
        "metadata before the upload",
    ),
    (
        "release.yml",
        "        run: " + APPROVED.format(""),
        "        env: { PATH: x }\n        run: " + APPROVED.format(""),
        "comparison with the commit",
    ),
    ("release.yml", ON_MAIN, "true", "tag on main"),
    (
        "release.yml",
        "- name: The tagged commit must be on main\n",
        "- name: The tagged commit must be on main\n        if: false\n",
        "tag on main",
    ),
    (
        "release.yml",
        "- name: The tagged commit must be on main\n",
        "- run: uv build\n      - name: The tagged commit must be on main\n",
        "tag on main",
    ),
    ("tests.yml", "part: [1, 2, 3, 4, 5, 6, 7, 8]", "part: [1, 2, 3, 4, 5, 6, 7]", "parts"),
    ("tests.yml", "part: [1, 2, 3, 4, 5, 6, 7, 8]", "part: [1, 2, 3, 4, 5, 6, 7, 7]", "parts"),
    ("tests.yml", "tools.suite_parts 8", "tools.suite_parts 9", "parts"),
    ("tests.yml", "typescript, test, wheel]", "typescript, test]", "closing job"),
    ("tests.yml", "    if: always()\n", "", "closing job"),
    (
        "tests.yml",
        "  types:\n    name: Types and generated files\n",
        "  types:\n    name: Types and generated files\n    continue-on-error: true\n",
        "closing job",
    ),
)
"""File, text, what takes its first place, and the guard that is gone then."""


@pytest.mark.parametrize(("name", "old", "new", "gone"), PLANTED)
def test_a_guard_that_is_taken_away_is_named(
    texts: dict[str, str], name: str, old: str, new: str, gone: str
) -> None:
    assert old in texts[name]
    assert gone in _faults({**texts, name: texts[name].replace(old, new, 1)})


def test_the_metadata_are_checked_by_the_versions_that_upload(texts: dict[str, str]) -> None:
    """An older program at the upload can refuse a file that a newer one has accepted."""
    pins = {found for text in texts.values() for found in re.findall(rf"{PUBLISH}@(\w+)", text)}
    assert pins == set(UPLOADER)
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    task = str(project["tool"]["poe"]["tasks"]["check-metadata"]["shell"])
    for versions in UPLOADER.values():
        assert dict(re.findall(r"--(?:from|with) (\w+)==(\S+)", task)) == versions
    assert task.endswith(" twine check --strict dist/*.tar.gz dist/*.whl")
