"""The rules for the workflows of this repository, each with a planted violation.

`GOOD` keeps every rule: a test job and an upload job. Each case changes one place of it, so the one
finding it gives comes from that change alone.
"""

import shutil
from pathlib import Path
from typing import Final

import pytest

from tools.check_workflows import (
    ACCEPTED,
    FOLDER,
    NAMED,
    NAMED_REQUIRED,
    Finding,
    Rule,
    check_text,
    index_hosts,
    is_accepted,
    main,
    missing_files,
    workflow_files,
)

pytestmark = [pytest.mark.terminal_output]

REPO: Final = Path(__file__).resolve().parents[1]
SHA: Final = "0123456789abcdef0123456789abcdef01234567"
GOOD: Final = f"""\
name: Tests
on:
  pull_request:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        part: [1, 2]
    steps:
      - uses: actions/checkout@{SHA}  # v7.1.0
        with:
          persist-credentials: false
      - name: Run
        if: github.event_name == 'push'
        env:
          PART: ${{{{ matrix.part }}}}
          GH_TOKEN: ${{{{ secrets.GITHUB_TOKEN }}}}
          PAGE: https://pypi.org/simple/
        run: python -m tools.suite_parts 2 "$PART"
  upload:
    needs: test
    runs-on: ubuntu-latest
    environment: testpypi-dev
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@{SHA}  # v8
        with:
          name: dist
          path: dist
      - run: sha256sum --check --strict SHA256SUMS
      - uses: pypa/gh-action-pypi-publish@{SHA}  # v1.13.0
        with:
          repository-url: https://test.pypi.org/legacy/
"""
CHECKOUT: Final = f"actions/checkout@{SHA}  # v7.1.0"
DOWNLOAD: Final = f"      - uses: actions/download-artifact@{SHA}  # v8\n"
SUMS: Final = "sha256sum --check --strict SHA256SUMS"
TOP: Final = "permissions:\n  contents: read\njobs:"
RUN: Final = 'run: python -m tools.suite_parts 2 "$PART"'
PAGE: Final = "https://pypi.org/simple/"
IMAGE: Final = f"docker.io/library/alpine@sha256:{'0' * 64}"
UPLOAD: Final = "    environment: testpypi-dev\n"


def _rules(text: str, hosts: tuple[str, ...] = ()) -> list[Rule]:
    return [finding.rule for finding in check_text("a.yml", text, hosts)]


def test_a_workflow_that_keeps_every_rule_has_no_finding() -> None:
    assert check_text("a.yml", GOOD, ("packages.example.net",)) == ()


@pytest.mark.parametrize(
    ("old", "new", "rule"),
    [
        pytest.param(f"checkout@{SHA}", "checkout@v7", "pinned", id="tag"),
        pytest.param(f"checkout@{SHA}", f"checkout@{SHA[:39]}", "pinned", id="39 digits"),
        pytest.param(f"checkout@{SHA}", f"checkout@{SHA}a", "pinned", id="41 digits"),
        pytest.param(f"checkout@{SHA}  # v7.1.0", f"checkout@{SHA}", "pinned", id="no version"),
        pytest.param("# v7.1.0", "# release/v1", "pinned", id="a branch as version"),
        pytest.param("runs-on: ubuntu-latest\n    strategy", "", "unreadable", id="broken"),
        pytest.param(TOP, "jobs:", "permissions", id="no rights named"),
        pytest.param(TOP, "permissions: read-all\njobs:", "permissions", id="read-all"),
        pytest.param(TOP, "permissions: {}\njobs:", "permissions", id="no right"),
        pytest.param(
            TOP,
            "permissions:\n  contents: read\n  id-token: write\njobs:",
            "permissions",
            id="token for every job",
        ),
        pytest.param(
            "  test:\n", "  test:\n    permissions: write-all\n", "permissions", id="write-all"
        ),
        pytest.param(
            "  test:\n",
            "  test:\n    permissions:\n      contents: write\n",
            "permissions",
            id="a job that writes",
        ),
        pytest.param(
            "  test:\n", "  test:\n    secrets: inherit\n", "secret", id="secrets handed on"
        ),
        pytest.param("secrets.GITHUB_TOKEN", "secrets.OTHER", "secret", id="another secret"),
        pytest.param(
            "secrets.GITHUB_TOKEN", "secrets.GITHUB_TOKEN_2", "secret", id="a similar name"
        ),
        pytest.param("secrets.GITHUB_TOKEN", "toJSON(secrets)", "secret", id="all secrets"),
        pytest.param("secrets.GITHUB_TOKEN", "secrets['X']", "secret", id="a secret by index"),
        pytest.param(
            "if: github.event_name == 'push'", "if: secrets.X != ''", "secret", id="in a condition"
        ),
        pytest.param("  pull_request:\n", "  pull_request_target:\n", "trigger", id="target"),
        pytest.param(
            "  pull_request:\n", "  release:\n    types: [published]\n", "trigger", id="release"
        ),
        pytest.param("  pull_request:\n", "  workflow_run:\n", "trigger", id="after another run"),
        pytest.param("  pull_request:\n", "  issue_comment:\n", "trigger", id="a comment"),
        pytest.param('"$PART"', "${{ matrix.part }}", "run", id="expression in a script"),
        pytest.param(
            RUN,
            f"shell: ${{{{ matrix.shell }}}}\n        {RUN}",
            "run",
            id="in the shell of a step",
        ),
        pytest.param(
            "  test:\n",
            "  test:\n    defaults:\n      run:\n        shell: ${{ matrix.shell }}\n",
            "run",
            id="in the shell of a job",
        ),
        pytest.param(
            "  test:\n", "  test:\n    container: alpine:3\n", "pinned", id="image by a tag"
        ),
        pytest.param(
            "  test:\n",
            f"  test:\n    container:\n      image: a/b@sha256:{'0' * 63}\n",
            "pinned",
            id="image with 63 digits",
        ),
        pytest.param(
            "  test:\n",
            "  test:\n    container:\n      options: --privileged\n",
            "pinned",
            id="container without an image",
        ),
        pytest.param(
            "  test:\n",
            f"  test:\n    services:\n      a:\n        image: {IMAGE}\n      b: redis\n",
            "pinned",
            id="one service by its name",
        ),
        pytest.param(
            "  test:\n",
            "  test:\n    services: ${{ fromJSON(vars.X) }}\n",
            "pinned",
            id="services from outside",
        ),
        pytest.param(
            "repository-url: https://test.pypi.org/legacy/",
            "password: pypi-abc",
            "secret",
            id="a literal password",
        ),
        pytest.param(
            "repository-url: https://test.pypi.org/legacy/",
            "PassWord: pypi-abc",
            "secret",
            id="a password in another spelling",
        ),
        pytest.param(
            RUN, 'run: |\n          echo a\n          echo "${{github.ref}}"', "run", id="block"
        ),
        pytest.param(
            "persist-credentials: false", "persist-credentials: true", "checkout", id="kept"
        ),
        pytest.param("persist-credentials: false", "fetch-depth: 0", "checkout", id="not named"),
        pytest.param(RUN, "run: pip install --extra-index-url x y", "extra-index", id="option"),
        pytest.param("PAGE: ", "PIP_EXTRA_INDEX_URL: ", "extra-index", id="variable"),
        pytest.param("PAGE: ", "UV_INDEX: ", "extra-index", id="variable of uv"),
        pytest.param("PAGE: ", "PIP_FIND_LINKS: ", "extra-index", id="variable for links"),
        pytest.param(RUN, "run: pip install --extra-index x y", "extra-index", id="shortened"),
        pytest.param(RUN, "run: pip install --extra-i=x y", "extra-index", id="shortened more"),
        pytest.param(RUN, f"run: pip install --extra {PAGE} y", "extra-index", id="shortened most"),
        pytest.param(RUN, f"run: uv sync --index {PAGE}", "extra-index", id="index of uv"),
        pytest.param(RUN, f"run: uv sync --index=a={PAGE}", "extra-index", id="named index"),
        pytest.param(
            RUN,
            f"run: |\n          uv sync --index \\\n            '{PAGE}'",
            "extra-index",
            id="two lines",
        ),
        pytest.param(RUN, f"run: pip install --find-links {PAGE} y", "extra-index", id="links"),
        pytest.param(
            RUN, f"run: pip install --find={PAGE} y", "extra-index", id="links, shortened"
        ),
        pytest.param("https://pypi.org/", "https://packages.example.net/", "host", id="host"),
        pytest.param("https://pypi.org/", "https://pypi.org.example.net/", "host", id="suffix"),
        pytest.param("https://pypi.org/", "https://a@example.net/", "host", id="login"),
        pytest.param(
            "name: Tests", "name: https://packages.example.net/x", "host", id="another server"
        ),
        pytest.param(
            "name: Tests", "name: Tests  # see ssh://example.net/x", "host", id="in a comment"
        ),
    ],
)
def test_a_planted_violation_is_found(old: str, new: str, rule: Rule) -> None:
    assert GOOD.count(old) == 1
    assert _rules(GOOD.replace(old, new)) == [rule]


def test_every_use_of_an_action_needs_its_version() -> None:
    twice = GOOD.replace(DOWNLOAD, f"{DOWNLOAD}{DOWNLOAD}".replace("  # v8", "", 1))
    assert _rules(twice) == ["pinned"]


def test_an_action_in_another_spelling_of_yaml_is_found_too() -> None:
    text = GOOD.replace(CHECKOUT, f'"actions\\x2fcheckout@{SHA}"  # v7')
    assert _rules(text) == ["pinned"]


@pytest.mark.parametrize("uses", ["docker://alpine:3", "./.github/actions/set-up"])
def test_an_action_that_cannot_be_pinned_is_refused(uses: str) -> None:
    assert "pinned" in _rules(GOOD.replace(CHECKOUT, uses))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(DOWNLOAD, f"      - uses: {CHECKOUT}\n", id="checkout"),
        pytest.param(DOWNLOAD, f"      - uses: a/b@{SHA}  # v1\n", id="another action"),
        pytest.param(SUMS, "python scripts/x.py", id="a script"),
        pytest.param(SUMS, f"{SUMS} && sh x.sh", id="a script behind the comparison"),
        pytest.param(SUMS, f"|\n          {SUMS}\n          sh x.sh", id="a second line"),
        pytest.param("pypa/gh-action-pypi-publish@", "a/b@", id="no upload"),
    ],
)
def test_a_job_with_an_identity_token_only_uploads(old: str, new: str) -> None:
    assert GOOD.count(old) == 1
    found = _rules(GOOD.replace(old, new))
    assert "id-token" in found
    assert set(found) <= {"id-token", "checkout"}


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(SUMS, f"{SUMS}\n        shell: bash -c 'sh x.sh; . {{0}}'", id="shell"),
        pytest.param(SUMS, f"{SUMS}\n        shell: sh", id="another shell"),
        pytest.param(SUMS, f"{SUMS}\n        env:\n          BASH_ENV: x.sh", id="env of a step"),
        pytest.param(
            SUMS, f"{SUMS}\n        env:\n          UV_VERSION: x", id="any env of a step"
        ),
        pytest.param(SUMS, f"{SUMS}\n        continue-on-error: true", id="failure ignored"),
        pytest.param(SUMS, f"{SUMS}\n        if: false", id="step switched off"),
        pytest.param(SUMS, f"{SUMS}\n        working-directory: x", id="another folder"),
        pytest.param(SUMS, "sha256sum --check --strict --ignore-missing", id="option as file"),
        pytest.param(SUMS, 'echo "PATH=." >> "$GITHUB_ENV"', id="variables of later steps"),
        pytest.param(SUMS, 'echo . >> "$GITHUB_PATH"', id="path of later steps"),
        pytest.param(UPLOAD, f"{UPLOAD}    env:\n      LD_PRELOAD: x.so\n", id="env of the job"),
        pytest.param(UPLOAD, f"{UPLOAD}    container: {IMAGE}\n", id="container"),
        pytest.param(
            UPLOAD, f"{UPLOAD}    services:\n      a: {{ image: '{IMAGE}' }}\n", id="service"
        ),
        pytest.param(
            UPLOAD, f"{UPLOAD}    defaults:\n      run:\n        shell: sh\n", id="shell of the job"
        ),
        pytest.param(
            UPLOAD,
            f"{UPLOAD}    defaults:\n      run:\n        working-directory: x\n",
            id="folder of the job",
        ),
        pytest.param(TOP, f"defaults:\n  run:\n    shell: python\n{TOP}", id="shell of the file"),
        pytest.param(TOP, f"env:\n  PATH: .\n{TOP}", id="env of the file"),
        pytest.param(TOP, f"env: ${{{{ fromJSON(vars.X) }}}}\n{TOP}", id="env from outside"),
    ],
)
def test_nothing_reaches_into_a_job_with_an_identity_token(old: str, new: str) -> None:
    assert GOOD.count(old) == 1
    assert _rules(GOOD.replace(old, new)) == ["id-token"]


def test_an_expression_as_the_shell_of_the_file_breaks_two_rules() -> None:
    shell = "defaults:\n  run:\n    shell: ${{ github.head_ref }}\n"
    assert _rules(GOOD.replace(TOP, f"{shell}{TOP}")) == ["id-token", "run"]
    alone = f"on: push\n{shell}{TOP}\n  a:\n    steps:\n      - run: ls\n"
    assert _rules(alone) == ["run"]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(SUMS, f"{SUMS}\n        shell: bash", id="plain shell"),
        pytest.param(TOP, f"defaults:\n  run:\n    shell: bash\n{TOP}", id="plain shell for all"),
        pytest.param(TOP, f'env:\n  UV_VERSION: "1"\n  NODE_VERSION: "2"\n{TOP}', id="versions"),
        pytest.param("  test:\n", "  test:\n    env:\n      PATH: x\n", id="env of another job"),
        pytest.param("  test:\n", f"  test:\n    container: {IMAGE}\n", id="image by its digest"),
        pytest.param(RUN, f"shell: pwsh\n        {RUN}", id="shell of another job"),
        pytest.param(RUN, f"run: pip install --index-url {PAGE} x", id="one index"),
        pytest.param(RUN, "run: python -m tools.index_state core --index pypi", id="a name"),
        pytest.param(RUN, "run: uv sync --extra docs", id="an extra"),
        pytest.param(RUN, "run: echo no extra-index here", id="a word"),
        pytest.param(RUN, "run: pip install --find-links dist x", id="a folder"),
    ],
)
def test_a_harmless_use_is_no_finding(old: str, new: str) -> None:
    assert GOOD.count(old) == 1
    assert _rules(GOOD.replace(old, new)) == []


def test_a_reusable_workflow_is_pinned_unless_it_is_local() -> None:
    head = f"on: push\n{TOP}\n  a:\n    uses: "
    local = "./.github/workflows/tests.yml"
    assert _rules(f"{head}{local}\n") == []
    assert _rules(f"{head}o/r/.github/workflows/x.yml@{SHA}  # v1\n") == []
    assert _rules(f"{head}o/r/.github/workflows/x.yml@main\n") == ["pinned"]
    assert _rules(f"{head}{local}\n    permissions:\n      id-token: write\n") == ["id-token"]


@pytest.mark.parametrize(
    "on", ["release", "[push, release]", "pull_request_target", "[push, workflow_run]"]
)
def test_the_short_forms_of_an_event_are_read(on: str) -> None:
    text = GOOD.replace("on:\n  pull_request:\n  push:\n    branches: [main]\n", f"on: {on}\n")
    assert _rules(text) == ["trigger"]


def test_a_script_given_to_an_action_is_read_too() -> None:
    old = "          persist-credentials: false\n"
    text = GOOD.replace(old, f"{old}          script: use('${{{{ github.head_ref }}}}')\n")
    assert _rules(text) == ["run"]


def test_a_host_of_the_project_file_is_found_without_an_address_and_not_repeated() -> None:
    text = GOOD.replace("name: Tests", "name: Packages.Example.net")
    assert _rules(text) == []
    found = check_text("a.yml", text, ("packages.example.net",))
    assert [finding.rule for finding in found] == ["host"]
    assert "example" not in found[0].text.lower()


@pytest.mark.parametrize("text", ["", "a: [", "on: push\n", "on: push\njobs: {}\n", "- a\n"])
def test_a_file_that_is_no_workflow_is_a_finding(text: str) -> None:
    assert _rules(text) == ["unreadable"]


def test_the_hosts_come_from_the_index_tables(tmp_path: Path) -> None:
    project = tmp_path / "pyproject.toml"
    assert index_hosts(project) == ()
    project.write_text(
        '[[tool.uv.index]]\nurl = "https://Packages.example.net/simple"\n'
        '[[tool.uv.index]]\nurl = "https://test.pypi.org/simple"\n',
        encoding="utf-8",
    )
    assert index_hosts(project) == ("packages.example.net",)


def test_the_command_reads_every_workflow_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "a.yml").write_text(GOOD, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(GOOD.replace("# v8", ""), encoding="utf-8")
    (tmp_path / "notes.md").write_text("no workflow", encoding="utf-8")
    call = ["--project", str(tmp_path / "none"), str(tmp_path)]
    assert main(call, required=False) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("b.yaml: pinned: ")
    assert lines[1:] == ["2 workflow files, 1 findings"]
    (tmp_path / "b.yaml").unlink()
    assert main(call, required=False) == 0


def test_without_a_workflow_the_command_says_so_and_passes_until_the_names_are_required(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "workflows"
    assert main([str(folder)], required=False) == 0
    assert capsys.readouterr().out == f"no workflow file in {folder.as_posix()}\n"
    assert main([str(folder)], required=True) == 1
    said = capsys.readouterr().out
    for name in ("tests.yml", "testpypi-dev.yml", "release.yml", "review.yml"):
        assert f"{name}: missing: the file does not exist" in said


def test_a_named_file_that_is_not_there_is_named(tmp_path: Path) -> None:
    (tmp_path / "tests.yml").write_text(GOOD, encoding="utf-8")
    assert missing_files(tmp_path, NAMED) == ("testpypi-dev.yml", "release.yml", "review.yml")


def test_an_accepted_file_is_accepted_by_its_name_and_its_bytes_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The review of pull requests breaks the rules knowingly; any other form of it is refused."""
    assert set(ACCEPTED) == {"review.yml"}
    file = tmp_path / "review.yml"
    shutil.copyfile(REPO / FOLDER / "review.yml", file)
    call = ["--project", str(tmp_path / "none"), str(tmp_path)]
    assert main(call, required=False) == 0
    file.write_bytes(file.read_bytes() + b"# one more line\n")
    assert main(call, required=False) == 1
    assert "review.yml: trigger: issue_comment" in capsys.readouterr().out
    file.unlink()
    shutil.copyfile(REPO / FOLDER / "review.yml", tmp_path / "other.yml")
    assert main(call, required=False) == 1


@pytest.mark.structural
def test_every_workflow_of_this_repository_keeps_the_rules() -> None:
    hosts = index_hosts(REPO / "pyproject.toml")
    found: list[Finding] = []
    for path in workflow_files(REPO / FOLDER):
        if is_accepted(path):
            continue
        found += check_text(path.name, path.read_text(encoding="utf-8"), hosts)
    assert found == []


@pytest.mark.structural
def test_the_named_workflows_exist() -> None:
    """`NAMED_REQUIRED` is True, so each of the files has to be there."""
    missing = missing_files(REPO / FOLDER) if NAMED_REQUIRED else ()
    assert missing == ()
