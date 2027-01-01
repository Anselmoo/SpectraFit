"""Every dataclass is forbidden; Pydantic BaseModel only (CLAUDE.md).

ruff `banned-api` catches imports; this scan is the second layer and also catches
aliased use such as `import dataclasses as dc` followed by `@dc.dataclass`.
"""

from pathlib import Path

import pytest

from tools.check_no_dataclass import find_dataclass_uses, main

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN = {
    "stdlib_from_import": "from dataclasses import dataclass\n",
    "stdlib_module_import": "import dataclasses\n",
    "stdlib_alias": "import dataclasses as dc\n\n@dc.dataclass\nclass A:\n    x: int\n",
    "make_dataclass": "from dataclasses import make_dataclass\n",
    "pydantic_from_import": "from pydantic.dataclasses import dataclass\n",
    "pydantic_module": "from pydantic import dataclasses\n",
    "pydantic_attr": "import pydantic\n\n@pydantic.dataclasses.dataclass\nclass A:\n    x: int\n",
}


@pytest.mark.parametrize("source", FORBIDDEN.values(), ids=FORBIDDEN.keys())
def test_planted_dataclass_is_flagged(tmp_path: Path, source: str) -> None:
    module = tmp_path / "planted.py"
    module.write_text(source, encoding="utf-8")
    uses = find_dataclass_uses([tmp_path])
    assert len(uses) >= 1
    assert all(use.path == str(module) for use in uses)
    assert all(use.line >= 1 for use in uses)


FULLWIDTH = "\uff44\uff41\uff54\uff41\uff43\uff4c\uff41\uff53\uff53\uff45\uff53"


def test_fullwidth_identifier_is_flagged(tmp_path: Path) -> None:
    source = f"import {FULLWIDTH} as dc\n\n@dc.dataclass\nclass A:\n    x: int\n"
    assert "dataclasses" not in source
    (tmp_path / "planted.py").write_text(source, encoding="utf-8")
    uses = find_dataclass_uses([tmp_path])
    assert [(use.line, use.detail) for use in uses] == [(1, "import dataclasses")]


@pytest.mark.parametrize(
    "source",
    ["import dataclasses\ndef broken(:\n", "x = '\u00e9'\ndef broken(:\n"],
    ids=["names_dataclasses", "non_ascii"],
)
def test_a_parsed_file_that_does_not_parse_raises(tmp_path: Path, source: str) -> None:
    (tmp_path / "broken.py").write_text(source, encoding="utf-8")
    with pytest.raises(SyntaxError):
        find_dataclass_uses([tmp_path])


def test_an_ascii_file_without_the_word_is_not_parsed(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    assert find_dataclass_uses([tmp_path]) == ()


def test_basemodel_is_not_flagged(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text(
        "from pydantic import BaseModel\n\nclass A(BaseModel):\n    dataclass_like: int\n",
        encoding="utf-8",
    )
    assert find_dataclass_uses([tmp_path]) == ()


ALLOWED_WITH_THE_WORD = {
    "field": "from pydantic import BaseModel\n\nclass A(BaseModel):\n    dataclasses_seen: int\n",
    "string_and_comment": "x = 'import dataclasses'  # dataclasses\n",
    "other_attribute": "import other\n\ny = other.dataclasses\n",
    "pydantic_other_attribute": "import pydantic\n\ny = pydantic.dataclasses_like\n",
    "other_module": "from other import dataclasses\n",
}


@pytest.mark.parametrize("source", ALLOWED_WITH_THE_WORD.values(), ids=ALLOWED_WITH_THE_WORD.keys())
def test_parsed_source_that_only_mentions_the_word_is_not_flagged(
    tmp_path: Path, source: str
) -> None:
    assert "dataclasses" in source
    (tmp_path / "ok.py").write_text(source, encoding="utf-8")
    assert find_dataclass_uses([tmp_path]) == ()


def test_main_exit_code(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text("import dataclasses\n", encoding="utf-8")
    assert main([str(tmp_path)]) == 1
    (tmp_path / "bad.py").unlink()
    assert main([str(tmp_path)]) == 0


@pytest.mark.structural
def test_no_dataclass_anywhere() -> None:
    assert find_dataclass_uses([REPO / "src", REPO / "tools", REPO / "tests"]) == ()
