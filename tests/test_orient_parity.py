"""The polars engine of `orient` gives the same face as the others.

The default engine is the pure-Python reference and pyarrow an optional
extra, so the parity runs over the reference, pyarrow and polars. "Bit for bit" compares each
float as its IEEE-754 binary64 pattern; model ``==`` is never used because NaN is unequal to
itself.
"""

import importlib.util
import itertools
import random
import shutil
import struct
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, get_args

import pytest
from pydantic import BaseModel

from spectrafit.project.uncertainty import SigmaMethod
from spectrafit.report.orient import (
    AXES,
    Engine,
    Levels,
    LongRow,
    LongTable,
    OrientSpec,
    PolarsExtraMissingError,
    WideTable,
    inverse_spec,
    orient,
    pivot,
    unpivot,
)

REPO: Final = Path(__file__).resolve().parents[1]
RUN: Final = "01JD0000000000000000000000"
METHODS: Final[tuple[SigmaMethod, ...]] = ("t0_covariance_scaled", "profile_likelihood")
WORDS: Final = ("ds", "Fe-Kα", "Δ", "日本語", "é", "naïve", "σ", "ds 1")
LATTICES: Final = 20
WIDE_SPECS: Final = [
    OrientSpec(face="wide", rows=order[:cut], cols=order[cut:])
    for order in itertools.permutations(AXES)
    for cut in range(len(AXES) + 1)
]


def _bits(value: object) -> object:
    """Make a dumped model comparable bit for bit.

    Args:
        value (object): A dumped model value.

    Returns:
        object: The value with each float as its ``<d`` bytes and each mapping as sorted pairs.
    """
    if isinstance(value, float):
        return struct.pack("<d", value)
    if isinstance(value, Mapping):
        return tuple((str(key), _bits(item)) for key, item in sorted(value.items()))
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(_bits(item) for item in value)
    return value


def _names(rng: random.Random, count: int, label: str) -> tuple[str, ...]:
    """Draw distinct labels, mixing ASCII and non-ASCII words.

    Args:
        rng (random.Random): The seeded generator.
        count (int): How many labels.
        label (str): A suffix that keeps the axes apart.

    Returns:
        tuple[str, ...]: ``count`` labels.
    """
    return tuple(f"{rng.choice(WORDS)}-{label}{index}" for index in range(count))


def _row(item: str, quantity: str, method: SigmaMethod, rng: random.Random) -> LongRow:
    sigma = rng.choice([0.01, float("nan"), -0.0, 0.0, 1e-300])
    return LongRow(
        item=item,
        quantity=quantity,
        sigma_method=method,
        value=rng.uniform(-1e3, 1e3),
        sigma=sigma,
        unit="eV",
        status="ok",
        provenance_id=RUN,
    )


def _lattice(seed: int) -> LongTable:
    """Build the synthetic lattice number ``seed``.

    It has 1 to 4 items, 1 to 4 quantities, one or both sigma methods, a share of empty groups,
    a failed item without a result in every third lattice, NaN sigmas and non-ASCII labels.

    Args:
        seed (int): The lattice number; the generator is seeded with it.

    Returns:
        LongTable: The lattice.
    """
    rng = random.Random(seed)  # noqa: S311  # seeded test data, not security
    items = _names(rng, rng.randint(1, 4), "i")
    quantities = _names(rng, rng.randint(1, 4), "q")
    methods = METHODS[: rng.randint(1, 2)]
    levels = Levels(items=items, quantities=quantities, sigma_methods=methods)
    failed = rng.choice(items) if seed % 3 == 0 else None
    rows: list[LongRow] = []
    for item in items:
        if item == failed:
            rows.append(
                LongRow(
                    item=item, unit="", status="failed", reason="no convergence", provenance_id=RUN
                )
            )
            continue
        for quantity, method in itertools.product(quantities, methods):
            if rng.random() < 0.25:
                continue
            rows.append(_row(item, quantity, method, rng))
    return LongTable(levels=levels, rows=tuple(rows))


def _lattices() -> list[LongTable]:
    return [_lattice(seed) for seed in range(LATTICES)]


def _same(left: BaseModel, right: BaseModel) -> bool:
    return type(left) is type(right) and _bits(left.model_dump()) == _bits(right.model_dump())


def _keyed(face: WideTable) -> list[tuple[tuple[str, ...], tuple[str, ...], object]]:
    """List the face's cells sorted by key.

    Args:
        face (WideTable): A face.

    Returns:
        list[tuple[tuple[str, ...], tuple[str, ...], object]]: Row key, column key and cell.
    """
    cells = [
        (rk, ck, face.cells[i][j])
        for i, rk in enumerate(face.row_keys)
        for j, ck in enumerate(face.col_keys)
    ]
    return sorted(cells, key=lambda cell: (cell[0], cell[1]))


def test_the_twenty_lattices_cover_the_named_cases() -> None:
    tables = _lattices()
    assert len(tables) == 20
    sigmas = [row.sigma for table in tables for row in table.rows if row.sigma is not None]
    assert any(sigma != sigma for sigma in sigmas)  # noqa: PLR0124  # NaN is the only self-unequal
    assert any(row.status == "failed" for table in tables for row in table.rows)
    assert any(
        len(table.rows) < len(table.levels.items) * len(table.levels.quantities) for table in tables
    )
    assert any(not label.isascii() for table in tables for label in table.levels.items)


@pytest.mark.parametrize("seed", range(LATTICES))
def test_polars_and_pyarrow_give_the_same_face_bit_for_bit(seed: int) -> None:
    table = _lattice(seed)
    for spec in WIDE_SPECS:
        arrow = orient(table, spec, engine="pyarrow")
        polars = orient(table, spec, engine="polars")
        reference = orient(table, spec)
        assert isinstance(arrow, WideTable)
        assert isinstance(polars, WideTable)
        assert _same(polars, arrow)
        assert _same(polars, reference)
        assert _keyed(polars) == _keyed(arrow)
        pairs = zip(itertools.chain(*polars.cells), itertools.chain(*arrow.cells), strict=True)
        assert all(left is right for left, right in pairs)
        assert _same(orient(polars, inverse_spec(table), engine="polars"), table)


def test_polars_keeps_a_lattice_without_rows_and_the_long_face() -> None:
    levels = Levels(items=("é",), quantities=("σ",), sigma_methods=METHODS)
    empty = LongTable(levels=levels, rows=())
    face = orient(empty, pivot(("item", "quantity")), engine="polars")
    assert isinstance(face, WideTable)
    assert face.cells == ((None, None),)
    assert orient(empty, unpivot(), engine="polars") is empty


def _fresh(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  # fixed argv, the interpreter running the tests
        [sys.executable, "-I", "-c", code], check=False, capture_output=True, text=True
    )


_BLOCK: Final = (
    "import sys\n"
    "class Block:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name.split('.')[0] in ('polars', 'pyarrow'):\n"
    "            raise ImportError(name)\n"
    "sys.meta_path.insert(0, Block())\n"
)
_LATTICE: Final = (
    "from spectrafit.report.orient import Levels, LongRow, LongTable, WideTable, orient, pivot\n"
    "row = LongRow(item='a', quantity='q', sigma_method='profile_likelihood', value=1.0,\n"
    "    sigma=0.1, unit='eV', status='ok', provenance_id='01JD0000000000000000000000')\n"
    "t = LongTable(levels=Levels(items=('a',), quantities=('q',),\n"
    "    sigma_methods=('profile_likelihood',)), rows=(row,))\n"
    "face = orient(t, pivot(('item',)))\n"
    "assert isinstance(face, WideTable) and face.cells == ((row,),)\n"
    "assert 'polars' not in sys.modules and 'pyarrow' not in sys.modules\n"
)


def test_without_the_extra_spectrafit_and_orient_work_and_polars_is_absent() -> None:
    """Fresh process, ``polars`` and ``pyarrow`` unimportable: the default engine still orients."""
    code = (
        _BLOCK
        + "import spectrafit\n"
        + _LATTICE
        + "from spectrafit.report.orient import PolarsExtraMissingError\n"
        + "try:\n"
        + "    orient(t, pivot(('item',)), engine='polars')\n"
        + "except PolarsExtraMissingError as error:\n"
        + "    print(error)\n"
        + "else:\n"
        + "    raise SystemExit('no error')\n"
        + "assert 'polars' not in sys.modules\n"
    )
    done = _fresh(code)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == (
        "the polars engine of orient needs polars, which the optional extra provides. "
        "Next step: pip install 'spectrafit[polars]'."
    )


def test_with_the_extra_installed_the_default_engine_still_leaves_polars_unimported() -> None:
    """The locked dev environment has polars; only an explicit engine imports it."""
    assert importlib.util.find_spec("polars") is not None
    done = _fresh("import sys\nimport spectrafit\n" + _LATTICE)
    assert done.returncode == 0, done.stderr


def test_polars_handles_an_axis_without_levels_like_the_other_engines() -> None:
    row = LongRow(item="é", unit="", status="failed", reason="no fit", provenance_id=RUN)
    table = LongTable(
        levels=Levels(items=("é",), quantities=(), sigma_methods=("profile_likelihood",)),
        rows=(row,),
    )
    for spec in WIDE_SPECS:
        faces = [
            orient(table, spec, engine=engine) for engine in ("reference", "pyarrow", "polars")
        ]
        assert all(_same(face, faces[0]) for face in faces)
        assert isinstance(faces[0], WideTable)
        assert faces[0].without_result == (row,)


def test_the_engine_names_are_the_three_engines() -> None:
    assert set(get_args(Engine.__value__)) == {"reference", "pyarrow", "polars"}
    assert issubclass(PolarsExtraMissingError, ImportError)


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel from a copy of the sources, so the working tree stays untouched.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the copy's folder.

    Returns:
        Path: The built wheel.
    """
    uv = shutil.which("uv")
    if uv is None:
        pytest.fail("uv is required to build the wheel")
    root = tmp_path_factory.mktemp("repo")
    for name in ("pyproject.toml", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "src"):
        source = REPO / name
        if source.is_dir():
            shutil.copytree(
                source, root / name, symlinks=True, ignore=shutil.ignore_patterns("__pycache__")
            )
        else:
            shutil.copy2(source, root / name)
    subprocess.run(  # noqa: S603  # fixed argv, uv resolved from PATH above
        [uv, "build", "--quiet", "--wheel", "--out-dir", str(root / "dist"), str(root)],
        check=True,
        capture_output=True,
    )
    (built,) = (root / "dist").glob("*.whl")
    return built
