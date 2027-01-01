"""Write ``tests/data/model_1_project.json``: a project whose fits an older version committed.

An earlier version with `ModelledResult` 1-1-4 wrote the file, so the tests of the migration
read what that code left on disk and not a copy made by hand. The file is a fixture: a run of the
script with this version writes the present format, not that one. The script shows how the file was
made; here it is only imported, for `data_file`, `MODEL` and the names of the fits.

The data are multiples of 2^-10 on a grid of 0.25, so the binned signal is exact on every machine.
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import Final

import numpy as np
from pydantic import TypeAdapter

import spectrafit as sf
from spectrafit.fitting import FitSettings
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.regrid import BinFactor
from spectrafit.reading import ColumnsOptions
from spectrafit.steps.paths import ProjectPath

DATA: Final = "data/fe_k.dat"
OPTIONS: Final = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.2, min=0.0),
            center=ParameterSpec(value=7118.5),
            sigma=ParameterSpec(value=1.8, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)


def data_file() -> str:
    """Write a noisy Gaussian on a slope as two columns.

    Returns:
        str: The text of the file.
    """
    axis = 7100.0 + 0.25 * np.arange(160)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = values + np.random.default_rng(20261220).normal(0.0, 0.02, axis.size)
    exact = np.round(values * 1024.0) / 1024.0
    rows = [f"{x!r} {y!r}" for x, y in zip(axis.tolist(), exact.tolist(), strict=True)]
    return "\n".join(["# energy intensity", *rows]) + "\n"


def write(output: Path) -> None:
    """Make the project in a scratch folder, commit two fits and bundle its files, caches aside.

    The fit of the raw signal takes the default settings, the fit of the binned signal names the
    solver ``lm`` and both its options.

    Args:
        output (Path): The bundle to write.
    """
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch) / "project"
        (root / "data").mkdir(parents=True)
        (root / DATA).write_text(data_file(), encoding="ascii", newline="\n")
        sf.init_project(root)
        session = sf.open_project(root)
        path = ProjectPath.model_validate(DATA)
        (raw,) = sf.read(path=path, options=OPTIONS, project=session).content_ids
        binned = sf.regrid(
            source=raw, method="bin_mean", target=BinFactor(factor=(2,)), project=session
        ).content_id
        lm = TypeAdapter(FitSettings).validate_python(
            {"solver": "lm", "max_iterations": 150, "tolerance": 1e-9}
        )
        fits = {
            "trf": sf.fit(source=raw, model=MODEL, project=session).result_id,
            "lm": sf.fit(source=binned, model=MODEL, settings=lm, project=session).result_id,
        }
        for target in (binned, *fits.values()):
            assert target is not None
            sf.commit(target=target, project=session)
        files = {
            file.relative_to(root).as_posix(): file.read_text(encoding="utf-8")
            for file in sorted(root.rglob("*"))
            if file.is_file() and file.parent.name != "cache"
        }
    bundle = {"raw": raw, "binned": binned, "fits": fits, "files": files}
    output.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
