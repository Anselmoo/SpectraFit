# SpectraFit 2

Every number SpectraFit gives you comes with the evidence to defend it, or a warning saying why you can't.

This is an alpha version (2.0.0a1). The alphas are called
2.0.0a1, 2.0.0a2 and so on, and the first beta is 2.1.0b1; there is no version 2.0.0 without a letter.

## SpectraFit 1

SpectraFit 1 is at its end of life: 1.5.3 is its last planned release. It stays on PyPI, and `pip install spectrafit` installs it until 2.1.0 is out.

SpectraFit 2 has no v1 to v2 migration.

The user documentation, with a tutorial and a manual, is in the folder `docs` of the source repository;
the installed package does not hold it.

## Install

From a checkout of this repository, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --no-dev
uv run --no-dev sf --help
uv run --no-dev sf --version
```

pip takes an alpha only when you name it. This line installs the alpha:

```bash
pip install "SpectraFit==2.0.0a1"
```

Without the version number pip installs version 1, and a normal update never moves you from version 1
to an alpha; `pip install --pre` does.

Without `--no-dev` uv also installs all development tools, about 1.3 GB more, and with them packages
of the extras below.

`sf --version` prints the version of SpectraFit and of `spectrafit-core`, one line each; give both when
you report a fault.

`sf` is the command-line tool. In Python, the library is `import spectrafit as sf`.

Some features need an optional extra. Add it to the install line, for example
`uv sync --locked --no-dev --extra hdf5`, and repeat `--extra` for each further one.

- `arviz`: export an uncertainty result for ArviZ and open it there. The export holds no posterior samples.
- `doe`: Sobol start points for a fit with many starts.
- `hdf5`: explain and read HDF5 and NeXus files.
- `image`: find start values for the peaks of an image, with `find_start_peaks` from
  `spectrafit.modules.image_start`.
- `pyarrow`: the pyarrow engine for the tables of a study of many fits.
- `polars`: the Polars engine for the same tables, as a second choice.
- `marimo`: a reactive marimo notebook.
- `pdf`: read parameter tables from PDF files. Reading scanned pages also needs the `tesseract`
  program, which is not included.

## First steps: from a data file to a report with a plot

SpectraFit reads a measured spectrum, fits the peaks you describe and writes a report with the plot,
the errors and the warnings.

Put the lines below into a file `first.py` in the folder of your data and run it there. After a pip
install that is `python first.py`; with a checkout, name its folder:

```bash
uv run --no-dev --project <folder of the checkout> python first.py
```

In a notebook, put them into cells; it works in the folder the notebook is in.

These lines make a file with two peaks, `sample.csv`, to try the way with. Leave them out if you have
a file of your own.

```python
import numpy as np

energy = np.linspace(700.0, 720.0, 401)
counts = 200.0 + 1800.0 * np.exp(-0.5 * ((energy - 707.0) / 0.9) ** 2)
counts += 900.0 * np.exp(-0.5 * ((energy - 711.5) / 1.1) ** 2)
rows = np.column_stack([energy, np.random.default_rng(7).poisson(counts)])
np.savetxt("sample.csv", rows, fmt="%g", delimiter=",", header="energy,counts", comments="")
```

The way itself makes the folder a project, reads the file, fits it from the start values you give, stores
the result and writes the report:

```python
import spectrafit as sf
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground
from spectrafit.model.components import ParameterSpec as P

sf.init_project(".")
project = sf.open_project(".")

table = {"delimiter": ",", "header_rows": 1}
options = {"axis_unit": "eV", "value_unit": "counts", "noise": "counts", "table": table}
sf.read(path="sample.csv", options=options, project=project)

background = LinearBackground(id="bg", slope=P(value=0.0), intercept=P(value=250.0))
first = GaussianPeak(id="p1", amplitude=P(value=1500.0), center=P(value=707.0), sigma=P(value=0.8))
second = GaussianPeak(id="p2", amplitude=P(value=1000.0), center=P(value=711.0), sigma=P(value=0.8))
model = FitModel(components=(background, first, second))

result = sf.fit(source="counts", model=model, project=project)  # the header of the column
sf.commit(target=result.result_id, project=project)
report = sf.write_report(project=project)
```

Your folder then holds:

```text
sample.csv
.spectrafit/          the project: data, results, how each was made; hidden, copy it along
report/
  report.html         open this one: the plot, the parameters with their errors, the warnings
  report.md
  report.ipynb
  report.json
  report.xlsx
  figure-1.png
  figure-1.pdf
  parameters.csv
  statistics.csv
  provenance.json     the versions the numbers were made with
  environment.lock
  annotations.jsonl   the notes of the project
  checksums.sha256
```

For a file of your own, change:

- `path`, the name of the file;
- `delimiter` and `header_rows`, how its columns are separated and how many lines stand above the numbers;
- `axis_unit` and `value_unit`; leave `"noise": "counts"` out unless the values are raw counts;
- `source="counts"`, the header of the column with the values. The first column is the axis, the others
  are signals;
- the peaks and their start values, read off your spectrum by eye.

To run it again with other start values, give the report a new folder name, such as
`sf.write_report(folder="report-2", project=project)`. An earlier report is never overwritten; without a
new name the last line stops and says so.

Someone may change a file of a report by mistake: `sha256sum -c checksums.sha256` in its folder names
every changed file (`shasum -a 256 -c checksums.sha256` on a Mac).

In the table of parameters, `dependency` goes from 0 to 1: close to 1, the other parameters can make up for a change of
this one, as slope and intercept do here. In a Jupyter notebook, run `%load_ext spectrafit.notebook` once;
results then show themselves as tables.

The same steps on the command line are `sf project init`, `sf read read`, `sf fit fit`, `sf project commit`
and `sf report write-report`. Each one prints what comes next, and shows its options with `--help`.

## What may change, and what is fixed from 2.1.0b1 on

Before 2.1.0b1 every name and every stored format may still change. A project may need the version that
made it, so write down the version with each project; `sf --version` prints it.

From 2.1.0b1, the first beta, on these names are fixed: the `sf` commands and their options, the functions of
`import spectrafit as sf`, the MCP tools, the words and field names in stored and exported files and in
results, and the settings. So are the five names that `spectrafit.modules` exports.

Everything else that is imported from below `spectrafit.`, such as `spectrafit.assess.series`, may move
or be renamed in any release. Some examples here need such imports; they are kept working with each
release. Technique modules written by others are not promised yet: the types that fill their slots may
still change. A stored field that no version writes yet may change until a version first writes it.

## A minimal fit in ten lines

The source repository, not the installed package, has a folder `examples/minimal_fit` with one fit of a
Gaussian peak, written twice: `minimal_fit.py` (10 lines of Python, run in an initialised project folder
that holds `spectrum.csv`) and `minimal_fit.toml` (8 lines of TOML, a recipe whose input is the raw signal
that `sf.read` stores for that CSV). The spectrum is computed, not measured. Every other value is a visible default. In a checkout,
`uv run --no-dev sf model show examples/minimal_fit/minimal_fit.toml --resolved --project <folder>` prints
the same spec with every default filled in; its SpecKey is the file's.
