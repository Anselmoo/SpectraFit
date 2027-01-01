# Fit

The fit unit fits a model to a stored signal. The result holds the values, the uncertainties, the checks and the warnings.

## Example

```python
import numpy as np

x = np.linspace(0.0, 10.0, 101)
y = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
y += np.random.default_rng(7).normal(0.0, 0.02, x.size)
np.savetxt(
    "spectrum.csv", np.column_stack([x, y]), delimiter=",", header="energy,signal", comments=""
)

from pathlib import Path

import spectrafit as sf

sf.init_project(Path("."))
project = sf.open_project(Path("."))

options = {"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}
signals = sf.read(path="spectrum.csv", options=options, project=project)
source = signals.content_ids[0]

from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=1.0)),
        GaussianPeak(id="peak", amplitude=P(value=1.5), center=P(value=4.8), sigma=P(value=0.6)),
    )
)

proposal = sf.seed_peaks(source=source, project=project)
assert len(proposal.peaks.peaks) == 1

result = sf.fit(source=source, model=model, project=project)
values = {p.name: p.value for p in result.outcome.parameters}
assert result.outcome.success
assert abs(values["peak.center"] - 5.0) < 0.02
assert abs(values["peak.amplitude"] - 2.0) < 0.05
```

## Many spectra with one model

`run_batch` fits one model to many spectra. Each spectrum is fitted on its own; use `sf.joint` if parameters are shared. It is a Python function and not a step, so there is no `sf` command for it.

Each spectrum is a `BatchItem` with a label and the data. The labels must be unique and have 1 to 200 characters. `seed_policy` says where the start values come from:

- `"template"` (the default): the model's start values, the same for every spectrum.
- `"propose"`: the peaks of each spectrum are found first, and they give the start values. Use it when peaks move from spectrum to spectrum.

The data below are synthetic. Three spectra have a peak at different places, and one has no peak.

```python
import numpy as np

from spectrafit.fitting import FitData
from spectrafit.fitting.batch import BatchItem, results_csv, run_batch
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

x = np.linspace(0.0, 10.0, 101)


def spectrum(center, height, seed):
    noise = np.random.default_rng(seed).normal(0.0, 0.02, x.size)
    y = 1.0 + height * np.exp(-0.5 * ((x - center) / 0.5) ** 2) + noise
    return FitData(
        x=tuple(x.tolist()),
        y=tuple(y.tolist()),
        sigma=(0.02,) * x.size,
        axis_unit="eV",
        value_unit="a.u.",
    )


items = [
    BatchItem(label="peak-at-4.6", data=spectrum(4.6, 2.0, 1)),
    BatchItem(label="peak-at-5.0", data=spectrum(5.0, 2.0, 2)),
    BatchItem(label="peak-at-7.5", data=spectrum(7.5, 2.0, 3)),
    BatchItem(label="no-peak", data=spectrum(5.0, 0.0, 4)),
]
model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=1.0)),
        GaussianPeak(id="peak", amplitude=P(value=1.5), center=P(value=4.8), sigma=P(value=0.6)),
    )
)

as_given = run_batch(items, model)
proposed = run_batch(items, model, seed_policy="propose")
assert as_given.counts().total == 4
assert proposed.counts().ok == 3


def center(row):
    value = next(p.value for p in row.result.outcome.parameters if p.name == "peak.center")
    return value, row.result.sigmas.of("peak.center").shown


assert as_given.rows[2].status == "warning"
assert abs(center(as_given.rows[2])[0] - 7.5) > 1.0

for row, true in zip(proposed.rows[:3], (4.6, 5.0, 7.5)):
    value, sigma = center(row)
    assert row.status == "ok"
    assert abs(value - true) < 5 * sigma

last = proposed.rows[3]
assert last.status == "failed"
assert last.result is None
assert "no peak" in last.reason
```

With the template's start values the fit of the peak at 7.5 ends in the wrong place. It is marked `warning`, not stopped.

### Reading the table

`table.rows` has one row per spectrum, in the order of your items. `table.counts()` counts them by status:

- `ok`: there is a result, and no check that sets the status found a fault. Without a `sigma` in the data there is no chi-square to judge, so `ok` says nothing about the size of the noise.
- `warning`: there is a result with numbers, and `reason` says what is wrong with them. Read it before you use them. One reason is a chi-square that does not agree with the `sigma` you stated: then the `sigma` or the model is wrong, and so are the error bars. The fit itself is the same as without the warning. A spectrum without a peak can still give numbers.
- `failed`: there is no result. `reason` gives the error and the next step. The other spectra are fitted all the same.
- `cancelled`: only with `halt_on_error=True`: an earlier spectrum failed or was lost.
- `lost`: a worker process gave no answer.

`row.result` holds the values, the standard errors and the warnings, as for a single fit. It is `None` for `failed`, `cancelled` and `lost`.

The table lives in memory only. It is not stored in a project. To keep it, write it as CSV:

```python
from pathlib import Path

text = results_csv(proposed)
Path("batch.csv").write_text(text, encoding="utf-8")
assert text.startswith("index,label,run_id,status,reason,")
assert any(line.startswith("3,no-peak,") for line in text.splitlines())
```

The file has one line per parameter and per peak height, area and width (`kind` is `derived`). A spectrum without a result has one line without numbers. The columns for the standard error are `sigma` and `sigma_withheld`, the second giving the reason when there is none. For a parameter that was held at a value both are empty, and `vary` is `false`. A parameter that follows another one also has `vary` `false` and no `sigma`, and its `sigma_withheld` is `tied`. In `table.parameter_rows()` and in JSON the fields have the same names.

The last column, `row_count`, is the number of lines below the header. It is the same on every line. With it a file that was cut off, for example by a full disk, is noticed. pandas and spreadsheets read it as an ordinary column; leave it out of your sums.

`read_results_csv` in `spectrafit.fitting.batch` reads the text back into the same rows. It refuses a file that has more or fewer lines than `row_count` says, or the same line twice. Keep the file as it was written: a file that a spreadsheet program opened and saved again may not be readable. The same holds for pandas with its default settings: it writes `True` for `true`, which is refused, and it can change a label such as `007`. If you want to save the table again with pandas, read it with `pandas.read_csv(path, dtype=str, keep_default_na=False)`.

```python
from spectrafit.fitting.batch import read_results_csv

assert read_results_csv(Path("batch.csv").read_text(encoding="utf-8")) == proposed.parameter_rows()
```

### Dry run

`dry_run=True` fits nothing. It shows, for each spectrum, the patches that would change the start values of the model. With `seed_policy="propose"` these come from the peaks of the spectrum. With the default `"template"` there are none, and the model's own start values apply. A spectrum that cannot be seeded has a `reason`.

```python
plan = run_batch(items, model, seed_policy="propose", dry_run=True)
assert plan.rows[0].patches
assert plan.rows[3].reason is not None
assert run_batch(items, model, dry_run=True).rows[0].patches == ()
```

### A series of files

Often each spectrum is a file of its own, measured at one condition, such as a temperature. A file does not carry the condition into the table, so keep it yourself, by file name. The block writes four invented files, reads them, fits them, and writes a table and a figure of the peak position against the temperature.

```python
import csv

from spectrafit.fitting import fit_data_from_signal
from spectrafit.show.builders import parameter_series, series_item_from_row
from spectrafit.show.mpl import render

temperatures = {"t100.csv": 100.0, "t150.csv": 150.0, "t200.csv": 200.0, "t250.csv": 250.0}
for number, (name, kelvin) in enumerate(temperatures.items()):
    values = 1.0 + 2.0 * np.exp(-0.5 * ((x - 4.2 - 0.004 * kelvin) / 0.5) ** 2)
    values += np.random.default_rng(number).normal(0.0, 0.02, x.size)
    columns = np.column_stack([x, values])
    np.savetxt(name, columns, delimiter=",", header="energy,signal", comments="")

options = {"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}
files = []
for name in temperatures:
    signals = sf.read(path=name, options=options, project=project)
    for warning in signals.axis_warnings:
        print(warning.message)  # the axis may be the wrong column: look at this file first
    data = fit_data_from_signal(project.fetch(signals.content_ids[0]))
    files.append(BatchItem(label=name, data=data))

table = run_batch(files, model)
points = [series_item_from_row(row, "peak.center", temperatures[row.label]) for row in table.rows]

with open("series-table.csv", "w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["temperature_K", "file", "status", "center_eV", "standard_error_eV"])
    for row, point in zip(table.rows, points):
        error = point.sigma.value if point.sigma.kind == "sigma" else ""
        writer.writerow([point.condition, point.label, row.status, point.value, error])

figure = parameter_series(
    points,
    parameter_label="peak position",
    parameter_unit="eV",
    condition_label="temperature",
    condition_unit="K",
)
Path("series-trend.png").write_bytes(render(figure, "png"))

for point in points:
    assert point.status == "ok"
    assert abs(point.value - 4.2 - 0.004 * point.condition) < 5 * point.sigma.value
assert len(Path("series-table.csv").read_text(encoding="utf-8").splitlines()) == 5
```

`series_item_from_row` takes a row, the name of a parameter and the condition. A row without a result, or whose fit ended without success of the solver, becomes a failed item: the figure shows a note at its place and no point, and the table has no value for it. A row with the status `warning` for another reason is drawn as a point, so read its `reason`. A point without a standard error has no error bar, and a note says why. There is no report of a series: `sf report` does not take a batch table.

### Every row of a plane

`map_items` turns each row of a RIXS plane into an item for `run_batch`, and `map_fit_csv` writes the results with the incident energy of each row. The block makes a small plane with invented counts: an elastic line, and a loss at 2 eV that is strongest at an incident energy of 102 eV.

```python
from spectrafit.fitting.map_fit import map_fit_csv, map_fit_report, map_items
from spectrafit.modules.rixs_map import EnergyTransfer, energy_transfer_map
from spectrafit.reading.detector_map import DetectorTableOptions, read_detector_map

incident = 101.0 + 0.1 * np.arange(21)
emission = 98.0 + 0.1 * np.arange(61)
over_incident, over_emission = np.meshgrid(incident, emission, indexing="ij")
transfer = over_incident - over_emission


def bell(values, centre, width):
    return np.exp(-0.5 * ((values - centre) / width) ** 2)


expected = 30.0 + 200.0 * bell(transfer, 0.0, 0.15)
expected += 300.0 * bell(over_incident, 102.0, 0.4) * bell(transfer, 2.0, 0.25)
counts = np.random.default_rng(1).poisson(expected)
rows = [
    f"{energy:.1f} {point} " + " ".join(map(str, counts[point]))
    for point, energy in enumerate(incident)
]
text = "# energy point\n" + "\n".join(rows) + "\n"
options = DetectorTableOptions(
    incident_column="energy", step_column="point", calibration=(98.0, 0.1), noise="counts"
)
plane = read_detector_map(text.encode(), path="plane.dat", options=options).map

part = energy_transfer_map(plane, EnergyTransfer(step=0.1, lo=0.8, hi=3.0)).map
loss_model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=30.0)),
        GaussianPeak(id="loss", amplitude=P(value=150), center=P(value=1.9), sigma=P(value=0.3)),
    )
)
table = run_batch(map_items(part), loss_model)
assert table.counts().total == 21
assert table.counts().failed == 0
assert table.rows[0].status == "warning"
assert table.rows[10].status == "ok"
position = {p.name: p.value for p in table.rows[10].result.outcome.parameters}["loss.center"]
assert abs(position - 2.0) < 4 * table.rows[10].result.sigmas.of("loss.center").shown

report = map_fit_report(part, table)
Path("map-fit.csv").write_text(map_fit_csv(report), encoding="utf-8")
assert report.coordinates[0].name == "incident_energy"
assert abs(report.coordinates[0].values[10] - 102.0) < 1e-9
```

The file repeats the number of pixels in the column `pixel_count` and the number of lines in `row_count`. `read_map_fit_csv` reads the file back and refuses it if pixels or lines are missing.

Rows far from 102 eV hardly show the loss. Their fits have the status `warning`, so read `reason` before you use them.

`energy_transfer_map` cuts the plane down to the transfers from 0.8 to 3 eV, so the elastic line is left out. Its `step` must be the width of one pixel, and the steps of the incident energy must be whole pixels. Otherwise neighbouring points share noise: `map_items` refuses such a map, and `fit_image` gives wrong error bars.

Modules for single techniques, with their readers and starting values, are described on the page [Technique modules](../techniques.md).

## Fitting an edge

A step such as an absorption edge needs start values near the edge. `step_start` takes them from the data: the place and the width from the steepest slope, the height from the levels at both ends. The result holds a start value for `amplitude`, `center` and `sigma` of a step.

The example has a peak beside the edge. `step_start` knows nothing of that peak, so give the peak start values of your own, on the right side of the edge.

```python
import numpy as np

from spectrafit.fitting import FitData, FitRequest, fit_spectrum, step_start
from spectrafit.model.components import ArctanStep, ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

energy = np.linspace(7080.0, 7180.0, 251)
mu = 0.05 + 0.5 + np.arctan((energy - 7120.0) / 1.5) / np.pi
mu += 0.4 * np.exp(-0.5 * ((energy - 7130.0) / 3.0) ** 2)
mu += np.random.default_rng(7).normal(0.0, 0.01, energy.size)

start = step_start(energy, mu)
assert abs(start.center.value - 7120.0) < 0.5

model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=float(mu[:10].mean()))),
        ArctanStep(id="edge", amplitude=start.amplitude, center=start.center, sigma=start.sigma),
        GaussianPeak(
            id="line",
            amplitude=P(value=0.3, min=0.0),
            center=P(value=7131.0, min=7122.0, max=7150.0),
            sigma=P(value=2.0, min=0.2, max=20.0),
        ),
    )
)
data = FitData(x=tuple(energy.tolist()), y=tuple(mu.tolist()), axis_unit="eV", value_unit="1")
result = fit_spectrum(FitRequest(model=model, data=data))

values = {p.name: p.value for p in result.outcome.parameters}
for name, true in (("edge.center", 7120.0), ("edge.sigma", 1.5), ("line.center", 7130.0)):
    assert abs(values[name] - true) < 5 * result.sigmas.of(name).shown
assert result.outcome.success
assert result.shown_warnings == ()
```

### A line that is steeper than the edge

`step_start` looks for the steepest rise in the data. A strong, narrow line beside the edge can rise more steeply than the edge itself. The start then lies on the line, and there is no warning. So check that `start.center` lies on the edge. If it does not, give `step_start` only the points around the edge, or write a start value of your own. The bounds of the center are then the ends of the points you gave.

```python
strong = mu + 3.0 * np.exp(-0.5 * ((energy - 7135.0) / 3.0) ** 2)
trapped = step_start(energy, strong)
assert abs(trapped.center.value - 7120.0) > 10.0  # on the line, not on the edge

around = energy < 7127.0
found = step_start(energy[around], strong[around])
assert abs(found.center.value - 7120.0) < 0.5
```

### What success means

`success` means that the solver stopped. It does not mean that this is the best fit. Here the same data are fitted from poor start values and without limits for the peak. The fit is a success too, but the peak is negative and far from its place:

```python
poor = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=0.05)),
        ArctanStep(id="edge", amplitude=P(value=1.0), center=P(value=7110.0), sigma=P(value=1.5)),
        GaussianPeak(id="line", amplitude=P(value=0.3), center=P(value=7150.0), sigma=P(value=2.0)),
    )
)
wrong = fit_spectrum(FitRequest(model=poor, data=data))
ended = {p.name: p.value for p in wrong.outcome.parameters}
assert wrong.outcome.success
assert ended["line.amplitude"] < 0 and ended["line.center"] > 7150.0
assert "correlated_residuals" in {w.kind for w in wrong.shown_warnings}
```

So read the warnings, plot the curve over the data, and look whether each component lies where it belongs.

`step_start` refuses data without a clear edge, such as a flat line or a ramp, with a `SeedError`, and an axis that does not ascend: turn a descending axis and its values round first. A value that it returns is still no proof of an edge.

The height that `step_start` gives is positive for a rising edge. Use it as it is for `ArctanStep` and `TanhStep`. `ErfcStep` falls along the axis: change the sign of the height, and start the background at the level above the edge. The [table of all kinds](model.md#formula-amplitude-and-width-of-every-kind) says what each parameter means.

## Did the fit work?

`result.outcome.success` means only that the solver stopped, not that this is the best fit. A fit can end on the wrong line. So read `result.shown_warnings` too, or the report, which shows these warnings too and may add some of its own. `result.outcome.warnings` is only the part that comes from the solver.

## Read errors and covariances by name

`result.outcome.parameters` stands in the order of your model. `result.outcome.covariance` has an order of its own, mostly the alphabet. Never pair the two by position: read both by name. `result.sigmas.of(name).sigma` gives the error of a parameter or the reason why there is none, and `covariance.entry(name, other)` the covariance of two parameters. Only free parameters have a covariance. `entry` refuses the name of a fixed or tied one, and gives `None` for a parameter that ended on a bound: it was held there, which does not mean that it is known exactly. In both cases `sigmas.of(name)` gives the reason. A mistyped name is refused too, if possible with the name you may have meant.

```python
import numpy as np

from spectrafit.fitting import FitData, FitRequest, fit_spectrum
from spectrafit.model.components import FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

x = np.linspace(-6.0, 6.0, 161)
y = 2.0 * np.exp(-0.5 * ((x + 1.5) / 0.8) ** 2) + 1.0 * np.exp(-0.5 * ((x - 1.5) / 1.2) ** 2)
y += np.random.default_rng(5).normal(0.0, 0.02, x.size)
data = FitData(
    x=tuple(x.tolist()),
    y=tuple(y.tolist()),
    sigma=(0.02,) * x.size,
    axis_unit="eV",
    value_unit="a.u.",
)
two_peaks = FitModel(
    components=(
        GaussianPeak(id="p2", amplitude=P(value=1.8), center=P(value=-1.4), sigma=P(value=0.9)),
        GaussianPeak(id="p1", amplitude=P(value=1.1), center=P(value=1.4), sigma=P(value=1.0)),
    )
)
two = fit_spectrum(FitRequest(model=two_peaks, data=data))

covariance = two.outcome.covariance
assert two.outcome.parameters[0].name == "p2.amplitude"
assert covariance.names[0] == "p1.amplitude"

error = two.sigmas.of("p2.amplitude").sigma
assert error.kind == "sigma"
assert abs(error.value**2 / covariance.entry("p2.amplitude", "p2.amplitude") - 1.0) < 1e-9
assert covariance.entry("p2.amplitude", "p2.sigma") < 0.0
```

An error of kind `no_sigma` has no `value` but a `reason`. Without errors in the data, the shown error can differ from the root of the entry by a factor, `result.sigmas.factor`.

## The ratio of two areas

`result.area_ratio("p2", "p1")` divides the area of the first peak by the area of the second and gives the error of the ratio. The error knows that the two areas come from one fit and move together. Do not divide the heights to get a ratio of areas when the widths differ: in the example the heights have the ratio 2.0, the areas 1.33.

```python
ratio = two.area_ratio("p2", "p1")
assert ratio.sigma.kind == "sigma"
assert abs(ratio.value - 2.0 * 0.8 / (1.0 * 1.2)) < 3 * ratio.sigma.value
assert ratio.warnings == ()

heights = {p.name: p.value for p in two.outcome.parameters}
assert abs(heights["p2.amplitude"] / heights["p1.amplitude"] - 2.0) < 0.1
```

It works for the Gaussian, Lorentzian, pseudo-Voigt and Voigt peaks, also with tied widths and heights. Where there is no error, `ratio.sigma` has a `reason` instead of a `value`. If the ties of the model fix the ratio, the reason is `no_first_order_change`. If the second area is zero, there is no ratio either.

The error is meant as value ± error. The true spread of a ratio reaches further to one side, and `ratio.warnings` says when this matters:

- `denominator_badly_known`: the error of the second area is 20 % of that area or more. Put the peak you know better second. Where the 95 % interval of the ratio has no end, it has no error.
- `shifted_areas`: the fit warns that a height or a width behind one of the areas is shifted, mostly because peaks overlap. This happens also when the second area is known well, such as for a weak peak beside a strong one. The error can then be too small on one side. This was measured in simulated fits of two Gaussian peaks, one twice or four times as high as the other. At a distance of 1.5 `sigma` the 95 % interval held the true ratio in 71 to 95 % of the fits that gave an error, less with more noise. At 1 `sigma` it was only 21 to 63 %, and about half of the fits or more gave no error. The strong peak divided by the weak one is the worse of the two directions. The warning also comes in fits whose interval is right or nearly right: at 2.5 `sigma` in 58 % of the fits of one case, at 2 `sigma` in all fits of another. Fix or tie a width or a distance you know, or look at the profile intervals of the parameters.

One case has no warning. If ties make the ratio pass a largest or smallest value, it hardly changes near that value, and the error there is too small.

The ratio is worked out when you ask for it and is not stored.

## How strongly a parameter depends on the others

After each error, `sf fit fit`, `sf fit joint`, `sf show result`, the notebook view and the report show the `dependency` of the parameter on the other parameters that show an error, a number from 0 to just below 1. A parameter without an error is not counted among them. At 0 the others say nothing about it. Close to 1 the others can nearly replace it: if you change it, they can change too and give almost the same curve. This is no fault by itself. The parameters of close peaks often have more than 0.999, and the fit can still be precise. Whether a value is precise is what its error says. The number helps you choose which parameter to fix or tie when an error is too large. Where a parameter has no error, there is no number either, and the reason stands in its place; `not_resolved` means that the parameters are too close to dependent, or their derivatives not exact enough, to give a number. In the JSON of a fit the numbers are in `dependencies`. A report has them in its parameter table; there is no report of a joint fit.

## Errors of the data

SpectraFit reads given errors (`sigma`) as absolute, in the unit of the signal: if you know only their relative size, leave them out, and the scatter of the residuals then sets the scale of the error bars, or keep in mind that the error bars, AIC and BIC are only as right as the scale of these errors.

Read raw counts with `noise="counts"` in the read options and without a sigma column; both together are refused. The error of each point is then the square root of its count, at least 1, and the fit can warn with `low_counts`. The warning does not remove the problem: from a few counts on, a fitted background comes out about one count low, whatever its height. If the counts are high, the shift of a peak is small against its error bars, and the warning says so. If they are low, widths and areas can be wrong too. This is what 400 fits each of one isolated peak gave:

| Background and height of the peak, in counts | Mean error of the area | The same, divided by the error bar | 95 % interval holds the true area |
|---|---|---|---|
| 200 and 900 | below 0.1 % | 0.03 to 0.05 | in 95 % |
| 6 and 27 | 1.5 % too large | 0.35 | in 90 % |
| 3 and 15 | 1.5 % too small | 0.32 | in 88 % |

Do not leave the errors of counts out. The noise of counts is larger in a peak than beside it, and a fit without errors takes it as equal everywhere. Its error bars are then wrong, and in most fits with a strong peak on a low background it has the warning `correlated_residuals`, although neighbouring points are independent.

A file with a rounded column of square roots has the same shift, but without the warning.

## Errors of the axis are not taken into account

SpectraFit takes the values of the axis as exact. If they have errors of their own, the error bars of a fit are too small, and a fitted width comes out a little too large. Compare the error of the axis with the `sigma` of your peak, not with its full width at half maximum, which is 2.35 times as large. This is what 500 fits each of one Gaussian gave, with 121 points over 8 `sigma`, noise of 1 % of the height, and an error of its own for every axis value:

| Error of each axis value | 68 % interval holds the true position | the true width | Reduced chi-square |
|---|---|---|---|
| none | in 67 % | in 68 % | 1.0 |
| 2 % of `sigma` | in 52 % | in 55 % | 1.4 |
| 5 % of `sigma` | in 30 % | in 35 % | 3.7 |
| 10 % of `sigma` | in 17 % | in 18 % | 11.6 |

A reduced chi-square far above 1 can be the sign of it: from 5 % on, every one of these fits had the warning `chi2_inconsistent_with_sigma`, at 2 % about four in ten. This works only if you give the errors of the signal. Without them, at 5 %, the intervals held the true position in 53 % of the fits, and most fits had no warning.

Several peaks were not measured, nor a shift of the whole axis. Such a shift moves every position by the same amount, and no fit can see it.

## Noise of several spectra fitted together

`sf.joint` fits several spectra with one model. If the spectra have no errors (`sigma`), the fit estimates the noise from the scatter of the residuals. There are two ways, and the result says in `noise_model` which one was used:

- `noise_model="scale_per_spectrum"` (the default): every spectrum has its own noise. A quiet spectrum counts more than a noisy one, so the values differ a little from those of the other way, not only the error bars.
- `noise_model="common_scale"`: one noise for all spectra. Use it only if all spectra were measured in the same way. If one of two spectra has 1.5 times the noise of the other, the error bars of its own parameters, such as its height, are already too small, and those of the quiet spectrum are too large. The fit then has the warning `unequal_noise`. Outliers can cause it too, so look at the residuals first.

Parameters that all spectra share are less affected: with twice the noise in one of two spectra, their error bars were about right with both ways.

Share only what is really equal. If a shared parameter differs in one spectrum and the spectra have no errors, the default takes the misfit of that spectrum for noise and gives it little weight.

No warning tests whether a shared parameter is equal in all spectra. The warning `correlated_residuals` can be a sign of it, but it does not find every case, and the spectrum it names need not be the one that differs. We fitted three spectra of one line of width 0.75, with given errors of 1 to 6 % of the height and a shared position and width, and moved the line of the first spectrum. There were 40 fits for each shift:

- Moved by 0.02, which is six combined errors of the single fits: only 10 of 40 fits had the warning, and it mostly named a spectrum that was not moved. The shared position was 7.5 of its own error bars away from the position in the other two spectra.
- Moved by 0.05: all 40 fits had the warning, but each named the moved spectrum and one that was not moved. In 36 of them the one that was not moved looked worse.

So check it yourself: fit each spectrum alone and compare the values with their errors. If two values differ by more than about three times their combined error, the root of the sum of the two squared errors, do not share the parameter.

The default needs enough points. If a spectrum has fewer than two points more than its share of the parameters, or no noise at all, the fit is refused. Give errors for every spectrum, or use `common_scale`. With fewer than ten such spare points the fit has the warning `noise_scale_uncertain`, and its error bars are too small: with nine, a 95 % interval of a shared position held the true value in 90 % of the fits. The effect gets smaller with more points per spectrum and larger with more spectra. It is small from about 18 spare points on with two spectra, 24 with five and more than 30 with twenty. Between ten and these numbers there is no warning.

Without errors the fit takes the noise as equally large everywhere in a spectrum. Raw counts are not like that: where there are more counts there is more noise. With about 1 to 5 counts per point the error bar of a height was too small, also in a fit of one spectrum: intervals of 68 % and 95 % held the true value in only 38 to 47 % and 69 to 78 % of the fits. No warning says so.

A message names a spectrum by the mark of its parameters, such as `s2` for `p_s2.amplitude`, and by the start of its content id. The marks follow the order of the content ids, not the order you gave. `sf fit joint` shows the label and the file instead, if the project knows them; a signal without a label is named by its place in `--sources`, such as `signal 2 of --sources`. The start of the content id stays if neither is known: with `--selection`, or if the list comes from a file.

## When a joint fit loses a spectrum

A joint fit can fit most spectra well and still miss the line of one: its peak shrinks to nothing or runs away. If the curve of a spectrum is then no better than a constant, the fit is mostly no success; the exceptions stand below. `outcome.success` is `False`, and the warning `engine_not_converged` names the spectrum. The values that belong only to this spectrum mean nothing then. Check the shared values too, because this spectrum took part in the fit and can pull them. If no spectrum is described, the shared values mean nothing either. Fit this spectrum alone to see whether the model and the start values suit it, and look whether the curve follows the line: such a fit is often a success without finding the line. Then fit all again with start values nearer to the lines, or leave the spectrum out.

This check has limits:

- If the spectra share both the centre and the width of the line, no spectrum is judged. A spectrum whose curve is worse than a constant then still belongs to a fit that is a success. In our simulated fits the warning `correlated_residuals` came each time.
- A weak line, with a height of 2 to 3 times the noise, is mostly not found as lost.
- Spectra with few points are not judged. With 20 or 24 points nothing was judged in simulated fits.
- If the lost spectrum has a background of its own, the fit mostly still counts as a success, because the background makes the curve better than a constant. Give the height of the peak a minimum of 0 if it cannot be negative. With a constant background the lost spectrum is then found. With a sloping background many cases still stay hidden. So look at the residuals of each spectrum and at the warning `correlated_residuals`, which names the spectrum too.
- A flat spectrum without a line can be called lost by mistake. With independent noise this did not happen in simulated fits. With smoothed data, or noise that is correlated from point to point for another reason, it often does: where neighbouring points had a correlation of 0.7, about 30 to 60 of 100 flat spectra were called lost, and with 0.9 up to 64 of 100. The minimum of 0 for the height, which helps to find a lost spectrum beside a constant background, makes this false alarm more frequent. Without that minimum, a constant background of its own prevented it in these fits.

## Limits of a tied parameter

A parameter that follows another one by a tie can have a `min` and a `max` of its own. The fit varies only the free parameters inside their limits, so it can only check a tied one at the end. If it ends outside, the fit is refused with a `FitError`. The error names the parameter, its value, the limit and the parameter it is tied to. Limit the free parameter behind the tie so that the tied one stays inside, change the limit, or remove the tie and let the parameter vary. If you only remove the tie, the parameter stays fixed at its start value. In a batch only the spectrum concerned fails.

A fit can end inside the limit and still be close to it. A [profile interval](assess.md#profile-intervals) then tries values beyond the limit, and these trial fits are refused too. The interval stays open on that side, with `profile_not_closed` and `profile_refit_failed`, and the `next:` line names the tied parameter, its limit and what to do.

[Show a stored result](project.md#show-a-stored-result) says what happens to a stored result of a fit that this version refuses.

## Lines that follow a measured condition

The block fits four invented spectra together. The first line moves with the magnetic field by 0.12 eV per tesla. The second line stays. Below its header the table has a row with the field of each spectrum. `label_index` says which row that is, counted from 0 below the header, and `label_name` and `label_unit` name the condition.

```python
from spectrafit.fitting.types import ConditionTie
from spectrafit.show.builders import stacked_figure
from spectrafit.show.mpl import render

fields = (0.0, 1.0, 2.0, 3.0)
axis = np.linspace(700.0, 720.0, 201)
rng = np.random.default_rng(4)
columns = [axis]
for field in fields:
    first = 80 * np.exp(-0.5 * ((axis - 707.0 - 0.12 * field) / 0.9) ** 2)
    second = 40 * np.exp(-0.5 * ((axis - 710.0) / 1.2) ** 2)
    columns.append(100 + first + second + rng.normal(0.0, 4.0, axis.size))
np.savetxt(
    "series.csv",
    np.vstack([[0.0, *fields], np.column_stack(columns)]),
    delimiter=",",
    header="energy,s1,s2,s3,s4",
    comments="",
)

options = {
    "axis_unit": "eV",
    "value_unit": "a.u.",
    "table": {"delimiter": ",", "header_rows": 1},
    "label_index": 0,
    "label_name": "field",
    "label_unit": "T",
}
series = sf.read(path="series.csv", options=options, project=project)
model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=100)),
        GaussianPeak(id="a", amplitude=P(value=70), center=P(value=707.2), sigma=P(value=1)),
        GaussianPeak(id="b", amplitude=P(value=30), center=P(value=710.2), sigma=P(value=1)),
    )
)
joint = sf.joint(
    sources=series.content_ids,
    model=model,
    shared=("a.sigma", "b.center", "b.sigma"),
    condition_ties=(ConditionTie(parameter="a.center", condition="field", factor=0.12),),
    project=project,
)

assert joint.outcome.success
assert joint.shown_warnings == ()
values = {p.name: p.value for p in joint.outcome.parameters}
sigma = joint.sigmas.of("a_s0.center").shown
seen = []
for place, spectrum in enumerate(joint.request.spectra):
    field = spectrum.conditions[0].value
    seen.append(field)
    assert abs(values[f"a_s{place}.center"] - (707.0 + 0.12 * field)) < 4 * sigma
assert sorted(seen) == [0.0, 1.0, 2.0, 3.0]
assert abs(values["b.center"] - 710.0) < 4 * joint.sigmas.of("b.center").shown

figure = stacked_figure(joint, order_by="field", x_label="energy", y_label="signal")
Path("series.png").write_bytes(render(figure, "png"))
```

You give the `factor` of a `ConditionTie`; the fit does not find it. If it is wrong, the lines do not fit the spectra, so look at the warnings and the residuals. Only the position of `a` in the spectrum marked `s0` has an error bar. The positions in the other spectra follow from it. `s0` need not be the first column of the file, because the marks follow the order of the content ids. `joint.request.spectra[0].conditions` tells which spectrum it is.

In a joint fit a line can follow a condition of its spectrum, such as the magnetic field. The fit takes the condition as exact. If the condition has an uncertainty, the error bars leave it out and can be much too small. The fit then has the warning `condition_sigma_left_out`. It names the condition and says how far its uncertainty moves each line in one spectrum. The same holds for all positions on an energy-loss axis, because the zero of the axis is measured (`elastic_line`).

To get the true error, fit again with the condition of one spectrum moved by its uncertainty. Do this for each spectrum, and add the changes in quadrature to the error bar. On an energy-loss axis move every point of the axis of that spectrum by the same amount as its zero; if you move the condition alone, a line that is not tied to it does not change. `spectrafit.modules.stacked.fit_stacked` does this for you.

## Widths of a round peak in an image

`spectrafit.modules.image_fit.fit_image` can fit the angle of one peak in an image (`rotation="free"`). A round peak has no angle. If the two widths differ by less than five standard errors, the result has the warning `undetermined_rotation`, and the errors of the two widths are missing (`None`), because they would be too small. The errors of the height and the centre stay.

- If you know that the peak is round, or that it lies along the rows and the axis, use `rotation="none"`. This gives errors of the widths. For a peak that lies at an angle these widths and errors are wrong.
- With few counts the rule also takes away errors that were right: in about 15 of 100 images at 100 counts in the top, and in about 30 of 100 at 30 counts. More counts help.
- Close to the limit the rule does not catch every case. If the two widths differ by only a little more than five standard errors, their true difference is probably smaller, and their errors can be too small.

## Limits for RIXS planes and loss axes

SpectraFit does not warn in all of these cases, so check them yourself.

- **The elastic line must be in the data.** `calibrate_detector` looks for lines that move with the incident energy and takes the one at the highest energy for the elastic line. If the elastic line was blocked or masked, that is a loss line, and the axis is wrong by the energy of that loss, often some eV. Compare the axis with one line whose energy you know.
- **A loss close to the elastic line shifts the zero.** If a weak loss line lies about two full widths from the elastic line, `find_elastic_line` can be off by 1 to 2 % of the full width of the elastic line, and the error it shows is too small. That is about 4 meV for a line 0.35 eV wide and up to 20 meV for one of 1.2 eV. If this matters for your loss energies, fit the elastic line and the loss line together in one model.
- **A normalised plane has one more error.** If you fit a height in a cut at constant incident energy of a normalised plane, the error of the divisor is not in the error of the height. `CutReport.scale_sigma` gives it as a fraction; add it in quadrature. Positions and widths are not touched. A height after normalising is relative to the highest value in the window (`divisor="max"`, the default) or to the mean of the window (`"mean"`), with the background included. The mean depends on the width of the window. The highest value is too high on average when the counts are few, so the heights come out too low.
- **A normalised plane does not warn about low counts.** The fit of a normalised cut has no `low_counts` warning, but a weak background still comes out too low: in a test 2.06 instead of 3 counts. Fit the raw cut, and then divide the heights by the divisor. The raw fit has the same shift, but it has the warning.
- **The fit of one spectrum leaves out the error of the zero.** `sf.fit` of a single spectrum on an energy-loss axis takes the zero as exact and does not warn. Add the uncertainty of the condition `elastic_line` in quadrature to the error bar of every position.
- **Such fits cannot be stored in a project yet.** `sf.commit` refuses a fit of RIXS cuts and of spectra that SpectraFit itself put on a loss axis. A file that already holds a loss axis is not affected. The result stays usable in Python.

## Peaks in an image

`fit_image` (in Python, `spectrafit.modules.image_fit`) fits two-dimensional Gaussian peaks to an image. It warns in many cases where the fit does not describe the image, but not in all. A fit without a warning can still be clearly wrong, so check these cases yourself.

`fit_image` has no shape for the elastic line of a RIXS plane. So cut the plane down first, and give the background. This block goes on from the plane in [Every row of a plane](#every-row-of-a-plane):

```python
from spectrafit.fitting.engine import PeakShape
from spectrafit.modules.image_fit import ImageFit, fit_image

start = PeakShape(amplitude=200, row_centre=102.2, axis_centre=1.8, row_width=0.5, axis_width=0.3)
image = fit_image(part, ImageFit(peaks=(start,)), background=30.0)
assert image.success
assert image.warnings == ()
peak = image.peaks[0]
height, row_centre, axis_centre, row_width, axis_width = image.sigma[0]
assert abs(peak.amplitude - 300.0) < 4 * height
assert abs(peak.row_centre - 102.0) < 4 * row_centre
assert abs(peak.axis_centre - 2.0) < 4 * axis_centre
assert abs(peak.row_width - 0.4) < 4 * row_width
assert abs(peak.axis_width - 0.25) < 4 * axis_width
```

- **The background is not fitted.** Without `background` it is taken as 0. If the image has one, the fit fails or misfits. So read `success` and the warnings.
- **Only raw counts have the right error bars.** The default `weights="counts"` takes the values for raw counts. For an averaged, regridded or flat-fielded image, also one binned by the mean, the error bars are wrong: 2 times too large for the mean of 4 scans, and 4 times for the mean of 16. Fit the raw counts or the sum of the scans. `weights="sigma"` is not a safe way out: with few counts it gave widths that were 2 or more error bars too small.
- **A second peak beside the first.** If a weaker peak lies beside the fitted one along a row or a column, the centre and the widths can be wrong by many error bars without a warning. In a test with a neighbour of 30 % of the height this happened in 12 of 100 images at 100 counts in the top, and in 31 of 100 at 10 counts. If a neighbour is possible, fit again with a second peak that starts there. If its height is more than five times its error, keep it. If it is less, or the second peak gets no errors, the image does not decide, and a neighbour is still possible. A sign of a neighbour is one width that is larger than you expect while the other is right; in the test it was about a third too large.
- **A flat top.** If the real peak is flatter at the top than a Gaussian, the height is wrong, mostly without a warning. The centre was right in our tests. Do not use the height or the widths of such a peak: `fit_image` has no shape for it.
- **Look at the residual image, but do not rely on it.** Subtract the fitted peaks and the background from the image, and sum the rest over about 5 x 5 points, because single points hide it in their noise. At 100 counts a missed neighbour shows there. At 30 counts or fewer it mostly does not, because the fitted peak grows wide and covers it.
- **Very few counts.** At about 10 counts in the top on an empty background the fit may not have settled. In about 1 of 100 images one more round changes a value by more than three error bars. Fit again with `refits=20`. If a value moves by more than its error, be careful with this fit: in our test about one in four of these was clearly wrong, some also after 20 rounds.
- **A fitted background.** `fit_surface` leaves out the region of the peak and carries the background on into it. If that region is large or reaches nearly to an edge of the image, the background takes a part of the peak with it. The warning `model_misfit` is then right: most of these fits have a wrong value, although the shape of the peak is right. Without the warning the error bars of the widths can still be too small. Leave out about three standard widths (`sigma`) to each side of the peak, not much more. Do not go much below that on a weak background, because the tails of the peak then count as background. If you have an image of the background alone, taken in the same way, and it is the same everywhere, give its mean as a constant: in our tests the error bars were then right.

## Commands

- `sf fit apply-patch`: change start values or add peaks in a model.
- `sf fit fit`: fit a stored signal with a model.
- `sf fit joint`: fit several stored signals together with one model. `--sources` is a list of names, content ids or both, such as `'["scan1", "scan2"]'`. See [Name a signal on the command line](prepare.md#name-a-signal-on-the-command-line).
- `sf fit seed-peaks`: propose start values for the peaks of a signal.

The MCP tools of this unit start with `fit_`.

### From a file to a fit with start values from the data

The example makes a file with synthetic data, reads it, seeds a template and fits it with `sf`
commands. `run_sf("...")` runs `sf` followed by those words, in the folder `commands`. In a shell
you type the same words after `sf`, and you save the output of a command to a file with `>`.

The template holds the background and the peak with rough start values. `seed-peaks` proposes
better start values as patches, and `apply-patch` puts them into the template. Keep the background
in the template: a peak that was seeded without one does not fit data that sit on an offset.

`seed-peaks` takes the name or the content id of a stored signal. `apply-patch` takes the list
under `patches` of the output of `seed-peaks`, not the whole output.

```python
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

folder = Path("commands")
folder.mkdir()
x = np.linspace(0.0, 10.0, 101)
y = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
y += np.random.default_rng(7).normal(0.0, 0.02, x.size)
np.savetxt(
    folder / "spectrum.csv",
    np.column_stack([x, y]),
    delimiter=",",
    header="energy,signal",
    comments="",
)
template = {
    "components": [
        {"kind": "constant", "id": "bg", "c": {"value": 1.0}},
        {
            "kind": "gaussian",
            "id": "peak",
            "amplitude": {"value": 1.0},
            "center": {"value": 4.0},
            "sigma": {"value": 1.0, "min": 0.01},
        },
    ]
}
(folder / "template.json").write_text(json.dumps(template))


def run_sf(words):
    environment = {**os.environ, "SPECTRAFIT_PROJECT": str(folder.resolve())}
    command = [sys.executable, "-m", "spectrafit", *shlex.split(words)]
    done = subprocess.run(command, cwd=folder, env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


run_sf("project init .")
options = '{"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}'
read = run_sf(f"read read --path spectrum.csv --options '{options}' --yes --json")
source = json.loads(read)["planned"]["signals"][0]["content_id"]

seed = run_sf(f"fit seed-peaks --source {source} --template @template.json --json")
(folder / "patches.json").write_text(json.dumps(json.loads(seed)["patches"]))
model = run_sf("fit apply-patch --template @template.json --patches @patches.json --yes --json")
(folder / "model.json").write_text(model)

fitted = run_sf(f"fit fit --source {source} --model @model.json --yes")
assert "peak.center: 5.00" in fitted
assert "peak.sigma: 0.50" in fitted
```

## Did the fit end in the right place?

A fit walks downhill from your start values. If they are far off, it can stop in the wrong valley,
for example on the small line beside the one you mean. It then still says `success`, and its error
bars look fine. After a single fit SpectraFit therefore repeats it from 8 other sets of start values
and warns when one of them ends clearly lower.

Here the start value 48 lies on the small line of the spectrum. The large line is at 40.

```python
import numpy as np

from spectrafit.fitting import FitData, FitRequest, check_starts, fit_spectrum
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)

x = np.linspace(0.0, 100.0, 201)
y = 0.1 + np.exp(-0.5 * ((x - 40.0) / 1.5) ** 2) + 0.3 * np.exp(-0.5 * ((x - 48.0) / 1.5) ** 2)
y += np.random.default_rng(0).normal(0.0, 0.02, x.size)
data = FitData(x=tuple(x), y=tuple(y), sigma=(0.02,) * x.size, axis_unit="eV", value_unit="counts")


def one_line(center, sigma):
    return FitModel(
        components=(
            ConstantBackground(id="background", c=ParameterSpec(value=0.1)),
            GaussianPeak(
                id="line",
                amplitude=ParameterSpec(value=0.5),
                center=ParameterSpec(value=center),
                sigma=ParameterSpec(value=sigma),
            ),
        )
    )


fit = fit_spectrum(FitRequest(model=one_line(48.0, 1.5), data=data))
assert fit.outcome.success

check = check_starts(fit)
assert "another start gives a clearly better fit" in check.better.text
assert round(check.better.positions[0].value) == 40
```

`check.better.text` says how much lower the other fit ends, where its lines are, and which start
values lead there. **The result you see is always the one from your own start values; it is never swapped.** To
take the better one, fit again from the values it names:

```python
center, sigma = (start.value for start in check.better.starts)
again = fit_spectrum(FitRequest(model=one_line(center, sigma), data=data))
assert again.outcome.rss < fit.outcome.rss - 10

assert check_starts(again).better is None
assert "found nothing clearly better" in check_starts(again).text
```

`fit_spectrum` itself never makes this check. `sf.fit`, `sf fit fit` and the tool `fit_fit` make it
for you:

- `sf.fit(...)` returns the fit with the outcome in `.start_check`, and a better start is the warning
  `better_start_found` in `.shown_warnings`. Switch it off with `sf.fit(..., start_check=False)`.
- The command `sf fit fit` prints the warning, or one line that begins with `other starts:`. With `--json` the
  warning goes to standard error. Switch it off with `--no-start-check`.
- `fit_fit` gives an agent the same text beside the result. Switch it off with
  `"start_check": false` beside `step`.

A report says it too. It makes the check when it is built, also for a stored result. The outcome is
not stored with the fit: with or without the check a fit has the same numbers and the same id. Only the
JSON of a report holds the warning.

**What is tried.** Each free position moves by up to 10 % of the axis range of the fitted points.
Each free width is multiplied by a factor between one half and two. All other start values stay, and
so do fixed values, ties and bounds. The 8 sets are always the same. The warning comes when the
lowest repeat has a chi2 more than 10 below that of your fit. Without errors on the data the noise is
estimated from the better fit. A repeat does not count when it fails, when a width ends at or below
zero, or when a peak ends narrower than one step of the axis, which is a fit of a single point.

**What it misses.** Nothing clearly better in 8 tries does not mean that there is no better fit. The
check was tested on 300 wrong fits of random spectra with 1 to 5 lines, with starts up to 10 % of the
axis range and a factor of 2 in width and height away. It missed 42 of them, one in seven. With starts
further off, up to 25 % of the axis range, it missed 61 of 300. With 5 lines and more it missed one in four, and the
line that says that nothing was found gives the rate for your number of free positions. Most of these fits had another warning, such as
`correlated_residuals`, so read all warnings. In 300 fits with a wrong line shape, wrong errors or correlated
noise it warned 3 times although the lines were in the right place. It misses more often:

- a line that starts far off;
- a wrong model: a missing line stays missing from every start;
- a wrong fit of a model with many lines. In our trials on spectra with 10 lines it missed 24 of 70
  wrong fits, and with 20 lines 6 of 10. From ten free positions on, the text says so;
- a line narrower than about one step of the axis, because such a repeat does not count;
- a start value for something other than a position or a width, such as an exponent or a decay time.
  A model with neither a free position nor a free width is not checked, and the text says that.

Many bad points beside each other can look like a line. Look at the better fit before you take it.

**What it costs.** With the repeats a single fit takes typically twice as long as without them. In one of four fits of our tests it was more than three times, and in single cases much more. That is why only single fits are checked: a series, a
watched folder and a joint fit are not, and where they show their result they say so. If the outcome
matters there, check one spectrum of the series as a single fit.

[Back to the start page](../index.md)
