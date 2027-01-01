# Show

The show unit builds figures. A figure is data first. You can then render it to PNG, SVG or PDF.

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

from spectrafit.show.builders import fit_figure
from spectrafit.show.mpl import render

result = sf.fit(source=source, model=model, project=project)
figure = fit_figure(result, x_unit="eV", y_unit="a.u.")
Path("fit.png").write_bytes(render(figure, "png"))
assert Path("fit.png").read_bytes().startswith(b"\x89PNG")
```

## Looking at the data

To look at a signal before any fit, draw what the project holds under its id. There is no `sf` command for this. This goes on from the example above:

```python
from spectrafit.show.builders import signal_figure

raw = signal_figure(project.fetch(source))
Path("signal.png").write_bytes(render(raw, "png"))
```

In a marimo notebook a cell runs again when a cell it depends on changes. A file is not a cell: after a data file changed on disk, run its read cell again.

## Plot styles

A figure can be drawn in one of three styles. Without a style nothing changes: the figure looks as before.

| Style | Form | Colours | Use it for |
|---|---|---|---|
| `scientific` | journal: 84 mm wide, 7 pt, thin axes, ticks inside | scientific style | papers |
| `scientific-spectrafit` | the same | SpectraFit | papers |
| `spectrafit` | 120 mm wide, 8 pt, light grid | SpectraFit | documentation, reports |

Pass the target of the style to any function that builds a figure. This goes on from the example above:

```python
from spectrafit.show.style import plot_target

figure = fit_figure(result, x_unit="eV", y_unit="a.u.", target=plot_target("scientific"))
Path("fit.pdf").write_bytes(render(figure, "pdf"))

wide = plot_target("scientific").model_copy(update={"width_mm": 174.0})
figure = fit_figure(result, x_unit="eV", y_unit="a.u.", target=wide)
Path("fit-wide.pdf").write_bytes(render(figure, "pdf"))
```

The same invented spectrum in the three styles:

![Fit of three peaks in the scientific style: black points, a vermilion model, dashed components](images/style-scientific.png)

![The same fit in the scientific form with SpectraFit colours: a blue model](images/style-scientific-spectrafit.png)

![The same fit in the SpectraFit style: wider, with a light grid](images/style-spectrafit.png)

The style belongs to the figure. So the static picture in a notebook and the files of a report bundle have it too. A figure in a scientific style has no SpectraFit logo and no SpectraFit font.

**Interactive figure.** It takes the colours and sizes of the style, not its fonts, ticks and grid. All styles draw the data in black for white paper, so the points are hard to see in a notebook with a dark theme. Use a light theme or the static picture there.

**Fonts.** The scientific form takes the first of Arial, Helvetica, Arimo, Liberation Sans and Nimbus Sans that is installed, the SpectraFit form takes IBM Plex Sans. If none is installed, the figure is drawn in DejaVu Sans, which always comes with matplotlib. So the same figure can look a little different on another computer. A figure without a style does not depend on the installed fonts.

**Colour-blind readers and grey print.** SpectraFit figures never tell two curves apart by colour alone: each also has its own dash or marker, or its name beside it. Keep it that way in your own figures, because the colours are not enough:

- The scientific colours have pairs that are hard to tell apart. For everyone: the two blues. With a red or green deficiency: vermilion and sand. With a blue deficiency: blue and green, green and light blue, purple and sand.
- The SpectraFit colours stay apart with each of the three deficiencies, some only just.
- In grey print most pairs look alike in both sets: 16 of 21 scientific pairs and 26 of 36 SpectraFit pairs.

## Several spectra in one figure

`fit_figure` draws the fit of one spectrum. For a joint fit (`sf.joint`) use `stacked_figure`, also in `spectrafit.show.builders`. It draws the spectra over each other, each with its curve, and the residuals below. Both draw the model from the first to the last fitted point, so a masked end of the spectrum does not widen the axis; `fit_figure(result, fitted_range=False)` draws it over the whole spectrum. With `order_by` the spectra are sorted by a condition, for example `order_by="field"`. The [fit chapter](fit.md) has a joint fit with such a figure.

## One parameter over many spectra

`parameter_series`, also in `spectrafit.show.builders`, draws one fitted parameter against a condition such as the temperature. The [fit chapter](fit.md) goes from several files to the table and this figure.

## A RIXS plane in both views

A RIXS plane can be drawn over the emission energy or over the energy transfer. Both pictures show the same counts. Draw both, because each one makes another kind of feature easy to see:

| Feature | Over the emission energy | Over the energy transfer |
|---|---|---|
| Elastic line | diagonal | level, at 0 |
| Loss at a fixed energy transfer | diagonal | level |
| Emission line at a fixed emission energy | level | diagonal |

`plane_figure` draws the axis that the plane has. A measured plane has the emission energy. `energy_transfer_map` gives the same plane over the energy transfer. The incident energy is on the x axis. To draw it upwards, pass `incident_axis="y"`: this turns the picture only, not the plane and not the cuts.

This example makes a small detector table with invented counts, reads it and draws both views:

```python
from pathlib import Path

import numpy as np

from spectrafit.modules.rixs_map import EnergyTransfer, MapCut, energy_transfer_map, plane_figure
from spectrafit.reading.detector_map import DetectorTableOptions, read_detector_map
from spectrafit.show.mpl import render

incident = 100.0 + 0.1 * np.arange(61)
emission = 95.0 + 0.1 * np.arange(111)
over_incident, over_emission = np.meshgrid(incident, emission, indexing="ij")
loss = over_incident - over_emission


def bell(values, centre, width):
    return np.exp(-0.5 * ((values - centre) / width) ** 2)


expected = 2.0 + 200.0 * bell(loss, 0.0, 0.2)
expected += 80.0 * bell(over_emission, 101.0, 0.3)
expected += 250.0 * bell(over_incident, 103.0, 0.6) * bell(loss, 2.0, 0.3)
counts = np.random.default_rng(7).poisson(expected)

names = "# energy point\n"
rows = [
    f"{energy:.1f} {point} " + " ".join(map(str, counts[point]))
    for point, energy in enumerate(incident)
]
table = (names + "\n".join(rows) + "\n").encode()

options = DetectorTableOptions(
    incident_column="energy", step_column="point", calibration=(95.0, 0.1), noise="counts"
)
plane = read_detector_map(table, path="plane.dat", options=options).map

row = MapCut(held="incident_energy", at=103.0)
by_emission = plane_figure(plane, [row, MapCut(held="emission_energy", at=101.0)])
Path("plane-emission.png").write_bytes(render(by_emission, "png"))

transfer = energy_transfer_map(plane, EnergyTransfer(step=0.1, lo=-1.0, hi=6.0)).map
by_transfer = plane_figure(transfer, [row, MapCut(held="energy_transfer", at=2.0)])
Path("plane-transfer.png").write_bytes(render(by_transfer, "png"))
assert transfer.axis_name == "energy_transfer"
```

The emission energy against the incident energy. The cuts are at 103 eV incident energy and at 101 eV emission energy:

![RIXS plane over the emission energy: the elastic line and the loss are diagonal, the emission line is level](images/plane-emission.png)

The energy transfer against the incident energy, from the same plane. The cuts are at 103 eV incident energy and at 2 eV energy transfer:

![The same RIXS plane over the energy transfer: the elastic line and the loss are level, the emission line is diagonal](images/plane-transfer.png)

Grey cells were not measured, or were measured only in part. To fit one row over the energy transfer, cut the measured plane with `MapCut(held="incident_energy", at=103.0, over_transfer=True)`. This cut does not regrid the axis, so its points stay independent.

A cut is not stored in the project, so `sf.fit` does not take it. Fit its signal with `fit_spectrum`. This goes on from the example above. In this row the loss line lies at a transfer of 2 eV, and the emission line lies on top of it:

```python
from spectrafit.fitting import FitRequest, fit_data_from_signal, fit_spectrum
from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P
from spectrafit.modules.rixs_map import cut_map

cut = cut_map(plane, MapCut(held="incident_energy", at=103.0, over_transfer=True))
model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=3.0)),
        GaussianPeak(id="elastic", amplitude=P(value=150), center=P(value=0), sigma=P(value=0.2)),
        GaussianPeak(id="loss", amplitude=P(value=250), center=P(value=1.8), sigma=P(value=0.3)),
    )
)
result = fit_spectrum(FitRequest(model=model, data=fit_data_from_signal(cut.signal)))

assert result.outcome.success
values = {p.name: p.value for p in result.outcome.parameters}
truth = {"elastic.center": 0.0, "loss.center": 2.0, "loss.amplitude": 330.0, "loss.sigma": 0.3}
for name, true in truth.items():
    assert abs(values[name] - true) < 4 * result.sigmas.of(name).shown
assert "low_counts" in {warning.kind for warning in result.shown_warnings}
```

The warning `low_counts` is right here: the background has only 2 counts, and its fitted value is too low. The [fit chapter](fit.md) fits a peak in a part of a plane, and every row of a plane.

A map made from another map says how it was made. The metadata item `map_definition` holds the parameters as JSON text: the step and the range of the energy transfer, the window and the divisor of a normalisation, the block size of a binning, the content ids of the dark and flat images, or the shape a line was straightened with. For the map above, `transfer.metadata.get("map_definition").value` is `{"hi":6,"lo":-1,"step":0.1}`. A spectrum taken from such a map carries this text on. It holds its own parameters beside it: a cut in `cut_definition`, a sum or mean over the map in `reduction_definition`. The exports to NeXus and to a long table do not hold this text. They name the content id of the map, and the stored map has it.

A map read by `read_detector_map` holds the name of the reader and its options in `read_definition`, the calibration included.

Known limit: the fit of an averaged map or cut gives no warning about low counts, also where the counts are really low. This holds for a table with several scans and for a cut with `combine="mean"` over several lines. Fit the sum instead: cut with `combine="sum"`, or sum the scans in the table before you read it. A sum made by `bin_map` or `reduce_map` does not help: it is no longer marked as counts, so its fit gives no such warning.

A normalised plane does not give this warning either, but the fitted background stays too low: in a test a background of 3 counts was read as 2.06. Fit the cut of the raw plane, and then divide the heights by the divisor of that row. The raw fit has the same shift, but it has the warning. `normalise_map` gives the divisors in `report.divisor`.

The coordinates, the axis and the conditions of a map need different names, and upper and lower case do not count: `T` for the temperature and `t` for the time are refused together, so write `temperature` and `time`.

## Commands

- `sf show result`: show a stored result of the project. The [project chapter](project.md) says how.

The figures have no `sf` command. Build them from Python. The MCP tools of this unit start with `show_`.

[Back to the start page](../index.md)
