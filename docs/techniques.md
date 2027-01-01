# Technique modules

A technique module collects what one kind of spectroscopy needs. It holds file readers, preparation recipes, starting values, report tables, example data and kernels, the line shapes that suit the technique. A module adds no fitting method of its own. Its parts are the settings of the normal steps, so you read, prepare and fit as always.

Four modules come with SpectraFit:

| Name | Technique |
|---|---|
| `xas` | X-ray absorption |
| `xes` | X-ray emission |
| `rixs` | Resonant inelastic X-ray scattering, 1-D cuts |
| `mossbauer` | Moessbauer spectroscopy of 57Fe |

`spectrafit.modules` has five names that are fixed from the first beta on: `TechniqueModule`, `module_entries`, `register_module`, `run_example` and `technique_module`. Everything deeper, for example the module files `spectrafit.modules.rixs_map` or `spectrafit.modules.mossbauer_sites`, can still change.

All example data here are synthetic. They are made from known values and are not measurements.

The code blocks of this page build on each other: run them from the top, in one session.

## What is installed

`module_entries` lists each module with its six parts. `run_example` reads, prepares and fits the example data of a module. Its `failures` are empty when the fitted values pass the module's own tests. The report table of the example is in `.reading`; each row has a `value`, a `sigma` and a `text` to quote.

```python
from spectrafit.modules import module_entries, run_example, technique_module

entries = {entry.name: entry for entry in module_entries()}
assert {"mossbauer", "rixs", "xas", "xes"} <= set(entries)
parts = {slot.slot: slot.entries for slot in entries["xas"].slots}
assert len(parts) == 6 and "gaussian" in parts["kernels"]
assert parts["readers"] == ("energy_mu_sigma",)
assert parts["example_data"] == ("cu_k_edge",)
```

## X-ray absorption (`xas`)

- **Reader** `energy_mu_sigma`: three columns separated by blanks: energy in eV, normalised absorption and its sigma. Lines that start with `#` are skipped.
- **Preparation** `deglitch`: flags points that lie off the median of a 4 eV window, such as monochromator glitches. It does not find every glitch, see [below](#glitches-that-the-filter-misses).
- **Starting values** `cu_k_edge`: an arctangent step, one Gaussian white line and a constant.
- **Report table** `edge_and_white_line`: edge energy, edge jump, white-line energy and white-line area.
- **Example** `cu_k_edge`.

What `sigma` means depends on the shape. For a Gaussian it is the standard deviation. For a Lorentzian it is the half width at half maximum. For the arctangent step it is the half width at half maximum of the derivative of the step. So the full width of the edge is twice `edge.sigma`.

```python
xas = technique_module("xas")
run = run_example(xas, "cu_k_edge")
assert run.failures == ()
table = {row.name: row.text for row in (*run.reading.parameters, *run.reading.derived)}
assert "white_line.area" in table

edge = next(row for row in run.reading.parameters if row.name == "edge.center")
assert abs(edge.value - 8980.5) < 5 * edge.sigma
```

### Your own file

Pass the reader's settings to `sf.read` and the starting values to `sf.fit`. The block below first writes a small file, so that there is something to read. Put your own file there.

The starting values and their limits are made for the copper K edge. The edge must lie between 8969 and 8989 eV, the white line between 8985 and 9010 eV. For another edge, write your own model.

SpectraFit has no step that shifts an energy axis. Correct the axis with your reference foil before you read the file. The error of that calibration is not in the error of `edge.center`; add it in quadrature.

```python
from pathlib import Path

import numpy as np

import spectrafit as sf

energy = np.linspace(8940.0, 9040.0, 401)
step = 1.0 * (0.5 + np.arctan((energy - 8981.0) / 1.5) / np.pi)
white_line = 0.6 * np.exp(-0.5 * ((energy - 8996.5) / 2.5) ** 2)
noise = np.random.default_rng(11).normal(0.0, 0.005, energy.size)
absorption = 0.03 + step + white_line + noise
absorption[300] += 0.4  # a glitch
np.savetxt(
    "edge.dat",
    np.column_stack([energy, absorption, np.full(energy.size, 0.005)]),
    header="energy_eV mu sigma",
)

sf.init_project(Path("."))
project = sf.open_project(Path("."))
signals = sf.read(path="edge.dat", options=xas.readers[0].options, project=project)
flagged = sf.despike(
    source=signals.content_ids[0],
    method={"method": "hampel", "window_x": 4.0},
    project=project,
)
assert 300 in flagged.signal.masked
result = sf.fit(source=flagged.content_id, model=xas.starting_values[0].model, project=project)

assert result.outcome.success
assert result.stationarity.passed
values = {p.name: p.value for p in result.outcome.parameters}
for name, true in (("edge.center", 8981.0), ("white_line.center", 8996.5)):
    sigma = result.sigmas.of(name).shown
    assert abs(values[name] - true) < 5 * sigma
```

`sf.fit` alone does not run the preparation recipe. So the block flags glitches first with `sf.despike`, with the 4 eV window of `deglitch`, and fits the flagged signal. The flagged points are left out of the fit. More on such steps is in the [prepare chapter](manual/prepare.md).

### Glitches that the filter misses

The median filter has two blind spots:

- **A glitch on the steep edge.** There the signal itself changes fast, so one wrong point does not stand out. It can shift the edge energy by several error bars. In a test with an edge jump of 1.7 and noise of 0.004, one point that was 0.03 too high shifted the edge by 2.4 error bars on average, and almost none of the fits had a warning.
- **A glitch about half as wide as the window.** The median then follows the glitch.

So look at the residuals near the edge and compare repeated scans. Mask a point that you do not trust by hand with `sf.mask`.

## X-ray emission (`xes`)

- **Reader** `energy_counts_sigma`: comma-separated columns below one header line: energy in eV, counts and their sigma.
- **Preparation** `despike_and_bin`: flags detector spikes in a 2 eV window, then averages pairs of points.
- **Starting values** `cu_k_alpha`: two Lorentzian lines and a constant. The weaker line is tied to the main line: 19.95 eV below it, the same width and half the height. So it has no standard error of its own. Equal widths and half the height are a simplification.
- **Report table** `main_line`: energy, full width at half maximum and area of the main line.
- **Example** `cu_k_alpha`.

The starting values are made for copper K alpha only. The main line (K alpha 1) must lie between 8042.78 and 8052.78 eV. A line just outside ends at the limit, with the warning `parameter_at_bound`. Further away the fit can take another line for it. Look at the plot and the warnings.

A well-measured copper spectrum shows that the lines are not that simple. The fit then has the warning `correlated_residuals`, and you need your own model. For another element you need one too.

```python
run = run_example(technique_module("xes"), "cu_k_alpha")
assert run.failures == ()
table = {row.name: row.text for row in (*run.reading.parameters, *run.reading.derived)}
assert "ka_major.fwhm" in table

line = run.reading.parameters[0]
assert line.name == "ka_major.center"
assert abs(line.value - 8048.1) < 5 * line.sigma
```

### Raw counts

If your file holds raw counts, read them with `noise="counts"` and without a sigma column. SpectraFit refuses both together. It then takes the square root of each count as its error, at least 1, and it knows that the values are counts. So it can warn with `low_counts` where the counts are low.

The warning does not remove the problem. With few counts the fitted background can be too low by many error bars, and the areas and widths can be wrong too. A file with a rounded column of square roots has the same shift, but without the warning.

### Your own element

Two lines of a doublet are tied with `OffsetTie` (a fixed distance) and `RatioTie` (a fixed factor). The tied parameters need `vary=False`. The block fits an iron K alpha doublet with invented numbers. The second line lies 13 eV below the first and has the same width. Its height is free. `sf.despike` and `sf.regrid` do here what the recipe `despike_and_bin` does.

```python
from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    LorentzianPeak,
    OffsetTie,
    RatioTie,
)
from spectrafit.model.components import ParameterSpec as P

energy = np.linspace(6370.0, 6430.0, 601)
expected = 20 + 3000 / (1 + ((energy - 6403.84) / 1.3) ** 2)
expected += 1530 / (1 + ((energy - 6390.84) / 1.3) ** 2)
counts = np.random.default_rng(5).poisson(expected)
counts[100] += 900  # a detector spike
np.savetxt(
    "iron-k-alpha.csv",
    np.column_stack([energy, counts]),
    fmt=("%.2f", "%d"),
    delimiter=",",
    header="energy,counts",
    comments="",
)

options = {
    "axis_unit": "eV",
    "value_unit": "counts",
    "noise": "counts",
    "table": {"delimiter": ",", "header_rows": 1},
}
source = sf.read(path="iron-k-alpha.csv", options=options, project=project).content_ids[0]
flagged = sf.despike(source=source, method={"method": "hampel", "window_x": 2.0}, project=project)
assert 100 in flagged.signal.masked
binned = sf.regrid(
    source=flagged.content_id,
    method="bin_mean",
    target={"kind": "factor", "factor": (2,)},
    project=project,
)

first = LorentzianPeak(
    id="ka1", amplitude=P(value=2000, min=0), center=P(value=6402), sigma=P(value=2, min=0.1)
)
second = LorentzianPeak(
    id="ka2",
    amplitude=P(value=1000, min=0),
    center=P(value=6389, vary=False),
    sigma=P(value=2, vary=False),
)
model = FitModel(
    components=(first, second, ConstantBackground(id="bg", c=P(value=20))),
    ties=(
        OffsetTie(target=second.ref.center, source=first.ref.center, delta=-13.0),
        RatioTie(target=second.ref.sigma, source=first.ref.sigma, factor=1.0),
    ),
)
result = sf.fit(source=binned.content_id, model=model, project=project)

assert result.outcome.success
values = {p.name: p.value for p in result.outcome.parameters}
truth = {"ka1.center": 6403.84, "ka1.sigma": 1.3, "ka1.amplitude": 3000, "ka2.amplitude": 1530}
for name, true in truth.items():
    assert abs(values[name] - true) < 4 * result.sigmas.of(name).shown
assert abs(values["ka1.center"] - values["ka2.center"] - 13.0) < 1e-6
assert "low_counts" in {warning.kind for warning in result.shown_warnings}
```

## RIXS cuts (`rixs`)

The module works on 1-D cuts: energy loss at one incident energy. It does not fit a whole map at once. The [show chapter](manual/show.md) cuts one row out of a plane and fits it. The [fit chapter](manual/fit.md) fits a peak in a part of a plane, and every row of a plane.

- **Readers** `loss_cut` (one cut: energy loss in eV, intensity and sigma, separated by blanks) and `map_rows` (a map: the first row holds the energy loss, every other row its incident energy and one cut; each row becomes a spectrum). If rows and columns are exchanged in your table, `map_rows` reads it as many short spectra and does not warn. So check the number of spectra and of points.
- **Preparation** `loss_window`: keeps energy losses from -1 to 4 eV and masks the rest.
- **Starting values** `rixs_loss_cut`: an elastic line, one loss line and a constant.
- **Report table** `loss_feature`: offset of the elastic line, energy loss, both areas and the width of the elastic line.
- **Example** `loss_cut`.

```python
run = run_example(technique_module("rixs"), "loss_cut")
assert run.failures == ()
table = {row.name: row.text for row in (*run.reading.parameters, *run.reading.derived)}
assert "loss.area" in table

loss = next(row for row in run.reading.parameters if row.name == "loss.center")
assert abs(loss.value - 1.1) < 5 * loss.sigma
```

### Where the starting values work

The limits are: the elastic line within 0.2 eV of zero, the loss line between 0.3 and 3 eV. The fit does not find every loss inside these limits, because it starts at 1 eV: it can miss a loss that lies away from there, a narrow one sooner than a broad one. Set the start value near the loss you see in the plot.

A fit that misses the loss still says `success`, because this means only that the solver stopped. Read `shown_warnings` of the result: it holds all the warnings that the report shows.

For a loss further out, change the start value. The limits stay. The block makes a cut with a loss at 2.5 eV, which the fit misses from 1 eV and finds from the new start. The noise is that of counting.

```python
from spectrafit.fitting.seed import SetStart

template = technique_module("rixs").starting_values[0].model
start = template.components[1].center.model_copy(update={"value": 2.5})
moved = sf.apply_patch(
    template=template, patches=(SetStart(component="loss", parameter="center", spec=start),)
)

loss_axis = np.linspace(-1.0, 4.0, 401)
cut = 1000 * np.exp(-0.5 * (loss_axis / 0.05) ** 2) + 5
cut += 300 * np.exp(-0.5 * ((loss_axis - 2.5) / 0.08) ** 2)
cut = np.random.default_rng(2).poisson(cut)
sigma = np.sqrt(np.maximum(cut, 1))
np.savetxt("cut.dat", np.column_stack([loss_axis, cut, sigma]), header="loss_eV counts sigma")
reader = next(r for r in technique_module("rixs").readers if r.name == "loss_cut")
source = sf.read(path="cut.dat", options=reader.options, project=project).content_ids[0]

missed = sf.fit(source=source, model=template, project=project)
assert missed.outcome.success
assert "correlated_residuals" in {warning.kind for warning in missed.shown_warnings}
found = sf.fit(source=source, model=moved, project=project)
centre = next(p.value for p in found.outcome.parameters if p.name == "loss.center")
assert abs(centre - 2.5) < 5 * found.sigmas.of("loss.center").shown
```

A loss beyond 3 eV needs your own model.

Read the limits for RIXS planes and loss axes in the [fit chapter](manual/fit.md) before you use loss energies.

## Moessbauer of 57Fe (`mossbauer`)

The module covers the simple level: doublets and sextets as Lorentzian lines on a flat baseline, in transmission. The lines of one site are tied together.

- **Reader** `velocity_counts_sigma`: comma-separated columns below one header line: velocity in mm/s, counts and their sigma.
- **Preparation**: none. The velocity axis must be calibrated with your own alpha-iron spectrum.
- **What the file must hold**: a folded spectrum over the velocity in mm/s. SpectraFit does not fold a spectrum and does not turn channel numbers into a velocity. The reader skips exactly one header line. If your file has none, the first channel is lost, so add a header line.
- **Starting values** `fe57_doublet` and `alpha_iron_sextet`.
- **Report tables** `doublet_lines` (the two line positions) and `sextet_lines` (the two outer lines).
- **Examples** `doublet` and `alpha_iron`.

The starting values assume a velocity axis in mm/s and a baseline of about one million counts. `fe57_doublet` starts at an isomer shift of 0.35 mm/s and a splitting of 0.8 mm/s. `alpha_iron_sextet` starts at alpha-iron: 33 T and isomer shift 0. The line positions have no limits, so a wrong fit does not stop at one. A site far from these values can be fitted wrongly. Look at the plot and the warnings. For another site, write your own model as below.

```python
mossbauer = technique_module("mossbauer")
doublet = run_example(mossbauer, "doublet")
sextet = run_example(mossbauer, "alpha_iron")
assert doublet.failures == ()
assert sextet.failures == ()
table = {r.name: r.text for r in (*doublet.reading.parameters, *sextet.reading.parameters)}
assert "iron_6.center" in table

first, second = doublet.reading.parameters
assert abs(first.value - -0.1) < 5 * first.sigma
assert abs(second.value - 0.7) < 5 * second.sigma
```

### Calibrate your own spectrum

Measure an alpha-iron foil on the same spectrometer. `fit_alpha_iron` reads the error of the velocity axis from it, and `sf.calibrate_velocity` corrects your sample spectrum. Then fit the corrected signal. `read_sites` gives the isomer shift, the splitting and the field of each site, with their errors. The block writes two files of its own. Put yours there. Here the axis is wrong by a factor 1.01 and an offset of 0.05 mm/s.

```python
from spectrafit.model.mossbauer import ALPHA_IRON_LINES, Doublet, MossbauerModel
from spectrafit.modules.mossbauer_sites import (
    fit_alpha_iron,
    read_sites,
    render_sites_markdown,
)

velocity = np.linspace(-10.0, 10.0, 512)
rng = np.random.default_rng(5)


def write(name, positions, depths):
    true = (velocity - 0.05) / 1.01
    lines = zip(positions, depths)
    counts = 1e6 - sum(depth / (1 + ((true - p) / 0.125) ** 2) for p, depth in lines)
    counts = rng.poisson(counts).astype(float)
    table = np.column_stack([velocity, counts, np.sqrt(counts)])
    np.savetxt(name, table, delimiter=",", header="velocity,counts,sigma", comments="")


write("iron.csv", ALPHA_IRON_LINES, (5e4,) * 6)
write("sample.csv", (-0.4, 1.6), (5e4,) * 2)

options = mossbauer.readers[0].options
iron = sf.read(path="iron.csv", options=options, project=project).content_ids[0]
sample = sf.read(path="sample.csv", options=options, project=project).content_ids[0]

calibration = fit_alpha_iron(project.fetch(iron))
assert calibration.resolved_lines == 6
assert abs(calibration.gain - 1.01) < 4 * calibration.gain_sigma
assert abs(calibration.offset - 0.05) < 4 * calibration.offset_sigma
corrected = sf.calibrate_velocity(
    source=sample, reference=iron, calibration=calibration, project=project
)

site = Doublet(id="fe", isomer_shift=0.5, quadrupole_splitting=1.8, linewidth=0.3, depth=5e4)
sites = MossbauerModel(sites=(site,), baseline=1e6)
result = sf.fit(source=corrected.content_id, model=sites.fit_model(), project=project)
assert result.outcome.success

reading = read_sites(result, sites, corrected)
sites_table = render_sites_markdown(reading)  # print it, or write it to a file
assert "| fe | doublet |" in sites_table
assert reading.zero == "alpha_iron"
assert reading.warnings == ()
iron_site = reading.sites[0]
assert iron_site.isomer_shift.calibration_sigma is not None
assert iron_site.isomer_shift.sigma.value > iron_site.isomer_shift.fit_sigma
assert abs(iron_site.isomer_shift.value - 0.6) < 4 * iron_site.isomer_shift.sigma.value
splitting = iron_site.quadrupole_splitting
assert abs(splitting.value - 2.0) < 4 * splitting.sigma.value
```

Always pass the output of `sf.calibrate_velocity` to `read_sites`, here `corrected`. The standard errors of the fit do not hold the error of the calibration, and only `read_sites` adds it. The warnings about the sites, for example about two sites that fit equally well with other lines, appear only in `reading.warnings`. `sf.fit` and the report do not show them.

Two limits have no warning, or none that says enough:

- **Two overlapping doublets.** When lines of the two sites nearly coincide, two solutions with other pairs of lines can fit equally well. In a test with first lines 0.05 mm/s apart, 11 of 40 fits were wrong by more than 3.5 error bars and had no warning. Start the fit from several isomer shifts and splittings and compare the results.
- **An alpha-iron spectrum on a narrow axis.** From about ±2.5 mm/s downwards only two of the six lines are on the axis, and `fit_alpha_iron` may take them for the wrong pair. The gain was then 25 % wrong with an error of 0.1 %. Up to ±3.5 mm/s the gain can still be wrong, because the second and fifth line lie at the edge of the axis. The only warning says how few lines are resolved. Record at least ±4 mm/s, better all six lines.

After the calibration the isomer shift is relative to alpha-iron. Do not add the value of your source to it. The page [Reference values](reference-values.md) says when to add it.

Alpha-iron has the same lines on both sides of zero. So the calibration does not notice an axis that runs the wrong way round. The isomer shift and the quadrupole shift then have the wrong sign. Check the direction of the axis with a sample whose isomer shift you know.

### A site with a magnetic field

A `Sextet` has a hyperfine field in tesla instead of a splitting. This block goes on from the one above and uses the same calibration. The depths of the six lines are in the ratio 3:2:1:1:2:3.

```python
from spectrafit.model.mossbauer import Sextet, line_positions

true_site = Sextet(id="ox", isomer_shift=0.35, hyperfine_field=50.0, linewidth=0.25, depth=6e4)
write("oxide.csv", line_positions(true_site), (6e4, 4e4, 2e4, 2e4, 4e4, 6e4))
oxide = sf.read(path="oxide.csv", options=options, project=project).content_ids[0]
corrected = sf.calibrate_velocity(
    source=oxide, reference=iron, calibration=calibration, project=project
)

site = Sextet(id="ox", isomer_shift=0.3, hyperfine_field=49.0, linewidth=0.3, depth=5e4)
sites = MossbauerModel(sites=(site,), baseline=1e6)
result = sf.fit(source=corrected.content_id, model=sites.fit_model(), project=project)
reading = read_sites(result, sites, corrected)
assert reading.warnings == ()
field = reading.sites[0].hyperfine_field
assert field.unit == "T"
assert abs(field.value - 50.0) < 4 * field.sigma.value
assert field.sigma.value > field.fit_sigma
shift = reading.sites[0].isomer_shift
assert abs(shift.value - 0.35) < 4 * shift.sigma.value
```

[Back to the start page](index.md)
