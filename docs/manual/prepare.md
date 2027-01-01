# Prepare

The prepare unit works on a stored signal before the fit: smooth, mask, regrid and more. A step returns a new signal and a report. The raw signal does not change.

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

smoothed = sf.smooth(
    source=source, method={"method": "moving_average", "window": 5}, project=project
)
assert smoothed.content_id != source
assert smoothed.report.equivalent_fwhm_points > 1
```

## Glitches that `sf.despike` misses

A median filter does not find a glitch on a steep edge, because the signal itself changes fast there. Such a glitch can shift the energy of an absorption edge by several error bars without a warning. It also misses a glitch that is about half as wide as its window. Look at the residuals, compare repeated scans, and mask such points by hand:

```python
masked = sf.mask(
    source=source,
    methods=({"method": "ranges", "ranges": ({"lo": 2.95, "hi": 3.05},)},),
    reason="glitch, seen in one of two scans",
    project=project,
)
assert masked.signal.masked == (30,)
```

## Calibrate a velocity axis from the command line

`sf prepare calibrate-velocity` needs a calibration, and only Python makes one: `fit_alpha_iron` fits your alpha-iron spectrum. Write its result to a file. The block makes two spectra of its own. Put yours there.

```python
from spectrafit.model.mossbauer import ALPHA_IRON_LINES
from spectrafit.modules.mossbauer_sites import fit_alpha_iron

velocity = np.linspace(-10.0, 10.0, 512)
rng = np.random.default_rng(5)
options = {
    "axis_unit": "mm/s",
    "value_unit": "counts",
    "noise": "counts",
    "table": {"delimiter": ",", "header_rows": 1},
}


def velocity_spectrum(name, lines):
    expected = 1e6 - sum(5e4 / (1 + ((velocity - line) / 0.125) ** 2) for line in lines)
    table = np.column_stack([velocity, rng.poisson(expected)])
    np.savetxt(name, table, delimiter=",", header="velocity,counts", comments="")
    return sf.read(path=name, options=options, project=project).content_ids[0]


iron = velocity_spectrum("iron.csv", ALPHA_IRON_LINES)
sample = velocity_spectrum("sample.csv", (-0.4, 1.6))

calibration = fit_alpha_iron(project.fetch(iron))
assert abs(calibration.gain - 1.0) < 4 * calibration.gain_sigma
Path("cal.json").write_text(calibration.model_dump_json(), encoding="utf-8")
```

Then run `sf prepare calibrate-velocity --source SAMPLE_ID --reference IRON_ID --calibration @cal.json --project . --yes`. Put the names or the content ids of your two spectra there. In this example both columns have the name `counts`, so a name is refused: take the ids, the values of `sample` and `iron`. Without `--yes` the command asks before it stores the result. The spectra must be folded, with the velocity in mm/s.

## Name a signal on the command line

Each command that takes a stored signal takes its name or its content id. The name is the header of its column in the file, or for example `column_2` where the header has none:

```bash
sf prepare smooth --project . --source signal --method '{"method": "moving_average", "window": 5}' --yes
```

What the project records is the id, so a step is the same with the name and with the id. A name that several signals share is refused, and the message names their files. `sf read read` and `sf project find-documents` show the ids with `--json`. In Python and in the tools for agents only a few steps, such as the fit, take a name; the others take the id.

An option that takes JSON takes a name in quotes: `sf project find-documents --project . --parent '"signal"'`. The result of a step, such as a smoothed signal or a fit, has no name; use its id.

## Commands

- `sf prepare calibrate-velocity`: correct the velocity axis of a Moessbauer spectrum. It needs a [calibration file](#calibrate-a-velocity-axis-from-the-command-line).
- `sf prepare combine`: difference, sum or ratio of two signals.
- `sf prepare derivative`: first derivative.
- `sf prepare despike`: mark spikes.
- `sf prepare mask`: mask points.
- `sf prepare merge`: merge several scans.
- `sf prepare regrid`: change the axis of a signal.
- `sf prepare shift-t0`: shift a time axis.
- `sf prepare smooth`: smooth a signal.

The MCP tools of this unit start with `prep_`.

[Back to the start page](../index.md)
