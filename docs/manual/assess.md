# Assess

The assess unit checks results. For example, the consistency audit looks for breaks in the method between runs of one project.

The audit compares only fits of a prepared signal, such as a masked or smoothed one. The signal and the fit must both be stored with `sf.commit`. Any other fit is left out: `audit.runs` lists the runs that were compared, and `audit.notes` names each run that was left out, with the reason `not_committed`. A fit of a signal as it was read is always left out. So check `audit.runs` too: without it, an audit that compared nothing looks like one that found no break.

## Example

```python
import numpy as np

x = np.linspace(0.0, 10.0, 101)
peak = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
noise = np.random.default_rng(7).normal(0.0, 0.02, (2, x.size))
table = np.column_stack([x, peak + noise[0], peak + noise[1]])
np.savetxt("spectrum.csv", table, delimiter=",", header="energy,first,second", comments="")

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

edge = {"method": "ranges", "ranges": ({"lo": 0.0, "hi": 0.5},)}
runs = []
for signal in signals.content_ids:
    masked = sf.mask(source=signal, methods=(edge,), reason="edge of the scan", project=project)
    sf.commit(target=masked.content_id, project=project)
    result = sf.fit(source=masked.content_id, model=model, project=project)
    sf.commit(target=result.result_id, project=project)
    runs.append(result.result_id)

audit = sf.audit_consistency(runs=tuple(runs), project=project)
assert len(audit.runs) == 2
assert audit.breaks == ()
```

## Profile intervals

The standard error assumes that the fit behaves like a parabola around the best values. A profile interval does not. SpectraFit holds one parameter at a series of values, fits all other free parameters again each time, and looks where the misfit has risen by a set amount. It gives the interval at 68.27 % and at 95 %. The two sides can differ.

A profile interval helps when a standard error is missing, or when a warning says that the data do not determine a parameter, or determine it only poorly. After such a warning, `sf fit fit` and the notebook view also print a `next:` line with the call.

Ask for it by the names of the parameters: `sf.fit(..., profile=("peak.center",))`. On the command line, give `sf fit fit` the option `--profile` with a JSON list, such as `--profile '["peak.center"]'`. A name that is unknown or held fixed is refused. The example goes on from the one above.

```python
fitted = sf.fit(source=source, model=model, profile=("peak.center",), project=project)

profile = fitted.result.uncertainty[-1]
assert profile.method == "t1_profile_likelihood"
row = next(r for r in profile.parameters if r.name == "peak.center")
inner, outer = row.intervals
assert outer.lower < inner.lower < row.estimate < inner.upper < outer.upper
assert abs(row.estimate - 5.0) < 5 * row.sigma.value
assert 10 <= profile.diagnostics.n_refits <= 14
```

The profile is in `fitted.result.uncertainty`, after the standard one. `fitted.uncertainty` still holds the standard errors. `sf.commit` stores the profile with the result.

### An open side

Sometimes the misfit never rises far enough on one side. Then the data set no limit there, and the interval is open on that side. Such a level is in `open_intervals`, with `None` for the missing edge. A level that is open on both sides is in neither list. An edge that is a limit of the parameter itself is marked (`lower_at_bound`, `upper_at_bound` or `at_bound`).

In this synthetic example a peak is much broader than the data range, so the data hardly tell its width.

```python
t = np.linspace(-1.0, 1.0, 41)
broad = np.exp(-0.5 * t**2) / np.sqrt(2.0 * np.pi)
broad += np.random.default_rng(0).normal(0.0, 0.02, t.size)
np.savetxt(
    "broad.csv",
    np.column_stack([t, broad, np.full(t.size, 0.02)]),
    delimiter=",",
    header="energy,signal,sigma",
    comments="",
)
broad_signals = sf.read(
    path="broad.csv",
    options={**options, "value_indices": (1,), "sigma_indices": (2,)},
    project=project,
)
broad_model = FitModel(
    components=(
        GaussianPeak(
            id="p",
            amplitude=P(value=1.0),
            center=P(value=0.0, vary=False),
            sigma=P(value=1.0, min=0.05),
        ),
        ConstantBackground(id="bg", c=P(value=0.0)),
    )
)
wide = sf.fit(
    source=broad_signals.content_ids[0],
    model=broad_model,
    profile=("p.sigma",),
    project=project,
)

width = next(r for r in wide.result.uncertainty[-1].parameters if r.name == "p.sigma")
(closed,) = width.intervals
(open_side,) = width.open_intervals
assert open_side.upper is None
assert open_side.lower < width.estimate
assert closed.upper - width.estimate > 2 * (width.estimate - closed.lower)
standard = next(r for r in wide.uncertainty.parameters if r.name == "p.sigma")
assert abs(width.estimate - 1.0) < 5 * standard.sigma.value
```

Here the 95 % interval has a lower edge only. The 68.27 % interval is closed but reaches much further up than down.

A side can also stay open because a tied parameter reaches its own limit. The trial fits beyond it are refused, and the `next:` line names the parameter, the limit and what to do. [Limits of a tied parameter](fit.md#limits-of-a-tied-parameter) says more.

### Cost and limits

A profile costs about 10 to 14 extra fits per parameter, and up to 98 where an interval stays open. Name only the parameters you need.

A Longhand export of a fit with profile intervals is refused. Export the same fit without a profile.

## Commands

- `sf assess audit-consistency`: audit runs of the project for method breaks.

The MCP tools of this unit start with `assess_`.

[Back to the start page](../index.md)
