# Model

A model is a list of components, such as a constant background and a Gaussian peak. Each parameter has a start value. You can also check an expression written in plain ASCII.

## Example

```python
import spectrafit as sf

from spectrafit.model.components import ConstantBackground, FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

model = FitModel(
    components=(
        ConstantBackground(id="bg", c=P(value=1.0)),
        GaussianPeak(id="peak", amplitude=P(value=1.5), center=P(value=4.8), sigma=P(value=0.6)),
    )
)

report = sf.expression_check(expression="amp*exp(-x/tau) + c")
assert report.names == ("amp", "c", "exp", "tau", "x")
assert [component.id for component in model.components] == ["bg", "peak"]
```

## Formula, amplitude and width of every kind

A component is named by its `kind`. The amplitude and the width do not mean the same in every kind. Look here before you compare a value with one from another program or another shape.

In the formulas `x` is the axis and `z = (x - center) / sigma`. `ln` is the natural logarithm, `erf` the error function, `erfc` is 1 less `erf`, `w` is the Faddeeva function, `Re` the real part and `i` the imaginary unit. The meanings hold for a positive amplitude and positive widths, and in `generalised_logistic` for a positive `rate` and `shape`.

| Kind | Formula | Amplitude | Width |
|---|---|---|---|
| `gaussian` | `amplitude * exp(-z**2 / 2)` | height at the centre | `sigma`: standard deviation; the full width at half maximum is `2.355 * sigma` |
| `lorentzian` | `amplitude / (1 + z**2)` | height at the centre | `sigma`: half width at half maximum; the full width at half maximum is `2 * sigma` |
| `pseudo_voigt` | `amplitude * (fraction / (1 + z**2) + (1 - fraction) * exp(-z**2 / 2))` | height at the centre | `sigma`: standard deviation when `fraction` is 0; `sigma`: half width at half maximum when `fraction` is 1; `fraction` below 0 counts as 0 and above 1 as 1 |
| `true_voigt` | `amplitude * Re(w(v)) / Re(w(v0))` with `v = (x - center + i * gamma) / (sigma * sqrt(2))` and `v0 = i * gamma / (sigma * sqrt(2))` | height at the centre | `sigma`: standard deviation when `gamma` is 0; `gamma`: half width at half maximum when `sigma` is near 0; the sign of `gamma` does not count |
| `pearson7` | `amplitude / (1 + z**2 * (2**(1 / m) - 1))**m` | height at the centre | `sigma`: half width at half maximum |
| `split_pearson7` | `amplitude / (1 + z**2 * (2**(1 / m) - 1))**m` with `z = (x - center) / (sigma_l if x < center else sigma_r)` and `m = m_l if x < center else m_r` | height at the centre | `sigma_l`: half width at half maximum below the centre; `sigma_r`: half width at half maximum above the centre |
| `moffat` | `amplitude / (1 + z**2)**beta` | height at the centre | `sigma`: half width at half maximum when `beta` is 1; the full width at half maximum is `2 * sigma * sqrt(2**(1 / beta) - 1)` |
| `students_t` | `amplitude / (1 + z**2 / nu)**((nu + 1) / 2)` | height at the centre | `sigma`: half width at half maximum when `nu` is 1; `sigma`: standard deviation when `nu` is large |
| `log_normal` | `amplitude * exp(-ln(x / center)**2 / (2 * sigma**2)) if x > 0 else 0` | height at the centre | `sigma` is a pure number; the full width at half maximum is `2 * center * sinh(sigma * sqrt(2 * ln(2)))` |
| `split_gaussian` | `amplitude * exp(-(x - center)**2 / (2 * s**2))` with `s = sigma_l if x < center else sigma_r` | height at the centre | `sigma_l`: standard deviation below the centre; `sigma_r`: standard deviation above the centre |
| `skewed_gaussian` | `amplitude * exp(-z**2 / 2) * (1 + erf(gamma * z / sqrt(2)))` | value at the centre, not the maximum | `sigma`: standard deviation when `gamma` is 0 |
| `exp_gaussian` | `amplitude * gamma / 2 * exp(gamma * (center - x) + (gamma * sigma)**2 / 2) * erfc((center + gamma * sigma**2 - x) / (sigma * sqrt(2)))` | area, not the height | `sigma`: standard deviation when `gamma` is large; the standard deviation of the whole peak is `sqrt(sigma**2 + 1 / gamma**2)` |
| `asym_ir` | `amplitude * exp(-z**2 / 2) / (1 + exp(-k * (x - center)))` | twice the value at the centre | `sigma`: standard deviation when `k` is 0 |
| `fano` | `amplitude * (q + e)**2 / (1 + e**2)` with `e = (x - center) / gamma` | level far from the centre; the value at `x = center` is `amplitude * q**2` | `gamma`: half width at half maximum when `q` is large |
| `breit_wigner` | `amplitude * (q * sigma / 2 + x - center)**2 / ((sigma / 2)**2 + (x - center)**2)` | level far from the centre; the value at `x = center` is `amplitude * q**2` | `sigma`: full width at half maximum when `q` is large |
| `doniach_sunjic` | `amplitude * cos(pi * gamma / 2 + (1 - gamma) * arctan(z)) / (1 + z**2)**((1 - gamma) / 2)` | height at the centre when `gamma` is 0; the value at `x = center` is `amplitude * cos(pi * gamma / 2)` | `sigma`: half width at half maximum when `gamma` is 0 |
| `harmonic_ir` | `amplitude / ((center**2 - x**2)**2 + (sigma * x)**2)` | the value at `x = center` is `amplitude / (sigma * center)**2` | `sigma`: full width at half maximum when `center` is large |
| `double_exponential` | `A1 * exp(-lam1 * x) + A2 * exp(-lam2 * x)` | the value at `x = 0` is `A1 + A2` | no width; `lam1` and `lam2` are rates |
| `kww` | `amplitude * exp(-(x / tau)**beta) if x >= 0 else 0` | the value at `x = 0` is `amplitude` | no width; the value at `x = tau` is `amplitude / exp(1)` |
| `exp_over_linear` | `exp(-rate * x) / (lin_const + lin_slope * x)` | the value at `x = 0` is `1 / lin_const` | no width |
| `arctan_step` | `amplitude * (1 / 2 + arctan(z) / pi)` | height of the step, which rises along the axis | `sigma`: half width at half maximum of the slope |
| `tanh_step` | `amplitude / 2 * (1 + tanh(z))` | height of the step, which rises along the axis | 88 % of the step lies below `x = center + sigma` |
| `generalised_logistic` | `amplitude / (1 + exp(shift - rate * x))**(1 / shape)` | height of the step, which rises along the axis | no width; 50 % of the step lies below `x = shift / rate` when `shape` is 1 |
| `erfc_step` | `amplitude / 2 * erfc(z / sqrt(2))` | height of the step, which falls along the axis | `sigma`: standard deviation of the slope |
| `tauc` | `amplitude * (x - e_gap)**exponent if x > e_gap else 0` | the value at `x = e_gap + 1` is `amplitude` | no width |
| `constant` | `c` | the value at `x = 0` is `c` | no width |
| `linear` | `slope * x + intercept` | the value at `x = 0` is `intercept` | no width |
| `quadratic` | `amplitude * (x - center)**2 + offset` | the value at `x = center + 1` is `amplitude + offset` | no width |
| `power_law_offset` | `amplitude * (offset + x)**(-1 / shape)` | the value at `x = 1 - offset` is `amplitude` | no width |
| `mgh09_rational` | `amplitude * (x**2 + num_lin * x) / (x**2 + den_lin * x + den_const)` | the limit for large `x` is `amplitude` | no width |
| `rational_cubic` | `(a0 + a1 * x + a2 * x**2 + a3 * x**3) / (1 + b1 * x + b2 * x**2 + b3 * x**3)` | the value at `x = 0` is `a0` | no width |
| `power_saturation` | `amplitude * (1 - (1 + rate * x / 2)**-2)` | the limit for large `x` is `amplitude` | no width |
| `saturating_exponential` | `amplitude * (1 - exp(-rate * x))` | the limit for large `x` is `amplitude` | no width |
| `cauchy_dispersion` | `a + b / x**2 + c / x**4 if x > 0 else 0` | the limit for large `x` is `a` | no width |

These kinds are easy to read wrongly:

- `exp_gaussian`: the amplitude is the area under the peak, not its height.
- `asym_ir`: the amplitude is twice the value at the centre.
- `skewed_gaussian`: the amplitude is the value at the centre. The maximum lies beside the centre and is higher.
- `breit_wigner` and `harmonic_ir`: `sigma` is a full width. In `fano`, `gamma` is the half width of the same line.
- `pseudo_voigt`: outside 0 to 1 the curve does not change with `fraction`. A fitted value there says nothing. Give `fraction` the bounds 0 and 1, it has none by default.

### The direction of a step

With a positive amplitude `arctan_step` and `tanh_step` rise along the axis. So does `generalised_logistic` if `rate` and `shape` are positive too. `erfc_step` falls along the axis. If you fit `erfc_step` to a rising edge, its amplitude comes out negative, and the background is the level above the edge, not below it. That is no fault of the fit. The [fit page](fit.md#fitting-an-edge) shows how to start the fit of an edge.

## Tied parameters

`OffsetTie` holds a parameter at a fixed distance from another one, and `RatioTie` at a fixed factor. Use them for a doublet, for example. The tied parameter needs `vary=False`. The page [Technique modules](../techniques.md) has an example, under "Your own element".

## The command line

`sf fit fit --model` takes a model as JSON, or `@` and the name of a file that holds the JSON. First make a project and read a spectrum into it, as the [read page](read.md) shows:

```python
from pathlib import Path

import numpy as np

x = np.linspace(0.0, 10.0, 101)
y = 1.0 + 2.0 * np.exp(-0.5 * ((x - 5.0) / 0.5) ** 2)
y += np.random.default_rng(7).normal(0.0, 0.02, x.size)
np.savetxt("peak.csv", np.column_stack([x, y]), delimiter=",", header="energy,counts", comments="")

sf.init_project(Path("."))
options = {"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}
signals = sf.read(path="peak.csv", options=options, project=sf.open_project(Path(".")))
assert signals.labels == ("counts",)
```

This command fits a linear background and one Gaussian peak. `--source` takes the content id that the read gave, or the label of the signal, here `counts`. `--yes` approves the write.

```bash
sf fit fit --project . --source counts --model '{"components": [{"kind": "linear", "id": "bg", "slope": {"value": 0.0}, "intercept": {"value": 1.0}}, {"kind": "gaussian", "id": "peak", "amplitude": {"value": 1.5}, "center": {"value": 4.8}, "sigma": {"value": 0.6}}]}' --yes
```

## A linear background on an energy axis

The linear background is `slope * x + intercept`. The intercept is the value of the line at x = 0. On an energy axis, for example from 525 eV to 545 eV, 0 is far outside the data. The intercept can then be a large or negative number with a large error, although the fit is good. It is not the background level that you see under the peaks.

Slope and intercept hang together for the same reason. A small change of the slope moves the line at 0 by a lot, because 0 is so far from the data. The fit must then move the intercept the other way. So do not read the intercept or its error alone.

`sf fit fit`, `sf fit joint`, `sf show result` and the notebook view show the level in the middle of the fitted data too, in the line below the intercept, such as `bg at x = 535 eV (middle of the data): 240.0 ± 1.2 counts`. Its error takes into account that slope and intercept hang together. Where one of the two has no error, because it is fixed, tied or at a bound, or where the fit did not end at rest, the reason stands in place of the error. The level is worked out when it is shown. It is not in the JSON of a fit, not stored and not in the report.

To get the level at another place, put a point `x0` of the data range into the line:

`level = bg.slope * x0 + bg.intercept`

For example, take a slope of 4.0 counts per eV, an intercept of -1900 counts and x0 = 535 eV:

```python
slope, intercept, x0 = 4.0, -1900.0, 535.0
level = slope * x0 + intercept
assert level == 240.0
```

The level is 240 counts. Do not get the error of the level by combining the errors of slope and intercept: it would be far too large, because the two hang together.

## Commands

- `sf model expression-check`: check an expression and list the names in it.

The MCP tools of this unit start with `model_`.

## Reference values

[Reference values](../reference-values.md) lists published isomer shifts of 57Co sources and says how to use their sign.

[Back to the start page](../index.md)
