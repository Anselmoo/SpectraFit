# Review rules

What a reviewer needs to know about SpectraFit. The general rules for code are in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

SpectraFit 1 is in use in research. A changed number in a fit result is worse than a crash, because
nobody notices it.

## Fit results

- A change to a model, a default, a constant or the pre-processing changes published results.
  Report it if the pull request does not say so and no test compares the numbers.
- `amplitude` is the area of `gaussian`, `lorentzian` and `pseudovoigt`, but the height of
  `orcagaussian`. `voigt` has no `amplitude`.
- `fwhmg`, `fwhml` and `fwhmv` are full widths at half maximum. The `width` of `orcagaussian` is a
  standard deviation. Mixing them up is a real defect.
- Parameter names are split at `_`: `model_parameter_peak`, and `model_parameter_peak_dataset` in a
  global fit. A `_` in the name of a model or parameter breaks this.
- `global_` is `0`, `1` or `2`. A change to the solver must work for a single fit and for global
  fits.

## Things users depend on

- Input files in JSON, YAML and TOML have the same meaning. Values under `settings` win over the
  command line.
- These names stay as they are: the command line options, the keys of input files, the output files
  `*_fit.csv`, `*_correlation.csv`, `*_components.csv` and `*_summary.json`, and their columns and
  keys.
- A new model needs its function in `spectrafit/models/regular.py` or
  `spectrafit/models/moessbauer.py`, a method in `DistributionModels`, an entry in
  `DistributionModelAPI`, a test and documentation.
- The code runs on Python 3.9 to 3.13 and on Linux, Windows and macOS. Report syntax, paths or
  encodings that work on only some of them.
- `jupyter`, `jupyter-dash` and `graph` are optional extras. The command `spectrafit` must work
  without them.

## Known and intended

- The pickle converters load pickle files, which can run code. They are meant for files that users
  made themselves. Report it only if a change loads pickle data from another source.
- `vendor/` holds submodules of other projects. Do not review their content.
