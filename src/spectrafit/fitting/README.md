<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The fit unit: the `Engine` port to a least-squares solver, its spectrafit-core implementation (`_core.py`, the only importer of `spectrafit_core`), the typed fit request and result, and the SpectraFit 2 stationarity check reported beside the engine's own verdict. The batch driver `run_batch` with its executors (inline, process pool, Slurm; `batch.py`, `executors.py`), one fit per pixel of a stored map with a report that keeps the pixel coordinates (`map_fit.py`), peak seeding as typed spec patches (`seed.py`, `seed_step.py`), declared model-space designs (`design.py`) and designed start values, a full enumeration and a Sobol multistart (`doe.py`, scipy from the `doe` extra). Imports `model`, `project` and `prep`.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
fitting/
├── README.md
├── __init__.py
├── _core.py
├── _run_directory.py
├── _shard.py
├── _worker.py
├── area_ratio.py
├── autocorrelation.py
├── background_level.py
├── batch.py
├── condition_sigma.py
├── counting.py
├── dependency.py
├── derived.py
├── design.py
├── difference_steps.py
├── doe.py
├── engine.py
├── engine_words.py
├── estimate_shift.py
├── executors.py
├── fit_step.py
├── identifiability.py
├── joint.py
├── joint_step.py
├── linearisation.py
├── map_fit.py
├── plateau.py
├── run.py
├── seed.py
├── seed_step.py
├── sigma_policy.py
├── spectrum_names.py
├── stable_algebra.py
├── start_check.py
├── stationarity.py
├── stationarity_text.py
├── summary.py
├── t0.py
├── types.py
├── unequal_noise.py
├── values.py
└── vertex.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

A joint fit of spectra without a sigma estimates one noise scale per spectrum, or one for all with `noise_model="common_scale"`. `unequal_noise.py` compares the scatter of the spectra by Fisher's F with the spare points of each; a fit with one scale for all then carries an `UnequalNoiseWarning` (`unequal_noise`) that names the spectra and the other model. No value or standard error changes.

`spectrum_names.py` writes how a message names a spectrum of a joint fit: the mark of its parameters and the start of its content id, for which the CLI puts the label and the file. `engine_words.py` says in the words of a user why a joint fit is no success when it does not describe one of its spectra, and why a fit is refused that ends with a tied parameter outside its limits; the message of the engine stays as it is in the result. A joint fit takes the measured conditions as exact. `condition_sigma.py` warns with a `ConditionSigmaWarning` (`condition_sigma_left_out`) where a parameter follows a condition with a sigma above zero, or where the zero of an energy-loss axis has one. `fit_stacked` adds the part of the zeros and leaves that warning out.

The Slurm work directory of a batch must be private to one user: each result names the SHA-256 of its shard, which refuses a swapped or planted file, but not one written by the owner of the directory. The directory of a local pool is temporary and is never resumed.

A worker process (`_worker.py`) takes no arguments and reads no standard input: `SPECTRAFIT_RUN_MANIFEST` names the manifest of its run directory and `SLURM_ARRAY_TASK_ID` or `JOB_COMPLETION_INDEX` its shard. It writes only into the directory `results` beside the manifest: the run ledger, one line for every finished fit, and the result file (`_run_directory.py`). On SIGTERM it finishes the current fit, records it and exits with code 0; running a Slurm batch again in the same work directory fits only what is not recorded.
A masked point stays in the request and in the result. `CoreEngine.solve` gives spectrafit-core the unmasked points only, and the residual sum of squares and the degrees of freedom count them only, so a fit with a mask equals the fit of the data with those points deleted. Every result row of a batch table carries a `sigma_method` beside `stderr`, which the CSV calls `sigma`.

`FitData.static_subtraction` declares a static background subtraction the data passed before SpectraFit saw them (`DeclaredSubtraction`). The fit ignores it; the report step turns it into the static-subtraction flag. It is left out of the serialized form when None, so the JSON and the request digest of undeclared data are unchanged. A fit of a stored signal takes it from the signal's lineage: `fit_data_from_signal` reads `declared_subtraction_of(signal)` (the stored `SubtractionRecord` a read declared, carried by the prep pump) and converts it with `declared_subtraction`, so the fit door (`sf.fit`, `sf fit fit`, the MCP fit tool) needs no parameter for it. `modelled_result` copies the request's declaration back to `ModelledResult.static_subtraction` (`subtraction_record`), a copy for direct reading that the commit replay, the close and the verification replay compare with the lineage.

`FitData.noise="counts"` says that `y` was declared as raw counts when the file was read (`ColumnsOptions(..., noise="counts")`) and that `sigma` is their `sqrt(max(y, 1))`. The fit is the same with and without it. A declared fit gets one `LowCountsWarning` (kind `low_counts`) where `counting.py` predicts that this weighting shifts a component by more than 4 % of its area (10 % for a background beside a fitted peak or edge). Data without the declaration get the same warning, worded as a guess, if every value in use is a whole count and every `sigma` is exactly its `sqrt(max(y, 1))`; in a joint fit this must hold for every spectrum. `fit_data_from_signal` takes it from the signal; a prepared signal keeps it while its values are counts or a mean of counts.

Before the solver runs, `fit_spectrum` lints the model (`identifiability.py`): from the canonical sf-ir expression, the start values, the bounds and the data axis alone it predicts which parameters are likely to end with a correlation above 0.9 (`likely_correlated`), at a bound (`likely_at_bound`) or not determined at all (`likely_undetermined`). `likely_at_bound` assumes a signal-to-noise ratio of 100 and says that it is a prediction; where a parameter did end is told by `parameter_at_bound`. Each finding is an `IdentifiabilityWarning`, but a correlation is no warning of the fit: with close peaks it stands on the precise fits too. The others are the last of the result's `warnings` and show in the report; none stops a fit, and a batch row keeps its status `ok`.

How strongly each parameter depends on the others (`dependency.py`) is worked out when a fit is shown, from the covariance behind the shown error, and is never stored: the squared multiple correlation, with no more digits than are real, or the reason there is no number. The level of a linear background at the middle of the data (`background_level.py`) is worked out in the same way, from slope, intercept and their covariance, since the intercept alone is the value at 0, far outside a spectrum.

`FitResult.area_ratio` divides the areas of two peaks and gives the error of the ratio (`area_ratio.py`). The gradient of an area comes from the engine's written-out derivatives, integrated over the whole line; an area or an area error that does not come out as the engine gave it leaves the ratio without an error. Nothing of it is stored. The parameters of an `EngineOutcome` and its covariance stand in different orders: read them by name, with `FitResult.sigmas.of` and `Covariance.entry`.

After the fit, `autocorrelation.py` tests whether neighbouring residuals are independent, as the error bars assume: the Ljung-Box statistic of the normalised residuals in `x` order. Below the level the result carries a `CorrelatedResidualsWarning` (`correlated_residuals`), a batch row gets the status `warning`, and every door shows it; no value, standard error or `success` changes. An exact fit, whose residuals are only rounding and the solver's last step, fewer than three points or equal residuals are `not_tested`, which the notebook and the command line say in words; noise above 8 epsilons of the data and the terms of the model is tested whatever the offset under it. `FitResult.residual_correlation` and the stored `ModelledResult.residual_correlation` keep the verdict with the version of its level. The report's `AUTOCORRELATED` flag uses the same function and level, so the two agree under one version.

A fit can also stop where a free parameter no longer changes the curve: the solver sees no slope and reports success, whatever the residuals are. `plateau.py` reads the Jacobian of the stationarity check. A column no larger than the rounding of its own difference has vanished, and the result carries a `PlateauWarning` (`stopped_on_plateau`) with the names of the parameters. A batch row gets the status `warning`, a batch ensemble leaves the row out, the notebook shows the convergence as not confirmed, and every door shows the text; no value, standard error or `success` changes.

The error bars also take the model as a straight line in its parameters. Where it bends within an error bar, as for a peak with a weak shoulder, the estimates are shifted on average. `estimate_shift.py` predicts the shift from the second derivatives at the solution (Box 1971), with two more model evaluations per free parameter. Above a tenth of an error bar the result carries an `EstimateShiftWarning` (`shifted_estimates`), a batch row gets the status `warning`, a batch ensemble keeps the row, and every door shows it; no value, standard error or `success` changes. The verdict of the T0 result carries the reason of the same name, which the stored result keeps. The module docstring lists where the rule is silent, for instance at an endpoint that is no minimum or without a covariance. A fit of several spectra is judged as one. The image fit (`modules/image_fit.py`) has errors of its own and is not judged.
