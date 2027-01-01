# `spectrafit.report`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The report unit: text for numbers a renderer shows. `numbers.py` re-exports `format_value`, the one rule for the digits of a value that comes with an uncertainty, from `project/numbers.py`, so the renderers here and the figure annotations of `show` call one function; the CSV export never calls it and keeps full precision. `build.py` is the one report builder every door calls, reached from the doors through the view step `build_step.py`: a `FitResult` becomes a `Report` (`model.py`) that carries the consistency audit the build runs first on the bound project's runs and refuses when stale (`StaleAuditError`) and the |H(f)| of every filtering step of the recipe, rendered by `renderers.py` as Markdown, single-file HTML, notebook and JSON oracle, with long-format parameter and statistics CSV tables (`tables.py`) and a bundle with `checksums.sha256`, provenance and a hashed environment lockfile (`bundle.py`). `orient.py` holds the long-format results table (`LongTable` of `LongRow`s on declared `Levels`: one row per item, quantity and sigma method with value, sigma or a no-sigma reason, unit, status and provenance id) and `orient(lattice, OrientSpec)`, the one op that turns it into a wide face and back exactly, with a pure-Python reference engine, the pyarrow engine of the optional `pyarrow` extra or the polars engine of the optional `polars` extra (`PyarrowExtraMissingError` and `PolarsExtraMissingError` name the extra when missing); `pivot` and `unpivot` only build specs (in memory, not stored). Figures belong to the show unit. The data folder `fonts/` holds the standalone report's IBM Plex Sans and JetBrains Mono (subset) woff2 files with their SIL OFL 1.1 licence texts, inlined by `_style.py` as data URIs and pinned by sha256 in its README. Imports `fit`, `model`, `project` and the foundation.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
report/
├── fonts/
├── longhand/
├── README.md
├── __init__.py
├── _style.py
├── bound.py
├── build.py
├── build_step.py
├── bundle.py
├── close_step.py
├── experiment.py
├── method_ids.py
├── methods_facts.py
├── model.py
├── numbers.py
├── orient.py
├── renderers.py
├── synthetic_steps.py
├── tables.py
├── validation.py
├── verify.py
└── write_step.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## The rule

`format_value(value, uncertainty, unit=..., rule=SigmaDigits(digits=2))` returns a `Formatted`; `render(formatted, style)` writes it as `paren`, `plusminus` or `columns`.

1. The last shown digit is at `q = floor(log10 sigma) - (digits - 1)`.
2. Sigma is rounded half-up at `q`; if that carries to `10**digits`, `q` moves up one place.
3. The value is rounded half-even at `q` (a value that rounds to zero has no sign).
4. Outside the exponent window (default `10**-2` to `10**4`), or when `q` is above the units, value and sigma share one exponent; a unit that takes an SI prefix shows it instead.
5. `NoSigma(reason)` shows six significant digits and always `σ not available: <reason>`.

| value | sigma | digits | `paren` |
| --- | --- | --- | --- |
| 23.4567 | 0.0987 | 2 | `23.457(99)` |
| 23.4567 | 0.0987 | 1 | `23.5(1)` |
| 7113.2049 | 0.0213 | 2 | `7113.205(21)` |
| 1.0 | 0.0996 | 2 | `1.00(10)` |
| 1234.5 | 12.0 | 2 | `1234(12)` |
| 5.5 | 0.25 | 1 | `5.5(3)` |

With the unit `s`, `1.2345e-7` and sigma `2.1e-9` read `123.4 ± 2.1 ns` in `plusminus`.

## Tables and the Excel workbook

`parameters_csv` and `statistics_csv` write the two tables as CSV. The parameter table has the
columns of the project CSV export and then `dependency` and `dependency_withheld`: how strongly a
parameter depends on the others, or why there is no number, from `parameter_dependencies` as at
every other door. The JSON has the same two names and `dependency_text`, which the other renderings
show in the column `dependency`. `report_xlsx` writes the same rows as an Excel workbook with the
sheets `parameters` and `statistics`. Numbers are numeric cells holding the same float the CSV text
reads back to; a number that is not finite, or an integer above 2**53, is text, so the file holds
every value as given (Excel itself shows `-0.0` and denormal numbers as 0). Text that contains
`_x0041_`-style runs or a carriage return is escaped so that it reads back unchanged. The workbook
is built with the standard library, with stored members and a fixed time stamp, so the same report
always gives the same bytes. `write_bundle` writes it as `report.xlsx`; the bundle golden pins its
bytes by its line in `checksums.sha256.golden`.

## Method validation

`build_report(..., validation=ValidationStudy(...))`, or `validation` of the step `ReportBuild` at every door, adds a method validation that follows ICH Q2(R2). From the calibration points and at least 3 recovery levels of at least 2 replicates it gives slope, intercept, residual SD, range, the recovery and the repeatability (relative SD) of each level, LOD = 3.3 s/S and LOQ = 10 s/S, each with its sigma and method or the reason there is none. Read a sigma with the Student t quantile at its degrees of freedom. The sigma of a recovery is the standard error of its replicates at the fitted line; the line's own uncertainty is not in it, which the report states as `recovery_sigma`. Replicates that are equal within rounding (64 ulps) have no sigma (`zero_sigma`) and a repeatability of 0 %. The sigma of LOD and LOQ is tested for coverage from 16 degrees of freedom and up to a relative slope sigma of 0.05; outside that range the report warns `limit_sigma_outside_band`. The section keeps the measurements in the report JSON; a report without it has no such key.

## Figures in the bundle

`build_report(result, ..., figures=(fit_figure(result),))` keeps the given `FigureSpec`s in
`Report.figures`; without `figures` the report keeps its bytes and content digest. `write_bundle`
writes the n-th figure as `figure-<n>.pdf` and `figure-<n>.png` (n from 1) through
`spectrafit.show.mpl.render`, and the checksum list covers them. The notebook holds the same PNG
itself and the HTML an SVG as wide as the text; the Markdown links to the file beside it. The
`files` step `WriteReport` (`write_step.py`) is the door to a stored fit: `sf report write-report`,
`sf.write_report` and the MCP tools `report_write_report` and `report_write_report_commit` plan the
bytes of `bundle_contents`, the ones `write_bundle` writes, for one new folder of the project. A
plot that breaks a figure rule or cannot be drawn is left out, and the report and the answer of the
step say why (`PlotLeftOutWarning`). `fit_figure` draws data, the model line and, for a model of
two or more components, one dashed line per component (ties applied), with the residuals below. The
one call that gives a paper's files: `write_bundle(build_report(result, title="...",
figures=(fit_figure(result),)), Path("bundle"))`.

## The annotation log in the bundle

`write_bundle(report, directory, annotations=session.annotations)` writes the project's annotation log as `annotations.jsonl`, the bytes of the log, and the checksum list covers it. The whole log goes in, withdrawn annotations and withdrawals included. An empty log gives an empty file. A report does not know its project, so without `annotations` the bundle has no such file. A damaged log raises `LogError` and nothing is written. The parameter CSV carries no log: it is a table for other programs. The verification files of `close_report` read the log from the project and end with it as comments; they run the same code.

## The environment lockfile

`environment.lock` lists each installed distribution with the digest of the file hashes its `RECORD` declares. It names the software a report ran with; it does not re-hash the installed files, so a file edited after installation leaves it unchanged. A distribution without a `RECORD` that hashes its files (a conda or distribution package) makes `write_bundle` raise `ReportError`, as does a `RECORD` that cannot be read. Next step: reinstall that distribution from a wheel with uv or pip, then build the report again.

## Measurement conditions

`build_report(..., conditions=signal.conditions, result_hash=content_hash(stored))` copies each
condition into a `ConditionRow` (name, value, sigma, unit, provenance) bit for bit, in the given
order, with a human text made by `format_value`. The provenance of a condition row is the stored
result's content hash, never the request digest; conditions without a `result_hash` raise
`ReportError`. Every report text (a name, a unit, a title, a message) is one line without outer
white space and without a character of the Unicode categories Cc, Cf, Cs, Co, Cn, Zl or Zp, the set
of `project.tiers` (an empty unit is allowed); names are one identity under NFKC and case folding,
units compare exactly. A condition has no sigma method, so its sigma is a `StatedSigma` (`Sigma`
requires a method); no sigma is `NotGiven` and shows `σ not available: not_given` and a zero sigma
`σ not available: zero_sigma`. `dropped_conditions=(...)` adds one `condition_dropped` warning per
condition a Merge moved to metadata because the merged scans disagree. `parameters_csv` and the
workbook add one `derived` row per derived quantity after the parameter rows (its sigma and method,
or an empty sigma and the reason in `sigma_withheld`), then one `condition` row per condition;
Markdown, HTML and the notebook show a `Conditions` table only when there are some, and the JSON
rendering keeps the numbers at full precision. The `Report` layout is `format_version` 7; other
versions are refused. The `Derived quantities` table follows the parameters when the fit has any:
the height, area and FWHM of each peak spectrafit-core derives them for (`FitResult.derived`), each
as the text of `derived_text` with its sigma or the reason there is none, and the JSON keeps the
value and the typed `Sigma` or `NoSigma`.

## Closing a report

`close_report` (`verify.py`) writes the verification file of a committed fit and runs it in a fresh process. The `files` step `CloseReport` (`close_step.py`) is its door: `sf report close-report --project <root> --yes`, `sf.close_report(..., project=...)` and the MCP tools `report_close_report` (plans, writes nothing) and `report_close_report_commit`. Its run plans the bytes with `verification_files`, the planning half of `close_report`, so every door writes the library's file; the commit writes them and `check_verification_files` runs them before the Operation is appended, and a file that does not verify leaves nothing. The step names the fit by its stored result, model and settings as `LonghandExport` does, and has no `copy_outside`; `bound.py` holds the bound-session and run-ledger checks both steps share.

## Synthetic data

The synthetic generators reach the doors through the steps of `synthetic_steps.py`: the views `Simulate` (`report_simulate`, `sf report simulate`, `sf.simulate`) and `SyntheticScenario` (`report_synthetic_scenario`) return exactly what `generate` and `scenario` of `spectrafit.synthetic` return, and hold no generator logic. The `files` step `SaveSynthetic` (`report_save_synthetic`) keeps a generated signal in the project as `verification/synthetic/<name>.json`, the signal with the spec it came from; a spec with a negative zero is refused, naming the field, since the operation log keeps RFC 8785 canonical JSON (which writes `-0.0` as `0`) and a shipped component's output can depend on the sign of a zero (a log-normal peak at centre `-0.0` is not finite, at `0.0` it is). The view `Verify` (`report_verify`, `sf report verify` and the bare alias `sf verify`) takes the records from the operation log's `save_synthetic` lines, requires each record's spec to equal its logged spec bit for bit (the sign of a zero included), regenerates each from its logged spec, compares every generated field (values, sigma, clean, axis, truth, `provenance.spec_digest`) bit for bit and returns a `VerdictView`: exit 0 when every record checks; 3 (`EXIT_INPUT_CHANGED`) for a record that is missing, swapped, changed, unknown (unlogged, a signal or not), unrecorded or mismatched, for a log line that does not hash to its `plan_hash` (the save line a record is checked against under this release's numerics epoch, any other line under any epoch so far), for a save line whose parameters hold no valid step (every other record is still checked), for a gap in the log and for a torn last log line, whatever `names` selects; else 4 (`EXIT_LINEAGE_DIFFERS`) naming each record and the first field that does not regenerate; 65 only when the record folder is a symbolic link or leaves the project, when a logged record is a link, no regular file, larger than 64 MiB or not a signal (an empty file included), or when a whole log line is not an operation. The log is checked against itself only: its `plan_hash` binds only the kind, the numerics epoch and the parameters of a line; every other field of a log line is unbound, and a record is checked against its logged spec. Removing the whole log together with all records is indistinguishable from a fresh project, which verifies with 0 checked.

## Static background subtraction

Data that arrive already background-subtracted declare it when they are read: `ColumnsOptions(..., static_subtraction=SubtractionRecord(method=..., program=..., version=...))`. The raw signal stores it, the prep pump carries it to every prepared signal, `fit_data_from_signal` puts it on the fit input of every fit of a stored signal, and the stored result keeps a copy (`ModelledResult.static_subtraction`). An inline request declares it on the fit input directly: `FitData(..., static_subtraction=DeclaredSubtraction(...))`. The report step `ReportBuild` (the path of the CLI, the notebook facade and the MCP tool) passes `static_subtraction_flag(request.model, request.data.static_subtraction)` to `build_report(..., static_subtraction=...)`, which adds one `ReportWarning` of kind `static_background_subtraction` after the other warnings; its message names the method, the program and its version, and which background component is still fitted, if any. With the default `None` the report is unchanged. A static subtraction is allowed, but the report never hides it: the flag is in the `Report` and in the Markdown, HTML, notebook and JSON renderings. `close_report` and `CloseReport` fit the stored signal again, so their request carries the signal's declaration; the close refuses a stored result whose copy disagrees with the signal (`check_subtraction_copy`, `SubtractionMismatchError`) and a fit whose data declare otherwise than the signal. The `VerificationPlan` carries the stored copy (left out of the JSON when None); the verification file re-reads the files with the same read options, so the replayed request derives the same declaration from the re-prepared signal and exits 2 when the plan's copy disagrees with it. The close takes the files with the options they were read with, the declaration included; a file read without it reads to another raw signal and is refused. The standalone Longhand flavour refuses a declared read option, since its report could not flag it.

## Read-time notes

`build_report(..., notes=signal.metadata.notes)` copies each `Note` into `Report.notes` unchanged, text included, in the order written. Markdown, HTML and the notebook show a `Notes` section after the conditions only when there are notes: one label line (`Note 1 (file_note)`) and the text with its line breaks; Markdown escapes only what its syntax needs and HTML puts the escaped text in `pre`. The JSON rendering carries the note objects byte for byte. A report without notes leaves the field out of its serialized form, so its bytes and content digest are those of a report built before notes existed.

## Residual diagnostics

Every report has a `residual_diagnostics` section, converged fit or not: `build_report(..., engine=None, thresholds=DEFAULT_THRESHOLDS)` evaluates the fitted model (spectrafit-core unless an engine is given) and calls `spectrafit.assess.lenses.residual_diagnostics`. The section holds up to 21 normal Q-Q pairs and the largest Q-Q deviation, the Jarque-Bera normality statistic, the Ljung-Box statistic with the lag-1 autocorrelation, the threshold version and the flags `UNWEIGHTED` (no sigma, residuals `normalised="by_rms"`), `NON_NORMAL` and `AUTOCORRELATED`. A fit whose residuals cannot be formed gets `status = not_available` with a typed reason. Markdown, HTML and the notebook show a `Residual diagnostics` table and a `Residual Q-Q` table; the JSON carries the same numbers at full precision. The section is recomputed at every build and never stored with the run, so a new threshold version re-evaluates a stored fit without rewriting it. The Q-Q figure is drawn by `show.builders.qq_figure` beside the report.
