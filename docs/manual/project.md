# Project

A project is a folder. It keeps your data, your results and how each result was made. `sf.commit` stores a result only if it can be run again from the stored raw signals.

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

result = sf.fit(source=source, model=model, project=project)
stored = sf.commit(target=result.result_id, project=project)
assert stored.broken is None

states = sf.run_states(project=project)
assert [run.state for run in states.runs] == ["current"]
assert "version = 1" in sf.recipe_show(target=result.result_id, project=project).text
```

## Describe a stored result

Give a stored result one line in your own words, for example the beam time and the sample:

```python
sf.commit(target=result.result_id, description="second beam time, sample B", project=project)
assert sf.run_states(project=project).runs[0].description == "second beam time, sample B"
```

On the command line, this is `sf project commit --target <result_id> --description "second beam time, sample B"`. The description is optional and has at most 200 characters, on one line. `sf project run-states` shows it beside the result. The result itself stays the same with or without it.

You cannot change or delete a description. To correct one, store the same result again with a new description: the list shows the newest one, and the earlier ones stay in the project. An undo does not remove a description either.

A stale result cannot be stored again, so its description stays as it is. `sf project replay` makes a new result in its place, and that one starts without a description: store it again with one.

The description is part of the project. Whoever gets a copy of the project can read it, so write nothing private. The script of `sf project session-export` repeats it too.

If an agent stores the result, the description is written by the agent. The question before storing marks it as the agent's words; the list shows the text without saying who wrote it.

## Watch a folder

`sf watch` fits files as they arrive in a folder of the project. It reads a file, fits each signal in it and stores each result, without asking you. A file is taken only after it stayed unchanged for `--stable-polls` polls (at least 2), so a file that is still being written is left alone. A file whose content the project has already fitted and stored is skipped, whatever `--options` and `--model` it was fitted with. To fit it again, read and fit it yourself, or watch it in a new project. The command stops after `--ticks` polls, or on Ctrl-C. Without `--ticks` it runs until then. While the watcher runs, a file that failed is not tried again until it changes.

A file whose axis looks like the wrong column waits. The watcher shows the warning once, and neither reads the file into the project nor fits it; the other files go on. If the warning is right, start the watcher again with corrected `--options`, for example with another `axis_index`: it takes the same file then. The warning can be wrong, for example for a true loop beside a column that only rises. Then read and fit the file yourself with the two commands the watcher shows. If another file of the project has a signal of the same name, give the id in place of the name: the read shows it as `content_id` with `--json`. If a file waits after `--ticks` polls, the last line names it and the exit code is 65. The function `sf.watch_poll_once` and the tool for agents only look at names, sizes and hashes, so they call such a file ready (`submit`); the warning comes with the read.

Any other fit that did not converge or has warnings is stored. The warnings go to standard error, so read them before you use a result.

This writes a new spectrum into the folder `incoming` of the project from the example above:

```python
Path("incoming").mkdir()
new = 1.0 + 2.5 * np.exp(-0.5 * ((x - 5.2) / 0.5) ** 2)
new += np.random.default_rng(8).normal(0.0, 0.02, x.size)
np.savetxt(
    "incoming/scan.csv",
    np.column_stack([x, new]),
    delimiter=",",
    header="energy,signal",
    comments="",
)
```

Watch it, with the column options and the model written as JSON. Each of the two options also takes `@` and the name of a file that holds the JSON:

```bash
sf watch --project . --folder incoming --pattern '*.csv' --options '{"axis_unit": "eV", "value_unit": "a.u.", "table": {"delimiter": ",", "header_rows": 1}}' --model '{"components": [{"kind": "constant", "id": "bg", "c": {"value": 1.0}}, {"kind": "gaussian", "id": "peak", "amplitude": {"value": 1.5}, "center": {"value": 4.8}, "sigma": {"value": 0.6}}]}' --interval 0.2 --ticks 3
```

The command can end without an error although a file failed, so check what was stored. The project now holds a second result:

```python
runs = sf.run_states(project=project).runs
assert [run.state for run in runs] == ["current", "current"]
```

## Show a stored result

`sf show result` shows a result that is stored in the project: its parameters with their errors and units, the statistics and the warnings, in the words `sf fit` writes. `sf watch` stores fits without asking, so this is how to read them. It stores and logs nothing.

Without `--target` it shows the result stored last:

```bash
sf show result --project .
```

`--target` takes the label of a signal, or the file it was read from, as a path in the project or as the name alone:

```bash
sf show result --project . --target incoming/scan.csv
```

Where one signal was fitted and stored several times, the last one is shown. Where a name means different results, such as two columns of one file, or a single fit and a joint fit of one signal, the command lists them with their content ids and shows none; take one of the ids as the target. The ids of all stored results are listed by:

```bash
sf project find-documents --doc-type '"modelled_result"' --json --project .
```

`sf fit fit` and `sf fit joint` record that a fit was run, but store no result. Store it with the line the fit prints last, `sf project commit --target <result_id>` with the id of the result filled in. A batch (`run_selection`) stores no result, so it cannot be shown: its table is the `ResultsTable` that call returns.

The command runs the recorded fit step again on the stored signal, so that the warnings are there too. Where that does not give the stored result again, by the rule a replay uses, nothing is shown. Warnings, derived quantities, statistics and robust errors are those of this run: a stored result does not hold them. A result whose input was superseded is marked. A damaged newest result is named, and no older one is shown in its place. A name that may mean a damaged result is refused too, for example where two columns of one file have the same name and one of their results is lost. If other stored results cannot be read, the output says how many; in the JSON this is `unreadable_results`. `--json` prints the stored parameters, the derived quantities, the statistics, the warnings and, in `notes`, the other lines of the text. In Python, `sf.result(target="incoming/scan.csv", project=project)` returns the same, with the whole fit under `fit`:

A stored result can come from a fit that this version refuses, because a tied parameter ended [outside its own limits](fit.md#limits-of-a-tied-parameter). It cannot be shown, reported or exported as longhand, and the message says so. Its numbers are still in the project: `project.fetch(result_id).parameters` reads them in Python. Change the tie or the limit, fit again and store the new result. The same holds for a stored result with a profile interval that needed trial fits beyond such a limit: it is not made again.

```python
shown = sf.result(target="incoming/scan.csv", project=project)
assert [signal.path for signal in shown.signals] == ["incoming/scan.csv"]
assert shown.fit is not None
assert shown.warnings == shown.fit.shown_warnings
```

## Claims

A claim is a statement about some spectra, such as how many components they need. `sf claim new` registers it, together with a falsification rule: the criterion (AIC or BIC) and the margin by which the claim must lose to be refuted. The rule is mandatory and cannot be changed afterwards. `sf claim select` compares two claims, each by one stored fit result of the same spectrum, and stores the verdict. The losing claim stays in the list as a negative result. A selection is final: an undo does not take it back. `sf claim list` shows the claims and their status:

```bash
sf claim list --project .
```

## Settings

`sf config show` prints each setting, its value and where the value came from:

```bash
sf config show --project .
```

The first of these that holds a value wins:

1. an explicit argument, such as `--set show.dpi=600`;
2. the environment variable `SPECTRAFIT_<UNIT>_<NAME>`, such as `SPECTRAFIT_SHOW_DPI`;
3. the file `spectrafit.toml` in the project folder;
4. the file `settings.toml` in your SpectraFit folder (`SPECTRAFIT_HOME`, else `$XDG_DATA_HOME/spectrafit`, else `~/.spectrafit`);
5. the built-in default.

Each setting says its state. `sf config show`, `sf.settings()` and the MCP resource `spectrafit://project/settings` give the same one:

- **in effect**: SpectraFit reads the value;
- **no effect yet**: nothing reads the value, and the line says what is missing;
- **fit step default**: the default of a field of the fit step. Files and variables cannot change it, so that a stored result says how it was made. A settings file that names one is refused, and an environment variable for it is ignored.

If a file or a variable sets a value that does nothing, the line says so and names the file and table, or the variable.

A variable that begins with `SPECTRAFIT_` and that SpectraFit does not read is probably misspelled. The last lines of `sf config show` name each one, never its value; in Python and in the JSON they are `unknown_variables`.

| Setting | Default | State | What is missing |
| --- | --- | --- | --- |
| `read.preview_rows` | `20` | no effect yet | no read command prints rows of a table yet |
| `prepare.preview_points` | `500` | no effect yet | no command draws a preview of a prepared signal yet |
| `model.expression_style` | `"unicode"` | no effect yet | no output writes an expression in a chosen style yet |
| `fit.progress` | `false` | no effect yet | a fit reports no progress yet |
| `fit.kind` | `"trf"` | fit step default | |
| `fit.iteration_limit` | `200` | fit step default | |
| `fit.convergence_tolerance` | `1e-12` | fit step default | |
| `assess.top_warnings` | `5` | no effect yet | every warning is listed; nothing shortens the list yet |
| `show.figure_format` | `"svg"` | no effect yet | no sf command saves a figure yet |
| `show.dpi` | `300` | no effect yet | no sf command saves a figure yet |
| `show.color` | `"auto"` | in effect | |
| `report.language` | `"en"` | no effect yet | reports are written in English only |
| `report.author` | `""` | no effect yet | a report has no author field yet |
| `project.log_level` | `"warning"` | in effect | |

`show.color` is for `sf` only: a notebook and the MCP server draw no terminal colour. It takes `auto`, `always` or `never`. `never` removes all colour. `auto` colours a terminal, unless `TERM` is `dumb`. `always` also colours a terminal whose `TERM` is `dumb`. `NO_COLOR`, a pipe and `--json` output are never coloured, whatever the setting says.

`project.log_level` takes `debug`, `info`, `warning` or `error`. It is the level of SpectraFit's own messages in `sf` and in the MCP server, which write them to the error output. Lines of the MCP framework itself are not affected, and the logging of your own program or notebook is not changed. Warnings that are part of an output, and warnings about your results or stored data, are shown at every level. At `error` one thing is left unsaid: that the document index, a cache in `.spectrafit` that is rebuilt when needed, could not be written. Neither setting changes a number or what is stored.

A settings file or a variable that is refused, for example for a value outside its range, is left out as a whole, and the other places still count. A command names what it left out in one line on the error output and goes on. `sf config show` prints every setting with the value that applies, names each refused place and exits with code 78. `sf.settings()` and the MCP resource raise the first refusal instead.

## Recipes

A recipe is the list of steps that made a result, with their inputs and parameters. `sf recipe show --target <result id>` prints it as TOML. `sf recipe export --target <result id> --to python` writes it as Python calls; `--to` also takes `toml`, `mcp` and `graph`.

## Approve code from an agent

An agent can file Python code for something no step does. SpectraFit keeps it inside the project and never runs it. It becomes a file in `procedures/` only when you promote it. The agent gets an id for the code, 64 hex digits, which is the checksum of the code.

In a Jupyter notebook, `%load_ext spectrafit.notebook` makes results show themselves. For the code, make the project session with `sf.open_project` and end a cell with `promote_display(project, proposal_id, "my_name")`, imported from `spectrafit.project.promote_display`. The display shows the target file, the checksum, the whole code with line numbers, the matching terminal command and a button, "Approve and promote". Nothing is written until you click it. A click made by a script in the page is ignored, so only your own click on the button promotes. This is not a full wall: a program that controls the browser or the notebook kernel could still do it. A notebook without a running widget shows the code and the command, but no button.

In a terminal, `sf project promote-code <id> --to my_name --project .` shows the code, asks and writes `procedures/my_name.py`. It needs a person at a terminal and takes no `--yes`.

## Commands

- `sf project commit`: store a result by its content id, only if it replays; with `--description`, one line of your own words goes with it.
- `sf project dataset-revisions`: list the revisions of a dataset.
- `sf project discard-proposal`: discard a code proposal of an agent.
- `sf project find-documents`: find stored documents.
- `sf project list-claims`: list claims and their status.
- `sf project list-collections`: list collections.
- `sf project move-member`: move a member of a collection to another revision.
- `sf project new-claim`: register a claim about spectra.
- `sf project new-collection`: name a list of documents.
- `sf project propose-action`: propose a writing step before it runs.
- `sf project propose-code`: keep code written by an agent for a person to review.
- `sf project recipe-export`: export the recipe of a result.
- `sf project recipe-show`: show the recipe of a result.
- `sf project reject-action`: reject a proposed step.
- `sf project replay`: run stale results again.
- `sf project run-states`: show the stored results, which of them are current or stale, and their descriptions.
- `sf project select-claim`: choose between two claims.
- `sf project session-export`: write the committed steps as a shell script. The script stops at the first step that is refused, such as a fit that ended with a tied parameter outside its limits, and the steps after it do not run.
- `sf project show-snapshot`: show a snapshot after checking its files.
- `sf project snapshot`: freeze documents into a snapshot.
- `sf project supersede`: record that one document replaces another.
- `sf project undo`: undo a command on datasets and claims.
- `sf project watch-poll-once`: check a folder once for new files.

The commands on collections, claims, snapshots and replaced documents take a signal by its [name or its content id](prepare.md#name-a-signal-on-the-command-line).

`sf project snapshot` keeps a copy of the `uv.lock` file and reads `uv.lock` in the project folder unless you name another one. For `lockfile` (`--lockfile`): give the uv.lock this environment was installed from.

An export of a project carries its notes. It then says how many go out and that they may hold names and sample data, so read them before you pass the export on. The command line writes this notice to standard error, the MCP server sends it beside the result, and a notebook shows it after `%load_ext spectrafit.notebook`.

The MCP tools of this unit start with `project_`.

[Back to the start page](../index.md)
