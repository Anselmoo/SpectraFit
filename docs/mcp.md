# MCP server

MCP (Model Context Protocol) is a way for an AI assistant to call programs. The SpectraFit MCP server lets an assistant read, prepare, fit and report your spectra with the same steps as the command line and Python. It runs on your computer and talks to the client over standard input and output.

Each step has a tool, for example `fit_fit`: it computes and writes nothing to the project. A step that can write has a second tool whose name ends in `_commit`, for example `fit_fit_commit`.

## Connect a client

Make your data folder a project first. The server does not start on a folder that is not one. This line does it for the folder you are in:

```bash
sf project init .
```

`pip install` puts the program `sf` into its Python environment, see [Install](../README.md#install). A bare `sf`, as in the commands on this page, is found only while that environment is active. Without it, write the full path of `sf` in the environment: `bin/sf`, on Windows `Scripts\sf.exe`.

Then register the server with your client. With Claude Code, run this in your data folder:

`claude mcp add spectrafit -- /path/to/environment/bin/sf mcp --project .`

Another client needs the same command: the program `/path/to/environment/bin/sf` with the arguments `mcp --project /path/to/data`.

If you work from a checkout of the repository, write `uv run --no-dev --project /path/to/checkout sf` in place of `sf`, with the path of your checkout.

`sf mcp` takes these options:

- `--project`: the project folder. It is read once, when the server starts. Without a project the server writes nothing and takes no file paths.
- `--units`: serve only some tools. The names are `read`, `prep`, `model`, `fit`, `assess`, `show`, `report` and `project`, separated by commas, for example `--units fit,prep,project`. Writing needs `project`: its tools file the proposal that every write needs, see below. The full list holds all 79 tools and is about 0.5 MB of text, which is still a lot for an assistant to load, so name only the units you need. `show` has one tool, `show_result`, for a stored result; figures come from Python.
- `--output-schemas`: put the form of each tool's result (its JSON Schema) into the tool list too. The list is then about 1 MB. You need this only for a client that checks results against a schema. The results are the same without it.
- `--allow-agent-commits`: see below.

Instead of the first two options you can set `SPECTRAFIT_PROJECT` (an absolute folder) and `SPECTRAFIT_UNITS` (names separated by commas). An option wins over its variable.

The tool list says what a tool takes, not what it returns. To see the form of one result, read the resource `spectrafit://<unit>/output-schema/<tool>`, for example `spectrafit://fit/output-schema/fit_fit`. It also explains each field.

## What the agent sees of your signals

`read_read` answers with one entry per signal of the file, in the order of the file: the content id, the label, the unit of the axis, the unit of the values and the number of points. The label is the header of the column. It is empty (`null`) for a file without a header. The agent gives the content id as `source` to the next steps, or the label once the read is committed.

`read_read_commit` gives the same entries when they are short. With more than 50 signals, or with very long labels or units, it leaves them out and says so in `signals_left_out`; `read_read` still gives them.

If the axis looks like the wrong column, both answers have the list `axis_warnings`. Its entry gives the column that was read as the axis (`axis_index`), up to three columns that may be the axis (`candidates`) and a sentence that says what to do. The numbers count from 0. Without such a warning the list is left out.

## A call, with its arguments

The tool of a step takes all fields of the step inside one argument, `step`. A field of the step
beside it is refused. `fit_fit` also takes `start_check`: `false` leaves out the [repeats from other start
values](manual/fit.md#did-the-fit-end-in-the-right-place). A `_commit` tool also takes
`confirm_token`, the token you get after your yes. This call smooths a stored signal:

```python
tool = "prep_smooth"
arguments = {
    "step": {
        "source": "sha256:736718feddb131ee7a5c627cea33f34b77b0e5a0826a69e4b47850f1dd3da1f2",
        "method": {"method": "moving_average", "window": 5},
    }
}
```

The `source` is the content id of your own signal, not the one shown here. The signal must be
stored in the project: read it with `read_read_commit`, or on the command line with
`sf read read`. The result of `read_read` alone is not stored.

## A result that is too large to send

A result is not sent if its message would be larger than 65536 bytes. The message holds the JSON
twice, so this happens from about half of that. The tool answers with a summary instead: the
number of points, the smallest and largest number of the largest arrays, the warnings, the number of
pages (`n_pages`) and the address of the pages (`uri`), such as
`spectrafit://prep/result/sha256:…/{page}`.

A page is an MCP resource, not a tool, so your client has to be able to read resources. Replace
`{page}` by `0`, `1` and so on up to `n_pages - 1`, and read each one. A page holds at most 10000
points and at most 65536 bytes.

- `head` holds the single values, such as units. Only page 0 has it.
- `slices` holds the arrays. Each entry names its place in the result (`path`, a JSON pointer such
  as `/signal/values`), the position of its first value (`start`) and the `values`. Put the slices
  of one `path` together in the order of `start`.
- Where `text` is true, the values are pieces of one long text. Join them.

The server keeps the four large results used last, and only while it runs. For an older one it
answers that it holds no such result. Call the tool again.

## How you approve what the agent writes

Before an agent can write with a step, it files a proposal: the step, its parameters, why, and what it expects. Then it commits that same step.

**Your client can ask you.** Some clients can show a question from the server (MCP elicitation). The server then asks you before each write, also before it files a proposal. Only your yes lets the agent go on.

The question has two parts. First comes what SpectraFit knows itself: the step, the proposal it accepts, and the number, type, folder and size of the files it writes. Then comes what the agent wrote or could choose: the file names, the parameters, the reason and the expected outcome. Each of these lines starts with `agent>`. Characters that could hide or move text are shown as codes, for example `\u202e`, and a wide gap as its number of spaces.

- **A long line wraps on your screen.** The wrapped part has no `agent>` in front, but it still belongs to the agent. The agent's words end only at the line `End of the agent's words.`
- **Long texts are cut.** The question shows 600 characters of each parameter, of the reason and of the expected outcome, then the full length. The parameters include all default values, so a model is often cut. The last line of the question then says how to read everything: say no, and run `sf project accept-action` with the number of the proposal. The proposal stays open.
- **Before a proposal is filed, nothing shows its full text.** Filing runs nothing. After it, the same command shows the text. For code an agent files, the command lists the full reason, but nothing shows a cut expected outcome.

**Your client cannot ask you.** This also holds for clients that use the newer versions of the protocol. The agent files the proposal, but it cannot commit the step. The proposal stays open. You accept it yourself, in a terminal, in the project folder. This lists the open proposals:

```bash
sf project accept-action --project .
```

Give the number of a proposal, as in `sf project accept-action 3 --project .`. The command shows the same two parts as the question above, with nothing cut. Then it asks you, and commits the step on your yes. It needs a person at a terminal: it takes no `--yes` and no piped answer.

Filing a proposal, rejecting one, and filing code for you to review need no person at this kind of client. They only record a request. Code an agent files is never run; see [the project chapter](manual/project.md).

## Giving up the approval

With `--allow-agent-commits`, an agent can commit its own proposals when the client cannot ask you. Then nobody checks a write before it happens. The operation log of the project records that no user was asked. A client that can ask you still asks.

## What this does not protect against

**A well-worded text can talk you into a yes.** The reason and the expected outcome are written by the agent, and SpectraFit does not check whether they are true. The agent may be wrong, or it may repeat an instruction that was hidden in a file or a web page it read. Judge a step by what it does: its kind, its parameters and the files it writes. Say no if you are not sure. The approval is your responsibility.

The approval guards the MCP tools. It does not guard your computer. An agent that also has a shell can run `sf` itself, for example a command with `--yes`, or it can drive a terminal and answer the question. The log is a record, not a proof of who acted. Give an agent a shell only if you trust it with your project.

[Back to the start page](index.md)
