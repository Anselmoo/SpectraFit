# `spectrafit.mcp`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The MCP door: a thin adapter over library types. `_adapter.py` is the only module that imports fastmcp; `_generator.py` turns every registered step into a dry-run tool and a confirm-token commit tool named `<unit prefix>_<kind>`. No domain logic lives here.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
mcp/
├── README.md
├── __init__.py
├── __main__.py
├── _adapter.py
├── _bounds.py
├── _generator.py
├── _models.py
├── _notes.py
├── _preview.py
├── _prompts.py
├── _resources.py
├── _run_worker.py
└── _runs.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Register with a client

Run this in the project folder; the server binds that folder (`--project .`, read once at start):

```sh
claude mcp add spectrafit -- uv run python -m spectrafit.mcp --project .
```

To list fewer tools, add `--units` with one or more unit prefixes (`read`, `prep`, `model`, `fit`,
`assess`, `show`, `report`, `project`), comma-separated or repeated, e.g. `--units fit,prep,project`.
Writing needs `project`, whose tools commit what was approved. The
server then lists only those units' tools and the resources whose URI starts with one of them;
the server-wide resources (`host_info`, tool status, ASCII names, schemas) are left out. An
unknown prefix stops the server with the valid ones.

Where the client can ask you, the question names first what the server knows (step, plan, proposal,
number, type, folder and size of the files) and then the agent's own words, each line marked `agent>`:
the file names, the parameters of the very step that is committed, the reason and the expected outcome,
shortened and with every character that hides or moves text as its escape. A cut names the way to the
full text, or says that there is none. Nothing checks what they claim: a well-worded text can talk a user into a
yes, and the approval is the user's responsibility.

Where the client cannot ask you (no elicitation), an agent gets no confirm token for its own
proposal. The proposal stays open until you accept it in a terminal: `sf project accept-action`
lists the open ones, `sf project accept-action <id> --project .` shows one, asks and commits it.
`--allow-agent-commits` lets the agent commit without you; the operation log then records
`user_asked: false`. The option has no environment variable.

`--project` and `--units` can come from the environment instead: `SPECTRAFIT_PROJECT` (an absolute
folder) and `SPECTRAFIT_UNITS` (prefixes separated by commas). An option that is given wins.
A `.env` file in the start folder is not read; FastMCP's own settings come from `FASTMCP_*`
variables, or from the file that `FASTMCP_ENV_FILE` names.

The tool list leaves out the JSON Schema of the results: it was almost half of the list, and a client
reads the structured result without it. The resource `spectrafit://<prefix>/output-schema/{tool}` gives
the schema of one tool with its fields described; `--output-schemas` puts all of them into the list.

## Long-running steps

A step that sets `long_running = True` has no blocking view tool. `<unit prefix>_<kind>_start` returns a
`run_id` at once, and the work goes on in a process of its own (`_run_worker.py`). `run_status` tells
the state (`running`, `finished`, `failed`, `cancelled`) and gives the output of a finished run; an
output above the limit below comes back as the summary, with pages under `spectrafit://run/result/`.
`run_cancel` kills the process and everything it started. The two run tools are listed once, and only on
a server that offers such a step; no step of this version is one. A server
runs four at a time, forgets its runs when it stops, and stops them then. An input that only the
session holds must be committed first, because the process of a run reads the project, not the session.

## Large results

A tool result carries at most 65 536 bytes of JSON inline. A larger output comes back as a
summary: `content_id`, `n_points`, `min`, `max`, the size and the largest arrays, and a `uri` such
as `spectrafit://prep/result/<content_id>/{page}` (the prefix is the tool's unit). Read the pages
`0` to `n_pages - 1` from that resource; a page holds at most 10 000 points and at most 65 536
bytes of JSON text, and names each place by a JSON pointer and `kinds` (`k` for a key, `i`
for a list position). An output with a key path longer than 256 characters is paged as its JSON
text in pieces, to be joined and parsed. The server keeps the
last four oversize results in memory, so an evicted or unknown id is answered by calling the tool
again. A preview of a prepared signal comes with a PNG as image content, at most 1 MiB as base64.
