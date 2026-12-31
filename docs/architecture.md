# Architecture and decisions

This page tells how SpectraFit 2 is built and which decisions shape it. It is for readers of the source code. To use the program, start with the [manual](index.md).

## The aim

Every number SpectraFit gives you comes with the evidence to defend it, or a warning saying why you can't.

The program assumes one thing about your data: a measured value is a model value plus noise, and the kind of noise is known.

## The parts

SpectraFit 2 is a Python application. The fit itself runs in a separate package, `spectrafit-core`, which is written in Rust.

- **Doors.** The Python functions, the command line `sf` and the MCP server are three ways to the same steps. They hold no calculation of their own, and the tables behind them are generated from one list of steps.
- **Eight units.** Read, prepare, model, fit, assess, show, report and project. Each unit is one part of the package, one group of commands and one chapter of the manual.
- **Technique modules.** They sit on top of the units and add models for one kind of measurement.
- **Foundation.** The steps, the stored data types and the error types. Everything else uses them.

A part may import only from the parts below it. Only one module may import `spectrafit_core`, and only one may import the command-line library.

## The decisions

### A result is stored only if it can be calculated again

`sf.commit` calculates the result again from the raw files in a new process. It stores the result only if both agree. Otherwise the project records that the result was not reproducible.

Reason: notebook cells are often run out of order, and then nobody can repeat the number.

### Data and results have a fingerprint of their content

Raw data, prepared data, fitted models and derived tables are kept apart. Each is named by a hash of its content, so a change is seen.

### Preparation is a chain of named steps

Each step takes data that cannot be changed and returns new data that knows how it was made. The recipe is read from the data. Nobody has to write it down.

### The background is part of the model

By default the background is fitted together with the peaks, so its uncertainty reaches the peak parameters. A background that was subtracted before the fit is allowed and marked as such.

### One rule decides which uncertainty is shown

The rule is applied once for each fit. Python, the command line, the MCP server and the report show the same uncertainty, or the same reason why there is none.

### Methods are checked against independent sources

Methods are written from the literature and, where a reference exists, tested against another open-source program or published values. That program is used only in the tests.

### Types are explicit

Every stored or exchanged value is a Pydantic model. Files that people write are TOML.

### The library never prints

Library code returns results and warnings. Only the command line writes to the terminal.

### The core brings its own linear algebra

`spectrafit-core` uses linear algebra written in Rust and needs no BLAS or LAPACK from the system. So there is one library less that can change a result.

## What is left out

- SpectraFit 2 has no graphical user interface and no hosted service.
- It does not read settings or results of SpectraFit 1.
