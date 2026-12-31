# SpectraFit 2

SpectraFit fits spectra.

Version 2 is an alpha. Until 2.1.0b1, names and stored formats may still change.

## SpectraFit 1

SpectraFit 1 is at its end of life: 1.5.3 is its last planned release. It stays on PyPI, and `pip install spectrafit` installs it until 2.1.0 is out.

SpectraFit 2 has no v1 to v2 migration.

## Install

See [Install](../README.md) in the README: it also lists the optional extras.

## Three ways in

- Python: `import spectrafit as sf`
- Command line: `sf --help`
- [MCP server](mcp.md) for AI tools: `sf mcp`

## For your own code

- [SDK](sdk.md): helpers to compare two signals; provisional.

## Tutorial

- [First fit](tutorials/first-fit.ipynb): make a spectrum, fit it, read the report.

## Architecture and decisions

- [Architecture and decisions](architecture.md): how the program is built, and why.

## Manual

The manual has one chapter for each of the eight units.

1. [Read](manual/read.md)
2. [Prepare](manual/prepare.md)
3. [Model](manual/model.md)
4. [Fit](manual/fit.md)
5. [Assess](manual/assess.md)
6. [Show](manual/show.md)
7. [Report](manual/report.md)
8. [Project](manual/project.md)

## Techniques

- [Technique modules](techniques.md): X-ray absorption, emission, RIXS cuts and Moessbauer.

## Design values

- [Design values](style/README.md): colours, sizes and fonts of pages and figures, also as CSS and JSON.

## Reference values

- [Reference values](reference-values.md): published numbers for 57Fe, with their sign convention and source.
