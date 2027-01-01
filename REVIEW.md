# Review rules

What a reviewer needs to know about SpectraFit 2. The general rules for code are in
[`CLAUDE.md`](CLAUDE.md).

SpectraFit is used in research. A wrong number in a fit result is worse than a crash, because nobody
notices it.

## Fit results

- A change to a model, a default, a constant, a tolerance or a prepare step can change results.
  Report it if the pull request does not say so and no test compares the numbers.
- `amplitude` is the height of `GaussianPeak`, `LorentzianPeak` and `PseudoVoigtPeak`, not their
  area. `sigma` is the standard deviation of a Gaussian and the half width at half maximum of a
  Lorentzian. Mixing them up is a real defect.
- A result that may mislead carries a typed warning. Report a change that drops a warning, softens
  its condition or hides it at one of the doors.
- A stored number, a reference value or a tolerance that changes only to make a test pass is a
  defect.

## Things users depend on

- The command line, the notebook and the MCP server are generated from the steps and hold no logic
  of their own. A new rule belongs into the library.
- Before 2.1.0b1 names and stored formats may still change. Such a change still needs a line in
  `CHANGELOG.md`, and a project that can no longer be read has to be refused with a clear message.
- The code is meant to run on Python 3.13 and newer, on Linux, Windows and macOS. Report paths, encodings or
  line ends that work on only some of them.

## Known and intended

- Files that a tool generates say so in their first lines. Review their source instead.
- `src/spectrafit/show/_widget_esm.py` is the packed form of `plotlib/`. Do not review its content.
- Long literal tables of numbers in `tests/golden` are recorded results. What matters is why they
  changed, not each number.
