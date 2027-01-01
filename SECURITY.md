# Security policy

## Supported versions

Only the newest version of SpectraFit gets security fixes. While version 2 is an alpha, that is the
newest alpha. SpectraFit 1 is at its end of life and gets no further fixes.

## Report a vulnerability

Please report it privately, not in an issue: open the
[Security tab](https://github.com/Anselmoo/SpectraFit/security) and choose "Report a vulnerability".
Say which version you use (`sf --version`), what happens and how to repeat it. A made-up file that
shows the fault helps more than your own data.

## What to know when you use SpectraFit

- Data files are read as data. No file you read is run as code.
- `sf mcp` gives an assistant access to the project folder it was started for. Saving asks you
  first, unless you start it with `--allow-agent-commits`.
- A report holds your data, your notes and the versions of the packages used. Look through it before
  you pass it on.
