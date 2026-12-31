# NIST StRD reference datasets

The sixteen `.dat` files are unmodified copies of datasets from the NIST Statistical Reference Datasets (StRD),
Information Technology Laboratory, National Institute of Standards and Technology
(https://www.itl.nist.gov/div898/strd/), retrieved 2026-11-21 (the first four) and 2026-12-08 (the other twelve):

| File | Source |
|---|---|
| `Eckerle4.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Eckerle4.dat |
| `Roszman1.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Roszman1.dat |
| `Norris.dat` | https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat |
| `Pontius.dat` | https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Pontius.dat |
| `MGH09.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/MGH09.dat |
| `Misra1a.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat |
| `Misra1b.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1b.dat |
| `BoxBOD.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/BoxBOD.dat |
| `Thurber.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Thurber.dat |
| `Hahn1.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Hahn1.dat |
| `Kirby2.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Kirby2.dat |
| `Misra1d.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1d.dat |
| `MGH17.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/MGH17.dat |
| `Gauss1.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Gauss1.dat |
| `Gauss2.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Gauss2.dat |
| `Gauss3.dat` | https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Gauss3.dat |

The bytes are kept as fetched (CRLF line ends); the SHA-256 of each file is pinned and checked in
`tests/test_nist_strd.py`. The data are a work of the US Government, produced by NIST, and are used here as
test oracles for the solvers. They are not covered by this repository's BSD-3-Clause licence. Credit for each
dataset goes to NIST and to the contributors named in each file's header.
