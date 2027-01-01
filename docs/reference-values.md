# Reference values

SpectraFit holds a few published numbers that you need beside a fit. Each one is a record with its unit, its zero point, its sign convention, its source and the licence of the source. No fit uses these numbers on its own.

Today there are 14 values for 57Fe. 13 come from one publication of the U.S. National Bureau of Standards (Misc. Publ. 260-13, 1967):

- the isomer shift of a source of 57Co in Cr, stainless steel, alpha-iron, Pd, Cu and Pt, against sodium nitroprusside (printed) and against alpha-iron (computed from the printed numbers),
- the isomer shift of sodium nitroprusside against alpha-iron (computed),
- the quadrupole splitting of sodium nitroprusside. It is the full distance between the two lines and has no zero point.

One value comes from a journal article and is **not a value of a national laboratory**: the isomer shift of a source of 57Co in Rh against alpha-iron.

## All values

The source class of a record is in its field `source_class`, the licence answer in `source.redistribution`.

| Id | Value | Unit | Zero point | Source class | Redistribution |
| --- | --- | --- | --- | --- | --- |
| `fe57-source-cr-vs-snp` | 0.007 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-stainless-vs-snp` | 0.018 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-alpha-fe-vs-snp` | 0.025 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-pd-vs-snp` | 0.044 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-cu-vs-snp` | 0.048 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-pt-vs-snp` | 0.060 | cm/s | sodium nitroprusside | national laboratory | allowed |
| `fe57-source-cr-vs-alpha-fe` | -0.18 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-source-stainless-vs-alpha-fe` | -0.07 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-source-pd-vs-alpha-fe` | 0.19 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-source-cu-vs-alpha-fe` | 0.23 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-source-pt-vs-alpha-fe` | 0.35 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-snp-vs-alpha-fe` | -0.25 | mm/s | alpha-Fe | national laboratory | allowed |
| `fe57-snp-quadrupole-298k` | 0.1726 | cm/s | none | national laboratory | allowed |
| `fe57-source-rh-vs-alpha-fe` | 0.10906 | mm/s | alpha-Fe | literature | allowed |

## 57Co in Rh

- Source: A. Błachowski, K. Komędera, K. Ruebenbauer, G. Cios, J. Żukrowski and R. Górnicki, "Electric quadrupole interaction in cubic BCC α-Fe", J. Alloys Compd. 673, 420-425 (2016), read as [arXiv:1511.04933](https://arxiv.org/abs/1511.04933), p. 7. It prints S = -0.10906(4) mm/s, the shift of an alpha-iron absorber against a source of 57Co in Rh.
- **Our number is not a literal quote: its sign is turned.** The article gives alpha-iron against rhodium. The record gives rhodium against alpha-iron, as all records here do, so it is +0.10906 mm/s.
- The uncertainty of 0.00004 mm/s is the fit uncertainty of one source and one foil. It is not the spread between foils.
- For that spread see R. Subramanian, "Mössbauer spectroscopy, nuclear inelastic scattering and density functional theory studies on oxobridged iron complexes and their reaction under Gif-type conditions", [dissertation, University of Stuttgart, 2010](https://d-nb.info/1010038761/34), p. 28. It prints -0.109 mm/s for an alpha-iron foil against 57Co in Rh, both at room temperature, and says that the value holds for the spectrometer described there. Depending on the purity of the foil, it "usually varies from" -0.102 to -0.114 mm/s. In the sign of our record that is +0.109, and +0.102 to +0.114 mm/s.
- Source and absorber of the article were at about 24 C.
- SpectraFit does not convert this value to the nitroprusside scale.

## The sign

- The value of a host is the transition energy of 57Fe in the host minus that in the reference. A positive value means more energy in the host.
- Shift of an absorber on the reference scale = measured velocity + value of the host of your source. The measured velocity is the energy in the absorber minus the energy in the source. This holds only if the zero of the velocity axis is the source. After `sf.calibrate_velocity` the shift is already relative to alpha-iron, so do not add the value of the host. The page [Technique modules](techniques.md) shows such a calibration.
- In an emission experiment the 57Co is in your sample and the absorber is the reference. The measured velocity then has the opposite sign of the shift of the sample.

The caption of Figure 1 (p. 2) of Misc. Publ. 260-13 can be read the other way round. The axis of the figure and the definition on p. 11 settle it: the numbers are host minus nitroprusside.

## Example

You measure sodium nitroprusside with a source of 57Co in Pd and find the centre of the doublet at -0.44 mm/s.

```python
from decimal import Decimal

from spectrafit.model.reference_values import reference_value

host = reference_value("fe57-source-pd-vs-alpha-fe")
assert (host.value, host.unit, host.relative_to) == (Decimal("0.19"), "mm/s", "alpha-Fe")

shift = Decimal("-0.44") + host.value
assert shift == Decimal("-0.25")
assert shift == reference_value("fe57-snp-vs-alpha-fe").value
```

An unknown id raises an error that names the known ones.

## Limits

- The National Bureau of Standards gives no uncertainty and no temperature for the shifts. The printed numbers are rounded, which alone allows an error of 0.01 mm/s. For Pd and nitroprusside a more precise measurement exists (Violet and Pipkorn, 1971); its numbers are not among these records.
- The record of the quadrupole splitting of nitroprusside is between 1 and 2 % larger than later work of the same laboratory found, which needs no velocity scale (L. J. Swartzendruber and L. H. Bennett, J. Res. Natl. Bur. Stand. 74A, 691, 1970). A velocity scale set with this record can be too wide by as much, which is far more than its uncertainty says. Calibrate with alpha-iron where you can.
- We found no free source of a national laboratory for 57Co in Rh, so its record is a literature value.
- The grade of the stainless steel is not stated.

[Back to the start page](index.md)
