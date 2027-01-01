<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The read unit: library functions that turn the bytes of a data file into L0 `RawSignal`s. `columns.py` reads delimited text in column or row orientation with typed `ColumnsOptions`, capped at `MAX_TABLE_BYTES` and `MAX_TABLE_ROWS` (`TableTooLargeError`); `axis_check.py` warns when the axis of a table looks like the wrong column, and changes nothing; `long.py` converts between long-format XYZ tables and rectangular `Grid2D` maps and cuts a map into signals; `stats.py` computes load statistics once per file content hash and reader options in a `ReadSession`; `digitized.py` holds `DigitizedSignal`, digitized data with its provenance and a derived noise model; `hdf5.py` opens an HDF5 or NeXus file in its own child process (`open_hdf5`: bytes over a pipe, hash computed by the caller, deadline, CPU and memory limits, `Hdf5ProcessError`), whose handle explains the file (`data_explain`: tree, shapes, dtypes, attributes, previews, NXdata signals, links listed and never followed) and reads one line of a signal as a typed hyperslab (`read_hyperslab`, selection kept in the read-time metadata); `nexus.py` holds those reads as private in-process functions and their capped options, run only in the child (`_hdf5_child.py`) and by tests on synthetic files, through the optional `hdf5` extra; HDF4 is not supported; `hdf5_step.py` is the view step `ExplainHdf5` (`sf read explain-hdf5`) behind the `hdf5` extra, which checks the extra in the calling process and raises `Hdf5ExtraMissingError` with the one install hint of every door; `result_h5.py` holds the compression default for HDF5 result arrays; `pdf_tables.py` reads published parameter tables from a PDF's text layer or by OCR; pdfminer parses only in a child process (`_pdf_text.py`, bounded inside by `_pdf_guard.py`), which also builds each page's table, so no glyph reaches the caller, and PDFium renders only in another (`_pdf_render.py`), both with the frames and limits of `_child.py`, and a child's refusal crosses as a typed kind whose text the caller writes (`_pdf_refusal.py`). `kimopack.py` and `skultrafast.py` read the time-resolved files of KiMoPack (`.SIA` text and the HDF5 project, an assumed layout) and of skultrafast (text) as one signal per delay by parsing the bytes, never importing either package (`timeresolved.py` holds their shared options, units and caps); the HDF5 project is read in the `open_hdf5` child, whose in-process pandas-frame read is `_kimopack_hdf5.py`. `detector_map.py` reads a table of detector pixels by column name into a stored map; `detector_spectrum.py` reads reduced spectra of a planar detector in two text layouts, pixel and counts, and a tagged text with a `<DATA>` block. The readers take bytes (or a stream) and open no file; the HDF5 child and the two PDF children are the only subprocesses. Imports `project`, `signal` and the foundation.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
reading/
├── README.md
├── __init__.py
├── _child.py
├── _files.py
├── _hdf5_child.py
├── _kimopack_hdf5.py
├── _pdf_guard.py
├── _pdf_refusal.py
├── _pdf_render.py
├── _pdf_text.py
├── axis_check.py
├── columns.py
├── counts.py
├── detect.py
├── detector_map.py
├── detector_spectrum.py
├── digitized.py
├── hdf5.py
├── hdf5_step.py
├── kimopack.py
├── long.py
├── nexus.py
├── pdf_tables.py
├── read_step.py
├── result_h5.py
├── skultrafast.py
├── stats.py
└── timeresolved.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## File types of the read door

`sf.read`, `sf read read` and the MCP read tool detect the type of a file from the content of its first 64 KiB
(`detect.py`); the extension plays no part. A table and a matrix can be the same bytes: a numeric table of three
columns or more in blanks or tabs is also a delay matrix to its readers, and a head that ends before the file does
may show too little. The table is the ordinary case, so such a file is read as a table of columns, with a warning
that names the other readings and how to give the type (`file_type`); `file_type="columns"` confirms the table and
silences it. A matrix is detected only on a clear sign, a blank or text corner, and a map only as a complete grid of
at least 2 x 2 in a file seen whole. The cost: a matrix with a number in its corner (the `0` that `savetxt` writes)
is read as a table, with the warning. A file no table reader takes that fits two other formats, or none, is refused
with the candidates named. The rule and the files it covers are in the docstring of `detect.py`.
`file_type` names the type yourself, and options that say how a table is written (delimiter, header rows, column
indices) name it a table of columns; neither is ever second-guessed. Delimiter and header of a table stay with the rule
of `TableFormat.delimiter = "auto"`. A long table and the time-resolved matrices need `coordinate`, the name and unit
of their second axis. A general HDF5 file is refused with the way to list and read its datasets.

## Not supported

- **HDF4.** `open_hdf5` and its `data_explain` and `read_hyperslab` read HDF5 and NeXus (HDF5) only. An HDF4 file is
  refused with a `ReadError` that names the format; convert it first (for example with `h4toh5`).

## Assumed layouts

- **KiMoPack HDF5.** `read_kimopack_hdf5` reads the pandas fixed-format frame (`axis0` columns,
  `axis1` index, `block0_items`, `block0_values` stored index by columns with `transposed=True`; read
  from `pandas/io/pytables.py` 3.1.1) in the group `ds` of a project file, through the `hdf5` extra.
  Other `pandas_type`, `ndim`, `nblocks`, multi, date or period indexes and a column order that
  differs from `axis0` are refused. That KiMoPack writes this layout is assumed from public
  documentation; it is tested only with synthetic frames written with h5py in pandas' layout. Links, virtual
  and external datasets are refused. The file is read in the child process of `open_hdf5`:
  a crash, hang or memory breach of libhdf5 is `Hdf5ProcessError`, never a lost caller.
