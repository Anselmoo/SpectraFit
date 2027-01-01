"""Write a map to a NeXus file or to a long text table.

Both forms keep every number bit for bit: HDF5 stores the float64 values as they are, and the table
writes the shortest decimal that reads back to the same float64.

`map_to_nexus` gives one ``NXdata`` group ``/entry/map`` with the datasets ``signal``,
``signal_errors``, ``signal_mask`` (1 where masked), ``axis`` and ``coordinate_1`` (and
``coordinate_2``). The datasets have no filter and no chunks, so any HDF5 library reads them.
``open_hdf5`` of `spectrafit.reading` opens the file as any other NeXus file.

`map_to_long` gives one line per point: the coordinates of the pixel, the axis value, the value,
its sigma and the mask. A missing value is an empty cell.

Neither form carries the lineage, the conditions or the metadata of the map; the file names the
content id of the map instead. So the ``map_definition`` of a derived map is read from the stored
map of that id and not from the exported file. Both carry the annotation log of its project if the
caller gives it: the HDF5 file as the ``NXnote`` group ``/entry/annotations``, whose
``data`` are the bytes of the log file, the table as comment lines at its end.
"""

import csv
import io
from typing import Final

import numpy as np

from spectrafit.project.annotation_export import log_bytes, tell_of_notes, with_log_comments
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.hashing import stored_id
from spectrafit.project.maps import SignalMap
from spectrafit.project.session import ANNOTATIONS_FILE
from spectrafit.reading.nexus import Hdf5ExtraMissingError

NEXUS_GROUP: Final = "/entry/map"
"""The NXdata group of an exported map."""

NOTE_GROUP: Final = "/entry/annotations"
"""The NXnote group with the annotation log of the map's project."""


def map_to_nexus(plane: SignalMap, *, annotations: AnnotationLog | None = None) -> bytes:
    """Write a map as an HDF5 file with one NXdata group.

    Args:
        plane (SignalMap): The map.
        annotations (AnnotationLog | None): The annotation log of the project the map comes from;
            a map does not know its project, so without the argument there is no log.

    Returns:
        bytes: The file; `NOTE_GROUP` is there only for a log with an entry.

    Raises:
        Hdf5ExtraMissingError: If h5py is not installed.
    """
    try:
        import h5py  # noqa: PLC0415  # optional extra, as in spectrafit.reading.nexus
    except ImportError as error:
        problem = "writing HDF5 needs h5py, which the optional hdf5 extra provides"
        raise Hdf5ExtraMissingError(problem, "pip install 'spectrafit[hdf5]'") from error
    log = b"" if annotations is None else log_bytes(annotations)
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as file:
        entry = file.create_group("entry")
        entry.attrs["NX_class"], file.attrs["default"] = "NXentry", "entry"
        entry.attrs["default"] = "map"
        data = entry.create_group("map")
        data.attrs["NX_class"], data.attrs["signal"] = "NXdata", "signal"
        single = len(plane.coordinates) == 1
        data.attrs["axes"] = ["coordinate_1" if single else ".", "axis"]
        data.attrs["axis_indices"], data.attrs["map_id"] = 1, stored_id(plane)
        signal = data.create_dataset("signal", data=plane.plane())
        signal.attrs["units"] = plane.value_unit
        sigma = plane.sigma_plane()
        if sigma is not None:
            errors = data.create_dataset("signal_errors", data=sigma)
            errors.attrs["units"] = plane.value_unit
            errors.attrs["correlated_along_axis"] = plane.sigma_correlated
        data.create_dataset("signal_mask", data=plane.masked_plane().astype(np.uint8))
        axis = data.create_dataset("axis", data=plane.axis)
        axis.attrs["units"], axis.attrs["long_name"] = plane.axis_unit, plane.axis_name
        for number, coordinate in enumerate(plane.coordinates, start=1):
            name = f"coordinate_{number}"
            place = data.create_dataset(name, data=coordinate.values)
            place.attrs["units"], place.attrs["long_name"] = coordinate.unit, coordinate.name
            data.attrs[f"{name}_indices"] = 0
        if plane.scale_sigma is not None:
            data.create_dataset("row_scale_errors", data=plane.scale_sigma)
        if log:
            note = file.create_group(NOTE_GROUP)
            note.attrs["NX_class"] = "NXnote"
            note.create_dataset("file_name", data=ANNOTATIONS_FILE)
            note.create_dataset("type", data="application/jsonl")
            note.create_dataset("data", data=np.frombuffer(log, dtype=np.uint8))
    tell_of_notes(log.decode())
    return buffer.getvalue()


def _cell(value: float) -> str:
    # the shortest text of a float that reads back to it; nothing for a missing value
    return "" if np.isnan(value) else repr(value)


def map_to_long(plane: SignalMap, *, annotations: AnnotationLog | None = None) -> str:
    """Write a map as a CSV table with one line per point.

    Args:
        plane (SignalMap): The map.
        annotations (AnnotationLog | None): The annotation log of the project the map comes from;
            a map does not know its project, so without the argument there is no log.

    Returns:
        str: A comment line with the id of the map, a header with ``name [unit]`` of each column,
            and the points, pixel by pixel. The sigma column is there if the map has a sigma, and
            named ``correlated sigma`` where neighbouring points share noise; ``row scale sigma``
            is there if the rows have a relative uncertainty of their own. The entries of the log
            follow as comment lines after an empty line.
    """
    buffer = io.StringIO(newline="")
    buffer.write(f"# map {stored_id(plane)}\n")
    writer = csv.writer(buffer, lineterminator="\n")
    header = [f"{c.name} [{c.unit}]" for c in plane.coordinates]
    header += [f"{plane.axis_name} [{plane.axis_unit}]", f"value [{plane.value_unit}]"]
    sigma, scale = plane.sigma_plane(), plane.scale_sigma
    if sigma is not None:
        kind = "correlated sigma" if plane.sigma_correlated else "sigma"
        header.append(f"{kind} [{plane.value_unit}]")
    header.append("masked")
    if scale is not None:
        header.append("row scale sigma [1]")
    writer.writerow(header)
    values, masked, axis = plane.plane(), plane.masked_plane(), plane.axis.tolist()
    for pixel in range(len(plane.values)):
        place = [repr(float(c.values[pixel])) for c in plane.coordinates]
        spread = None if sigma is None else sigma[pixel].tolist()
        last = [] if scale is None else [repr(float(scale[pixel]))]
        for point, value in enumerate(values[pixel].tolist()):
            cells = [*place, repr(axis[point]), _cell(value)]
            if spread is not None:
                cells.append(_cell(spread[point]))
            writer.writerow([*cells, int(masked[pixel, point]), *last])
    return with_log_comments(buffer.getvalue(), annotations)
