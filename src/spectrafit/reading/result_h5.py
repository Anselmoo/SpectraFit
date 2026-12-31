"""A compression setting for HDF5 arrays of a fit result.

SpectraFit does not write such a file yet.
"""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field


class Hdf5Compression(BaseModel):
    """One way of storing a chunked dataset; the fields are the h5py arguments of that name.

    Attributes:
        compression (Literal['lzf', 'gzip'] | None): The filter; None stores uncompressed.
        compression_opts (int | None): The gzip level 0 to 9; None for lzf and for no filter.
        shuffle (bool): Whether the byte-shuffle filter runs before the compressor.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    compression: Literal["lzf", "gzip"] | None = None
    compression_opts: int | None = Field(default=None, ge=0, le=9)
    shuffle: bool = False

    @property
    def label(self) -> str:
        """Name the set as the report does, for example ``gzip-4+shuffle``.

        Returns:
            str: ``none``, ``lzf`` or ``gzip-<level>``, then ``+shuffle`` if shuffled.
        """
        name = self.compression or "none"
        if self.compression_opts is not None:
            name += f"-{self.compression_opts}"
        return name + ("+shuffle" if self.shuffle else "")


RESULT_H5_COMPRESSION: Final = Hdf5Compression(compression="gzip", compression_opts=1, shuffle=True)
"""The default compression of a dataset."""
