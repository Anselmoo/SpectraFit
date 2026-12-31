"""The HDF5 explain door: `sf.explain_hdf5`, ``sf read explain-hdf5`` and its MCP tool.

One view Step behind the optional ``hdf5`` extra: it reads the bytes of an HDF5 or NeXus file of
the bound project, opens them in the `open_hdf5` child and returns `data_explain`'s
tree, shapes, dtypes, attributes and previews. h5py is imported only in the
child, so the step checks the extra in the calling process first: without it the CLI and the
notebook raise `Hdf5ExtraMissingError` with the one install hint of `install_hint`, and the MCP
door hides the tool and names the extra in its status resource.
"""

from typing import ClassVar, override

from pydantic import BaseModel

from spectrafit.reading.hdf5 import Hdf5Limits, open_hdf5
from spectrafit.reading.nexus import ExplainOptions, Hdf5Explain, Hdf5ExtraMissingError
from spectrafit.reading.read_step import read_admitted
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.extras import Extra, extra_available, install_hint
from spectrafit.steps.paths import ProjectPath


@register_step
class ExplainHdf5(Step):
    """Explain an HDF5 or NeXus file of the bound project; a view, it writes nothing.

    Attributes:
        path (ProjectPath): The file, relative to the project folder.
        options (ExplainOptions): The caps of the explanation.
    """

    unit: ClassVar[Unit] = "read"
    kind: ClassVar[str] = "explain_hdf5"
    summary: ClassVar[str] = (
        "Explain an HDF5 or NeXus file of the project: its tree, shapes, dtypes and attributes. "
        "Previews and NXdata signals are read in a child process; links are listed, never "
        "followed."
    )
    output_model: ClassVar[type[BaseModel]] = Hdf5Explain
    effect: ClassVar[Effect] = "view"
    requires_extra: ClassVar[Extra | None] = "hdf5"

    path: ProjectPath
    options: ExplainOptions = ExplainOptions()

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> Hdf5Explain:
        """Explain the file, after checking that the ``hdf5`` extra is installed.

        Args:
            fetch (FetchDocument | None): Unused: the step reads a file, not a stored document.
            door (Door): Unused: the explanation is the same from every door.

        Returns:
            Hdf5Explain: What `data_explain` found.

        Raises:
            Hdf5ExtraMissingError: If h5py (the ``hdf5`` extra) cannot be imported; raised before
                the file is read, the same in every door.
        """
        if not extra_available("hdf5"):
            problem = "explaining an HDF5 file needs the hdf5 extra (h5py), which is not installed"
            raise Hdf5ExtraMissingError(problem, install_hint("hdf5"))
        limits = Hdf5Limits()
        # at most one byte over the cap is read, so `open_hdf5` refuses a larger file by its cap
        data = read_admitted(self.path, limits.max_bytes + 1)
        with open_hdf5(data, path=self.path.given, limits=limits) as handle:
            return handle.data_explain(self.options)
