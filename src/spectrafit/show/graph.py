"""The graph kinds: a closed union of data-only charts that no renderer of this version draws.

A `GraphChart` carries data only: nodes, links, values and a hierarchy, without a layout. So it
is not a `FigureSpec` layer and matplotlib refuses it with a `FigureError` that names the kind.
"""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat, model_validator

from spectrafit.show.spec import Name

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class GraphNode(BaseModel):
    """A node of a Sankey diagram.

    Attributes:
        id (Name): Unique within the chart; links name it.
        label (Name | None): Text drawn at the node; None draws the id.
    """

    model_config = _FROZEN

    id: Name
    label: Name | None = None


class FlowLink(BaseModel):
    """A weighted link from one node to another.

    Attributes:
        source (Name): Id of the node it leaves.
        target (Name): Id of the node it enters.
        value (PositiveFloat): Its weight: a flow width or a bundle strength.
    """

    model_config = _FROZEN

    source: Name
    target: Name
    value: PositiveFloat = Field(allow_inf_nan=False)


class TreeNode(BaseModel):
    """A node of a hierarchy; a node without children is a leaf.

    Attributes:
        id (Name): Unique within the tree.
        label (Name | None): Text drawn at the node; None draws the id.
        value (PositiveFloat | None): Size of a leaf; a pack needs it on every leaf.
        children (tuple['TreeNode', ...]): The nodes below it.
    """

    model_config = _FROZEN

    id: Name
    label: Name | None = None
    value: PositiveFloat | None = Field(default=None, allow_inf_nan=False)
    children: tuple["TreeNode", ...] = ()

    def walk(self) -> tuple["TreeNode", ...]:
        """List this node and every node below it, depth first.

        Returns:
            tuple['TreeNode', ...]: The nodes, this one first.
        """
        return (self, *(node for child in self.children for node in child.walk()))

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        ids = [node.id for node in self.walk()]
        if len(ids) != len(set(ids)):
            message = f"tree node {self.id!r}: a node id appears twice below it"
            raise ValueError(message)
        return self


def _unique(ids: list[str], what: str) -> set[str]:
    """Require unique ids and return them as a set.

    Args:
        ids (list[str]): The ids, in order.
        what (str): What they name, for the message.

    Returns:
        set[str]: The ids.

    Raises:
        ValueError: If an id appears twice.
    """
    if len(ids) != len(set(ids)):
        message = f"a {what} id appears twice"
        raise ValueError(message)
    return set(ids)


def _known(links: tuple[FlowLink, ...], ids: set[str], what: str) -> None:
    """Require every link end to be one of ``ids``.

    Args:
        links (tuple[FlowLink, ...]): The links.
        ids (set[str]): The ids a link may name.
        what (str): What they must be, for the message.

    Raises:
        ValueError: If a link names another id.
    """
    for link in links:
        for end in (link.source, link.target):
            if end not in ids:
                message = f"link {link.source!r} -> {link.target!r} names an unknown {what} {end!r}"
                raise ValueError(message)


class Sankey(BaseModel):
    """Flows between nodes, drawn with widths proportional to their values.

    Attributes:
        kind (Literal['sankey']): Tag of the `GraphChart` union.
        nodes (tuple[GraphNode, ...]): The nodes, ids unique.
        links (tuple[FlowLink, ...]): The flows; each end is a node id.
        description (Name): The accessible name of the chart (``aria-label``).
    """

    model_config = _FROZEN

    kind: Literal["sankey"] = "sankey"
    nodes: tuple[GraphNode, ...] = Field(min_length=1)
    links: tuple[FlowLink, ...]
    description: Name

    @model_validator(mode="after")
    def _links_name_nodes(self) -> Self:
        _known(self.links, _unique([node.id for node in self.nodes], "node"), "node")
        return self


class Chord(BaseModel):
    """Flows between groups as a square matrix.

    Attributes:
        kind (Literal['chord']): Tag of the `GraphChart` union.
        names (tuple[Name, ...]): The groups, unique.
        matrix (tuple[tuple[FiniteFloat, ...], ...]): ``matrix[i][j]`` flows from group ``i``
            to group ``j``; square, one row per name, no negative entry.
        description (Name): The accessible name of the chart.
    """

    model_config = _FROZEN

    kind: Literal["chord"] = "chord"
    names: tuple[Name, ...] = Field(min_length=1)
    matrix: tuple[tuple[FiniteFloat, ...], ...]
    description: Name

    @model_validator(mode="after")
    def _square(self) -> Self:
        _unique(list(self.names), "group")
        size = len(self.names)
        if len(self.matrix) != size or any(len(row) != size for row in self.matrix):
            message = f"the matrix must be square with one row and column per name ({size})"
            raise ValueError(message)
        if any(value < 0.0 for row in self.matrix for value in row):
            message = "a chord matrix has no negative flow"
            raise ValueError(message)
        return self


class EdgeBundling(BaseModel):
    """Links between the leaves of a hierarchy, bundled along it.

    Attributes:
        kind (Literal['edge_bundling']): Tag of the `GraphChart` union.
        root (TreeNode): The hierarchy.
        links (tuple[FlowLink, ...]): Links between leaves.
        description (Name): The accessible name of the chart.
    """

    model_config = _FROZEN

    kind: Literal["edge_bundling"] = "edge_bundling"
    root: TreeNode
    links: tuple[FlowLink, ...] = Field(min_length=1)
    description: Name

    @model_validator(mode="after")
    def _links_name_leaves(self) -> Self:
        _known(self.links, {node.id for node in self.root.walk() if not node.children}, "leaf")
        return self


class Pack(BaseModel):
    """A hierarchy drawn as nested circles sized by the leaf values.

    Attributes:
        kind (Literal['pack']): Tag of the `GraphChart` union.
        root (TreeNode): The hierarchy; every leaf has a value.
        description (Name): The accessible name of the chart.
    """

    model_config = _FROZEN

    kind: Literal["pack"] = "pack"
    root: TreeNode
    description: Name

    @model_validator(mode="after")
    def _leaves_have_values(self) -> Self:
        for node in self.root.walk():
            if not node.children and node.value is None:
                message = f"leaf {node.id!r} has no value; a pack sizes every leaf by its value"
                raise ValueError(message)
        return self


type GraphChart = Annotated[Sankey | Chord | EdgeBundling | Pack, Field(discriminator="kind")]
"""The closed union of the four graph kinds; no renderer of this version draws it."""

GRAPH_KINDS: Final = (Sankey, Chord, EdgeBundling, Pack)
"""The members of `GraphChart`, in catalogue order."""
