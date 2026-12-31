"""The figure index: a list of figures with their digests.

One entry per (draft, target) pair: the draft's name, the target id, the `figure_digest` of the
`FigureSpec` that `build` gives for them (same draft, data and target, same digest),
the digest of the result the figure was built from, and its caption. The index is a pure
function of its sources, so adding or deleting a figure adds or removes exactly its entry, and
the order of the sources never matters (entries are sorted by name, then target id).

`check_index` compares a stored index with the current sources and reports every difference:
a figure whose result changed (``stale``), a figure that no longer builds to the listed digest
(``digest``), a source with no entry (``missing``) and an entry with no source (``orphan``).
Nothing is kept silently.
"""

import itertools
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from spectrafit.project.identities import Digest
from spectrafit.show.build import build
from spectrafit.show.draft import FigureDraft, Target
from spectrafit.show.spec import Name, figure_digest

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class FigureSource(BaseModel):
    """What one figure is built from.

    Attributes:
        name (Name): Name of the draft; with the target id it identifies the figure.
        draft (FigureDraft): The theme-free figure, data included.
        target (Target): Where the figure is going.
        result_digest (Digest): ResultDigest of the result the draft was made from.
        caption (Name): The caption shown next to the figure.
    """

    model_config = _FROZEN

    name: Name
    draft: FigureDraft
    target: Target
    result_digest: Digest
    caption: Name


class IndexEntry(BaseModel):
    """One line of the index.

    Attributes:
        name (Name): Name of the draft.
        target_id (Name): Id of the target.
        digest (Digest): `figure_digest` of the built `FigureSpec`.
        result_digest (Digest): ResultDigest of the result the figure was built from.
        caption (Name): The caption.
    """

    model_config = _FROZEN

    name: Name
    target_id: Name
    digest: Digest
    result_digest: Digest
    caption: Name


class FigureIndex(BaseModel):
    """The index: its entries sorted by name, then target id.

    Attributes:
        entries (tuple[IndexEntry, ...]): One entry per (draft, target) pair.
    """

    model_config = _FROZEN

    entries: tuple[IndexEntry, ...]


class IndexFinding(BaseModel):
    """One difference between a stored index and the current sources.

    Attributes:
        name (Name): Name of the draft.
        target_id (Name): Id of the target.
        kind (Literal['stale', 'digest', 'missing', 'orphan']): ``stale``: the source result
            changed since indexing; ``digest``: the figure builds to another digest;
            ``missing``: a source has no entry; ``orphan``: an entry has no source.
    """

    model_config = _FROZEN

    name: Name
    target_id: Name
    kind: Literal["stale", "digest", "missing", "orphan"]


def _entry(source: FigureSource) -> IndexEntry:
    """Build the entry of one source.

    Args:
        source (FigureSource): The figure's source.

    Returns:
        IndexEntry: Its digest comes from building the figure.
    """
    return IndexEntry(
        name=source.name,
        target_id=source.target.id,
        digest=figure_digest(build(source.draft, source.target)),
        result_digest=source.result_digest,
        caption=source.caption,
    )


def build_index(sources: Sequence[FigureSource]) -> FigureIndex:
    """List every figure once.

    Args:
        sources (Sequence[FigureSource]): The figures of a project, in any order.

    Returns:
        FigureIndex: One entry per source, sorted by name and target id.

    Raises:
        ValueError: Two sources share a name and a target id.
    """
    entries = sorted((_entry(source) for source in sources), key=lambda e: (e.name, e.target_id))
    keys = [(e.name, e.target_id) for e in entries]
    for before, after in itertools.pairwise(keys):
        if before == after:
            message = f"two figures share the name {after[0]!r} and the target {after[1]!r}"
            raise ValueError(message)
    return FigureIndex(entries=tuple(entries))


def check_index(index: FigureIndex, sources: Sequence[FigureSource]) -> tuple[IndexFinding, ...]:
    """Compare a stored index with the current sources; report every difference.

    Args:
        index (FigureIndex): The stored index.
        sources (Sequence[FigureSource]): The current figures.

    Returns:
        tuple[IndexFinding, ...]: Sorted by name and target id; empty when nothing differs.
            A figure whose result changed is ``stale`` even when its digest is unchanged; one
            whose digest changed is ``digest``; a figure with both changes shows both.
    """
    stored = {(e.name, e.target_id): e for e in index.entries}
    current = {(s.name, s.target.id): s for s in sources}
    found: list[IndexFinding] = []
    for (name, target_id), source in current.items():
        entry = stored.get((name, target_id))
        if entry is None:
            found.append(IndexFinding(name=name, target_id=target_id, kind="missing"))
            continue
        if entry.result_digest != source.result_digest:
            found.append(IndexFinding(name=name, target_id=target_id, kind="stale"))
        if entry.digest != _entry(source).digest:
            found.append(IndexFinding(name=name, target_id=target_id, kind="digest"))
    found.extend(
        IndexFinding(name=name, target_id=target_id, kind="orphan")
        for name, target_id in stored
        if (name, target_id) not in current
    )
    return tuple(sorted(found, key=lambda f: (f.name, f.target_id, f.kind)))
