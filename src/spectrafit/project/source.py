"""Read verified documents from the object store for `Step.run`; walk their parents."""

from functools import partial

from pydantic import BaseModel

from spectrafit.project.registry import REGISTRY
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import PreparedSignal
from spectrafit.steps import FetchDocument


def fetch_document(store: ObjectStore, content_id: str) -> BaseModel:
    """Return the verified document stored under a content id, of any registered type.

    Args:
        store (ObjectStore): The project's object store.
        content_id (str): ``sha256:`` plus 64 lowercase hex digits.

    Returns:
        BaseModel: The document at this code's schema, known by ``content_id``.

    Raises:
        StoreError: The id is malformed, or the object is missing or damaged.
        SchemaError: The stored document type is unknown or does not read.
    """  # noqa: DOC502  # raised by ObjectStore.fetch
    return store.fetch(content_id, REGISTRY)


def store_fetcher(store: ObjectStore) -> FetchDocument:
    """Bind `fetch_document` to a store, for a door to pass to `Step.run`.

    Args:
        store (ObjectStore): The project's object store.

    Returns:
        FetchDocument: Reads one document from ``store`` by content id.
    """
    return partial(fetch_document, store)


def went_through(document: BaseModel, kind: str, fetch: FetchDocument) -> bool:
    """Tell whether a step of one kind made a signal or any signal it was derived from.

    Args:
        document (BaseModel): The signal.
        kind (str): The kind of the step, such as ``calibrate_velocity``.
        fetch (FetchDocument): Reads a parent by content id.

    Returns:
        bool: True if such a step was applied. A document that is no prepared signal ends its
            branch of the walk.
    """
    pending = [document]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, PreparedSignal):
            continue
        if current.operation.name == kind:
            return True
        fresh = set(current.parents) - seen
        seen |= fresh
        pending.extend(fetch(parent) for parent in sorted(fresh))
    return False
