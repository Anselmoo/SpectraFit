"""Large-size variants of two tests: 1000 annotation notes and 2000 coverage replicates.

Both tests carry the marker `nightly`: the ordinary runs leave them out, ``pytest -m nightly`` runs
them. They reuse the helpers of the small variants, `test_fifty_annotations_change_no_hash` in
`test_annotation_log.py` and `test_scaled_95_intervals_cover_at_95_percent_in_600_replicates` in
`test_scaled_coverage.py`, by import, so each property has one definition.
"""

from pathlib import Path

import pytest
from tests.test_annotation_log import _appending_notes_changes_no_hash
from tests.test_scaled_coverage import (
    N_REPLICATES,
    _scaled_95_intervals_cover_and_the_normal_interval_does_not,
)


@pytest.mark.nightly
def test_thousand_annotations_change_no_hash(tmp_path: Path) -> None:
    """The nightly variant of the fifty-note test: 1000 notes."""
    _appending_notes_changes_no_hash(tmp_path, 1000)


@pytest.mark.nightly
def test_scaled_95_intervals_cover_at_95_percent_and_the_normal_interval_does_not() -> None:
    """The nightly variant: 2000 replicates."""
    _scaled_95_intervals_cover_and_the_normal_interval_does_not(N_REPLICATES)
