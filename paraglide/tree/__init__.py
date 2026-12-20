"""Accessibility tree cache, multi-root search, coverage, pruning, and diffing."""

from paraglide.tree.cache import TreeCache, TreeSnapshotResult
from paraglide.tree.coverage import CoverageReport, compute_coverage_report
from paraglide.tree.differ import compute_tree_diff, snapshot_from_elements
from paraglide.tree.pruner import prune_elements, serialize_elements
from paraglide.tree.search import GlobalElementSearch, SearchMatch

__all__ = [
    "CoverageReport",
    "GlobalElementSearch",
    "SearchMatch",
    "TreeCache",
    "TreeSnapshotResult",
    "compute_coverage_report",
    "compute_tree_diff",
    "prune_elements",
    "serialize_elements",
    "snapshot_from_elements",
]
