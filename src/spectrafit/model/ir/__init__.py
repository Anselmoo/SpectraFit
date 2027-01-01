"""The own minimal expression IR `sf-ir`: node kinds and op table."""

from spectrafit.model.ir.kernels import KERNELS, KernelSpec, kernel_spec
from spectrafit.model.ir.nodes import NodeKind
from spectrafit.model.ir.ops import (
    ALGEBRA_OPS,
    KERNEL_PARTIAL,
    MAX_ALGEBRA_OPS,
    OpGroup,
    OpSpec,
    op_spec,
)

__all__ = [
    "ALGEBRA_OPS",
    "KERNELS",
    "KERNEL_PARTIAL",
    "MAX_ALGEBRA_OPS",
    "KernelSpec",
    "NodeKind",
    "OpGroup",
    "OpSpec",
    "kernel_spec",
    "op_spec",
]
