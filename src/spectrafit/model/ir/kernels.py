"""The kernel table: components as opaque kernel `op` leaves.

A kernel leaf is an `op` named after the core wire string of its kind. Its operands are the
axis `x` followed by one `param` leaf per kernel parameter, in the field order of the SF2
component class; they are positional and never sorted. The table lists exactly the component
kinds SpectraFit 2 exposes (the keys of `spectrafit.fitting._core._MODEL_TYPES`). The names are
disjoint from the algebra op names, and they do not count against
`spectrafit.model.ir.ops.MAX_ALGEBRA_OPS`.
"""

from pydantic import BaseModel, ConfigDict


class KernelSpec(BaseModel):
    """One kernel of the kernel table.

    Attributes:
        kind (str): The kernel kind and `op` name, the core wire string.
        parameters (tuple[str, ...]): The parameter names, in operand order after the axis.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    parameters: tuple[str, ...]


_PEAK = ("amplitude", "center", "sigma")

#: Every exposed component kind, in the order of the `ComponentModel` union.
KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(kind="gaussian", parameters=_PEAK),
    KernelSpec(kind="lorentzian", parameters=_PEAK),
    KernelSpec(kind="linear", parameters=("slope", "intercept")),
    KernelSpec(kind="constant", parameters=("c",)),
    KernelSpec(kind="arctan_step", parameters=_PEAK),
    KernelSpec(kind="quadratic", parameters=("amplitude", "center", "offset")),
    KernelSpec(kind="erfc_step", parameters=_PEAK),
    KernelSpec(kind="pseudo_voigt", parameters=(*_PEAK, "fraction")),
    KernelSpec(kind="true_voigt", parameters=(*_PEAK, "gamma")),
    KernelSpec(kind="tanh_step", parameters=_PEAK),
    KernelSpec(kind="generalised_logistic", parameters=("amplitude", "shift", "rate", "shape")),
    KernelSpec(kind="tauc", parameters=("amplitude", "e_gap", "exponent")),
    KernelSpec(kind="double_exponential", parameters=("A1", "lam1", "A2", "lam2")),
    KernelSpec(kind="kww", parameters=("amplitude", "tau", "beta")),
    KernelSpec(kind="exp_over_linear", parameters=("rate", "lin_const", "lin_slope")),
    KernelSpec(kind="power_law_offset", parameters=("amplitude", "offset", "shape")),
    KernelSpec(kind="pearson7", parameters=(*_PEAK, "m")),
    KernelSpec(
        kind="split_pearson7",
        parameters=("amplitude", "center", "sigma_l", "sigma_r", "m_l", "m_r"),
    ),
    KernelSpec(kind="moffat", parameters=(*_PEAK, "beta")),
    KernelSpec(kind="students_t", parameters=(*_PEAK, "nu")),
    KernelSpec(kind="log_normal", parameters=_PEAK),
    KernelSpec(kind="split_gaussian", parameters=("amplitude", "center", "sigma_l", "sigma_r")),
    KernelSpec(kind="skewed_gaussian", parameters=(*_PEAK, "gamma")),
    KernelSpec(kind="exp_gaussian", parameters=(*_PEAK, "gamma")),
    KernelSpec(kind="mgh09_rational", parameters=("amplitude", "num_lin", "den_lin", "den_const")),
    KernelSpec(kind="rational_cubic", parameters=("a0", "a1", "a2", "a3", "b1", "b2", "b3")),
    KernelSpec(kind="power_saturation", parameters=("amplitude", "rate")),
    KernelSpec(kind="saturating_exponential", parameters=("amplitude", "rate")),
    KernelSpec(kind="fano", parameters=("amplitude", "center", "gamma", "q")),
    KernelSpec(kind="breit_wigner", parameters=(*_PEAK, "q")),
    KernelSpec(kind="doniach_sunjic", parameters=(*_PEAK, "gamma")),
    KernelSpec(kind="harmonic_ir", parameters=_PEAK),
    KernelSpec(kind="asym_ir", parameters=(*_PEAK, "k")),
    KernelSpec(kind="cauchy_dispersion", parameters=("a", "b", "c")),
)


def kernel_spec(kind: str) -> KernelSpec | None:
    """Look up a kernel by kind.

    Args:
        kind (str): The kernel kind.

    Returns:
        KernelSpec | None: The entry, or None if ``kind`` is not in the table.
    """
    for spec in KERNELS:
        if spec.kind == kind:
            return spec
    return None
