"""The kernel catalogue: every component kind a model can name.

One entry per class of `ComponentModel`, in union order: its `kind`, role, parameters,
amplitude parameter, method id where the class carries one, and the first line of its
docstring. `COMPONENT_CLASSES` lists the classes once; a test holds it equal to the union, so a
new line shape cannot be left out.
"""

from typing import Final

from pydantic import BaseModel, ConfigDict

from spectrafit.model.components import (
    ArctanStep,
    AsymmetricBand,
    BreitWignerFano,
    CauchyDispersion,
    ComponentModel,
    ConstantBackground,
    DoniachSunjicPeak,
    DoubleExponentialDecay,
    ErfcStep,
    ExpGaussianPeak,
    ExpOverLinear,
    FanoResonance,
    GaussianPeak,
    GeneralisedLogistic,
    HarmonicOscillatorBand,
    KwwDecay,
    LinearBackground,
    LogNormalPeak,
    LorentzianPeak,
    Mgh09Rational,
    MoffatPeak,
    ParameterSpec,
    Pearson7Peak,
    PowerLawBackground,
    PowerSaturation,
    PseudoVoigtPeak,
    QuadraticBackground,
    RationalCubic,
    Role,
    SaturatingExponential,
    SkewedGaussianPeak,
    SplitGaussianPeak,
    SplitPearson7Peak,
    StudentsTPeak,
    TanhStep,
    TaucEdge,
    TrueVoigtPeak,
)

COMPONENT_CLASSES: Final[tuple[type[ComponentModel], ...]] = (
    GaussianPeak,
    LorentzianPeak,
    ArctanStep,
    LinearBackground,
    ConstantBackground,
    QuadraticBackground,
    ErfcStep,
    PseudoVoigtPeak,
    TrueVoigtPeak,
    TanhStep,
    GeneralisedLogistic,
    TaucEdge,
    DoubleExponentialDecay,
    KwwDecay,
    ExpOverLinear,
    PowerLawBackground,
    Pearson7Peak,
    SplitPearson7Peak,
    MoffatPeak,
    StudentsTPeak,
    LogNormalPeak,
    SplitGaussianPeak,
    SkewedGaussianPeak,
    ExpGaussianPeak,
    Mgh09Rational,
    RationalCubic,
    PowerSaturation,
    SaturatingExponential,
    FanoResonance,
    BreitWignerFano,
    DoniachSunjicPeak,
    HarmonicOscillatorBand,
    AsymmetricBand,
    CauchyDispersion,
)
"""The component classes in the order of the `ComponentModel` union."""


class KernelEntry(BaseModel):
    """One component kind.

    Attributes:
        kind (str): The discriminator a model names it by.
        role (Role): Peak, edge or background.
        parameters (tuple[str, ...]): Its parameters in field order.
        amplitude (str | None): The parameter that scales it, if any.
        method_id (str | None): Its method id, if the class carries one.
        summary (str): The first line of its docstring.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    role: Role
    parameters: tuple[str, ...]
    amplitude: str | None
    method_id: str | None
    summary: str


def _entry(component: type[ComponentModel]) -> KernelEntry:
    fields = component.model_fields
    method_id = vars(component).get("METHOD_ID")
    return KernelEntry(
        kind=str(fields["kind"].default),
        role=component.ROLE,
        parameters=tuple(name for name, info in fields.items() if info.annotation is ParameterSpec),
        amplitude=component.AMPLITUDE,
        method_id=method_id if isinstance(method_id, str) else None,
        summary=(component.__doc__ or "").strip().splitlines()[0],
    )


def kernel_catalogue() -> tuple[KernelEntry, ...]:
    """List every component kind of the model unit.

    Returns:
        tuple[KernelEntry, ...]: One entry per component class, in union order.
    """
    return tuple(_entry(component) for component in COMPONENT_CLASSES)
