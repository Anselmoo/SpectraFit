"""The XAS module: an edge step with a white line on a normalised spectrum.

The example is a synthetic copper K edge with known values, not measured data; the tests of the
example accept about seven times the sigma of the fit, 0.05 eV on the edge.
"""

from typing import Final

from spectrafit.model.components import (
    ArctanStep,
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.model.templates.techniques import CU_K_EDGE
from spectrafit.modules.contract import (
    ExampleCheck,
    ExampleData,
    LensDerived,
    LensParameter,
    ReaderPreset,
    ReportLens,
    TechniqueModule,
)
from spectrafit.modules.recipes import UNBOUND, PrepRecipe, chain
from spectrafit.modules.registry import register_module
from spectrafit.prep.despike import Despike, Hampel
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

_EDGE: Final = ArctanStep(
    id="edge",
    amplitude=ParameterSpec(value=1.0),
    center=ParameterSpec(value=8980.5),
    sigma=ParameterSpec(value=1.2),
)
_WHITE_LINE: Final = GaussianPeak(
    id="white_line",
    amplitude=ParameterSpec(value=0.6),
    center=ParameterSpec(value=8996.0),
    sigma=ParameterSpec(value=2.5),
)
_LEVEL: Final = ConstantBackground(id="level", c=ParameterSpec(value=0.05))

XAS: Final = register_module(
    TechniqueModule(
        name="xas",
        title="X-ray absorption spectroscopy",
        kernels=(
            "arctan_step",
            "erfc_step",
            "tanh_step",
            "gaussian",
            "lorentzian",
            "pseudo_voigt",
            "true_voigt",
            "constant",
            "linear",
            "quadratic",
        ),
        readers=(
            ReaderPreset(
                name="energy_mu_sigma",
                summary="White-space columns energy in eV, normalised absorption and its sigma; "
                "lines starting with # are skipped.",
                options=ColumnsOptions(
                    table=TableFormat(delimiter="whitespace"),
                    value_indices=(1,),
                    sigma_indices=(2,),
                    axis_unit="eV",
                    value_unit="1",
                ),
            ),
        ),
        prep_recipes=(
            PrepRecipe(
                name="deglitch",
                summary="Mask monochromator glitches: points off the median of a 4 eV window.",
                steps=chain(Despike(source=UNBOUND, method=Hampel(window_x=4.0))),
            ),
        ),
        starting_values=(CU_K_EDGE,),
        report_lenses=(
            ReportLens(
                name="edge_and_white_line",
                summary="Where is the edge, and how strong is the white line above it?",
                title="XAS: edge and white line",
                template=CU_K_EDGE.name,
                parameters=(
                    LensParameter(parameter=_EDGE.ref.center, unit="eV", meaning="edge energy"),
                    LensParameter(parameter=_EDGE.ref.amplitude, unit="1", meaning="edge jump"),
                    LensParameter(
                        parameter=_WHITE_LINE.ref.center, unit="eV", meaning="white-line energy"
                    ),
                ),
                derived=(
                    LensDerived(
                        component=_WHITE_LINE.id, quantity="area", meaning="white-line area"
                    ),
                ),
            ),
        ),
        example_data=(
            ExampleData(
                name="cu_k_edge",
                summary="Synthetic copper K edge at 8980.5 eV with a white line at 8996 eV.",
                spec=SyntheticSpec(
                    axis=AxisGrid(lo=8940.0, hi=9040.0, n=401, unit="eV"),
                    model=FitModel(components=(_EDGE, _WHITE_LINE, _LEVEL)),
                    noise=GaussianNoise(sigma=0.005),
                    seed=20261219,
                    value_unit="1",
                ),
                reader="energy_mu_sigma",
                recipe="deglitch",
                template=CU_K_EDGE.name,
                lens="edge_and_white_line",
                tests=(
                    ExampleCheck(parameter=_EDGE.ref.center, expected=8980.5, tolerance=0.05),
                    ExampleCheck(parameter=_EDGE.ref.amplitude, expected=1.0, tolerance=0.005),
                    ExampleCheck(parameter=_EDGE.ref.sigma, expected=1.2, tolerance=0.06),
                    ExampleCheck(parameter=_WHITE_LINE.ref.center, expected=8996.0, tolerance=0.05),
                    ExampleCheck(parameter=_WHITE_LINE.ref.amplitude, expected=0.6, tolerance=0.01),
                ),
            ),
        ),
    )
)
"""The registered XAS module."""
