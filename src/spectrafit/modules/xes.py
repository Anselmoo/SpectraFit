"""The XES module: an emission doublet in counts.

The example is a synthetic copper K alpha doublet with counting noise and known values, not
measured data. Its tests accept about seven times the sigma of the fit.
"""

from typing import Final

from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    LorentzianPeak,
    ParameterSpec,
)
from spectrafit.model.templates.techniques import CU_K_ALPHA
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
from spectrafit.prep.regrid import BinFactor, Regrid
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.synthetic.spec import AxisGrid, PoissonNoise, SyntheticSpec

_MAJOR: Final = LorentzianPeak(
    id="ka_major",
    amplitude=ParameterSpec(value=1000.0),
    center=ParameterSpec(value=8048.1),
    sigma=ParameterSpec(value=1.2),
)
_MINOR: Final = LorentzianPeak(
    id="ka_minor",
    amplitude=ParameterSpec(value=500.0),
    center=ParameterSpec(value=8028.15),
    sigma=ParameterSpec(value=1.2),
)
_LEVEL: Final = ConstantBackground(id="level", c=ParameterSpec(value=20.0))

XES: Final = register_module(
    TechniqueModule(
        name="xes",
        title="X-ray emission spectroscopy",
        kernels=(
            "lorentzian",
            "gaussian",
            "pseudo_voigt",
            "true_voigt",
            "constant",
            "linear",
        ),
        readers=(
            ReaderPreset(
                name="energy_counts_sigma",
                summary="Comma-separated columns energy in eV, counts and their sigma below one "
                "header line.",
                options=ColumnsOptions(
                    table=TableFormat(delimiter=",", header_rows=1),
                    value_indices=(1,),
                    sigma_indices=(2,),
                    axis_unit="eV",
                    value_unit="counts",
                ),
            ),
        ),
        prep_recipes=(
            PrepRecipe(
                name="despike_and_bin",
                summary="Mask detector spikes in a 2 eV window, then average pairs of points.",
                steps=chain(
                    Despike(source=UNBOUND, method=Hampel(window_x=2.0)),
                    Regrid(source=UNBOUND, method="bin_mean", target=BinFactor(factor=(2,))),
                ),
            ),
        ),
        starting_values=(CU_K_ALPHA,),
        report_lenses=(
            ReportLens(
                name="main_line",
                summary="Where is the main emission line, how wide and how large is it?",
                title="XES: main line",
                template=CU_K_ALPHA.name,
                parameters=(
                    LensParameter(
                        parameter=_MAJOR.ref.center, unit="eV", meaning="main-line energy"
                    ),
                ),
                derived=(
                    LensDerived(component=_MAJOR.id, quantity="fwhm", meaning="line width"),
                    LensDerived(component=_MAJOR.id, quantity="area", meaning="main-line area"),
                ),
            ),
        ),
        example_data=(
            ExampleData(
                name="cu_k_alpha",
                summary="Synthetic copper K alpha doublet at 8048.1 and 8028.15 eV in counts.",
                spec=SyntheticSpec(
                    axis=AxisGrid(lo=8000.0, hi=8080.0, n=800, unit="eV"),
                    model=FitModel(components=(_MAJOR, _MINOR, _LEVEL)),
                    noise=PoissonNoise(scale=1.0),
                    seed=20261219,
                    value_unit="counts",
                ),
                reader="energy_counts_sigma",
                recipe="despike_and_bin",
                template=CU_K_ALPHA.name,
                lens="main_line",
                tests=(
                    ExampleCheck(parameter=_MAJOR.ref.center, expected=8048.1, tolerance=0.05),
                    ExampleCheck(parameter=_MAJOR.ref.sigma, expected=1.2, tolerance=0.06),
                    ExampleCheck(parameter=_MAJOR.ref.amplitude, expected=1000.0, tolerance=50.0),
                    ExampleCheck(parameter=_MINOR.ref.center, expected=8028.15, tolerance=0.05),
                    ExampleCheck(parameter=_MINOR.ref.amplitude, expected=500.0, tolerance=25.0),
                ),
            ),
        ),
    )
)
"""The registered XES module."""
