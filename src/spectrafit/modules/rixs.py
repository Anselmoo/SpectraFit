"""The RIXS module on 1-D cuts: energy loss at one incident energy.

The slots work on spectra: a table of finished cuts enters as one signal per incident energy
(``map_rows``). A plane measured as one map is a `spectrafit.project.maps.SignalMap`:
`spectrafit.reading.detector_map` reads it from a detector table and
`spectrafit.modules.rixs_map` puts it on the energy-transfer axis, normalises it, draws it and cuts
it into spectra for this module. Nothing fits a whole map at once. The example is a synthetic cut
with known values, not measured data; its tests accept about seven times the sigma of the fit.
"""

from typing import Final

from spectrafit.model.components import (
    ConstantBackground,
    FitModel,
    GaussianPeak,
    ParameterSpec,
)
from spectrafit.model.templates.techniques import RIXS_LOSS_CUT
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
from spectrafit.prep.mask import Mask, Ranges, XRange
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

_ELASTIC: Final = GaussianPeak(
    id="elastic",
    amplitude=ParameterSpec(value=200.0),
    center=ParameterSpec(value=0.02),
    sigma=ParameterSpec(value=0.08),
)
_LOSS: Final = GaussianPeak(
    id="loss",
    amplitude=ParameterSpec(value=80.0),
    center=ParameterSpec(value=1.1),
    sigma=ParameterSpec(value=0.15),
)
_LEVEL: Final = ConstantBackground(id="level", c=ParameterSpec(value=2.0))

RIXS: Final = register_module(
    TechniqueModule(
        name="rixs",
        title="Resonant inelastic X-ray scattering, 1-D energy-loss cuts",
        kernels=(
            "gaussian",
            "lorentzian",
            "pseudo_voigt",
            "true_voigt",
            "constant",
            "linear",
        ),
        readers=(
            ReaderPreset(
                name="loss_cut",
                summary="White-space columns energy loss in eV, intensity and its sigma: one cut.",
                options=ColumnsOptions(
                    table=TableFormat(delimiter="whitespace"),
                    value_indices=(1,),
                    sigma_indices=(2,),
                    axis_unit="eV",
                    value_unit="counts",
                ),
            ),
            ReaderPreset(
                name="map_rows",
                summary="White-space map: the first row holds the energy loss, every other row "
                "its incident energy and one cut; each row becomes a signal.",
                options=ColumnsOptions(
                    table=TableFormat(delimiter="whitespace"),
                    orientation="rows",
                    label_index=0,
                    label_name="incident_energy",
                    label_unit="eV",
                    axis_unit="eV",
                    value_unit="counts",
                ),
            ),
        ),
        prep_recipes=(
            PrepRecipe(
                name="loss_window",
                summary="Keep energy losses from -1 to 4 eV and mask the rest.",
                steps=chain(
                    Mask(
                        source=UNBOUND,
                        methods=(Ranges(ranges=(XRange(lo=-1.0, hi=4.0),), where="outside"),),
                        reason="outside the energy-loss window of the cut",
                    )
                ),
            ),
        ),
        starting_values=(RIXS_LOSS_CUT,),
        report_lenses=(
            ReportLens(
                name="loss_feature",
                summary="At which energy loss is the feature, and how large is it beside the "
                "elastic line?",
                title="RIXS: loss feature of a cut",
                template=RIXS_LOSS_CUT.name,
                parameters=(
                    LensParameter(
                        parameter=_ELASTIC.ref.center, unit="eV", meaning="elastic-line offset"
                    ),
                    LensParameter(parameter=_LOSS.ref.center, unit="eV", meaning="energy loss"),
                ),
                derived=(
                    LensDerived(component=_ELASTIC.id, quantity="area", meaning="elastic area"),
                    LensDerived(component=_LOSS.id, quantity="area", meaning="loss area"),
                    LensDerived(component=_ELASTIC.id, quantity="fwhm", meaning="resolution"),
                ),
            ),
        ),
        example_data=(
            ExampleData(
                name="loss_cut",
                summary="Synthetic cut with the elastic line at 0.02 eV and a loss at 1.1 eV.",
                spec=SyntheticSpec(
                    axis=AxisGrid(lo=-2.0, hi=6.0, n=401, unit="eV"),
                    model=FitModel(components=(_ELASTIC, _LOSS, _LEVEL)),
                    noise=GaussianNoise(sigma=2.0),
                    seed=20261219,
                    value_unit="counts",
                ),
                reader="loss_cut",
                recipe="loss_window",
                template=RIXS_LOSS_CUT.name,
                lens="loss_feature",
                tests=(
                    ExampleCheck(parameter=_ELASTIC.ref.center, expected=0.02, tolerance=0.003),
                    ExampleCheck(parameter=_ELASTIC.ref.sigma, expected=0.08, tolerance=0.003),
                    ExampleCheck(parameter=_LOSS.ref.center, expected=1.1, tolerance=0.01),
                    ExampleCheck(parameter=_LOSS.ref.sigma, expected=0.15, tolerance=0.01),
                    ExampleCheck(parameter=_LOSS.ref.amplitude, expected=80.0, tolerance=5.0),
                ),
            ),
        ),
    )
)
"""The registered RIXS module, on 1-D cuts."""
