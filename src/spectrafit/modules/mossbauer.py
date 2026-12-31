"""The Moessbauer module of 57Fe at the simple level: doublets and sextets.

The kernels are Lorentzian lines on a flat baseline; a site is a group of tied lines
(`spectrafit.model.mossbauer`). `spectrafit.modules.mossbauer_sites` calibrates the velocity axis
on alpha-iron, reads isomer shift, splittings and field from a fit, each field with the constant
it was converted with, and compares several site models of one spectrum. The module ships no prep
recipe: the one preparation of the technique, ``calibrate_velocity``, needs the numbers of the
user's own alpha-iron spectrum.

Both examples are synthetic with counting noise and known values. Their tests accept about seven
times the sigma of the fit.
"""

from typing import Final

from spectrafit.model.mossbauer import (
    FIELD_CONVERSION,
    VELOCITY_UNIT,
    Doublet,
    MossbauerModel,
    Sextet,
    center_ref,
)
from spectrafit.model.templates.techniques import (
    ALPHA_IRON_SEXTET,
    ALPHA_IRON_SITE,
    FE57_DOUBLET,
    FE57_DOUBLET_SITE,
)
from spectrafit.modules.contract import (
    ExampleCheck,
    ExampleData,
    LensParameter,
    ReaderPreset,
    ReportLens,
    TechniqueModule,
)
from spectrafit.modules.registry import register_module
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.synthetic.spec import AxisGrid, PoissonNoise, SyntheticSpec

_READER: Final = "velocity_counts_sigma"
_FE: Final = FE57_DOUBLET_SITE.id
_IRON: Final = ALPHA_IRON_SITE.id


def _spec(site: Doublet | Sextet, seed: int) -> SyntheticSpec:
    """Describe a transmission spectrum of one site: 512 channels, baseline 1e6 counts.

    Args:
        site (Doublet | Sextet): The site.
        seed (int): The noise seed.

    Returns:
        SyntheticSpec: The spectrum over 10 mm/s to both sides.
    """
    return SyntheticSpec(
        axis=AxisGrid(lo=-10.0, hi=10.0, n=512, unit=VELOCITY_UNIT),
        model=MossbauerModel(sites=(site,), baseline=1e6).fit_model(),
        noise=PoissonNoise(scale=1.0),
        seed=seed,
        value_unit="counts",
    )


MOSSBAUER: Final = register_module(
    TechniqueModule(
        name="mossbauer",
        title="Moessbauer spectroscopy of 57Fe",
        kernels=("lorentzian", "constant"),
        readers=(
            ReaderPreset(
                name=_READER,
                summary="Comma-separated columns velocity in mm/s, counts and their sigma below "
                "one header line.",
                options=ColumnsOptions(
                    table=TableFormat(delimiter=",", header_rows=1),
                    value_indices=(1,),
                    sigma_indices=(2,),
                    axis_unit=VELOCITY_UNIT,
                    value_unit="counts",
                ),
            ),
        ),
        starting_values=(FE57_DOUBLET, ALPHA_IRON_SEXTET),
        report_lenses=(
            ReportLens(
                name="doublet_lines",
                summary="Where are the two lines of the doublet?",
                title="Moessbauer: doublet",
                template=FE57_DOUBLET.name,
                parameters=(
                    LensParameter(
                        parameter=center_ref(_FE, 0), unit=VELOCITY_UNIT, meaning="first line"
                    ),
                    LensParameter(
                        parameter=center_ref(_FE, 1), unit=VELOCITY_UNIT, meaning="second line"
                    ),
                ),
            ),
            ReportLens(
                name="sextet_lines",
                summary="Where are the outer lines of the sextet?",
                title="Moessbauer: sextet",
                template=ALPHA_IRON_SEXTET.name,
                parameters=(
                    LensParameter(
                        parameter=center_ref(_IRON, 0), unit=VELOCITY_UNIT, meaning="first line"
                    ),
                    LensParameter(
                        parameter=center_ref(_IRON, 5), unit=VELOCITY_UNIT, meaning="last line"
                    ),
                ),
            ),
        ),
        example_data=(
            ExampleData(
                name="doublet",
                summary="Synthetic doublet: isomer shift 0.30, splitting 0.80, width 0.25 mm/s.",
                spec=_spec(
                    Doublet(
                        id=_FE,
                        isomer_shift=0.3,
                        quadrupole_splitting=0.8,
                        linewidth=0.25,
                        depth=5e4,
                    ),
                    seed=20261219,
                ),
                reader=_READER,
                template=FE57_DOUBLET.name,
                lens="doublet_lines",
                tests=(
                    ExampleCheck(parameter=center_ref(_FE, 0), expected=-0.1, tolerance=0.01),
                    ExampleCheck(parameter=center_ref(_FE, 1), expected=0.7, tolerance=0.01),
                ),
            ),
            ExampleData(
                name="alpha_iron",
                summary="Synthetic alpha-iron foil at 33.04 T "
                f"({FIELD_CONVERSION.tesla_per_mm_s:.4f} T/(mm/s)), width 0.25 mm/s.",
                spec=_spec(ALPHA_IRON_SITE.model_copy(update={"linewidth": 0.25}), seed=20261220),
                reader=_READER,
                template=ALPHA_IRON_SEXTET.name,
                lens="sextet_lines",
                tests=(
                    ExampleCheck(parameter=center_ref(_IRON, 0), expected=-5.3066, tolerance=0.01),
                    ExampleCheck(parameter=center_ref(_IRON, 5), expected=5.3066, tolerance=0.01),
                ),
            ),
        ),
    )
)
"""The registered Moessbauer module."""
