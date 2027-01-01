"""The numbers and lines that describe a fit as a whole, for every door.

``sf fit fit`` and ``sf fit joint`` write them, and a stored result (``sf show result``,
``sf.result``, the MCP tool) holds them as data.
"""

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.fitting.autocorrelation import untested_text
from spectrafit.fitting.spectrum_names import spectrum_text
from spectrafit.fitting.types import FitResult, JointFitResult
from spectrafit.project.uncertainty import T0Diagnostics


class FitStatistics(BaseModel):
    """The numbers that describe a fit as a whole, named as a report names them.

    Attributes:
        n_points (int): Points the fit used; masked points are not counted.
        dof (int): Degrees of freedom, as the engine reports them.
        rss (float | None): Residual sum of squares at the endpoint; None for a joint fit of data
            without sigma, whose residuals are weighted by estimated noise levels.
        chi2 (float | None): The sigma-weighted chi2; None for data without sigma, where ``rss``
            is the whole sum, and for a fit under the Poisson likelihood.
        reduced_chi2 (float | None): ``chi2 / dof``; None without ``chi2`` or when ``dof`` is not
            positive.
        deviance (float | None): The goodness of a Poisson fit; None for every other fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_points: int = Field(ge=0)
    dof: int
    rss: float | None
    chi2: float | None
    reduced_chi2: float | None
    deviance: float | None

    def lines(self) -> list[str]:
        """Write the statistics for a reader.

        Returns:
            list[str]: A ``statistics`` header, the points, the degrees of freedom and then the
                deviance of a Poisson fit; else the chi2 and the reduced chi2 (``not available``
                without positive degrees of freedom); else the residual sum of squares, if the
                fit has one.
        """
        lines = ["statistics", f"  points: {self.n_points}", f"  degrees of freedom: {self.dof}"]
        if self.deviance is not None:
            return [*lines, f"  deviance: {self.deviance:.6g}"]
        if self.chi2 is not None:
            reduced = "not available" if self.reduced_chi2 is None else f"{self.reduced_chi2:.6g}"
            return [*lines, f"  chi2: {self.chi2:.6g}", f"  reduced chi2: {reduced}"]
        if self.rss is None:
            return lines
        return [*lines, f"  residual sum of squares (no sigma given): {self.rss:.6g}"]


def fit_statistics(fit: FitResult | JointFitResult) -> FitStatistics:
    """Take the fit-wide numbers of a fit.

    A chi2 is named only where every spectrum came with a sigma: without one it is the plain
    residual sum of squares, which says nothing about the fit when divided by the degrees of
    freedom.

    Args:
        fit (FitResult | JointFitResult): The fit.

    Returns:
        FitStatistics: The statistics.
    """
    if isinstance(fit, JointFitResult):
        n_points = sum(spectrum.n_points for spectrum in fit.spectra)
        weighted = all(spectrum.data.sigma is not None for spectrum in fit.request.spectra)
    else:
        n_points = len(fit.request.data.x) - len(fit.request.data.masked)
        weighted = fit.request.data.sigma is not None
    check, dof = fit.stationarity, fit.outcome.dof
    chi2 = check.chi2 if weighted else None
    return FitStatistics(
        n_points=n_points,
        dof=dof,
        rss=None if isinstance(fit, JointFitResult) and not weighted else fit.outcome.rss,
        chi2=chi2,
        reduced_chi2=chi2 / dof if chi2 is not None and dof > 0 else None,
        deviance=check.deviance,
    )


def spectrum_lines(fit: JointFitResult) -> tuple[list[str], list[str]]:
    """Write how a joint fit took the noise, and which spectrum each mark of a parameter means.

    Args:
        fit (JointFitResult): The fit.

    Returns:
        tuple[list[str], list[str]]: The noise model and one line per spectrum with its signal, its
            points and its estimated noise; then a line for each spectrum whose residuals were not
            tested for correlation. A fit of one spectrum has no noise model and no marks.
    """
    unit = fit.request.spectra[0].data.value_unit
    head = [] if fit.noise_model is None else [f"noise model: {fit.noise_model}"]
    head.append(
        "spectra (a parameter with the mark _s0 belongs to s0 alone, one without a mark to all)"
        if len(fit.spectra) > 1
        else "spectra"
    )
    untested: list[str] = []
    for place, spectrum in enumerate(fit.spectra):
        level = spectrum.noise_level
        noise = "" if level is None else f", noise {level:.3g}{'' if unit == '1' else f' {unit}'}"
        name = spectrum_text(place, spectrum.signal)
        head.append(f"  {name}: {spectrum.n_points} points{noise}")
        told = untested_text(spectrum.residual_correlation)
        untested += [] if told is None else [f"residual correlation s{place}: {told}"]
    return head, untested


def with_component_names(fit: JointFitResult, kind: str, message: str) -> str:
    """Add to a warning on components that are not significant which they are, and where.

    The names are only shown: the warning a result, a report or an agent holds stays as it is.

    Args:
        fit (JointFitResult): The fit that warns.
        kind (str): The kind of the warning.
        message (str): Its sentence.

    Returns:
        str: For ``component_not_significant`` the sentence, then each component with its spectrum,
            or with ``all spectra`` where they share its amplitude; else the sentence unchanged.
    """
    diagnostics = fit.uncertainty.diagnostics
    if kind != "component_not_significant" or not isinstance(diagnostics, T0Diagnostics):
        return message
    named: list[str] = []
    for amplitude in diagnostics.not_significant:
        component = amplitude.rsplit(".", 1)[0]
        places = [n for n, spectrum in enumerate(fit.spectra) if amplitude in spectrum.parameters]
        if len(places) == 1:
            (place,) = places
            where = spectrum_text(place, fit.spectra[place].signal)
            named.append(f"{component.removesuffix(f'_s{place}')} in {where}")
        else:
            named.append(f"{component} in all spectra")
    return f"{message}; not significant here: {', '.join(named)}"
