"""An engine that states errors where spectrafit-core gives none (`UnprovenErrors`).

spectrafit-core gives no standard error at an end point that is not stationary. Another engine may.
SpectraFit 2 must show no such number where its own T0 finds no rank, whatever the engine says;
`UnprovenErrors` puts such numbers in so that this rule stays tested.
"""

from collections.abc import Mapping

from spectrafit.fitting import FitData, FitRequest
from spectrafit.fitting._core import CoreEngine
from spectrafit.fitting.engine import Vector
from spectrafit.fitting.types import EngineInfo, EngineOutcome
from spectrafit.model.components import FitModel
from spectrafit.synthetic.gate_cases import Scaling, case_request


def stopped_early(replicate: int, scaling: Scaling) -> FitRequest:
    """Give a replicate of case D1 at the solver tolerance 1e-8 instead of the default 1e-12.

    Replicates 16 and 45 then stop above a minimum, 45 with both amplitudes named as rank
    deficient; at the default both reach one. A user may still ask for 1e-8, so the doors have to
    handle such an end point.

    Args:
        replicate (int): The replicate.
        scaling (Scaling): ``absolute`` (with the true sigma) or ``scaled`` (without).

    Returns:
        FitRequest: The request.
    """
    request = case_request("D1", replicate, scaling)
    settings = request.settings.model_copy(update={"convergence_tolerance": 1e-8})
    return request.model_copy(update={"settings": settings})


class UnprovenErrors:
    """The core engine, with an error for each parameter that lacks one for want of a covariance.

    Values, warnings and every reason other than ``no_covariance`` stay core's. The covariance
    degrees of freedom are those of a full rank, as for errors that hold for every parameter.

    Attributes:
        stderr (float): The error it states.
        core (CoreEngine): The engine behind it.
    """

    def __init__(self, stderr: float) -> None:
        """Wrap a fresh `CoreEngine`.

        Args:
            stderr (float): The error to state.
        """
        self.stderr = stderr
        self.core = CoreEngine()

    @property
    def info(self) -> EngineInfo:
        """Core's name and version.

        Returns:
            EngineInfo: `CoreEngine.info`.
        """
        return self.core.info

    def evaluate(self, model: FitModel, data: FitData, values: Mapping[str, float]) -> Vector:
        """Evaluate the model with core.

        Args:
            model (FitModel): The model.
            data (FitData): The abscissa.
            values (Mapping[str, float]): A value per qualified name.

        Returns:
            Vector: The model at ``data.x``.
        """
        return self.core.evaluate(model, data, values)

    def solve(self, request: FitRequest) -> EngineOutcome:
        """Fit with core and state `stderr` where the reason is ``no_covariance``.

        Args:
            request (FitRequest): The request.

        Returns:
            EngineOutcome: Core's outcome with those errors.
        """
        outcome = self.core.solve(request)
        given = {m.name for m in outcome.missing_sigma if m.reason == "no_covariance"}
        if not given:
            return outcome
        return outcome.model_copy(
            update={
                "parameters": tuple(
                    p.model_copy(update={"engine_sigma": self.stderr}) if p.name in given else p
                    for p in outcome.parameters
                ),
                "missing_sigma": tuple(m for m in outcome.missing_sigma if m.name not in given),
                "covariance_dof": outcome.dof - len(outcome.at_bound),
            }
        )
