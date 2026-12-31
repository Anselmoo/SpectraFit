from pathlib import Path

import spectrafit as sf
from spectrafit.model.components import FitModel, GaussianPeak
from spectrafit.model.components import ParameterSpec as P

project = sf.open_project(Path())
options = {"axis_unit": "eV", "value_unit": "a.u."}
signals = sf.read(path="spectrum.csv", options=options, project=project)
peak = GaussianPeak(id="p1", amplitude=P(value=4.0), center=P(value=7110.0), sigma=P(value=1.0))
fit = sf.fit(source=signals.content_ids[0], model=FitModel(components=(peak,)), project=project)
sf.commit(target=fit.result_id, project=project)
