"""The template library of the model unit.

A template is a named `FitModel` whose every value carries a source (`library`). Spin-orbit
doublets and multiplets lower to plain peaks and ties (`multiplet`); modules ship templates such
as the Ti 2p doublet of titanium oxide (`ti_2p`).
"""

from spectrafit.model.templates.library import (
    ComponentOrigin,
    ParameterSource,
    Template,
    TemplateEntry,
    TemplateError,
    TemplateNameClashError,
    TemplateNotFoundError,
    ValueSource,
    module_templates,
    resolve_template,
    save_template,
    template_entries,
)
from spectrafit.model.templates.multiplet import (
    SPIN_ORBIT_DEGENERACY,
    Multiplet,
    MultipletLine,
    SourcedSpec,
    SourcedValue,
    multiplet_template,
    spin_orbit_doublet,
)

__all__ = [
    "SPIN_ORBIT_DEGENERACY",
    "ComponentOrigin",
    "Multiplet",
    "MultipletLine",
    "ParameterSource",
    "SourcedSpec",
    "SourcedValue",
    "Template",
    "TemplateEntry",
    "TemplateError",
    "TemplateNameClashError",
    "TemplateNotFoundError",
    "ValueSource",
    "module_templates",
    "multiplet_template",
    "resolve_template",
    "save_template",
    "spin_orbit_doublet",
    "template_entries",
]
