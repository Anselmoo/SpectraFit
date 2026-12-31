# `spectrafit.show`

<!-- rrt:auto:start:rrt-docs-map -->
## Purpose

The show unit: figures as data. A `FigureSpec` is the resolved figure: physical size, ticks, limits, number formats, decimated data and colours are numbers in it, built from at most eight primitive layer kinds. Builders turn a theme-free `FigureDraft` plus a target into a `FigureSpec`, and `equation_text` writes an equation with its fitted values as a `Text` layer; the matplotlib renderer draws it for the CLI and all static export. `widget.py` is the notebook renderer: `figure_view` gives an anywidget whose front end is the d3 bundle built from `plotlib/` by `npm run bundle` into the generated `_widget_esm.py` (base64 lines, sha256 and the licences of the bundled d3 modules); it draws the spec's limits and ticks as given, never its own. `corner.py` draws the corner plot of a parameter ensemble and the covariance ellipses of one fit from the correlation lens. Imports `assess`, `fit`, `prepare` and the units below them.

## Tree

<!-- rrt:auto:start:rrt-docs-map-tree -->
```text
show/
├── README.md
├── __init__.py
├── _widget_esm.py
├── breaks.py
├── build.py
├── builders.py
├── catalogue.py
├── corner.py
├── cues.py
├── draft.py
├── graph.py
├── index.py
├── mpl.py
├── palette.py
├── result_step.py
├── spec.py
├── stats.py
├── style.py
├── validate.py
└── widget.py
```
<!-- rrt:auto:end:rrt-docs-map-tree -->
<!-- rrt:auto:end:rrt-docs-map -->

## Builders

`builders.py` turns fits and signals into a `FigureSpec` through the theme-free draft: `signal_figure`,
`fit_figure`, `qq_figure`, `waterfall`, `stacked_figure` and `parameter_series`. None of them adds a layer
kind.

`stacked_figure` lays the spectra of a joint fit over each other, each with its fitted curve and one display
offset stated in the label (0 puts them on one base line), above the residuals of all of them. A condition
such as the incident energy or the field orders and names them.

`parameter_series` takes `SeriesItem`s (label, condition value, value, `Sigma | NoSigma`, status) and
orders them by condition value only; an item without a condition raises `FigureBuildError`. A fitted item
with a sigma is a point with an error bar, one without is a point without a bar, with a `Text` note that names
the reason, and a failed item is a `Text` note at its position: no item is dropped without a mark. The notes
are kept inside the axes. `series_item_from_row` makes an item from a row of a batch table; a fit without
success of the engine is a failed item.

`equation_text` writes an equation or results box as one `Text` layer. Its template
names parameters (`A1 + A10 * exp(-t / tau)`); each name that is an `EquationParameter` becomes
`render(format_value(value, sigma), style)`, the text the report shows, and a name is matched whole, so
`A1` never matches inside `A10`. The values are resolved into the layer, so the figure digest changes
when a value changes. `format_value` lives in `spectrafit.project.numbers`, below `show` in the layer
order; `spectrafit.report.numbers` re-exports it.

## A second cue beside colour

No figure tells two series apart by colour alone. `validate`, and with it every
render, refuses a figure in which series of one kind share the dash, the marker or the opacity, unless each
has its own name written at it as a `Text` layer. The refusal names the series and the remedy.

`cues.py` holds what the builders use. Up to three curves differ in dash and up to four point clouds in
marker. With more, and in `stacked_figure` from two spectra on, `build_named` writes the name of each at its
trace, in its colour, and the legend leaves it out. No data value, limit, tick or unit changes; only the figure gets taller, up to twice its height to
keep the names off other traces and up to eight times to find a place for each. Beyond that the builder
refuses with `FigureBuildError`: draw fewer traces, or shorten their names.

## Plot styles

`style.py` holds the three plot styles (`PlotStyle`). `plot_target(style)` gives the `Target` to pass to a
builder, and `form_of(spec)` gives the matplotlib renderer the fonts, inks, ticks and grid of that style. It finds
them by the target id and version the figure stores, so there is no new field, and any other target is drawn as
before. The widget draws the colours and sizes only. A journal figure may use the SpectraFit colours, never the
logo or the house fonts.

## Axis breaks

`AxisDraft.breaks` and `AxisSpec.breaks` take `AxisBreak(lo, hi, mark="slashes")`: the range is left out and
drawn as a gap of 2 % of the axis with two slashes on the axis line, by matplotlib and by the widget alike. A
break without a mark fails validation. An axis with a break is linear, has no secondary axis
and carries no raster.

## Statistics, graphs and the catalogue

`stats.py` reduces the statistics plots to the eight layer kinds, so both renderers draw them:
`histogram_figure` (unit-area bars and a Gaussian KDE whose bandwidth the caller gives),
`acf_figure` (biased ACF normalised by lag 0, white-noise band), `box_figure` (Tukey quartiles,
1.5 IQR whiskers, outliers), `dendrogram_figure` (from a scipy-format linkage matrix) and
`rixs_figure` (a regular-grid map, the incident energy on x, with each cut below it in its
rule's colour). scipy is only their test oracle.

`graph.py` holds `GraphChart`, the closed union of the four graph kinds (Sankey, chord, edge
bundling, pack). It carries data only and no renderer of this version draws it; `mpl.draw` and
`mpl.render` refuse it with a `FigureError` naming the kind before any figure is made.

`catalogue.py` lists every plot kind (`CATALOGUE`) with purpose, renderers, Python reduction,
layer kinds and validator rules; `mismatches` compares it with the builders and graph kinds.
