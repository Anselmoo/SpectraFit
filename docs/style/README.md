# Design values

The colours, sizes and fonts of SpectraFit, for everybody who builds on them. [spectrafit.css](spectrafit.css) holds them as CSS variables, [spectrafit.json](spectrafit.json) as data.

These three files are generated. The values live in `src/spectrafit/_design_tokens.py`, `src/spectrafit/show/palette.py` and `src/spectrafit/show/style.py`. Change them there, then run `python -m tools.design_values`. A test fails when the files differ.

The light theme is the default. The dark one follows the system; `data-theme="light"` or `data-theme="dark"` on the root element decides it.

(A) marks a system colour of Apple, (O) a colour of Okabe and Ito; see [Sources](#sources).

## Pages, text and states

| Name | Light | Dark | For |
|---|---|---|---|
| `--sf-surface-page` | `#f2f2f7` (A) | `#000000` | background of a page |
| `--sf-surface-card` | `#ffffff` | `#1c1c1e` (A) | background of a card, a note or a figure |
| `--sf-border-subtle` | `rgba(60,60,67,.29)` | `rgba(84,84,88,.65)` | line between rows, edge of a card |
| `--sf-border-strong` | `#c7c7cc` (A) | `#48484a` (A) | line under a table head, edge of a button, axes and grid of a figure |
| `--sf-text-primary` | `#000000` | `#ffffff` | text, and the measured data of a figure |
| `--sf-text-secondary` | `rgba(60,60,67,.60)` | `rgba(235,235,245,.60)` | labels, table heads, side notes |
| `--sf-success` | `#34c759` (A) | `#30d158` (A) | a finished step in the terminal |
| `--sf-warning` | `#7f5c1d` | `#cda76b` | a warning; a sand colour, so that it is not taken for an error |
| `--sf-warning-soft` | `rgba(127,92,29,.10)` | `rgba(205,167,107,.16)` | background of a warning label |
| `--sf-danger` | `#ff3b30` (A) | `#ff453a` (A) | an error in the terminal |

## Fonts, sizes, spacing, radii, width and shadow

| Name | Kind | Value | For |
|---|---|---|---|
| `--sf-font-body` | font | `'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif` | text and titles |
| `--sf-font-mono` | font | `'JetBrains Mono','IBM Plex Mono',ui-monospace,'SFMono-Regular',monospace` | numbers, tables, code and labels |
| `--sf-text-xs` | text size | `0.75rem` | tables and notes |
| `--sf-text-sm` | text size | `0.8125rem` | the sentence in place of an empty table |
| `--sf-text-base` | text size | `1rem` | running text |
| `--sf-text-2xl` | text size | `1.875rem` | title of a page |
| `--sf-leading-tight` | line height | `1.1` | titles |
| `--sf-leading-normal` | line height | `1.55` | running text |
| `--sf-tracking-tight` | letter spacing | `-0.02em` | titles |
| `--sf-tracking-wide` | letter spacing | `0.04em` | table heads in capitals |
| `--sf-weight-regular` | weight | `400` | text |
| `--sf-weight-semibold` | weight | `600` | titles, table heads, labels |
| `--sf-space-2` | spacing | `8px` | inside a small element, below a heading |
| `--sf-space-3` | spacing | `12px` | between a heading and its content, inside a button |
| `--sf-space-4` | spacing | `16px` | side margin of a page |
| `--sf-space-5` | spacing | `24px` | below a title |
| `--sf-space-6` | spacing | `32px` | above a section, top and bottom of a page |
| `--sf-radius-md` | radius | `10px` | buttons and fields |
| `--sf-radius-lg` | radius | `16px` | cards |
| `--sf-radius-full` | radius | `999px` | round labels |
| `--sf-layout-content` | width | `1120px` | largest width of the content of a page |
| `--sf-shadow-sm` | shadow | `0 1px 3px hsl(0 0% 0% / 0.08),0 1px 2px hsl(0 0% 0% / 0.05)` | a card that lies on the page |

## Plot colours of SpectraFit

For documentation and reports. Give curves a second mark beside the colour, such as dashes: some pairs look alike to colour-blind readers.

| Name | Light | Dark | For |
|---|---|---|---|
| `--sf-plot-1` | `#007aff` (A) | `#0a84ff` (A) | a curve |
| `--sf-plot-2` | `#ae5fd4` | `#9e3ed0` | a curve |
| `--sf-plot-3` | `#04769b` | `#64d2ff` (A) | a curve |
| `--sf-plot-4` | `#ff2d55` (A) | `#ff375f` (A) | a curve |
| `--sf-plot-5` | `#59a362` | `#49ef6c` | a curve |
| `--sf-plot-6` | `#b38f0a` | `#ffd60a` (A) | a curve |
| `--sf-plot-7` | `#4c4dcc` | `#4e57f8` | a curve |
| `--sf-plot-8` | `#8e8e93` (A) | `#8e8e93` (A) | a curve |

## Plot colours of the scientific style

For papers, on white, so they have no dark values. Here too some pairs need a second mark: [the manual](../manual/show.md#plot-styles) names them.

| Name | Value | For |
|---|---|---|
| `--sf-scientific-ink` | `#111111` | text, axes and measured data |
| `--sf-scientific-series-1` | `#0072b2` (O) | a curve |
| `--sf-scientific-series-2` | `#d55e00` (O) | a curve |
| `--sf-scientific-series-3` | `#008060` | a curve |
| `--sf-scientific-series-4` | `#a8558a` | a curve |
| `--sf-scientific-series-5` | `#b07800` | a curve |
| `--sf-scientific-series-6` | `#2f8ac4` | a curve |

## Figures

The three plot styles. They draw for white paper: a figure takes the light values, also in a dark notebook. A figure for a paper carries no logo and no house font. If no font of the list is installed, DejaVu Sans takes its place.

A figure without a style has colours of its own, `PALETTE` in `src/spectrafit/show/palette.py`. They are not in these files.

|  | `scientific` | `scientific-spectrafit` | `spectrafit` |
|---|---|---|---|
| Size | 84 x 63 mm | 84 x 63 mm | 120 x 80 mm |
| Axis labels | 7 pt | 7 pt | 8 pt |
| Tick labels, legend | 6 pt | 6 pt | 7.2 pt |
| Curves | 1 pt | 1 pt | 1.2 pt |
| Axes | 0.5 pt, `#111111` | 0.5 pt, `#000000` | 0.8 pt, `#c7c7cc` |
| Tick length | 2 pt | 2 pt | none |
| Grid | none | none | 0.4 pt, `#c7c7cc` |
| Text colour | `#111111` | `#000000` | `#000000` |
| Picture files | 600 dpi | 600 dpi | 300 dpi |
| Fonts | Arial, Helvetica, Arimo, Liberation Sans, Nimbus Sans | Arial, Helvetica, Arimo, Liberation Sans, Nimbus Sans | IBM Plex Sans |
| Colours in drawing order | `#111111` `#d55e00` `#0072b2` `#008060` `#a8558a` `#b07800` `#2f8ac4` | `#000000` `#007aff` `#ae5fd4` `#04769b` `#ff2d55` `#59a362` `#b38f0a` `#4c4dcc` `#8e8e93` | `#000000` `#007aff` `#ae5fd4` `#04769b` `#ff2d55` `#59a362` `#b38f0a` `#4c4dcc` `#8e8e93` |

The CSS file holds the sizes of `scientific` as `--sf-scientific-width`, `-height`, `-text`, `-text-small`, `-curve`, `-axis` and `-tick`.

## Sources

- The sizes and colours are the author's own work, except for the values named here.
- (O) Masataka Okabe and Kei Ito, "Color Universal Design (CUD): How to make figures and presentations that are friendly to Colorblind people", 2002, modified 2008, <https://jfly.uni-koeln.de/color/>.
- (A) 15 values equal system colours of Apple as published before June 2025 in the Human Interface Guidelines, <https://developer.apple.com/design/human-interface-guidelines/color>. The page shows newer values for some of them today.
- Fonts: IBM Plex Sans (Copyright 2017 IBM Corp., Reserved Font Name "Plex") and JetBrains Mono, both under the SIL Open Font License 1.1. The files and both licence texts are in `src/spectrafit/report/fonts`.
