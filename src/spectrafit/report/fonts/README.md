# `spectrafit.report/fonts`

## Provenance

The fonts of the standalone HTML report, embedded by
`report/_style.py` (`font_face_css`). Both families are under the SIL Open Font License 1.1; the
licence texts are the two `.txt` files here and travel with the fonts.

| File | Source | sha256 |
|---|---|---|
| `IBMPlexSans-Regular.woff2` | npm `@ibm/plex-sans@2.0.0`, `fonts/complete/woff2/`, unchanged | `78efbe80177406a1b80d5925e706e3366290bf0d5309d7b0bd2d7f0d607f3c4c` |
| `IBMPlexSans-SemiBold.woff2` | same, unchanged | `0fe2655c3c88b0b4c578b0046333fde7fb60d18419b9d07b4a1e115ac893e7f6` |
| `JetBrainsMono-Regular.woff2` | `JetBrains/JetBrainsMono` v2.304, `fonts/webfonts/`, subset | `958d3fecbdf58404b9762cf911c1a9ab95073968a2fbfbade2937b48c2b6a527` |
| `JetBrainsMono-SemiBold.woff2` | same, subset | `43019f6bdd55fc0395b553cc9f470fce5b8231e3030edefb260dbc6dac4c57bc` |
| `IBMPlexSans-LICENSE.txt` | npm `@ibm/plex-sans@2.0.0`, `LICENSE.txt` | `7e6b2818edbd8f6a01ae80641cc8f16a51080d08fb4e532be3a0b6f74adb07da` |
| `JetBrainsMono-OFL.txt` | `JetBrains/JetBrainsMono` v2.304, `OFL.txt` | `30f0c136e3c88e422d0791acd97238870f9054a9729bc34cf2ff0d4ed8cac4ad` |

IBM Plex Sans is embedded unchanged: its licence reserves the font name "Plex", so a subset
(a modified version under the OFL) could not keep the name. JetBrains Mono reserves no name; it is
subset to Latin, Latin Extended-A, Greek, punctuation, super- and subscripts, letterlike symbols,
arrows and mathematical operators, without code ligatures, with fonttools 4.55.3:

```bash
uvx --from 'fonttools[woff]==4.55.3' pyftsubset JetBrainsMono-Regular.woff2 --unicodes="U+0000-017F,U+0370-03FF,U+2000-206F,U+2070-209F,U+2100-214F,U+2190-21FF,U+2200-22FF" --flavor=woff2 --layout-features='kern,mark,mkmk,ccmp,locl' --output-file=JetBrainsMono-Regular.woff2
```

The same command with `SemiBold` makes the second file.
