"""Longhand export: a committed result as hard-coded Python.

A ledger target becomes a typed `Program` (`ir`), which the emitter (`emit`) writes as `ast`
only and the layout (`layout`) joins into a jupytext percent script or an nbformat 4.4
notebook. The `api` flavour calls SpectraFit's public names and reproduces the stored
ResultDigest; the `standalone` flavour uses only NumPy, SciPy and the standard library, with
the NumPy references of `references`.
"""
