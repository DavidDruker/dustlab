# Generative AI log

For the report's "Declaration of use of generative AI" appendix. Add a row every time an LLM is used on this tool, and fill in the review column honestly. An empty review cell means no human has checked that item yet.

| Date | Tool | What was generated | What the humans reviewed |
|---|---|---|---|
| 2026-11-30 | Claude Code (Claude Fable 5.2, Anthropic) | The whole first version of this repository from the team's written specification: the `dustlab` Python package (synthetic image generator, area and brightness measures, flags, threshold sweep, alignment, diagnostics image, calibration, batch, summary and plots, mass balance, command line), the pytest suite (111 tests), the web page in `docs/` and its JavaScript port of the measure, the synthetic sample dataset and web examples, `README.md`, `METHODS_AND_LIMITATIONS.md` and this log. | _Not yet reviewed. To do: read the measure code, run the tests, run 3 real photo pairs and confirm the red overlay matches the visible dust._ |
| 2026-11-30 | Claude Code (Claude Fable 5.2, Anthropic) | Design choices the specification left open, made by the LLM: the rule for the Otsu threshold when paper and dust are fully separated (lowest level 20% above the brightest paper pixel); the extra flags LOW_DUST_BEFORE, EXPOSURE_DRIFT, THIN_FILM, SCATTER_OUTSIDE_ROI, WHOLE_PHOTO; all flag limits other than the 10-point, 1% and 5-point limits given in the specification; the saturation rule in calibration; the 4-megapixel reduction in the web page. | _Not yet reviewed. These are judgement calls and should be checked or changed by the team._ |

Notes for the appendix:

- The regression targets in the specification came from an earlier prototype. Its images were not available, so the targets were reproduced with a new synthetic generator, not by re-running the original files.
- All testing so far is on synthetic images. No real photo and no real scale reading has been through the tool.
- The report text must be the team's own. `METHODS_AND_LIMITATIONS.md` is source material, not report text.
