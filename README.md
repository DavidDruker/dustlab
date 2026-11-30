# dustlab

Measures how much dust a cleaning method removed, from a BEFORE and an AFTER photo of white dust (cornstarch) on black paper. Built for an ESC101 Praxis proxy test comparing sticky putty and a lint roller against a broom-and-dustpan baseline.

**Web page (no install): https://daviddruker.github.io/dustlab/**

Drop in the two photos and read the percent removed. Photos are analysed in the browser and are not uploaded.

## What it reports

Counting white pixels is not enough: smeared dust covers more pixels while the amount drops, and piled-up dust covers fewer pixels while the amount stays. So the tool reports several measures and flags disagreement.

| Measure | What it is | Unit |
|---|---|---|
| Area | share of the test area brighter than a threshold | % of ROI |
| Brightness amount | sum of (pixel − paper level) over dust pixels ÷ 255 | white-pixel equivalents |
| Calibrated mass (command line only) | brightness amount converted through a calibration table | g |

Percent removed = (before − after) ÷ before, for each measure. The headline number is the brightness measure. Read [METHODS_AND_LIMITATIONS.md](METHODS_AND_LIMITATIONS.md) before quoting any number.

## Using the web page

1. Add the BEFORE and AFTER photos.
2. Press **Mark test area** and drag a box around the dusty region. Leave out tape, edges and the gray card: anything bright inside the box counts as dust.
3. If you have a gray card in frame, press **Mark gray patch** and drag a box inside it. This corrects for a brightness change between the photos.
4. Check that the red overlay matches the dust you can see. Read any warnings. Then use the number.
5. **Download diagnostics image** and **Download result row** give you the evidence and a log line (version, time, boxes, threshold, filenames).

The page reduces photos larger than 4 megapixels before analysis, so its numbers can differ slightly from the command-line tool on the same files.

## Photo capture checklist

- [ ] Camera on a fixed stand pointing straight down, same position for before and after. Do not move it between trials.
- [ ] Manual exposure, ISO, focus and white balance, all locked. No HDR, no beauty filters, no auto-enhancement. Prefer PNG or RAW over JPEG.
- [ ] Diffuse lighting from two sides at a low angle. Avoid glare on the glass (the tool warns when near-white pixels exceed 1%). If glare persists, try a polarizer, or remove the glass and use black paper directly.
- [ ] A gray card or a clean strip of paper in a corner of the frame, outside the test area, for the gray patch.
- [ ] Matte black paper, same sheet every trial. Mark the test-area corners with tape.
- [ ] Name files `<method>_t<trial>_before.<ext>` and `<method>_t<trial>_after.<ext>`, for example `putty_t1_before.png`.

## Command-line tool

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python -m dustlab --help
```

| Command | What it does |
|---|---|
| `python -m dustlab roi photo.png` | draw the test area and gray patch, saved to `session.json` |
| `python -m dustlab measure before.png after.png --roi X Y W H --ref X Y W H` | one pair; prints numbers, sweep and flags, writes a diagnostics image |
| `python -m dustlab batch folder` | every named pair in a folder using `folder/session.json`; writes `results.csv` and one diagnostics image per pair |
| `python -m dustlab calibrate folder` | photos of known masses plus `masses.csv` → `calib.csv`, fit report, plot |
| `python -m dustlab summarize results.csv` | mean, SD and n per method; paste-ready markdown table and bar chart |
| `python -m dustlab balance readings.csv --photo results.csv` | mass balance from scale readings, compared with the photo result |
| `python -m dustlab synth out --sample-dataset` | synthetic test photos with known truth |

Other options on `measure` and `batch`: `--threshold N`, `--calib calib.csv`, `--align` (undo a small camera shift), `--config session.json`, `--out DIR`. OpenCV (`pip install opencv-python`) is optional and only improves `--align`.

Try the whole pipeline on the synthetic sample:

```
python -m dustlab calibrate sample_data/calib --config sample_data/session.json
python -m dustlab batch sample_data --calib sample_data/calib/calib.csv
python -m dustlab summarize sample_data/dustlab_out/results.csv
python -m dustlab balance sample_data/balance.csv --photo sample_data/dustlab_out/results.csv
```

Everything in `sample_data/` is synthetic. Its removal percentages were typed into the generator and say nothing about real putty or rollers.

Every results row records the script version, timestamp, ROI, ref, threshold, calibration file hash and input filenames. Original photos are only ever read.

### Calibration protocol (for grams)

Area and brightness are not grams until calibrated.

- Needs a scale reading to 0.01 g. A 1 g scale cannot resolve the leftover dust.
- Weigh 6 or more known masses (for example 0.05, 0.1, 0.2, 0.5, 1.0, 2.0 g), 3 photos each, under the exact trial setup.
- `masses.csv` has columns `filename,mass_g`.
- The tool fits a monotonic curve, reports the usable range, and cuts the curve where thick layers stop getting brighter.
- A calibration is valid only for the same camera, lighting, paper, ROI size and exposure.

### Mass balance (when a 0.01 g scale is available)

`readings.csv` columns: `method, trial, clean_g, before_g, after_g, tool_before_g, tool_after_g`.

- initial dust = before − clean
- remaining on glass = after − clean
- collected by tool = tool after − tool before
- scattered off the glass = initial − remaining − collected (by difference; a negative value is flagged as a measurement problem)

Caveat: putty can leave residue on the glass and a roller can shed a sheet. Either changes the tool's mass for reasons other than dust, which corrupts "collected" and "scattered".

## Tests

```
pip install pytest
python -m pytest
```

111 tests. They cover the synthetic generator, the regression targets from the first prototype, calibration, batch, summary, mass balance, the command line, and agreement between the web page's code and the Python code (needs Node.js; skipped without it).

Real-photo check, a human step that has **not** been done yet: run 3 real before/after pairs, open each diagnostics image, and confirm the red overlay matches the visible dust before trusting any number.

## Generative AI

This tool was written with an LLM. See [GENAI_LOG.md](GENAI_LOG.md).
