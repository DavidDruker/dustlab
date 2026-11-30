# Methods and limitations

Plain-language notes for the team to write its own report text from. Nothing here has been validated on real photos or against a real scale.

## What is measured

Both photos are converted to grayscale (0 = black, 255 = white). Only the pixels inside the test area (ROI) are used.

**Threshold.** A pixel counts as dust if it is brighter than a threshold. The threshold is chosen by Otsu's method on the BEFORE photo and reused on the AFTER photo, so both are judged by the same rule. Otsu picks the level that best splits the pixels into a dark group and a bright group. If the two groups are completely separated, every level in the gap is equally good, and the tool picks the lowest level that is still 20% above the brightest paper pixel. The threshold can also be set by hand.

**Measure 1, area.** Percent of ROI pixels counted as dust.
- Assumes: dust is a flat layer of even thickness.
- Cannot tell you: how much dust is there. Smearing raises area while the amount falls. Clumping lowers area while the amount stays.

**Measure 2, brightness amount.** Sum of (pixel − paper level) over the dust pixels, divided by 255. Paper level is the mean of the non-dust pixels in the same photo. Only dust pixels are summed, because summing every pixel adds sensor noise from the far more numerous paper pixels; the first prototype did that and reported 63% removed when the truth was 80%.
- Assumes: a pixel gets brighter in proportion to the dust on it. That holds only for thin layers.
- Cannot tell you: grams. It is an index. Thick piles stop getting brighter and clipped (near-white) pixels carry no thickness information, so piles are under-counted. Dust fainter than the threshold is not counted at all.

**Measure 3, calibrated mass.** Brightness amount converted to grams through a table built from photos of known masses.
- Assumes: the trial photos were taken under exactly the calibration setup.
- Cannot tell you: anything outside the calibrated range, or under a different camera, lighting, paper, ROI size or exposure.
- A limit worth stating in the report: calibration spreads dust evenly over the ROI, but a residual dust line is concentrated. If brightness is not proportional to local thickness, a table made from evenly spread dust will misjudge a concentrated line. Calibrating with dust laid out like the real residue would be more representative.

**Percent removed** = (before − after) ÷ before for each measure. The team's objective is defined by mass, so the brightness and calibrated-mass versions are the relevant ones. Area is kept as a cross-check.

## Flags

| Flag | Raised when | Meaning |
|---|---|---|
| SMEAR | brightness removed − area removed > 10 points | what is left is spread thinner |
| CLUMP | area removed − brightness removed > 10 points | what is left is piled up |
| AREA_INCREASED | more dust area after than before | smearing, glare, or swapped photos |
| NEGATIVE_REMOVAL | more brightness after than before | swapped photos, glare, exposure |
| GLARE | near-white pixels > 1% | glare counted as dust, or clipped dust |
| LOW_DUST_BEFORE | dust area < 0.5% of ROI, or dust barely brighter than paper | ratio of small numbers |
| EXPOSURE_DRIFT | paper level changed > 5% | lighting or auto-exposure changed, a shadow, or faint film |
| THIN_FILM | faint dust below the threshold worth > 5 points | number is probably too high; lower the threshold |
| SWEEP_UNSTABLE | result moves > 5 points when the threshold moves ±20% | report a range, not one number |
| SCATTER_OUTSIDE_ROI | white area outside the ROI grew | dust pushed out of the ROI counts as removed |
| WHOLE_PHOTO | no ROI set | tape, edges and the gray card count as dust |
| REF_INSIDE_ROI, REF_SATURATED, REF_SCALE_LARGE | problems with the gray patch | fix the patch or the exposure lock |
| ABOVE_CALIB_RANGE, CALIB_SETUP_MISMATCH | calibration does not cover this photo | grams are not valid |
| SHIFT_LARGE | `--align` found a large camera move | boxes may be in the wrong place |
| JPEG_INPUT, EXIF_EXPOSURE_CHANGED | file format or recorded camera settings | prefer PNG; lock exposure |

Flags are warnings, not corrections. A flagged number is still printed.

## Corrections

- **Gray patch (`--ref`).** The AFTER photo is multiplied by one factor so an unchanging gray patch matches the BEFORE photo. This assumes the camera's response is proportional with no offset, which real phone processing does not guarantee.
- **Alignment (`--align`).** Estimates a sideways camera shift and undoes it. Rotation and zoom are not corrected. The measures do not compare pixel against pixel, so a few pixels of shift matter little; a shift mainly matters because the ROI and gray-patch boxes are fixed in the frame.

## Mass balance

Initial, remaining and collected dust are differences of scale readings; scattered dust is whatever is left over, so every weighing error lands in it. With a 0.01 g scale and 0.2 g of dust, one scale step is 5% of the dust. The tool reports a worst-case error in percent removed and flags it when it exceeds 5 points. Putty residue and shed roller sheets change the tool's mass and corrupt "collected" and "scattered".

## What was tested, and how

Tested on synthetic images only. The generator draws a dust line with a known amount, then removes, smears, clumps, darkens, adds glare, noise, a camera shift or JPEG compression. In these images brightness is exactly proportional to dust, which is the assumption the brightness measure relies on, so these tests show the arithmetic is right. They do not show that cornstarch on glass behaves this way.

| Case | True | Area | Brightness | Flags |
|---|---|---|---|---|
| Plain removal | 79.7% | 79.7% | 79.7% | none |
| Smear (half the mass over twice the area) | 50.0% | −100.0% | 50.0% | SMEAR, AREA_INCREASED |
| Clump (piled into half the area) | 29.9% | 65.0% | 29.9% | CLUMP |
| AFTER 10% darker, no gray patch | 79.7% | 79.7% | 81.7% | EXPOSURE_DRIFT |
| AFTER 10% darker, with gray patch | 79.7% | 79.7% | 79.7% | REF_SCALE_LARGE |
| Two glare patches | 79.7% | 46.5% | 46.2% | GLARE |

The glare case is a failure the tool cannot fix: it reports a badly wrong number and a warning. Retake the photo.

## Limits to state in the report

- Brightness is an index until calibrated, and the calibration has its own limits (above).
- One camera setup only. Numbers from different setups, days or exposures are not comparable.
- Cornstarch (about 15 µm) only approximates household dust, which has a range of sizes, colours and stickiness.
- Three trials per method. A standard deviation from three values is rough; small differences between methods should not be read as real.
- Faint dust below the threshold is invisible to the tool. A clean-looking AFTER photo is not proof of 100% removal.
- Dust pushed outside the test area counts as removed unless the scatter flag catches it.
- Shadows from a hand or tool darken the paper and shift the paper level. Keep them out of the frame.
- Not validated against weighed dust. Until the mass-balance comparison is run on real trials, the photo number is an unverified proxy.
