// dustlab core measurement, JavaScript port of dustlab/measure.py.
//
// This file has no DOM code so the same functions run in the browser and in
// Node. tests/test_js_parity.py feeds identical pixels to this file and to the
// Python package and checks that the numbers and flags agree. If you change
// one side, change the other.

export const VERSION = "0.1.0";

export const NEAR_WHITE_LEVEL = 250; // pixels this bright carry no usable brightness information
export const SWEEP_OFFSETS = [-20, -10, 0, 10, 20]; // threshold changes tried, in percent

// Flag limits. Percentages are percentage points unless stated.
export const LIMITS = {
  DISAGREE_POINTS: 10, // area vs brightness disagreement that means smear or clump
  GLARE_PCT: 1, // near-white share of the measured region
  LOW_DUST_AREA_PCT: 0.5, // BEFORE dust area below this is too little to trust
  LOW_CONTRAST_LEVELS: 10, // dust this close to paper level is too faint to trust
  DRIFT_PCT: 5, // paper-level change between photos
  HIDDEN_FILM_POINTS: 5, // faint dust under the threshold, as points of percent removed
  SWEEP_POINTS: 5, // movement of percent removed across the threshold sweep
  SCATTER_PCT: 10, // growth of white area outside the ROI, relative to BEFORE dust
  REF_SCALE_PCT: 10, // reference-patch correction large enough to mention
};

export class DustlabError extends Error {}

/** RGBA bytes (canvas ImageData) to grayscale, same weights as the Python tool. */
export function toGray(rgba) {
  const n = rgba.length / 4;
  const gray = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    gray[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
  }
  return gray;
}

// Round half to even, like numpy.rint, so both tools bin pixels identically.
function rint(v) {
  let r = Math.round(v);
  if (r - v === 0.5 && (r & 1)) r -= 1;
  return r < 0 ? 0 : r > 255 ? 255 : r;
}

export function histogram(data) {
  const hist = new Float64Array(256);
  for (let i = 0; i < data.length; i++) hist[rint(data[i])]++;
  return hist;
}

/**
 * Dust/paper threshold by Otsu's method. Dust is `pixel > threshold`.
 *
 * When paper and dust are completely separated, every level in the empty gap
 * is equally good for Otsu. Then the threshold is the lowest level still 20%
 * above the brightest paper pixel (capped at the middle of the gap): low so a
 * thin smeared film is still counted, clear of the paper noise so the result
 * does not jump around in the sensitivity sweep.
 */
export function otsuThreshold(data) {
  const hist = histogram(data);
  let total = 0;
  let weighted = 0;
  for (let t = 0; t < 256; t++) {
    total += hist[t];
    weighted += t * hist[t];
  }
  let best = -1;
  let first = 0;
  let last = 0;
  let c0 = 0;
  let s0 = 0;
  for (let t = 0; t < 256; t++) {
    c0 += hist[t];
    s0 += t * hist[t];
    if (c0 === 0 || c0 === total) continue;
    const c1 = total - c0;
    const diff = s0 / c0 - (weighted - s0) / c1;
    const variance = c0 * c1 * diff * diff;
    if (variance > best) {
      best = variance;
      first = t;
      last = t;
    } else if (variance === best && t === last + 1) {
      last = t;
    }
  }
  if (best < 0) {
    let only = 0;
    while (only < 255 && hist[only] === 0) only++;
    return { threshold: only, source: "flat" }; // one level only: nothing is dust
  }
  if (last === first) return { threshold: first, source: "otsu" };
  const clearOfNoise = Math.floor((first * 5 + 3) / 4); // smallest t with 0.8 * t >= first
  return { threshold: Math.max(first, Math.min(clearOfNoise, Math.floor((first + last) / 2))), source: "otsu-gap" };
}

/**
 * Area and brightness amount of the dust in one region.
 *
 * Brightness amount = sum over DUST pixels of (pixel - paper level) / 255.
 * Only dust pixels are summed: paper pixels are noisy and vastly outnumber
 * dust pixels, so summing every pixel lets paper noise swamp the dust signal.
 */
export function regionStats(data, threshold) {
  const n = data.length;
  let k = 0;
  let dustSum = 0;
  let paperSum = 0;
  let nearWhite = 0;
  for (let i = 0; i < n; i++) {
    const v = data[i];
    if (v > threshold) {
      k++;
      dustSum += v;
    } else {
      paperSum += v;
    }
    if (v >= NEAR_WHITE_LEVEL) nearWhite++;
  }
  const paper = k < n ? paperSum / (n - k) : NaN;
  return {
    nPixels: n,
    dustPixels: k,
    areaPct: (100 * k) / n,
    paperLevel: paper,
    dustMean: k ? dustSum / k : NaN,
    amount: k ? (dustSum - k * paper) / 255 : 0,
    nearWhitePct: (100 * nearWhite) / n,
  };
}

export function percentRemoved(before, after) {
  if (!(before > 0) || Number.isNaN(after)) return NaN;
  return (100 * (before - after)) / before;
}

/** Re-measure with the threshold moved from -20% to +20%. */
export function thresholdSweep(beforeRoi, afterRoi, threshold) {
  return SWEEP_OFFSETS.map((offset) => {
    const t = threshold * (1 + offset / 100);
    const b = regionStats(beforeRoi, t);
    const a = regionStats(afterRoi, t);
    return {
      offsetPct: offset,
      threshold: t,
      areaRemovedPct: percentRemoved(b.areaPct, a.areaPct),
      brightnessRemovedPct: percentRemoved(b.amount, a.amount),
    };
  });
}

function span(rows, key) {
  const values = rows.map((r) => r[key]).filter((v) => !Number.isNaN(v));
  return values.length ? Math.max(...values) - Math.min(...values) : NaN;
}

function histQuantile(hist, n) {
  const half = Math.floor((n + 1) / 2);
  let cum = 0;
  for (let level = 0; level < 256; level++) {
    cum += hist[level];
    if (cum >= half) return level;
  }
  return 255;
}

/**
 * Brightness amount of faint pixels that are NOT counted as dust: everything
 * below the threshold that is clearly above the paper noise. A thin film left
 * by smearing hides here and would silently count as "removed".
 */
export function hiddenFilm(data, threshold) {
  const hist = new Float64Array(256);
  let n = 0;
  for (let i = 0; i < data.length; i++) {
    if (data[i] <= threshold) {
      hist[rint(data[i])]++;
      n++;
    }
  }
  if (n === 0) return 0;
  const median = histQuantile(hist, n);
  const spread = new Float64Array(256);
  for (let level = 0; level < 256; level++) spread[Math.abs(level - median)] += hist[level];
  const sigma = Math.max(0.5, 1.4826 * histQuantile(spread, n));
  let total = 0;
  for (let level = 0; level < 256; level++) {
    if (level > median + 3 * sigma) total += (level - median) * hist[level];
  }
  return total / 255;
}

export function checkBox(box, width, height, name) {
  if (box === null || box === undefined) return null;
  if (box.length !== 4) throw new DustlabError(`${name} box needs four numbers: X Y W H.`);
  const [x, y, w, h] = box.map((v) => Math.trunc(v));
  if (w <= 0 || h <= 0) {
    throw new DustlabError(`${name} box must have positive width and height, got W=${w} H=${h}.`);
  }
  if (x < 0 || y < 0 || x + w > width || y + h > height) {
    throw new DustlabError(
      `${name} box (x=${x}, y=${y}, w=${w}, h=${h}) is outside the photo, which is ${width} x ${height} pixels.`
    );
  }
  return [x, y, w, h];
}

/** Copy of the part of the photo inside the box (the photo itself if no box). */
export function crop(data, width, box) {
  if (!box) return data;
  const [x, y, w, h] = box;
  const out = new Float32Array(w * h);
  for (let row = 0; row < h; row++) {
    out.set(data.subarray((y + row) * width + x, (y + row) * width + x + w), row * w);
  }
  return out;
}

function mean(data) {
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i];
  return sum / data.length;
}

function boxesOverlap(a, b) {
  return a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
}

// White area that appeared outside the ROI, as % of the BEFORE dust area. Dust
// pushed out of the ROI vanishes from the measurement and would count as cleaned.
function outsideGrowth(before, after, width, height, roi, ref, t, dustPx) {
  if (!roi || roi[2] * roi[3] === width * height || dustPx === 0) return { pct: NaN, px: 0 };
  const inside = (box, x, y) => box && x >= box[0] && x < box[0] + box[2] && y >= box[1] && y < box[1] + box[3];
  let grown = 0;
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i++) {
      if (inside(roi, x, y) || inside(ref, x, y)) continue;
      if (after[i] > t) grown++;
      if (before[i] > t) grown--;
    }
  }
  return { pct: (100 * grown) / dustPx, px: grown };
}

const f = (v, d = 1) => (Number.isNaN(v) ? "n/a" : v.toFixed(d));
const signed = (v, d = 1) => (v >= 0 ? "+" : "") + v.toFixed(d);

function judge(b, a, areaRemoved, brightnessRemoved, sweepSpan, film, outside, hasRef) {
  const L = LIMITS;
  const flags = [];
  const add = (code, message) => flags.push({ code, message });
  const contrast = b.dustMean - b.paperLevel;
  if (b.dustPixels === 0 || b.areaPct < L.LOW_DUST_AREA_PCT || !(contrast >= L.LOW_CONTRAST_LEVELS)) {
    add("LOW_DUST_BEFORE", `Very little dust found in the BEFORE photo (area ${f(b.areaPct, 2)}% of the ROI, ${Number.isNaN(contrast) ? "0" : f(contrast, 0)} levels above paper). Percent removed is a ratio of small numbers and is not reliable. Check the ROI and the photo order.`);
  }
  if (Number.isNaN(b.paperLevel) || Number.isNaN(a.paperLevel)) {
    add("NO_PAPER", "Every pixel in the ROI was counted as dust, so the paper level is unknown. Include some clean paper in the ROI or raise the threshold.");
  }
  if (!Number.isNaN(areaRemoved) && !Number.isNaN(brightnessRemoved)) {
    if (brightnessRemoved - areaRemoved > L.DISAGREE_POINTS) {
      add("SMEAR", `Brightness says ${f(brightnessRemoved)}% removed but area says ${f(areaRemoved)}%. The dust that is left covers more paper than its amount explains: probable smearing. Trust brightness over area, and check the overlay.`);
    }
    if (areaRemoved - brightnessRemoved > L.DISAGREE_POINTS) {
      add("CLUMP", `Area says ${f(areaRemoved)}% removed but brightness says ${f(brightnessRemoved)}%. The dust that is left is piled into fewer pixels: probable clumping. Brightness can still under-count thick piles.`);
    }
  }
  if (a.areaPct > b.areaPct) {
    add("AREA_INCREASED", `More white area after (${f(a.areaPct, 2)}%) than before (${f(b.areaPct, 2)}%). Smearing, glare, or the photos are swapped.`);
  }
  if (brightnessRemoved < -5) {
    add("NEGATIVE_REMOVAL", "The AFTER photo holds more dust brightness than BEFORE. Check the photo order, glare and exposure.");
  }
  if (Math.max(b.nearWhitePct, a.nearWhitePct) > L.GLARE_PCT) {
    add("GLARE", `Near-white pixels: ${f(b.nearWhitePct, 2)}% before, ${f(a.nearWhitePct, 2)}% after (limit ${L.GLARE_PCT}%). Glare is counted as dust, and clipped pixels hide how thick the dust is. Fix the lighting or exposure and retake.`);
  }
  if (!Number.isNaN(b.paperLevel) && !Number.isNaN(a.paperLevel) && b.paperLevel > 0) {
    const change = 100 * (a.paperLevel / b.paperLevel - 1);
    if (Math.abs(change) > L.DRIFT_PCT) {
      const cause = hasRef
        ? "even after the gray-patch correction: a shadow, or a faint film below the threshold"
        : "exposure or lighting changed, a shadow fell on the paper, or a faint film sits below the threshold. Put a gray patch in the frame and mark it";
      add("EXPOSURE_DRIFT", `The paper level changed by ${signed(change)}% between photos (${f(b.paperLevel)} to ${f(a.paperLevel)}): ${cause}.`);
    }
  }
  if (!Number.isNaN(film) && film > L.HIDDEN_FILM_POINTS) {
    add("THIN_FILM", `Faint dust below the threshold in AFTER is worth about ${f(film, 0)} points of percent removed, so the reported number is probably too high. Check the threshold sensitivity table; a lower threshold can be tried with the command-line tool.`);
  }
  if (!Number.isNaN(sweepSpan) && sweepSpan > L.SWEEP_POINTS) {
    add("SWEEP_UNSTABLE", `Percent removed (brightness) moves ${f(sweepSpan)} points when the threshold changes by +/-20%. The result depends on the threshold choice; report the range, not one number.`);
  }
  if (!Number.isNaN(outside.pct) && outside.pct > L.SCATTER_PCT && outside.px > 50) {
    add("SCATTER_OUTSIDE_ROI", `White area outside the ROI grew by ${outside.px} px (${f(outside.pct, 0)}% of the BEFORE dust area). Dust pushed out of the ROI is being counted as removed.`);
  }
  return flags;
}

/**
 * Measure one before/after pair.
 * `before` and `after` are grayscale Float32Arrays (0 to 255), row by row.
 */
export function measurePair({ before, after, width, height, afterWidth = width, afterHeight = height, roi = null, ref = null, threshold = null, label = "", beforeFile = "", afterFile = "" }) {
  if (width !== afterWidth || height !== afterHeight) {
    throw new DustlabError(
      `BEFORE and AFTER photos are different sizes (${width}x${height} vs ${afterWidth}x${afterHeight}). They must come from the same camera position and settings; a different size usually means a crop, a zoom or a different camera mode.`
    );
  }
  roi = checkBox(roi, width, height, "ROI");
  ref = checkBox(ref, width, height, "ref");
  if (threshold !== null && !(threshold >= 0 && threshold < 255)) {
    throw new DustlabError(`threshold must be between 0 and 254, got ${threshold}.`);
  }
  const flags = [];
  if (!roi) {
    flags.push({ code: "WHOLE_PHOTO", message: "No test area is set, so the whole photo is measured. Tape, table edges, glare and the gray card all count as dust. Mark the test area." });
  }

  // Reference patch: an unchanging gray area. If it looks darker in AFTER, the
  // whole AFTER photo is darker, so AFTER is rescaled until the patch matches.
  let refScale = 1;
  if (ref) {
    const refBefore = mean(crop(before, width, ref));
    const refAfter = mean(crop(after, width, ref));
    if (refAfter < 1 || refBefore < 1) {
      throw new DustlabError("The gray-patch box is black in one photo; pick an unchanging mid-gray area.");
    }
    refScale = refBefore / refAfter;
    const scaled = new Float32Array(after.length);
    for (let i = 0; i < after.length; i++) scaled[i] = after[i] * refScale;
    after = scaled;
    if (Math.max(refBefore, refAfter) >= 245) {
      flags.push({ code: "REF_SATURATED", message: "The gray patch is nearly white (clipped), so the exposure correction is unreliable. Use a mid-gray patch." });
    }
    if (Math.abs(refScale - 1) * 100 > LIMITS.REF_SCALE_PCT) {
      flags.push({ code: "REF_SCALE_LARGE", message: `AFTER was rescaled by ${refScale.toFixed(3)} to match the gray patch. Exposure or lighting changed by more than ${LIMITS.REF_SCALE_PCT}% between photos; lock them.` });
    }
    if (boxesOverlap(ref, roi || [0, 0, width, height])) {
      flags.push({ code: "REF_INSIDE_ROI", message: "The gray patch overlaps the ROI, so the patch itself is being counted as dust. Draw the ROI so it excludes the patch." });
    }
  }

  const beforeRoi = crop(before, width, roi);
  const afterRoi = crop(after, width, roi);
  let source = "manual";
  if (threshold === null) ({ threshold, source } = otsuThreshold(beforeRoi));
  const b = regionStats(beforeRoi, threshold);
  const a = regionStats(afterRoi, threshold);
  const areaRemovedPct = percentRemoved(b.areaPct, a.areaPct);
  const brightnessRemovedPct = percentRemoved(b.amount, a.amount);

  const sweep = thresholdSweep(beforeRoi, afterRoi, threshold);
  const sweepAreaSpan = span(sweep, "areaRemovedPct");
  const sweepBrightnessSpan = span(sweep, "brightnessRemovedPct");
  const hiddenFilmPoints = b.amount > 0 ? (100 * (hiddenFilm(afterRoi, threshold) - hiddenFilm(beforeRoi, threshold))) / b.amount : NaN;
  const outside = outsideGrowth(before, after, width, height, roi, ref, threshold, b.dustPixels);

  flags.push(...judge(b, a, areaRemovedPct, brightnessRemovedPct, sweepBrightnessSpan, hiddenFilmPoints, outside, Boolean(ref)));

  return {
    label,
    beforeFile,
    afterFile,
    imageWidth: width,
    imageHeight: height,
    roi,
    ref,
    refScale,
    threshold,
    thresholdSource: source,
    before: b,
    after: a,
    areaRemovedPct,
    brightnessRemovedPct,
    sweep,
    sweepAreaSpan,
    sweepBrightnessSpan,
    hiddenFilmPoints,
    outsideRoiGrowthPct: outside.pct,
    version: VERSION,
    timestamp: new Date().toISOString(),
    flags,
  };
}

/** Flat record with the same column names as the Python tool's results.csv. */
export function toRow(r) {
  const box = (b) => (b ? b.join(" ") : "");
  return {
    label: r.label,
    before_file: r.beforeFile,
    after_file: r.afterFile,
    area_before_pct: r.before.areaPct,
    area_after_pct: r.after.areaPct,
    area_removed_pct: r.areaRemovedPct,
    amount_before: r.before.amount,
    amount_after: r.after.amount,
    brightness_removed_pct: r.brightnessRemovedPct,
    paper_before: r.before.paperLevel,
    paper_after: r.after.paperLevel,
    near_white_before_pct: r.before.nearWhitePct,
    near_white_after_pct: r.after.nearWhitePct,
    sweep_area_span: r.sweepAreaSpan,
    sweep_brightness_span: r.sweepBrightnessSpan,
    hidden_film_points: r.hiddenFilmPoints,
    outside_roi_growth_pct: r.outsideRoiGrowthPct,
    flags: r.flags.map((flag) => flag.code).join(";"),
    threshold: r.threshold,
    threshold_source: r.thresholdSource,
    roi: box(r.roi),
    ref: box(r.ref),
    ref_scale: r.refScale,
    image_size: `${r.imageWidth}x${r.imageHeight}`,
    version: `web ${r.version}`,
    timestamp: r.timestamp,
  };
}
