// Runs the web page's measurement code on raw grayscale bytes written by
// tests/test_js_parity.py and prints the result as JSON.
import { readFileSync } from "node:fs";
import { DustlabError, measurePair, toRow } from "../docs/dustlab-core.js";

const params = JSON.parse(readFileSync(process.argv[2], "utf8"));
const load = (path) => Float32Array.from(readFileSync(path));
const clean = (value) => (typeof value === "number" && Number.isNaN(value) ? null : value);

try {
  const result = measurePair({
    before: load(params.before),
    after: load(params.after),
    width: params.width,
    height: params.height,
    afterWidth: params.after_width ?? params.width,
    afterHeight: params.after_height ?? params.height,
    roi: params.roi,
    ref: params.ref,
    threshold: params.threshold,
  });
  const row = Object.fromEntries(Object.entries(toRow(result)).map(([k, v]) => [k, clean(v)]));
  row.sweep = result.sweep.map((s) => [clean(s.areaRemovedPct), clean(s.brightnessRemovedPct)]);
  console.log(JSON.stringify(row));
} catch (error) {
  if (!(error instanceof DustlabError)) throw error;
  console.log(JSON.stringify({ error: error.message }));
}
