"""Regenerate the synthetic example pairs used by the web page (docs/samples).

Run from the repository root:  python tools/make_web_samples.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dustlab.synth import SynthParams, make_pair, save_image  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "samples"
BASE = SynthParams(width=640, height=480)

EXAMPLES = [
    ("plain", "Plain removal", dict(remove=0.797),
     "Dust lifted cleanly in patches. Area and brightness should agree."),
    ("smear", "Smeared", dict(remove=0.5, smear=2.0),
     "Half the dust is left, spread thin over twice the area. Area alone says the dust doubled; brightness follows the amount."),
    ("clump", "Clumped", dict(remove=0.3, clump=2.0, brightness=110.0),
     "The dust that is left is piled into half the area. Area alone overstates the cleaning."),
    ("darker", "Darker AFTER photo", dict(remove=0.797, drift=0.9),
     "Same pair as Plain removal, but the AFTER photo is 10% darker. Then press Mark gray patch and drag a box inside the gray square (top left) to correct it."),
    ("glare", "Glare", dict(remove=0.797, glare=2),
     "Two glare patches in both photos are counted as dust, so the answer is badly wrong. The page should warn you rather than look confident."),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for seed, (name, title, knobs, description) in enumerate(EXAMPLES, start=40):
        pair = make_pair(SynthParams(**{**asdict(BASE), **knobs, "seed": seed}))
        save_image(pair.before, OUT / f"{name}_before.png")
        save_image(pair.after, OUT / f"{name}_after.png")
        index.append({
            "name": name,
            "title": title,
            "description": description,
            "before": f"{name}_before.png",
            "after": f"{name}_after.png",
            "roi": pair.truth["roi"],
            "ref": pair.truth["ref"],
            "true_removed_pct": round(pair.truth["true_removed_pct"], 2),
        })
    (OUT / "samples.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Wrote {len(index)} example pairs to {OUT}")


if __name__ == "__main__":
    main()
