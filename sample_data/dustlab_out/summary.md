## Percent of dust removed, per method

Mean ± sample standard deviation across trials.

| Method | Trials | Dust removed, brightness measure (%) | Dust removed, area measure (%) | Dust removed, calibrated mass (%) | Trials with flags |
|---|---|---|---|---|---|
| baseline | 3 | 3.3 ± 1.6 (n=3) | 3.3 ± 1.5 (n=3) | 3.3 ± 1.6 (n=3) | 0 |
| putty | 3 | 81.0 ± 18.2 (n=3) | 27.7 ± 110.6 (n=3) | 81.0 ± 18.3 (n=3) | 1 |
| roller | 3 | 77.0 ± 4.6 (n=3) | 80.3 ± 2.1 (n=3) | 77.0 ± 4.6 (n=3) | 1 |

## Measurement Matrix rows

Objective: clearance efficiency of at least 95% per use. Each number is a claim; the evidence is the photo test (dustlab, synthetic-validated; see METHODS_AND_LIMITATIONS.md).

| Criterion | Metric | Unit | baseline | putty | roller |
|---|---|---|---|---|---|
| Dust removed, brightness measure | (B_before - B_after) / B_before, mean ± SD | % | 3.3 ± 1.6 (n=3) | 81.0 ± 18.2 (n=3) | 77.0 ± 4.6 (n=3) |
| Dust removed, area measure | (A_before - A_after) / A_before, mean ± SD | % | 3.3 ± 1.5 (n=3) | 27.7 ± 110.6 (n=3) | 80.3 ± 2.1 (n=3) |
| Dust removed, calibrated mass | (m_before - m_after) / m_before, mean ± SD | % | 3.3 ± 1.6 (n=3) | 81.0 ± 18.3 (n=3) | 77.0 ± 4.6 (n=3) |

## Every trial

| Method | Trial | Brightness (%) | Area (%) | Mass (%) | Flags | Status |
|---|---|---|---|---|---|---|
| baseline | 1 | 2.9 | 3.0 | 2.9 | - | ok |
| baseline | 2 | 5.1 | 5.0 | 5.1 | - | ok |
| baseline | 3 | 2.1 | 2.0 | 2.1 | - | ok |
| putty | 1 | 90.0 | 90.0 | 90.0 | - | ok |
| putty | 2 | 60.0 | -100.0 | 60.0 | SMEAR;AREA_INCREASED | ok |
| putty | 3 | 93.0 | 93.0 | 93.0 | - | ok |
| roller | 1 | 78.0 | 78.0 | 78.0 | - | ok |
| roller | 2 | 72.0 | 82.0 | 71.9 | CLUMP | ok |
| roller | 3 | 81.1 | 81.0 | 81.0 | - | ok |

Notes:
- Flagged trials are included in the means. Look at their diagnostics images before using the numbers.
- With n = 3 the standard deviation is itself very uncertain; do not read small differences between methods as real.
