# Four-season benchmark

Each method uses the same 48 test cases. Success requires a returned fit and a median grid error of at most three pixels. Errors summarize returned fits only. Time includes matching and fitting, excluding model loading and file I/O. Timings are indicative and depend on hardware and concurrent jobs.

| Study | Method | Val /12 | Test /48 | Winter /24 | Rotated /24 | Fits | Median px | Median ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | [SIFT · gray](../results/seasons/sift-test.json) | 0 | 12 | 4 | 7 | 12 | 0.81 | 85.9 |
| E01 | [RootSIFT · gray](../results/seasons/gray-test.json) | 0 | 15 | 4 | 7 | 15 | 0.79 | 85.1 |
| E01 | [RootSIFT · CLAHE](../results/seasons/clahe-test.json) | 2 | 23 | 7 | 12 | 23 | 0.69 | 126.1 |
| E01 | [RootSIFT · gradients](../results/seasons/grad-test.json) | 0 | 9 | 0 | 4 | 9 | 0.66 | 105.4 |
| E01 | [RootSIFT · gray p2–98](../results/seasons/stretch-test.json) | 2 | 22 | 7 | 11 | 23 | 0.6 | 128.3 |
| E01 | [RootSIFT · B04 p2–98](../results/seasons/red-test.json) | 2 | 27 | 14 | 14 | 27 | 0.63 | 130.3 |
| E02 | [RootSIFT · logistic](../results/seasons/filter-test.json) | 2 | 26 | 9 | 14 | 26 | 0.75 | 329.5 |
| E03 | [SuperPoint + LightGlue](../results/seasons/lightglue-test.json) | 3 | 37 | 16 | 18 | 41 | 0.95 | 51.5 |
| E04 | [LoFTR · gray](../results/seasons/loftr-test.json) | 8 | 44 | 20 | 21 | 46 | 0.76 | 103.8 |
| E04 | [LoFTR · CLAHE](../results/seasons/loftr-clahe-test.json) | 5 | 38 | 15 | 17 | 43 | 0.61 | 106.3 |
| E04 | [LoFTR · B04 p2–98](../results/seasons/loftr-red-test.json) | 7 | 44 | 21 | 21 | 48 | 0.75 | 110.7 |
| E05 | [RoMa · RGB](../results/seasons/roma-rgb-test.json) | 5 | 40 | 16 | 18 | 42 | 0.74 | 260.4 |
| E05 | [RoMa · gray](../results/seasons/roma-gray-test.json) | 6 | 38 | 14 | 19 | 38 | 0.62 | 261.6 |
| E06 | [LoFTR · tuned projection](../results/seasons/adapted-test.json) | 0 | 5 | 1 | 1 | 5 | 0.55 | 93.8 |
| E06 | [LoFTR · low LR](../results/seasons/adapted-low-test.json) | 6 | 41 | 17 | 19 | 44 | 0.76 | 103.9 |
| E07 | [Siamese · paired](../results/seasons/plain-test.json) | 5 | 31 | 15 | 10 | 46 | 0.85 | 7.1 |
| E07 | [Siamese · augmented](../results/seasons/augmented-test.json) | 4 | 34 | 18 | 14 | 45 | 1.08 | 7.0 |
| E08 | [LoFTR · coarse to fine](../results/seasons/refined-test.json) | 8 | 46 | 22 | 22 | 46 | 0.7 | 524.4 |
