# Cross-season image registration

[Scores by method](benchmark.md) · [Per-case records](../results/seasons/) · [Acquisition manifest](../studies/manifest.json) · [Return to README](../README.md)

## What is being compared?

A local descriptor can use grayscale, but the optimal representation depends on what it learned to recognize. A change in season alters shadows, vegetation, water, snow and sometimes the visible ground itself. Colour conversion discards some of that variation. Once a true-colour composite clips highlights, averaging its channels cannot recover the underlying detail.

The paired RoMa comparison isolates colour by repeating the grayscale channel three times with the same frozen model. The B04 experiment changes both the source and the radiometric mapping. Its cleanest classical comparator is the percentile-stretched grayscale variant. The CNN experiment separately changes how training examples are sampled and augmented.

## Study protocol

Source data are modified Copernicus Sentinel-2 Level-1C products from [Deforestation in Ukraine](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine). Dates are 7 April 2019, 30 August 2016, 26 October 2016 and 5 December 2016. The B04 filenames use the same product and granule identifiers as TCI. Both inputs share a 10 m grid in EPSG:32636. There is no interpolation during crop extraction.

- Nine non-overlapping 512 × 512 windows yield 36 RGB composites and 36 matching red-band crops. Four northern regions train the CNNs, one is reserved for validation and four are scored separately. E02 reuses the original fitted filter from a different northern window. It does not intersect any held-out window.
- [TCI audit](../results/quality-TCI.json) and [B04 audit](../results/quality-B04.json) include checksums, missing coverage and percentiles. A TCI value of 255 is counted per channel. This is a clipping indicator, not a cloud mask. No winter case is discarded from evaluation.
- Six unordered date pairs per region, each with identity or a 7° rotation about (256,256), 1.03× scale and (+19, −12) shift of the target. The original target raster is warped before preprocessing. There are 12 validation cases and 48 test cases, including 24 with December. These are correlated repeated observations, not independent geographic samples.
- Fit a reference-to-target similarity with RANSAC. A prediction passes if it returns at least six consistent matches and its median discrepancy from the expected transformation on a 3 × 3 grid is ≤3 px. No fit counts as a miss. Median error alone can favor methods that refuse difficult cases. The same-grid assumption is a proxy, not surveyed truth. A fixed identity transform would trivially solve the 24 unchanged cases, so inspect the rotated column too.
- A single tile and one observation per season confound year, cloud cover, weather and season. We inspected results during development, including the second learning rate and the B04 LoFTR variant. Treat these as exploratory comparisons, not an independent final validation. For the next split, reserve entire new tiles, years and manually checked landmarks before tuning.

## What each run does

| Study | Control and intervention |
|---|---|
| E01 | SIFT or RootSIFT on grayscale with a 0.75 ratio filter. Also test CLAHE, Sobel magnitude, and separate per-window 2nd–98th percentile stretches on TCI luminance and B04. |
| E02 | Original logistic filter with CLAHE, RootSIFT and two alignment passes. The smaller 512 px evaluation window uses just one native block. |
| E03 | Frozen [SuperPoint and LightGlue](https://github.com/cvg/LightGlue) with up to 1,024 points. |
| E04 | Frozen [outdoor LoFTR](https://github.com/zju3dv/LoFTR), 384 px input. Test gray, gray plus CLAHE and stretched B04. |
| E05 | Frozen [RoMa](https://github.com/Parskatt/RoMa) at 392 px, one direction, no upsampling. Keep every eighth point per axis with confidence above 0.05. Compare RGB and gray. |
| E06 | Update only the final coarse LoFTR backbone projection using spatial InfoNCE for 100 steps. The rest stays in evaluation mode. AdamW learning rates are 0.0002 and 0.00001. The objective ignores downstream transformer matching and neither run surpassed frozen LoFTR. |
| E07 | A shared CNN learns 64-dimensional features from scratch for 400 steps. Mutual nearest neighbors on an 8 px grid supply up to 300 pairs. Compare aligned windows alone against synchronized quarter turns and flips with independent gamma and noise. |
| E08 | Estimate a global similarity using frozen LoFTR. Warp the second image to the first grid, run LoFTR on four overlapping 288 px crops and restore native coordinates. Keep one point per 4 px cell before refitting. Fall back to the coarse fit if refinement fails. |

The contrastive runs use four pairs of aligned 128 px windows per update. At each interior feature location, the positive is the corresponding position in the other season. Other positions within that pair are negatives. Symmetric cross-entropy uses temperature 0.07. We reject windows with zeros or low standard deviation during training. The augmented and plain CNNs share sampling seed 42 and use a separate random stream for augmentation. Repeated textures and residual misregistration can create false negatives. Only one training seed was evaluated.

## Reproduce

Use Python 3.12. CPU-only comparisons need the ordinary requirements. The full sweep was run on an RTX 3050 Laptop with PyTorch 2.6.0 and CUDA 12.4. Neural weights are downloaded on first use. RoMa plus DINOv2 alone require about 1.66 GB. Timings include per-case preprocessing and fitting, exclude model initialization, and were collected under varying background load. Do not use them as isolated hardware benchmarks.

```bash
python -m pip install -r requirements.txt
python -m studies.benchmark
python -m studies.summary
python -m pytest -q
python -m http.server 8050 --directory web --bind 127.0.0.1
```

Open /seasons.html on that server. The summary reads existing runs, including bundled neural records. To rebuild the source chips optionally run `python -m studies.dataset` with network access. To run the neural studies, install the GPU packages in a fresh environment. Install the two research repositories without their full dependency sets to avoid conflicting OpenCV packages.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-research.txt
python -m pip install --no-deps romatch==0.1.2 git+https://github.com/cvg/LightGlue.git@5a650c444718caffc2669dc0094cde908f42dd73
bash reproduce.sh
python -m studies.predict seasonal/test1-summer-TCI.png seasonal/test1-winter-TCI.png
```

The E08 command takes two 512 px colour crops. Use the original CLI for full scenes. The static viewer presents results computed offline. Open the command modules in [studies](../studies/) to change settings. The sweep overwrites local checkpoints, JSON and preview assets. Consult upstream model and dataset terms before reuse.
