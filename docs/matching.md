# From two Sentinel-2 windows to matched pixels

[Project](../README.md) · [Viewer](https://latkonazar.github.io/sentinel-2-image-matching/) · [Implementation](../inference.py)

## Inputs and outputs

Use two equally sized, north-up RGB crops with similar ground resolution. The matcher reads pixel arrays only. Map coordinates and dates are used to prepare and evaluate the samples. It assumes that one translation describes most of the shared area.

Each output row contains `[x1, y1, x2, y2, confidence]`. The first pair indexes image A, the second indexes B. Coordinates use native pixels from the top left, with x increasing rightward and y downward. A match from (900, 400) to (132, 400) has displacement (−768, 0). To place B on A's canvas, move B 768 px right. The CLI stores the componentwise median in `shift_b_minus_a_px` and reports an empty list and a null shift on rejection.

## What the network does

The [LoFTR authors](https://arxiv.org/abs/2104.00680) trained the outdoor checkpoint on MegaDepth with supervision derived from camera geometry and depth maps. This project uses the [Kornia implementation](https://github.com/kornia/kornia/tree/main/kornia/feature/loftr) for both inference and fine-tuning. The default CLI and video use Outdoor. The viewer also offers both fine-tuned variants.

1. Convert each input to grayscale, resize to 384 × 384 and scale intensities to [0, 1].
2. A shared convolutional network produces coarse and fine features. Self-attention relates positions within a scene. Cross-attention exchanges information between scenes.
3. Dual softmax and mutual selection give rough correspondences. Local matching refines the second position. Convert coordinates back to the source pixels.
4. Keep confidence scores ≥ 0.5. Require the displacement to lie within 6 px of the componentwise median. At least six pairs and 25% of the candidates must agree. Scores are model outputs with no probability calibration.

The keypoint inspector draws up to 22 spatially separated matches to keep the lines readable. The circular viewer selects landmarks in the lens from up to 128 saved pairs per scene. The video shows up to 14 per adjacent pair. All retained matches are available in the CLI JSON.

## Different parts of the frame

With `--tiled`, first search both full views using the same network. The preview tolerance grows with the longer side, up to three preview pixels for large inputs. If that fails, compare opposite halves and corners, then outer thirds. Within the first successful group, choose the proposal with the most consistent matches.

Round the estimated translation to locate two corresponding rectangles. Split the shared area into windows of up to 512 × 512 px. Match each pair, add its two separate origins and check displacement consistency across the full set. A failed overview triggers a final search in same-index tiles. The tiled mode requires at least 12 final matches. Both scenes must fit in host memory.

## Four-tile demonstration

The film opens with two crops sharing 25% of their area. At 7 seconds, four 1152 × 672 px crops from August and October 2016 form a mosaic. We supply the 2×2 order and match each horizontal and vertical neighbour pair separately. For each axis we average the two relevant median displacements, reverse the sign to place the images and round to whole pixels. The [saved measurements](../results/mosaic.json) give steps of 720 and 432 px, reproducing the original crop spacing. This is a visualization of a known grid layout. It does not infer tile order.

Run `python mosaic.py` to recompute the measurements from the four included PNGs or `python mosaic.py --extract` to first recreate them from the raw rasters. Run `python demo.py` alone to render the saved measurements.

## Fine-tuning

[Training code](../train.py) · [Window coordinates](../manifest.json) · [Loss history](../results/training.csv)

We used four true-colour scenes of T36UYA (EPSG 32636, 10 m per pixel) acquired on 30 August, 26 October and 5 December 2016 and 7 April 2019. We held out locations, while reusing the same acquisition dates. Training uses a 4,096 × 2,560 px rectangle starting at (6300, 512). Validation uses a separate 1,536 × 1,536 px rectangle at (9000, 3400). Neither rectangle intersects the evaluation windows. All coordinates are in source pixels.

Each step samples two different dates and two 256 × 256 px crops. Their origins differ by up to 96 px per axis in steps of eight. We skip either crop if its grayscale standard deviation is at most six or it contains a zero pixel. The grid supplies weak labels. An eight-pixel shift corresponds to one cell on LoFTR’s 32 × 32 coarse feature map. For each shared cell, its target index in the second crop is its original index shifted by the first crop origin minus the second, divided by eight. The loss averages cross-entropy in both directions over shared cells, with all cells in the other image as candidates. Physical changes and registration errors can make these targets noisy.

Both runs start from Outdoor. We update only the last self-attention and cross-attention blocks of the coarse transformer (1,312,768 parameters). The backbone, earlier blocks, batch statistics and fine refinement remain frozen. Each run uses AdamW at 0.00001, gradient norm clipping at 1, one pair per step and the same 400 sampled pairs (seed 42). **Seasonal + light** independently varies gamma (0.7–1.4), gain (0.8–1.2) and brightness (±0.06) on each normalized input, then clips to [0, 1]. A separate RNG (137) preserves the crop sequence.

Every 100 steps we evaluate 32 fixed unaugmented pairs (seed 123). The lowest validation loss occurred at step 400 for both runs. Loss went from 6.030 to 4.004 for Seasonal and 4.011 with light augmentation. These scores measure coarse classification. The final matching task also depends on confidence filtering, local refinement and rejection.

## What the numbers measure

For a match let **d** be its displacement B − A. The reference **g** is the first crop origin minus the second on the map grid. Point error is the Euclidean length of **d − g**. The mean pools all returned points on overlapping pairs, so high-count examples carry more weight. A pair succeeds when the componentwise median displacement is within 3 px of **g**. A rejection counts as a failure on a positive pair. On disjoint controls any output is a false acceptance.

[All 288 evaluations](../results/comparison.csv) use the same inference thresholds. The grid suite uses direct matching for six date combinations at each of four 512 px locations. For the shifted suites we use tiled matching on 1024 px crops. The development windows use horizontal (±768 px), vertical (±640 px) and diagonal (±533, −377 px) shifts. An additional window uses (±733, −117 px). Controls are adjacent crops. An eight-match false acceptance in earlier development motivated the 12-match cutoff. The development set was therefore used for tuning.

| Model | Grid success | Shift success | Additional window | Points returned | False accepts |
|---|---:|---:|---:|---:|---:|
| Outdoor | 22/24 | 38/48 | 4/6 | 36380 | 0/18 |
| Seasonal | 20/24 | 35/48 | 1/6 | 25793 | 0/18 |
| Seasonal + light | 20/24 | 35/48 | 1/6 | 24603 | 0/18 |

To reduce the effect of rejections, we compared the 56 overlapping pairs on which all models returned points. Giving each image pair equal weight, mean point error was 1.199 px for Outdoor, 1.050 px for Seasonal and 1.042 px for Seasonal + light. Each model still selects its own landmarks. At the unchanged 0.5 confidence threshold, both adaptations returned fewer matches and covered fewer pairs. We kept Outdoor as the default for coverage. Confidence recalibration was outside this comparison.

A 3 px tolerance corresponds to 30 m on the grid. The reference is based on crop geometry without surveyed landmarks. Some evaluation windows share terrain. This one-seed comparison on one tile cannot establish generalization to new tiles or sensors.

## International evaluation

[48 source windows and checksums](../holdout.csv) · [576 model evaluations](../results/holdout.csv) · [Evaluation script](../holdout.py)

We chose the 0.05 retry cutoff from seven thresholds on a validation window in Ukraine. On the earlier Ukrainian benchmark we then explored retrying only after rejection. This recovered 72 of 78 overlaps with zero false accepts on 18 controls. Those results informed the design. We froze the rule before evaluating new locations.

Adaptive uses the Seasonal + light checkpoint. LoFTR's internal candidate floor is lowered to 0.04999 so the second pass has access to weaker matches. We first require confidence ≥ 0.50. Only an empty final result triggers a retry at ≥ 0.05. The retry reuses identical image windows and retains the same displacement and support checks. The scores are confidence cutoffs, not calibrated probabilities.

We read 512 × 512 true-colour windows from Sentinel-2 L2A scenes in 12 countries. Each window is displaced by 1,024 columns from a previously sampled site in the same scene. The 2022–23 scenes are outside LoFTR adaptation and threshold selection. The six possible date pairs per site share images and are correlated. No site was removed for cloud, snow or open water.

- **72 aligned pairs** use direct matching on the full windows.
- **72 shifted pairs** use tiled matching on 320 px crops with offsets of ±192 px on one axis or (144, −96) and its reverse.
- **72 adjacent controls** use disjoint 256 px halves of the upper strip. We run 24 through tiled search and 48 through direct matching.
- **72 distant controls** use direct matching between a site and the next country in alphabetical site order, wrapping at the end.

| Model | Successful pairs | False accepts | Points within 3 px | Mean point error, px |
|---|---:|---:|---:|---:|
| Outdoor | 132/144 | 3/144 | 99.55% | 0.567 |
| Adaptive | 132/144 | 4/144 | 99.74% | 0.515 |

The deployment criterion was more successful pairs at no increase in false accepts. Adaptive did not meet both conditions. Both models rejected all 12 positive pairs at the Sydney window, which is mostly open water. Every false acceptance came from adjacent crops. Both models rejected all 72 distant pairs. The lower mean error applies only to points returned on overlapping pairs. False accepts count separately. The interactive circles use saved grid matches and compressed previews. All measurements use uncompressed decoded pixels. The video remains an Outdoor example.

## Rebuilding the examples

Run from the repository root after installing the dependencies in the README. The [dataset notebook](../notebooks/dataset.ipynb) shows the test windows. The [inference notebook](../notebooks/demo.ipynb) uses the included examples. Training and shifted evaluation need the four original rasters.

```bash
python prepare.py
python train.py
python compare.py
python holdout.py
python export_viewer.py
python -m pytest -q
```

Training writes the two updated blocks to `output/adaptation/seasonal.pt` and `output/adaptation/augmented.pt`. The CLI applies them over the verified Outdoor weights. Run `python inference.py samples/test-20160830.png samples/test-20161026.png --adaptive` after training to use the retry rule. The international evaluation and [viewer](../web/index.html) export require network access on the first run to cache the 48 windows. The optional movie renderer requires FFmpeg with libx264 and DejaVu fonts.
