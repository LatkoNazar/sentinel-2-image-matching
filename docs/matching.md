# From two Sentinel-2 windows to matched pixels

[Project](../README.md) · [Viewer](https://latkonazar.github.io/sentinel-2-image-matching/) · [Implementation](../inference.py)

## Inputs and outputs

Use two equally sized, north-up RGB crops with similar ground resolution. The matcher reads pixel arrays only. Map coordinates and dates are used to prepare and evaluate the samples. It assumes that one translation describes most of the shared area.

Each output row contains `[x1, y1, x2, y2, confidence]`. The first pair indexes image A, the second indexes B. Coordinates use native pixels from the top left, with x increasing rightward and y downward. A match from (900, 400) to (132, 400) has displacement (−768, 0). To place B on A's canvas, move B 768 px right. The CLI stores the componentwise median in `shift_b_minus_a_px` and reports an empty list and a null shift on rejection.

## What the network does

The [LoFTR authors](https://arxiv.org/abs/2104.00680) trained the outdoor checkpoint on MegaDepth with supervision derived from camera geometry and depth maps. This project uses the [Kornia implementation](https://github.com/kornia/kornia/tree/main/kornia/feature/loftr) with frozen weights. No Sentinel-2 fine-tuning was performed.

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

## What the numbers measure

The [manifest](../manifest.json) identifies tile T36UYA, EPSG:32636 at 10 m per pixel. The true-colour dates are 7 April 2019, 30 August 2016, 26 October 2016 and 5 December 2016. The split includes differences in year and weather as well as season.

For a returned pair, let **d** be its displacement (B minus A). The reference **g** is the difference between the crop origins (A minus B) on the shared map grid. The point error is the Euclidean length of **d − g**. The shift error uses the median displacement in place of **d**.

| Evaluation | Returned points within 3 px | Overlapping pairs with output | Median shift within 3 px | Unrelated pairs accepted |
|---|---:|---:|---:|---:|
| [Same grid](../results/pairs.csv) | 8,720 / 8,893 | 22 / 24 | — | — |
| [Shift development](../results/shifts.csv) | 25,262 / 25,809 | 38 / 48 | 38 / 48 | 0 / 12 |
| [Additional window](../results/shifts-extra.csv) | 1,507 / 1,678 | 4 / 6 | 4 / 6 | 0 / 6 |

Point agreement pools all retained pairs, so high-texture images carry more weight. Shift success gives each overlapping image pair one vote and counts rejections as failures. A 3 px threshold corresponds to 30 m on this grid. Locations come from the map grid without independently surveyed landmarks. Neither score guarantees absolute geolocation accuracy.

The same-grid check uses six date combinations at each of four 512 px locations. Two spring–winter pairs returned no matches. The shifted check uses 1024 px crops from two 2048 px windows, with horizontal (±768 px), vertical (±640 px) and diagonal (±533, −377 px) displacements. All non-overlapping controls are adjacent crops. An eight-point false match on a development control motivated raising the final minimum from six to twelve. That makes the 0/12 result a development measurement.

The additional window uses (±733, −117 px) shifts and six adjacent controls. Its spring–summer and spring–winter pairs returned no matches. These small studies reuse scenes within one tile. The next validation should sample different tiles and use independent landmark labels.

## Rebuilding the examples

Run from the repository root after installing the dependencies in the README. The included crops suffice for the notebooks, viewer and movie. Shift evaluation requires the original TCI rasters.

```bash
python prepare.py
python evaluate.py
python evaluate_shifts.py
python evaluate_shifts.py --extra
python export_shift.py
python mosaic.py
python demo.py
python -m pytest -q
```

[Data preparation](../notebooks/dataset.ipynb) checks the projection and grid in the source rasters. [Inference demo](../notebooks/demo.ipynb) shows how to inspect one feature at native resolution. The movie renderer requires FFmpeg with libx264 and DejaVu fonts. The [viewer](../web/index.html) replays saved predictions locally.
