**English** · [Українська](README.uk.md)

# Cross-season Sentinel-2 matching

Find the same shoreline, road junction or field boundary on two dates. This Python project uses pretrained LoFTR Outdoor to return pairs of pixel coordinates, including when the shared terrain falls on opposite edges of the images.

[Explore 24 seasonal pairs](https://latkonazar.github.io/sentinel-2-image-matching/) · [Watch the 26-second demo](https://latkonazar.github.io/sentinel-2-image-matching/#film) · [Method and evaluation](docs/matching.md)

[Download MP4](https://raw.githubusercontent.com/LatkoNazar/sentinel-2-image-matching/main/results/seasons.mp4) · 26 seconds · 1600 × 960 · 30 FPS · silent

https://github.com/user-attachments/assets/7084f523-fa20-47ca-a64d-e827457cef0e

Two crops share **25% of the terrain**. LoFTR finds 2,236 matches and estimates a horizontal shift of −767.82 px against a known −768 px. At 7 seconds, four August and October crops join into a **2×2 mosaic**. Their order is given. [Matches along the four seams](results/mosaic.json) determine the spacing.

## Try it locally

Use Python 3.12. The first run downloads and verifies the [outdoor weights](https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt). All sample images are included.

```bash
python -m pip install -r requirements.txt
python inference.py samples/test-20160830.png samples/test-20161026.png
python inference.py samples/shift-summer.png samples/shift-autumn.png --tiled --output output/shift
```

Open `matches.jpg` and `matches.json` in each output directory. Each match contains `[x1, y1, x2, y2, confidence]` in original pixels. The field `shift_b_minus_a_px` gives the median displacement from A to B, or null if the pair was rejected.

## How it works

[LoFTR](https://arxiv.org/abs/2104.00680) compares grayscale previews, uses attention to exchange context between images and refines corresponding positions. The pipeline filters low-confidence matches and rejects inconsistent displacements. The outdoor checkpoint was trained on MegaDepth. This project uses it without fine-tuning.

For shifted views, `--tiled` searches the full scene and, if needed, opposite edges and corners. It matches smaller windows inside the estimated intersection and returns the points in the two original coordinate systems. Use equal-sized, north-up images at the same ground resolution. Large rotations, weak texture and snow can prevent reliable matches.

## Results

| Test | Returned points within 3 px | Overlapping pairs with matches |
|---|---:|---:|
| [Same map grid](results/pairs.csv) | 8,720 / 8,893 (98.05%) | 22 / 24 |
| [Shifted crops](results/shifts.csv) | 25,262 / 25,809 (97.88%) | 38 / 48 |
| [Additional location](results/shifts-extra.csv) | 1,507 / 1,678 (89.81%) | 4 / 6 |

On the shifted development set, **38 of 48 pairs (79.17%)** had a median displacement within 3 px of the known crop offset. Ten pairs returned no matches. Point agreement counts only returned points. The reference comes from the shared map grid, without manual landmark labels. All sites come from a single Sentinel-2 tile. [Threshold selection, negative controls and limitations](docs/matching.md#what-the-numbers-measure)

[Dataset notebook](notebooks/dataset.ipynb) · [Inference notebook](notebooks/demo.ipynb) · [Reproduce the results](docs/matching.md#rebuilding-the-examples)

Contains modified Copernicus Sentinel data (2016, 2019) from [Deforestation in Ukraine](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine).
