**English** · [Українська](README.uk.md)

# Cross-season Sentinel-2 satellite image matching with LoFTR

Find the same shoreline, road junction or field boundary on two dates. This Python project uses pretrained LoFTR Outdoor to return pairs of pixel coordinates, including when the shared terrain falls on opposite edges of the images.

[Explore 96 seasonal pairs](https://latkonazar.github.io/sentinel-2-image-matching/) · [Watch the 26-second demo](https://latkonazar.github.io/sentinel-2-image-matching/#film) · [Method and evaluation](docs/matching.md)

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

[LoFTR](https://arxiv.org/abs/2104.00680) compares grayscale previews, uses attention to exchange context between images and refines corresponding positions. The pipeline filters low-confidence matches and rejects inconsistent displacements. The outdoor checkpoint was trained on MegaDepth. We also fine-tuned its last two coarse transformer blocks on Sentinel-2. The video and default CLI use Outdoor.

For shifted views, `--tiled` searches the full scene and, if needed, opposite edges and corners. It matches smaller windows inside the estimated intersection and returns the points in the two original coordinate systems. Use equal-sized, north-up images at the same ground resolution. Large rotations, weak texture and snow can prevent reliable matches.

## Evaluation across 12 countries

| Model | Successful pairs | False accepts | Points within 3 px | Mean point error, px |
|---|---:|---:|---:|---:|
| Outdoor | 132/144 | 3/144 | 99.55% | 0.567 |
| Adaptive | 132/144 | 4/144 | 99.74% | 0.515 |

**Outdoor remains the default.** Adaptive uses Seasonal + light and retries rejected pairs at 0.05 after a first pass at 0.50. On the new sites it did not improve coverage without additional false accepts. [Individual results](results/holdout.csv) · [Protocol](docs/matching.md#international-evaluation)

The viewer includes 72 international pairs and 24 Ukrainian pairs. The training comparison below uses only the Ukrainian tile.

## Pretrained LoFTR adapters

[Download Seasonal or Seasonal + light](https://huggingface.co/LatkoNazar/sentinel-2-loftr-adapters). After installing the project dependencies, run

```bash
python -m pip install huggingface_hub
hf download LatkoNazar/sentinel-2-loftr-adapters --local-dir output/hf-adapters
python inference.py samples/test-20160830.png samples/test-20161026.png --adapter output/hf-adapters/seasonal.pt
```

## Fine-tuning LoFTR

**Seasonal** adapts Outdoor on 400 pairs of crops from different dates. **Seasonal + light** uses the same crops with independent gamma, gain and brightness changes. Switch models in the [viewer](https://latkonazar.github.io/sentinel-2-image-matching/) to compare the same scene.

| Model | Successful pairs | Points within 3 px | Mean point error, px | False accepts |
|---|---:|---:|---:|---:|
| Outdoor | 64/78 | 97.55% | 1.117 | 0/18 |
| Seasonal | 56/78 | 99.05% | 0.990 | 0/18 |
| Seasonal + light | 56/78 | 99.07% | 0.987 | 0/18 |

Success requires the median displacement to be within 3 px of the known offset. Rejections count as failures on overlapping pairs. Point errors cover returned matches only. The reference is the crop grid on one tile without manual landmark labels.

### Reproduce the comparison

```bash
python prepare.py
python train.py
python compare.py
python holdout.py
python inference.py samples/test-20160830.png samples/test-20161026.png --adaptive
```

[Methods and limitations](docs/matching.md#fine-tuning) · [All results](results/comparison.csv) · [Training log](results/training.csv) · [Dataset notebook](notebooks/dataset.ipynb) · [Inference notebook](notebooks/demo.ipynb)

Contains modified Copernicus Sentinel data (2016, 2019) from [Deforestation in Ukraine](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine) and [Sentinel-2 L2A scenes](holdout.csv) from 2022–23.
