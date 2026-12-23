**English · [Українська](README.uk.md)**

# Cross-season Sentinel-2 image matching

Can you find the same road junction in two satellite images taken months apart? This Python pipeline pairs local features and estimates a transform from the first image to the second. The [interactive viewer](https://latkonazar.github.io/sentinel-2-image-matching/) replays the alignment. Choose **Run test** to watch the images converge or **Keypoints** to inspect individual matches.

[Inspect six pairs](https://latkonazar.github.io/sentinel-2-image-matching/) · [Keypoint notebook](notebooks/demo.ipynb) · [Methods and limitations (PDF)](docs/report.pdf) · [Filter weights](models/filter.json)

[![August and October 2016. Orange circles mark corresponding features. Blue lines connect up to 24 matches.](results/matches.jpg)](https://latkonazar.github.io/sentinel-2-image-matching/)

*30 August → 26 October 2016, central window. The fit retained 254 inliers. [Inspect the matrix and all coordinates](results/matches.json). Contains modified Copernicus Sentinel data (2016, 2019).*

## Four seasons · 18 configurations

[Study design and reproduction](docs/seasons.md) · [All scores](docs/benchmark.md) · [Interactive comparison](https://latkonazar.github.io/sentinel-2-image-matching/seasons.html) · [Seasonal images](seasonal/)

Which features survive winter? We tested four areas on the same grid across spring, summer, autumn and winter. Each of 24 date pairs was evaluated before and after a controlled transform. The table counts fits within **three pixels** on a nine-point probe grid. Missing fits count as failures.

| Method | All / 48 | Winter / 24 | Rotated / 24 |
|---|---:|---:|---:|
| RootSIFT · grayscale | 15 | 4 | 7 |
| RootSIFT · stretched red band | 27 | 14 | 14 |
| Siamese CNN · augmented | 34 | 18 | 14 |
| SuperPoint + LightGlue | 37 | 16 | 18 |
| RoMa · RGB | 40 | 16 | 18 |
| LoFTR · grayscale | 44 | 20 | 21 |
| **LoFTR · coarse to fine** | **46** | **22** | **22** |

**Grayscale is a useful control.** RoMa kept two more cases with RGB than with replicated grayscale. CLAHE improved classical RootSIFT but reduced LoFTR coverage. On the paired CNN, augmentation raised success from 31 to 34 cases in a single run. Fine-tuning the LoFTR projection degraded coverage at both learning rates.

The two missed E08 cases were transformed spring–winter pairs. This is a small, exploratory study on one tile with one acquisition per season. The grid proxy cannot establish absolute geolocation accuracy. Serve the interactive comparison with `python -m http.server 8050 --directory web --bind 127.0.0.1` and open /seasons.html.

## Original three-date CPU study

### Run on CPU

Use Python 3.12. The repository includes all nine native 1024 × 1024 crops and a fitted logistic filter. No Kaggle account or GPU is needed for this example.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python inference.py samples/test-20160830.png samples/test-20161026.png
python -m pytest -q
streamlit run app.py
```

The CLI writes **output/matches.jpg** and **output/matches.json**. Each row is [x₁, y₁, x₂, y₂] in original pixels, with the origin in the top left. The 2 × 3 matrix maps reference to target. Add `--baseline` for a 0.75 nearest-neighbor ratio filter. Fewer than six consistent points produce an explicit failure. The browser gallery displays precomputed matches. Use Python for new images.

### How the matcher works

1. Enhance local contrast and extract RootSIFT features on previews up to 1024 pixels across. Each candidate has four inputs — distance ratio, descriptor distance, absolute log scale change and mutual nearest-neighbor status.
2. Fit a coarse similarity transform with RANSAC. Project each 512-pixel reference block into the second scene and extend the search window by 64 pixels on each side.
3. Match again at native resolution. Restore full-scene coordinates and fit a global similarity with a three-pixel threshold. This model handles translation, uniform scale and rotation. It assumes limited local distortion.

### What changed across seasons?

Two held-out regions × three date pairs × two geometries give **12 cases**. One geometry preserves the raster grid. The other rotates the target by 7°, scales by 1.03 and shifts it (+38, −23) pixels. The evaluator compares estimated and expected transforms at nine interior points.

| Filter | Fits returned | Median of case median errors, successes only |
|---|---:|---:|
| Ratio 0.75 | 10/12 | 0.533 px |
| Logistic filter | 11/12 | 0.569 px |

The learned filter recovered one additional October–April pair. Both methods failed on the transformed southern August–April pair. The medians cover different subsets. **Grid agreement is a proxy.** No surveyed control points were available. The same acquisition dates appear in training and testing. These results do not establish accuracy in new locations or under snow cover. [All 24 runs](results/benchmark.json)

### Full-scene check

The [full August–October run](results/full.json) retained **17,904 inliers** across two 10,980 × 10,980 products in 101.4 seconds, excluding decoding. This is a scale check on one machine. The footprint includes the training area.

### Reproduce the data and evaluation

The [dataset notebook](notebooks/dataset.ipynb) shows the regions and dates. The [manifest](scenes.json) fixes the Kaggle paths, SHA-256 checksums and pixel offsets. We used T36UYA true-colour products from [Deforestation in Ukraine](https://www.kaggle.com/datasets/isaienkov/deforestation-in-ukraine), credited to Kostiantyn Isaienkov, Quantum and V. N. Karazin Kharkiv National University. The collection is listed as CC0. These experiments concern spatial correspondence, not forest loss.

```bash
python train.py
python evaluate.py
python export_demo.py
# Optional, downloads three large scene archives
python prepare.py
python full_scene.py
```

Training uses only the northern window. Of 7,000 candidates, 458 fell within four pixels on the common 10 m raster grid and served as weak positives. Coordinates are excluded from the learned inputs. Rebuilding the data requires network access and free disk space for the JP2 files and archives. Full images are decoded in memory even though the fine search is tiled. The web directory contains the static site published on gh-pages.
