"""Held-out region study with a controlled perturbation and a same-grid proxy."""

from inference import register, read, project, ROOT, cv, np, json
import itertools


def evaluate():
    rows = []
    grid = np.array(list(itertools.product([128, 512, 896], repeat=2)))
    for region in ["test", "south"]:
        files = sorted((ROOT / "samples").glob(region + "-*.png"))
        for a, b in itertools.combinations(files, 2):
            for turn in [0, 7]:
                truth = cv.getRotationMatrix2D((512, 512), turn, 1.03 if turn else 1.0)
                if turn:
                    truth[:, 2] += [38, -23]
                target = cv.warpAffine(read(b), truth, (1024, 1024))
                for learned in [False, True]:
                    row = dict(
                        region=region,
                        reference=a.stem,
                        target=b.stem,
                        rotation=turn,
                        learned=learned,
                    )
                    try:
                        M, pairs = register(read(a), target, learned)
                        errors = np.linalg.norm(
                            project(grid, M) - project(grid, truth), axis=1
                        )
                        row.update(
                            inliers=len(pairs),
                            grid_median_px=round(float(np.median(errors)), 3),
                            grid_max_px=round(float(errors.max()), 3),
                        )
                    except ValueError as exc:
                        row.update(failure=str(exc))
                    rows.append(row)
                    print(row, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/benchmark.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    evaluate()
