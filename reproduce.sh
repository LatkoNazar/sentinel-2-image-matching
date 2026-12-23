#!/usr/bin/env bash
# Run from a Python 3.12 research environment, see docs/seasons.md.
set -euo pipefail
cd "$(dirname "$0")"
python -m studies.benchmark
for method in lightglue loftr loftr-clahe loftr-red; do
    python -m studies.deep "$method"
done
python -m studies.roma
for mode in plain augmented adapted adapted-low; do
    python -m studies.contrast "$mode" --train
    if [[ "$mode" == adapted* ]]; then
        python -m studies.deep "$mode"
    fi
done
python -m studies.refine
python -m studies.gallery
python -m studies.summary
python -m pytest -q
