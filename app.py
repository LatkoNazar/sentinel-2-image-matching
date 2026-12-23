"""Inspect native-resolution matches without uploading imagery to a service."""

import streamlit as st
from inference import ROOT, cv, np, read, register, draw, project
import json

st.set_page_config(page_title="Sentinel-2 | Match explorer", layout="wide")
st.caption("SENTINEL-2    /    T36UYA    /    10 M PER PIXEL")
st.title("Seasonal image matching")
st.write(
    "Choose two acquisitions. The orange circles mark corresponding features, linked in blue."
)
left, right, mode = st.columns(3)
region = left.selectbox("Region", ["test", "south", "train"])
dates = {"30 Aug 2016": "20160830", "26 Oct 2016": "20161026", "7 Apr 2019": "20190407"}
start, end = right.selectbox(
    "Reference → target",
    [(a, b) for a in dates for b in dates if a != b],
    format_func=lambda x: " → ".join(x),
)
learned = (
    mode.radio("Descriptor filter", ["Learned", "Ratio 0.75"], horizontal=True)
    == "Learned"
)
if region == "train":
    st.warning("The descriptor filter was fitted on this region.")


@st.cache_data(max_entries=12)
def compute(region, start, end, learned):
    a, b = [read(ROOT / f"samples/{region}-{dates[key]}.png") for key in (start, end)]
    M, pairs = register(a, b, learned)
    return a, b, M, pairs


try:
    a, b, M, pairs = compute(region, start, end, learned)
except ValueError as e:
    st.warning(f"{e}. Inspect cloud cover or try another pair.")
    st.stop()
residual = np.linalg.norm(project(pairs[:, :2], M) - pairs[:, 2:], axis=1)
count, err = st.columns(2)
count.metric("Geometric inliers", len(pairs))
err.metric("Median fit residual (not ground truth)", f"{np.median(residual):.2f} px")
st.image(
    draw(a, b, pairs),
    channels="BGR",
    caption="Up to 24 matches shown. Modified Copernicus Sentinel data (2016, 2019).",
)
i = st.slider("Inspect correspondence", 1, len(pairs), 1)
for col, img, (x, y), name in zip(
    st.columns(2), (a, b), pairs[i - 1].reshape(2, 2), (start, end)
):
    crop = cv.getRectSubPix(img, (160, 160), (float(x), float(y)))
    cv.drawMarker(crop, (80, 80), (30, 148, 255), cv.MARKER_CROSS, 15, 1)
    col.image(crop, channels="BGR", width=320, caption=f"{name} · ({x:.1f}, {y:.1f})")
st.download_button(
    "Download all coordinates",
    json.dumps(dict(matrix=M.tolist(), matches=pairs.tolist())),
    "matches.json",
    "application/json",
)
