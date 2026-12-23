import pytest
from inference import ROOT, read, register, project, np, cv


def test_blank():
    blank = np.zeros((256, 256, 3), np.uint8)
    with pytest.raises(ValueError):
        register(blank, blank)


def test_seasons():
    a, b = [
        read(ROOT / f"samples/test-{date}.png") for date in ["20160830", "20161026"]
    ]
    M, pts = register(a, b)
    assert len(pts) > 30
    assert np.max(np.linalg.norm(project(pts[:, :2], M) - pts[:, 2:], axis=1)) <= 3
    assert np.linalg.norm(M[:, 2]) < 4


def test_different_sizes():
    a = read(ROOT / "samples/test-20160830.png")
    truth = np.array([[1.0, 0, 81], [0, 1.0, 47]])
    b = cv.warpAffine(a, truth, (1250, 1160))
    M, _ = register(a, b)
    assert np.allclose(M, truth, atol=0.5)
