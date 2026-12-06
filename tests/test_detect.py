import cv2
import numpy as np
import pytest
from skimage import data

from detect import FaceDetector, annotate, grayscale, intersection_over_union, run, suppress


def test_overlap_and_suppression():
    assert intersection_over_union((0,0,10,10),(0,0,10,10)) == 1
    assert intersection_over_union((0,0,10,10),(10,0,10,10)) == 0
    assert suppress([(0,0,10,10),(1,1,9,9),(30,30,5,5)]) == [(0,0,10,10),(30,30,5,5)]


def test_input_validation():
    with pytest.raises(ValueError):
        grayscale(np.empty((0,0), dtype=np.uint8))
    with pytest.raises(ValueError):
        grayscale(np.zeros((10,10), dtype=float))
    with pytest.raises(ValueError):
        FaceDetector(scale_factor=1)
    with pytest.raises(ValueError):
        FaceDetector().detect(np.zeros((10,10,2), dtype=np.uint8))


def test_real_image_and_negative_control():
    detector = FaceDetector()
    image = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    boxes = detector.detect(image)
    assert any(intersection_over_union(box, (170,60,110,120)) > .25 for box in boxes)
    assert detector.detect(np.zeros((150,200), dtype=np.uint8)) == []
    for x,y,w,h in boxes:
        assert x>=0 and y>=0 and x+w<=image.shape[1] and y+h<=image.shape[0]


def test_annotation_preserves_input_and_size():
    image = np.zeros((100,120,3), dtype=np.uint8)
    output = annotate(image, [(10,10,30,30)])
    assert output.shape == image.shape
    assert not image.any()
    assert output.any()


def test_pipeline(tmp_path):
    source = tmp_path / "sample.png"
    cv2.imwrite(str(source), data.coins())
    out = tmp_path / "results"
    result = run(source, out)
    assert result["detection_count"] == len(result["boxes"])
    assert (out / "annotated.png").stat().st_size > 0
    assert (out / "detections.json").exists()
    with pytest.raises(ValueError):
        run(tmp_path / "missing.png", out)
