"""Detect and annotate face regions in a local still image; no recognition."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def intersection_over_union(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax+aw, bx+bw)-max(ax,bx)) * max(0, min(ay+ah, by+bh)-max(ay,by))
    union = aw*ah + bw*bh - intersection
    return intersection / union if union else 0.0


def suppress(boxes, threshold=0.35):
    """Remove overlapping boxes, preferring larger detections."""
    if not 0 <= threshold <= 1:
        raise ValueError("Overlap threshold must be in [0, 1].")
    pending = sorted(boxes, key=lambda b: (-b[2]*b[3], *b))
    kept = []
    for box in pending:
        if all(intersection_over_union(box, prior) <= threshold for prior in kept):
            kept.append(tuple(box))
    return sorted(kept, key=lambda b: (b[1], b[0]))


def grayscale(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a non-empty uint8 image.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    raise ValueError("Expected grayscale, BGR or BGRA pixels.")


class FaceDetector:
    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=30, max_side=1600):
        if scale_factor <= 1 or min_neighbors < 1 or min_size < 1 or max_side < 32:
            raise ValueError("Invalid detector configuration.")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.max_side = max_side
        model_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(model_path))
        if self.cascade.empty():
            raise RuntimeError("Could not load OpenCV's frontal-face cascade.")

    def detect(self, image):
        gray = grayscale(image)
        h, w = gray.shape
        scale = min(1.0, self.max_side/max(h,w))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                              interpolation=cv2.INTER_AREA)
        size = max(1, round(self.min_size*scale))
        equalised = cv2.equalizeHist(gray)
        raw = self.cascade.detectMultiScale(equalised, scaleFactor=self.scale_factor,
                         minNeighbors=self.min_neighbors, minSize=(size,size))
        boxes = []
        for x,y,bw,bh in raw:
            x1, y1 = max(0, round(x/scale)), max(0, round(y/scale))
            x2, y2 = min(w, round((x+bw)/scale)), min(h, round((y+bh)/scale))
            if x2 > x1 and y2 > y1:
                boxes.append((x1,y1,x2-x1,y2-y1))
        return suppress(boxes)


def annotate(image, boxes):
    gray = grayscale(image)
    canvas = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if image.ndim == 2
              else cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image.copy())
    for x,y,w,h in boxes:
        cv2.rectangle(canvas, (x,y), (x+w-1,y+h-1), (72,180,52), 2)
    return canvas


def run(source, output, detector=None):
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not read input image.")
    detector = detector or FaceDetector()
    boxes = detector.detect(image)
    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "annotated.png"), annotate(image, boxes)):
        raise OSError("Could not save annotated image.")
    report = {"image_width": image.shape[1], "image_height": image.shape[0],
              "detection_count": len(boxes),
              "boxes": [dict(zip(("x","y","width","height"), box)) for box in boxes],
              "method": "OpenCV pretrained frontal-face Haar cascade"}
    (output / "detections.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--min-size", type=int, default=30)
    parser.add_argument("--min-neighbors", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, FaceDetector(min_size=args.min_size,
                     min_neighbors=args.min_neighbors)), indent=2))


if __name__ == "__main__":
    main()
