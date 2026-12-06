"""Run a small real-image smoke demonstration, not a benchmark."""
import json
from pathlib import Path

import cv2
from skimage import data

from detect import FaceDetector, annotate

out = Path("demo-results")
out.mkdir(exist_ok=True)
detector = FaceDetector()
report = {}
for name, pixels in (("astronaut", cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)),
                     ("coins", data.coins())):
    boxes = detector.detect(pixels)
    if not cv2.imwrite(str(out / f"{name}.png"), annotate(pixels, boxes)):
        raise OSError("Could not write demo image.")
    report[name] = {"detections": len(boxes), "boxes": boxes}
(out / "demo.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
