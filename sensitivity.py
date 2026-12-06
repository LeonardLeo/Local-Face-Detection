"""Compare detector settings on two known samples; not a general benchmark."""
import json
from pathlib import Path

import cv2
from skimage import data

from detect import FaceDetector, annotate, intersection_over_union

images = {"face_sample": cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR),
          "nonface_sample": data.coins()}
out = Path("demo-results")
out.mkdir(exist_ok=True)
results = []
for neighbors in (5, 8, 12):
    detector = FaceDetector(min_neighbors=neighbors)
    counts = {}
    for name, image in images.items():
        boxes = detector.detect(image)
        counts[name] = {"detections": len(boxes), "boxes": boxes}
        if name == "face_sample":
            counts[name]["known_region_found"] = any(
                intersection_over_union(box, (170, 60, 110, 120)) > .25 for box in boxes)
        if not cv2.imwrite(str(out / f"{name}_neighbors_{neighbors}.png"), annotate(image, boxes)):
            raise OSError("Could not write annotated demonstration.")
    results.append({"min_neighbors": neighbors, **counts})
(out / "sensitivity.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
print(json.dumps(results, indent=2))
