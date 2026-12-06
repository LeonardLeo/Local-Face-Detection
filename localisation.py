"""One-to-one localisation metrics and controlled still-image stress tests."""
import json
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from detect import FaceDetector, intersection_over_union


def match_boxes(predictions, references, threshold=.5):
    """Greedy one-to-one IoU matching; repeated detections count as false positives."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1].")
    pairs=sorted(((intersection_over_union(p,r),i,j)
                  for i,p in enumerate(predictions) for j,r in enumerate(references)),reverse=True)
    used_p=set()
    used_r=set()
    matches=[]
    for iou,i,j in pairs:
        if iou<threshold:
            break
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            matches.append(float(iou))
    return {"tp":len(matches),"fp":len(predictions)-len(matches),
            "fn":len(references)-len(matches),"matched_ious":matches}


def run(output):
    image=cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR)
    # Approximate manually specified reference, not a dataset-provided annotation.
    x,y,w,h=170,60,110,120
    cases={
        "original":(image,[(x,y,w,h)]),
        "horizontal_flip":(cv2.flip(image,1),[(image.shape[1]-x-w,y,w,h)]),
        "half_resolution":(cv2.resize(image,None,fx=.5,fy=.5),[(x//2,y//2,w//2,h//2)]),
        "reduced_brightness":(np.round(image.astype(float)*.55).astype(np.uint8),[(x,y,w,h)]),
        "coins":(data.coins(),[]),
        "blank":(np.zeros((256,256),dtype=np.uint8),[]),
    }
    detector=FaceDetector()
    report={}
    for name,(pixels,refs) in cases.items():
        pred=detector.detect(pixels)
        report[name]=match_boxes(pred,refs)
    result={"method":"IoU >= 0.5; greedy one-to-one matching",
            "reference":"Approximate manual box on one public sample and derived transformations",
            "cases":report,"limitation":"Correlated stress cases, not independent images or a localisation benchmark."}
    output.mkdir(parents=True,exist_ok=True)
    (output/"localisation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    print(json.dumps(run(Path("demo-results")),indent=2))
