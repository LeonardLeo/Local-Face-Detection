"""Controlled resolution and sensitivity experiment on public sample images."""
import json,time,statistics
from pathlib import Path
import cv2
from skimage import data
from detect import FaceDetector
from localisation import match_boxes

def run():
    cv2.setNumThreads(1)
    face=cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR);coins=data.coins()
    results=[]
    for size in (128,192,256,384,512):
        for neighbors in (3,5,8,12):
            detector=FaceDetector(max_side=size,min_neighbors=neighbors)
            for name,image,refs in [("face",face,[(170,60,110,120)]),("coins",coins,[])]:
                detector.detect(image)
                timings=[]
                for _ in range(5):
                    start=time.perf_counter();boxes=detector.detect(image);timings.append((time.perf_counter()-start)*1000)
                results.append({"max_side":size,"neighbors":neighbors,"sample":name,"median_ms":round(statistics.median(timings),3),
                    "detections":len(boxes),**match_boxes(boxes,refs)})
    return {"method":"Five timed calls after one warm-up; OpenCV single thread; detector construction excluded.",
        "opencv":cv2.__version__,"reference":"Approximate manual face box; coins negative control; correlated settings, not independent scenes.",
        "rows":results}
if __name__=="__main__":
    r=run();out=Path("demo-results");out.mkdir(exist_ok=True)
    (out/"resolution-benchmark.json").write_text(json.dumps(r,indent=2)+"\n")
    print("RESOLUTION_SUMMARY "+json.dumps(r),flush=True)
