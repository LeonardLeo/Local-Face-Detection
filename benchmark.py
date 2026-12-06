"""Evaluate image-level face presence on 200 labelled scikit-image patches."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from skimage import data

from detect import FaceDetector


def sample_split(images):
    """Stratified fixed 50/50 development and evaluation split."""
    if images.shape != (200,25,25):
        raise ValueError(f"Unexpected patch dataset shape: {images.shape}")
    rng=np.random.default_rng(42)
    face=rng.permutation(100)
    nonface=100+rng.permutation(100)
    return np.r_[face[:50],nonface[:50]],np.r_[face[50:],nonface[50:]]


def evaluate(images,indices,detector):
    tp=tn=fp=fn=0
    for i in indices:
        pixels=np.round(np.clip(images[i],0,1)*255).astype(np.uint8)
        # The original patches are too small for most frontal-face cascades.
        enlarged=cv2.resize(pixels,(100,100),interpolation=cv2.INTER_CUBIC)
        predicted=bool(detector.detect(enlarged))
        actual=i<100
        if actual and predicted: tp+=1
        elif actual: fn+=1
        elif predicted: fp+=1
        else: tn+=1
    return {"tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "accuracy":(tp+tn)/(tp+tn+fp+fn),
            "recall":tp/(tp+fn),"specificity":tn/(tn+fp),
            "precision":tp/(tp+fp) if tp+fp else 0,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}


def run(output):
    images=data.lfw_subset()
    dev,test=sample_split(images)
    assert not set(dev)&set(test)
    settings={}
    for neighbors in (3,5,8,12):
        detector=FaceDetector(min_neighbors=neighbors)
        settings[str(neighbors)]=evaluate(images,dev,detector)
    best=max(settings,key=lambda n:(settings[n]["accuracy"],settings[n]["specificity"],int(n)))
    start=time.perf_counter()
    held=evaluate(images,test,FaceDetector(min_neighbors=int(best)))
    elapsed=time.perf_counter()-start
    result={"dataset":"skimage.data.lfw_subset","n":200,"development":settings,
            "selected_min_neighbors":int(best),"test":held,"test_seconds":elapsed,
            "task":"image-level presence on enlarged labelled patches, not bounding-box accuracy"}
    output.mkdir(parents=True,exist_ok=True)
    (output/"patch_benchmark.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    print(json.dumps(run(Path("demo-results")),indent=2))
