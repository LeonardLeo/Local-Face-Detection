# Local Face Detection

Face detection identifies image regions that may contain a face. It does not determine who appears in an image. This project provides a local command-line tool for detecting frontal faces in still images, returning bounding boxes and an annotated copy.

## Approach

The implementation uses OpenCV's supplied pretrained frontal-face Haar cascade. Images are converted to greyscale, resized when necessary to limit computation, and histogram-equalised before detection. Detected coordinates are mapped back to the original resolution and overlapping boxes are suppressed using intersection-over-union (IoU).

The detector exposes the minimum face size and minimum neighbour count. These parameters affect sensitivity and false detections; changing them does not guarantee better accuracy.

No face identities, embeddings, tracking, recognition or demographic inference are produced. The tool runs locally and does not transmit input images.

## Run

Use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pytest -q
python detect.py --input /path/to/image.jpg --output results
```

The output directory contains `annotated.png` and `detections.json`, recording image dimensions, detection count and boxes in pixel coordinates. Use only images you are authorised to process.

## Demonstration and validation

```bash
python demo.py
```

The demonstration uses the public sample images provided by scikit-image: an image containing a face and a photograph of coins. The automated tests cover overlap suppression, invalid inputs, annotation, a known face region, a blank negative control and the file-based workflow. These checks demonstrate functionality on selected inputs; they are not a general face-detection benchmark. The project does not report detection accuracy without an independently annotated evaluation set.

### Observed behaviour

In the [initial validation run](https://github.com/LeonardLeo/facial_detection/actions/runs/47682131407), five functional tests passed. At the default settings the detector returned one bounding box in the face sample and three false detections in the photograph of coins. This illustrates why successful face localisation alone does not establish reliability.

Run `python sensitivity.py` to compare minimum-neighbour settings of 5, 8 and 12 on those same two images. Each setting produces annotated images and a JSON report. The two examples are exploratory controls, not independent evidence of the best general-purpose setting.

The [sensitivity validation run](https://github.com/LeonardLeo/facial_detection/actions/runs/47682324491) returned the following counts:

| Minimum neighbours | Known face located | False detections on coins |
| ---: | --- | ---: |
| 5 | Yes | 3 |
| 8 | Yes | 0 |
| 12 | Yes | 0 |

Both stricter settings retained the face detection and eliminated the false detections on this sample. The default setting is kept unchanged because these two images are insufficient to establish a general-purpose threshold. Use `--min-neighbors 8` or `--min-neighbors 12` to explore stricter detection on your own images.

## Labelled patch benchmark

The [scikit-image LFW subset](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.lfw_subset) provides 200 labelled greyscale patches (100 face and 100 non-face). The original 25 × 25 patches are enlarged to 100 × 100 pixels before detection. A fixed, stratified 100-patch development partition selects the minimum-neighbour setting from 3, 5, 8 and 12 by accuracy, breaking ties in favour of specificity. The remaining 100 patches are evaluated once with that setting. Run `python benchmark.py` to reproduce the confusion counts, precision, recall, specificity and runtime.

This evaluates image-level face presence on cropped patches, not bounding-box localisation accuracy in unconstrained scenes. The pretrained cascade's training overlap with the benchmark is unknown. No face identities or raw benchmark images are exported.

### Benchmark results

| Minimum neighbours | Development accuracy | Face recall | Non-face specificity |
| ---: | ---: | ---: | ---: |
| 3 | 95% | 90% | 100% |
| 5 | 95% | 90% | 100% |
| 8 | 90% | 80% | 100% |
| 12 | 87% | 74% | 100% |

The selected setting of 5 neighbours achieved 87% accuracy on the 100-patch evaluation partition: 37 of 50 face patches were detected and all 50 non-face patches were correctly rejected. Face recall was 74%, specificity was 100%, and F1 was 85.06%.

![Development setting comparison and held-out error counts](docs/patch-benchmark.svg)

The [recorded workflow](https://github.com/LeonardLeo/facial_detection/actions/runs/47697811808) passed seven automated tests and ran the demonstration, sensitivity comparison and benchmark. The gap between development and evaluation recall illustrates the uncertainty associated with a small dataset. The zero false positives in 50 cropped non-face patches do not contradict the three false detections observed in the larger coins image: these are different image conditions.

## Localisation stress checks

Run `python localisation.py` to evaluate bounding-box matching at IoU ≥ 0.5, using one approximate manual reference box on the public sample and coordinate-consistent horizontal flip, half-resolution and reduced-brightness transformations. The coins and blank images are negative controls. Duplicate boxes cannot match the same reference twice; unmatched predictions and references count as false positives and false negatives respectively.

These correlated transformations test behaviour under controlled changes to a known scene. They are not independently annotated images, and the manual reference is approximate. The JSON output records per-case match counts and IoU values.

### Observed localisation results

| Controlled case | Matched reference boxes | False positives | Matched IoU |
| --- | ---: | ---: | ---: |
| Original image | 1 | 0 | 0.655 |
| Horizontal flip | 1 | 0 | 0.743 |
| Half resolution | 1 | 0 | 0.851 |
| Reduced brightness | 1 | 0 | 0.655 |
| Coins | 0 | 3 | Not applicable |
| Blank image | 0 | 0 | Not applicable |

The [recorded localisation run](https://github.com/LeonardLeo/facial_detection/actions/runs/47698166153) passed ten tests. All four positive cases met the specified overlap threshold against the approximate manual reference; the coins negative control still produced three false detections. These results complement the 100-patch held-out presence evaluation, rather than replacing an independent scene-level detection benchmark.

## Attribution

The historical notebook in `Face Detection/` closely follows Jake VanderPlas's [Application: A Face Detection Pipeline](https://jakevdp.github.io/PythonDataScienceHandbook/05.14-image-features.html), from the *Python Data Science Handbook*. It is retained as a learning reference, not claimed as an independently developed method.

The standalone tool uses a different implementation based on [OpenCV](https://opencv.org/) and its bundled pretrained cascade. Sample images come from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html). The project does not claim authorship of the pretrained model or the reference images.

## Limitations

The cascade primarily detects frontal faces and may fail under unusual poses, occlusion, poor lighting or small face sizes. False detections are possible. The sample checks cannot establish performance across populations or imaging conditions. This is a local demonstration, not a production surveillance or identity-verification system.
