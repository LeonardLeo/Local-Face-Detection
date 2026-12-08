# Patch evaluation and localisation checks

## Demonstration and validation

```bash
python demo.py
```

The demonstration uses the public sample images provided by scikit-image: an image containing a face and a photograph of coins. The automated tests cover overlap suppression, invalid inputs, annotation, a known face region, a blank negative control and the file-based workflow. These checks demonstrate functionality on selected inputs; they are not a general face-detection benchmark. The project does not report detection accuracy without an independently annotated evaluation set.

### Observed behaviour

In the [initial validation run](https://github.com/LeonardLeo/Local-Face-Detection/actions/runs/47682131407), five functional tests passed. At the default settings the detector returned one bounding box in the face sample and three false detections in the photograph of coins. This illustrates why successful face localisation alone does not establish reliability.

Run `python sensitivity.py` to compare minimum-neighbour settings of 5, 8 and 12 on those same two images. Each setting produces annotated images and a JSON report. The two examples are exploratory controls, not independent evidence of the best general-purpose setting.

The [sensitivity validation run](https://github.com/LeonardLeo/Local-Face-Detection/actions/runs/47682324491) returned the following counts:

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

![Development setting comparison and held-out error counts](patch-benchmark.svg)

The [recorded workflow](https://github.com/LeonardLeo/Local-Face-Detection/actions/runs/47697811808) passed seven automated tests and ran the demonstration, sensitivity comparison and benchmark. The gap between development and evaluation recall illustrates the uncertainty associated with a small dataset. The zero false positives in 50 cropped non-face patches do not contradict the three false detections observed in the larger coins image: these are different image conditions.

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

The [recorded localisation run](https://github.com/LeonardLeo/Local-Face-Detection/actions/runs/47698166153) passed ten tests. All four positive cases met the specified overlap threshold against the approximate manual reference; the coins negative control still produced three false detections. These results complement the 100-patch held-out presence evaluation, rather than replacing an independent scene-level detection benchmark.

