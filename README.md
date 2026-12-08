# Local Face Detection

A face detector can draw a convincing rectangle around something that is not a face. In the coins photograph below, the default OpenCV cascade returns three such candidates. Changing the detection settings removes them on that image, but the same changes may also cause genuine faces to be missed.

FRAME is a local image inspection tool for exploring that behaviour. It detects candidate frontal-face regions in still images and lets you inspect their coordinates, change detection parameters and export the result without sending images to an external service.

![FRAME inspection workspace with a detected candidate on the public scikit-image face sample](docs/screenshots/inspection-desktop.jpg)

## Run locally

With Python 3.11, from the repository root:

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python studio_server.py
```

Open http://127.0.0.1:8765 in a browser. Choose a JPEG, PNG or WebP image or one of the two bundled scikit-image samples. Set the detection parameters and select Run detection.

The interface shows source and processed image dimensions, the number of candidate regions, detection time and pixel coordinates. Select a region in the results panel to highlight it. Annotations can be hidden while inspecting the original image; the PNG export includes all detected regions regardless of the visibility toggle. The JSON export includes the settings and bounding boxes.

[Mobile inspection workspace](docs/screenshots/inspection-mobile.jpg)

## Detection pipeline

The detector uses OpenCV's bundled pretrained frontal-face Haar cascade. Images are converted to grayscale, reduced to the selected processing limit if necessary and histogram-equalised. Bounding boxes are mapped back to the original pixel dimensions and overlapping predictions are suppressed using intersection-over-union (IoU).

| Setting | Purpose |
| --- | --- |
| Minimum neighbours | Controls how much supporting detection evidence is required |
| Scale factor | Controls the spacing of successive image scales |
| Minimum face size | Sets the minimum candidate size in source pixels |
| Processing limit | Caps the longest image dimension during detection |

The browser interface handles EXIF orientation before processing, rejects animated or unsupported files and limits inputs to 15 MiB and 16 million pixels. Changing parameters clears previous results. The local server binds to the IPv4 loopback address, checks request origin and host, and uses a restrictive Content Security Policy. Uploaded image bytes are processed in memory, with no external calls or automatic image writes. Exports are saved only when requested. This is a local single-user tool, not a hardened public server.

## False detections

![Coins negative control with three false candidate regions](docs/screenshots/negative-control.jpg)

At the default setting of five minimum neighbours, the detector returns three boxes in the coins photograph. With twelve neighbours it returns none in the tested image. This does not demonstrate that the stricter setting is universally better. A more selective detector may miss difficult faces.

The existing labelled-patch evaluation illustrates the same trade-off. On the 100-patch held-out partition, the development-selected setting of five neighbours detected 37 of 50 face patches and rejected all 50 non-face patches. This is an image-level presence experiment on enlarged cropped patches, not an independent scene-level localisation benchmark.

## Processing resolution and runtime

![Interactive resolution benchmark at eight minimum neighbours](docs/screenshots/benchmark-desktop.jpg)

I compared five processing limits and four minimum-neighbour settings on the same public face sample and coins photograph. Each configuration has one warm-up call followed by five timed calls, using one OpenCV thread. The recorded median excludes detector construction and browser overhead. Localisation is assessed at IoU ≥ 0.5 against an approximate manual reference box.

Results with five neighbours:

| Processing limit | Face median time (ms) | Matched IoU | Coins false positives |
| ---: | ---: | ---: | ---: |
| 128 | 9.8 | Missed | 0 |
| 192 | 26.9 | 0.655 | 0 |
| 256 | 49.6 | 0.851 | 1 |
| 384 | 110.4 | 0.720 | 3 |
| 512 | 141.9 | 0.655 | 3 |

The 128-pixel limit misses the reference face. At 256 pixels the box has better overlap with the approximate reference than at 512 pixels, while taking substantially less time on the recording machine. At eight neighbours, all five resolution settings reject the coins image, although the smallest resolution still misses the face.

The Benchmark workspace lets you switch neighbour settings and inspect the recorded timing and localisation results. The [full numerical record](docs/resolution-benchmark.json) contains all 40 configurations. These are correlated experiments on two images, not estimates of population-level performance. Timings vary across machines and runs.

## Command-line tools and reproducibility

```bash
python -m pytest -q
python detect.py --input /path/to/image.jpg --output results
python demo.py
python sensitivity.py
python benchmark.py
python localisation.py
python resolution_benchmark.py
```

The command-line detector writes an annotated PNG and a JSON report. The resolution experiment writes fresh measurements under `demo-results/`; the browser benchmark uses the recorded results in `docs/resolution-benchmark.json`. See [the patch evaluation and localisation checks](docs/validation.md) for the earlier experimental details.

| File | Purpose |
| --- | --- |
| `detect.py` | Image preprocessing, detection and annotation |
| `studio_server.py` | Local HTTP interface and bounded image decoding |
| `studio/` | Inspection and benchmark interface |
| `resolution_benchmark.py` | Controlled runtime and resolution comparison |
| `benchmark.py` | Labelled patch evaluation |
| `localisation.py` | Approximate reference-box stress checks |
| `tests/` | Regression and input-validation tests |
| `browser_review.py` | Browser interaction checks and screenshot generation |

## Attribution and limitations

The notebook in `Face Detection/` closely follows Jake VanderPlas's [Application: A Face Detection Pipeline](https://jakevdp.github.io/PythonDataScienceHandbook/05.14-image-features.html) from the *Python Data Science Handbook*. It is retained as a learning reference. The standalone tool uses a different implementation based on [OpenCV](https://opencv.org/). Sample images come from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html); the project does not claim authorship of these images or the pretrained model.

The cascade primarily detects frontal faces. Occlusion, pose, lighting and image size may affect its performance. The labelled patch sample and approximate manual reference cannot establish performance across populations or unconstrained scenes. The tool does not identify people, create face embeddings, infer demographics or track individuals. Use only images you are authorised to process.
