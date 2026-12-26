# Exemplar-Based Segmentation

Show the program one object in one photo, and it finds and segments the same object in other
photos. No training. It follows the idea of
[PerSAM](https://arxiv.org/abs/2305.03048), but uses the much smaller MobileSAM, and compares this
with simply describing the object in words.

## Results

[PerSeg](https://github.com/ZrrSkywalker/Personalize-SAM) dataset: 40 objects, 176 test images. The
first image of each object is the example.

| Method | mIoU | Images with IoU > 0.5 |
|---|---|---|
| Example, SAM features | 78.5 | 82% |
| Example, SAM features + refinement | 79.9 | 83% |
| Example, SAM features + scale weights + refinement | 85.6 | 89% |
| Example, DINOv2 features | 78.7 | 80% |
| **Example, DINOv2 features + scale weights** | **86.8** | **93%** |
| Example, DINOv2 features + scale weights + refinement | 85.9 | 89% |
| Text prompt, YOLO-World box | 87.3 | 93% |
| Upper bound: the true box given to MobileSAM | 94.1 | 100% |

For reference, the PerSAM paper reports 89.3 (PerSAM) and 95.3 (PerSAM-F) with the far larger
SAM ViT-H.

## What I learned

- **Finding the object is not the hard part.** The best-matching point lands on the object in 99 to
  100% of the images. The errors come from SAM choosing the wrong size: a part of the object, or
  the object plus its surroundings.
- **Two learned numbers fix much of that.** Learning how to mix SAM's three mask sizes on the
  example image adds about 6 to 8 points.
- **Text and example fail on different objects.** Without scale weights, text wins clearly on the
  teddy bear (88 against 30 with SAM features) and loses on the barn (16 against 96) and the
  candle (24 against 84).

## How it works

1. Encode the example image and average the features under the object into one vector.
2. Compare that vector with every location of a new image. The most similar point becomes a
   positive prompt, the least similar one a negative prompt.
3. MobileSAM turns the points into three masks of different size.
4. Mix the three masks with weights learned on the example (the PerSAM-F idea).

If you give a point or a box instead of a mask, MobileSAM first makes the example mask from it.

```
src/features.py         SAM and DINOv2 feature encoders
src/exemplar_match.py   object vector and matching
src/segment.py          MobileSAM wrapper, refinement, scale weights
src/ov_detect.py        YOLO-World text detection
src/pipeline.py         everything together
src/evaluate.py         the table above
demo.py                 try it on your own photos
```

## Run

```bash
pip install -r requirements.txt
python demo.py mug_1.jpg mug_2.jpg mug_3.jpg --box 400,300,900,850
```

This writes `result.png`. The first panel shows what was learned from the example. If that is not
your object, change the box.

To reproduce the table, download PerSeg from the link above, unzip it, and run:

```bash
python src/evaluate.py "path/to/data 3" --per-object    # add --limit 2 for a quick check
python -m pytest
```

## Limitations

- PerSAM's target-guided attention and target-semantic prompting are **not** implemented, because
  they need changes inside SAM's decoder.
- The program always returns a mask, even when the object is not in the photo.
- PerSeg photos show one large, clear object. Crowded scenes will be harder.
- The best row was picked on the same images it is reported on.
