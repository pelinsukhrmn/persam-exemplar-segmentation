# Exemplar-Based Segmentation Experiments

Playing around with one-shot / exemplar-based segmentation (PerSAM-style)
and open-vocabulary detection, on public images.

Give it one example of an object in one image, and it segments the same
object in new images — no retraining, no fine-tuning. Also comparing
this against text-prompted detection (YOLO-World / NanoOWL style —
"find: red backpack") to see where each approach breaks down.

> Uses public data only. Not connected to any sponsored or academic
> project — just me testing the underlying methods on my own.

## Why

Computer vision is my main focus (UAV perception pipelines, embedded
deployment). This is where I test segmentation/detection ideas in
isolation before deciding whether they're worth pulling into something
bigger — and honestly also just because I wanted to actually understand
how PerSAM's exemplar conditioning works instead of taking the paper's
word for it.

## Method, roughly

**Exemplar segmentation:**
1. One reference image, one point/box marking the object
2. Pull a feature embedding for that object from SAM's encoder
3. Use it to guide segmentation on new images with the same object
4. Optional refinement pass to clean up the mask

**Open-vocabulary detection:**
Text prompt in, bounding boxes out — no training on that specific class.

## Stack

SAM / MobileSAM, PyTorch, YOLO-World or NanoOWL for the detection side.

## Layout

```
src/
  exemplar_match.py   # exemplar embedding + matching
  segment.py           # SAM/MobileSAM wrapper
  ov_detect.py          # open-vocab detection wrapper
examples/              # sample images + outputs
notebooks/              # walkthrough / experiments
```

## Where this is at

Structure's up, working through the actual matching logic now. Goal for
v1 is just getting a clean exemplar → mask result on a handful of COCO
images, then I'll look at how mask quality changes with more exemplars
and where the open-vocab detector fails compared to it.
