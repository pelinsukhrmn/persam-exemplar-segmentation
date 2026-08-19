# Exemplar-Based Segmentation Experiments — PerSAM & Open-Vocabulary Detection

An independent exploration of exemplar-based (one-shot) segmentation and
open-vocabulary detection methods, using publicly available images and video.

> **Note:** This repo explores the general techniques (PerSAM-style exemplar
> conditioning, open-vocabulary detection) on public data as a personal
> learning project. It is **not** affiliated with, and does not contain any
> data or results from, any ongoing academic or sponsored research project.

## What's here

- A minimal PerSAM-style pipeline: give it one example ("exemplar") of an
  object in one image, and it segments the same object in new images —
  without retraining.
- A small comparison of open-vocabulary detectors (e.g. YOLO-World /
  NanoOWL–style text-prompted detection: "find: red backpack") on public
  sample images.
- Notes on what worked, what didn't, and why — this is a learning log as
  much as a codebase.

## Why

Computer vision / perception is my main technical focus (UAV vision
pipelines, embedded deployment). This repo is where I test out
segmentation/detection techniques in isolation, on general-purpose data,
before deciding how (or whether) to use them in bigger projects.

It's also one half of a paired experiment — alongside a RAG/LLM-orchestration
project — to compare what "core ML / applied research" work feels like day
to day versus "AI engineering" work.

## Method overview

**Exemplar-based segmentation (PerSAM-style):**
1. Provide one reference image + a point/box marking the object of interest.
2. Extract a feature embedding for that object ("personalization").
3. Use the embedding to guide the segmentation model (SAM) on new,
   unseen images containing the same object class/instance.
4. Optionally refine the mask with a cascaded/iterative pass.

**Open-vocabulary detection:**
1. Give a text prompt describing the object ("a red backpack").
2. The model localizes matching regions without being trained on that
   specific class.

## Stack

- **SAM / MobileSAM** — base segmentation model
- **PerSAM**-style exemplar conditioning (attention-guided, from the
  original paper's approach)
- **YOLO-World** or **NanoOWL** — open-vocabulary detection comparison
- Python 3.10, PyTorch

## Project layout

```
persam-exemplar-segmentation/
├── src/
│   ├── exemplar_match.py     # exemplar embedding extraction + matching
│   ├── segment.py             # SAM/MobileSAM segmentation wrapper
│   └── ov_detect.py           # open-vocabulary detection wrapper
├── examples/
│   ├── images/                 # public sample images (COCO subset, etc.)
│   └── results/                 # output masks / annotated images
├── notebooks/
│   └── 01_persam_walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Status

🚧 Skeleton stage — structure and method notes in place, implementation
in progress.

## Roadmap

- [ ] Get a minimal exemplar → segmentation pipeline running on 3-5 public
      sample images
- [ ] Add a small ablation: segmentation quality vs. number of exemplars
- [ ] Compare 1-2 open-vocabulary detectors on the same sample images
- [ ] Write up findings in the notebook (qualitative examples + notes on
      failure cases)

## Sample data

All images used in this repo are from public datasets (e.g. COCO) or
self-captured, non-sensitive photos — see `examples/images/README.md`
for sourcing details.
