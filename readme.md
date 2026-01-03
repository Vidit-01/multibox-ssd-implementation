
#  MultiBox SSD Object Detector (ResNet-50) – PyTorch

A custom implementation of **Single Shot MultiBox Detector (SSD)** using a **ResNet-50 backbone**, trained and evaluated on **COCO 2017 (val2017)** for fast experimentation. Includes anchor matching, bounding-box encoding/decoding, **Hard Negative Mining (HNM)**, NMS, and visualization.



## Highlights

* Backbone: **ResNet-50 (pretrained, frozen during RPN training)**
* Detection Heads:

  * `cls_head`: Predicts class scores for **81 classes (80 objects + 1 background)**
  * `bbox_head`: Predicts **anchor box offsets (tx, ty, tw, th)**
* Dataset: **COCO 2017 val**
* Training:

  * Uses IoU matching (>0.5) for positive anchors
  * **Hard Negative Mining (3× positives)** to stabilize training
  * Loss = **Classification (Cross-Entropy) + Smooth L1 (BBox Regression)**
* Inference:

  * Decodes predicted boxes
  * Applies **confidence thresholding**
  * Runs **Non-Maximum Suppression (NMS)**
  * Visualizes **GT vs predicted boxes**



## Features

* Automatic COCO download & resize to **512×512**
* Generates **6 anchors per cell** (3 scales × 2 aspect ratios)
* Computes **IoU matrix using torchvision.ops**
* Manual implementation of:

  * Anchor generation
  * Box encoding/decoding
  * Positive/Negative matching
  * HNM & NMS
* Lightweight training loop with progress bar
* GPU/CPU compatible


## How It Works

### 1. Dataset Loading

* COCO `bbox` converted from `[x, y, w, h]` → `[x1, y1, x2, y2]`
* Class labels mapped to 0-indexed COCO category IDs
* Custom `collate_fn` handles empty annotations

### 2. Model Forward Pass

```
Feature Map → cls_head predicts [A, 81]
            → bbox_head predicts [A, 4]
A = H × W × 6 anchors per cell
```

### 3. Loss Computation

```
Lcls: Cross-entropy on (positive + hard-negative anchors)
Lbox: Smooth L1 on only positive anchors
Final Loss = Lcls + Lbox
```

### 4. Inference Pipeline

```
Predicted offsets + anchors → decode_box() → refined boxes
Confidence filtering → NMS → final boxes
Plot GT (red) vs Pred (green)
```



## Run Training

```bash
python multibox-ssd.py
```



## Limitations

* Uses **only COCO val set**, not full training set (for quick learning)
* No SSD feature pyramid or extra layers beyond ResNet backbone
* Performance is not optimized for SOTA accuracy
* Training for **very few epochs** may not converge well (expected behavior)



## Possible Upgrades

* Add SSD300/512 multi-scale feature maps (Conv4_3, Conv7, etc.)
* Train on a smaller dataset (e.g., Chess Pieces, Pascal subset)
* Save model checkpoints
* Add mAP evaluation
* Convert to full Faster-R-CNN or SSD-style pyramids



