# %%
import torch
import torchvision.transforms as T
from torchvision.datasets import CocoDetection
import torch
from torch import nn
import torchvision.transforms as T
from torchvision.datasets import CocoDetection
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
import torchvision.ops as ops
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision.datasets.utils import download_and_extract_archive

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# %%
download_and_extract_archive(
    "http://images.cocodataset.org/zips/val2017.zip",
    "./coco"
)
download_and_extract_archive(
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "./coco"
)

ds = CocoDetection(
    root="./coco/val2017",
    annFile="./coco/annotations/instances_val2017.json",
    transform=T.Compose([T.Resize((512,512)),T.ToTensor()]),
)

# %%
# Get all COCO category IDs from the dataset
coco_cat_ids = ds.coco.getCatIds()
# Create a mapping from original COCO category ID to a new 0-indexed label (0 to 79)
coco_id_to_label = {coco_id: i for i, coco_id in enumerate(sorted(coco_cat_ids))}

def collate(batch):
    imgs, boxes, labels = [], [], []
    for img, anns in batch:
        imgs.append(img)

        if len(anns) == 0:
            boxes.append(torch.zeros((0,4), dtype=torch.float32))
            labels.append(torch.zeros((0,), dtype=torch.long))
        else:
            b = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32)
            b[:,2] += b[:,0]
            b[:,3] += b[:,1]
            boxes.append(b)

            # Apply the mapping for category_id
            l = torch.tensor([coco_id_to_label[a["category_id"]] for a in anns], dtype=torch.long)
            labels.append(l)

    return torch.stack(imgs), boxes, labels

loader = DataLoader(ds, 1, shuffle=True, collate_fn=collate)

# %%
from torchvision.ops import box_iou

def iou_matrix(anchors, gt_boxes):
    if anchors.size(0) == 0 or gt_boxes.size(0) == 0:
        return torch.zeros((anchors.size(0), gt_boxes.size(0)), device=anchors.device)

    return box_iou(anchors, gt_boxes)

# %%
import torchvision.models as models
import torch.nn as nn

resnet = models.resnet50(weights="IMAGENET1K_V1")

backbone = nn.Sequential(
    resnet.conv1,
    resnet.bn1,
    resnet.relu,
    resnet.maxpool,
    resnet.layer1,
    resnet.layer2,
    resnet.layer3,
    resnet.layer4,
).to(device)

# %%
num_classes = 81 # Changed from 21 to 81 (80 COCO categories + 1 background)
anchors_per_cell = 6
cls_head = nn.Conv2d(2048, 6 * num_classes, kernel_size=3, padding=1).to(device)
bbox_head = nn.Conv2d(2048, 6 * 4, kernel_size=3, padding=1).to(device)
opt = torch.optim.Adam(list(cls_head.parameters()) + list(bbox_head.parameters()), lr=1e-3)

# %%
def generate_anchors(fm_h, fm_w, stride, scales=[0.2], ratios=[1.0]):
    anchors = []
    for i in range(fm_h):
        for j in range(fm_w):
            cx = (j + 0.5) * stride
            cy = (i + 0.5) * stride
            for s in scales:
                for r in ratios:
                    w = stride * s * (r ** 0.5)
                    h = stride * s / (r ** 0.5)
                    x1 = cx - w/2
                    y1 = cy - h/2
                    x2 = cx + w/2
                    y2 = cy + h/2
                    anchors.append([x1, y1, x2, y2])
    return torch.tensor(anchors)

# %%
def encode_box(gt_box, anchor):
    a_cx = (anchor[0] + anchor[2]) / 2
    a_cy = (anchor[1] + anchor[3]) / 2
    a_w  = anchor[2] - anchor[0]
    a_h  = anchor[3] - anchor[1]

    g_cx = (gt_box[0] + gt_box[2]) / 2
    g_cy = (gt_box[1] + gt_box[3]) / 2
    g_w  = gt_box[2] - gt_box[0]
    g_h  = gt_box[3] - gt_box[1]

    tx = (g_cx - a_cx) / a_w
    ty = (g_cy - a_cy) / a_h
    # Add a small epsilon to prevent log(0) or log(negative)
    EPS = 1e-6
    tw = torch.log((g_w + EPS) / (a_w + EPS))
    th = torch.log((g_h + EPS) / (a_h + EPS))

    return torch.stack([tx, ty, tw, th])

# %%


# %%
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt

train_losses = [] # List to store loss values
for i in range(3):
    for imgs, gt_boxes_list, gt_labels_list in tqdm(loader, desc="Training Progress"):
        imgs = imgs.to(device);
        gt_boxes  = gt_boxes_list[0].to(imgs.device);
        gt_labels = gt_labels_list[0].to(imgs.device);

        # forward
        fm = backbone(imgs);
        _, _, H, W = fm.shape;

        # Corrected: Use scales and ratios that result in 6 anchors per cell (3 scales * 2 ratios = 6)
        anchors = generate_anchors(H, W, stride=32,
                                scales=[0.5, 1.0, 1.5],
                                ratios=[0.5, 1.0]);
        anchors = anchors.to(device);

        A = H * W * 6;  # This 'A' now correctly matches the number of generated anchors

        cls_pred  = cls_head(fm);
        bbox_pred = bbox_head(fm);

        cls_pred  = cls_pred.permute(0,2,3,1).reshape(A, num_classes);
        bbox_pred = bbox_pred.permute(0,2,3,1).reshape(A, 4);

        # Initialize cls_target to the background class ID (num_classes - 1)
        cls_target = torch.full((A,), fill_value=num_classes - 1, dtype=torch.long, device=device);
        box_target = torch.zeros(A, 4, device=device);
        pos = torch.zeros(A, dtype=torch.bool, device=device); # Initialize pos to all false

        # Only perform IoU matching if there are ground truth boxes
        if gt_boxes.size(0) > 0:
            ious = iou_matrix(anchors, gt_boxes);
            best_iou, best_gt = ious.max(dim=1);

            pos = best_iou > 0.5;

            if pos.any():
                cls_target[pos] = gt_labels[best_gt[pos]];
                box_target[pos] = torch.stack(
                    [encode_box(gt_boxes[g], anchors[a]) for a, g in zip(torch.where(pos)[0], best_gt[pos])]
                );

        # Hard Negative Mining
        cls_loss_all = F.cross_entropy(cls_pred, cls_target, reduction="none");
        pos_idx = torch.where(pos)[0];
        neg_idx = torch.where(~pos)[0];

        num_hard_neg = min(3 * pos_idx.size(0), neg_idx.size(0));
        hard_neg_idx = neg_idx[cls_loss_all[neg_idx].topk(num_hard_neg).indices] if num_hard_neg > 0 else torch.tensor([], dtype=torch.long, device=device);

        train_idx = torch.cat([pos_idx, hard_neg_idx]);

        # Ensure Lcls is a tensor and requires grad
        if train_idx.size(0) > 0:
            Lcls = cls_loss_all[train_idx].mean();
        else:
            Lcls = torch.tensor(0.0, device=device, requires_grad=True);

        # Ensure Lbox is a tensor and requires grad
        if pos.any():
            Lbox = F.smooth_l1_loss(bbox_pred[pos], box_target[pos]);
        else:
            Lbox = torch.tensor(0.0, device=device, requires_grad=True);

        loss = Lcls + Lbox;

        opt.zero_grad();
        loss.backward();
        opt.step();
        if loss.item() > 0:
            train_losses.append(loss.item()); # Store loss item

# %%
plt.figure(figsize=(10, 6))
plt.plot(train_losses)
plt.title('Training Loss Over Iterations')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# %%


# %%
import matplotlib.pyplot as plt
import numpy as np
import random
import torchvision.ops as ops

# Inverse mapping from 0-indexed label to original COCO category ID for visualization
label_to_coco_id = {v: k for k, v in coco_id_to_label.items()}

def decode_box(encoded_boxes, anchors):
    # Ensure EPS is the same as used in encode_box to maintain consistency
    EPS = 1e-6

    # Extract anchor center, width, and height
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w  = anchors[:, 2] - anchors[:, 0]
    a_h  = anchors[:, 3] - anchors[:, 1]

    # Extract encoded box values (tx, ty, tw, th)
    tx, ty, tw, th = encoded_boxes[:, 0], encoded_boxes[:, 1], encoded_boxes[:, 2], encoded_boxes[:, 3]

    # Decode ground truth center, width, and height
    g_cx = tx * a_w + a_cx
    g_cy = ty * a_h + a_cy
    # Use torch.exp and add EPS for consistency with encoding, and clamp to prevent issues
    g_w = torch.exp(tw) * (a_w + EPS)
    g_h = torch.exp(th) * (a_h + EPS)

    # Convert center-width/height to (x1, y1, x2, y2)
    x1 = g_cx - g_w / 2
    y1 = g_cy - g_h / 2
    x2 = g_cx + g_w / 2
    y2 = g_cy + g_h / 2

    return torch.stack([x1, y1, x2, y2], dim=1)


# Set model to evaluation mode
backbone.eval()
cls_head.eval()
bbox_head.eval()

# Choose a random index to pick an image from the dataset
idx = random.randint(0, len(ds) - 1)

# Get the image and its annotations from the dataset
img_tensor, annotations = ds[idx]

# Move image to device and add batch dimension
img_input = img_tensor.unsqueeze(0).to(device)

# Forward pass through the model
with torch.no_grad():
    fm = backbone(img_input)
    _, _, H, W = fm.shape
    anchors = generate_anchors(H, W, stride=32, scales=[0.5, 1.0, 1.5], ratios=[0.5, 1.0]).to(device)

    cls_pred = cls_head(fm).permute(0, 2, 3, 1).reshape(-1, num_classes)
    bbox_pred = bbox_head(fm).permute(0, 2, 3, 1).reshape(-1, 4)

    # Get class probabilities (remove batch dimension and softmax)
    cls_probs = torch.softmax(cls_pred, dim=1)

    # Get the predicted labels and their confidence scores
    conf_scores, pred_labels = torch.max(cls_probs[:, :-1], dim=1) # Exclude background class (last one)

    # Filter predictions based on a confidence threshold
    confidence_threshold = 0.05 # Lowered confidence threshold for visualization
    keep = conf_scores > confidence_threshold
    print(conf_scores)
    print(f"Number of predictions above confidence threshold ({confidence_threshold}): {torch.sum(keep).item()}")

    # Apply non-maximum suppression
    # First, decode the predicted bounding boxes
    decoded_boxes = decode_box(bbox_pred, anchors)

    # Filter decoded boxes and scores based on confidence
    filtered_boxes = decoded_boxes[keep]
    filtered_scores = conf_scores[keep]
    filtered_labels = pred_labels[keep]

    if filtered_boxes.size(0) > 0:
        # NMS requires boxes, scores, and IOU threshold
        nms_threshold = 0.5
        nms_indices = ops.nms(filtered_boxes, filtered_scores, nms_threshold)

        final_boxes = filtered_boxes[nms_indices]
        final_scores = filtered_scores[nms_indices]
        final_labels = filtered_labels[nms_indices]
    else:
        final_boxes = torch.empty((0, 4), device=device)
        final_scores = torch.empty((0,), device=device)
        final_labels = torch.empty((0,), device=device)

    print(f"Number of final predictions after NMS: {final_boxes.size(0)}")

# Prepare image for plotting
img_np = img_tensor.permute(1, 2, 0).cpu().numpy()

# Plotting
plt.figure(figsize=(12, 12))
plt.imshow(img_np)
ax = plt.gca()

# Plot ground truth boxes (red) for comparison
gt_boxes_np = []
if len(annotations) > 0:
    for ann in annotations:
        x_min, y_min, width, height = ann['bbox']
        gt_boxes_np.append([x_min, y_min, x_min + width, y_min + height])
    gt_boxes_np = np.array(gt_boxes_np)

for box in gt_boxes_np:
    x1, y1, x2, y2 = box
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                         fill=False, edgecolor='red', linewidth=2, linestyle=':')
    ax.add_patch(rect)

# Plot predicted boxes (green)
for box, score, label in zip(final_boxes.cpu().numpy(), final_scores.cpu().numpy(), final_labels.cpu().numpy()):
    x1, y1, x2, y2 = box
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                         fill=False, edgecolor='green', linewidth=2)
    ax.add_patch(rect)
    # Map the 0-indexed label back to the original COCO category ID for display
    original_coco_id = label_to_coco_id.get(label.item(), 'N/A')
    label_text = f'Pred: {original_coco_id} ({score:.2f})'
    ax.text(x1, y1 - 5, label_text, bbox=dict(facecolor='green', alpha=0.7), fontsize=9, color='white')

plt.title(f'Image {idx} - Ground Truth (Red, Dashed) and Predicted Boxes (Green)')
plt.axis('off')
plt.show()

# Set model back to training mode if needed for further training
backbone.train()
cls_head.train()
bbox_head.train()

# %%



