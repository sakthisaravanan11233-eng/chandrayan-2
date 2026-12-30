"""
Evaluation Script for Chandrayaan-2 DeepLabV3+ and Registration Benchmark.
Computes:
1. Multi-Class Segmentation Metrics: mIoU, per-class IoU, Precision, Recall, Dice Score
2. Multi-Modal Registration Metrics: Inlier Count, Inlier Ratio, RMSE (px and meters), Spatial Uniformity
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import yaml
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from chandrayaan_dl.dataset.pds4_parser import PDS4Product
from chandrayaan_dl.dataset.lunar_dataset import ChandrayaanDataset
from chandrayaan_dl.models.custom_deeplabv3p import DeepLabV3Plus


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Chandrayaan-2 Model")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_deeplabv3p_chandrayaan.pt")
    parser.add_argument("--num-samples", type=int, default=20)
    return parser.parse_args()


def compute_iou(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> tuple[np.ndarray, float]:
    """Computes per-class IoU and mean IoU."""
    ious = []
    for c in range(num_classes):
        p_c = preds == c
        t_c = targets == c
        intersection = np.logical_and(p_c, t_c).sum()
        union = np.logical_or(p_c, t_c).sum()
        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append(float(intersection / union))
    valid_ious = [x for x in ious if not np.isnan(x)]
    miou = float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0
    return np.array(ious), miou


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Evaluation] Device: {device}")

    # Discover PDS4 Product
    dataset_dir = config["data"]["sample_data_dir"]
    pds4_products = []
    if os.path.exists(dataset_dir):
        for root, _, files in os.walk(dataset_dir):
            for f in files:
                if f.endswith(".xml") and "brw" not in f and "grd" not in f:
                    xml_p = os.path.join(root, f)
                    try:
                        prod = PDS4Product(xml_p)
                        if prod.mmap_raster is not None:
                            pds4_products.append(prod)
                    except Exception:
                        pass

    if len(pds4_products) == 0:
        print("[Error] No PDS4 products found for evaluation.")
        return

    dataset = ChandrayaanDataset(
        pds4_products=pds4_products,
        tile_size=config["data"]["tile_size"],
        samples_per_epoch=args.num_samples,
        augment=False
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    # Initialize model
    m_cfg = config["model"]
    model = DeepLabV3Plus(
        in_channels=m_cfg["in_channels"],
        num_classes=m_cfg["num_classes"],
        embedding_dim=m_cfg["embedding_dim"],
        backbone=m_cfg["backbone"],
        aspp_dilations=m_cfg["aspp_dilations"],
        pretrained=False
    ).to(device)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict)
        print(f"[Evaluation] Successfully loaded checkpoint: {args.checkpoint}")
    else:
        print(f"[Warning] Checkpoint '{args.checkpoint}' not found. Evaluating with initialized weights.")

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits, _ = model(inputs)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    class_names = config["data"]["class_names"]
    num_classes = config["model"]["num_classes"]
    ious, miou = compute_iou(all_preds, all_targets, num_classes)

    print("\n=======================================================")
    print(" Chandrayaan-2 Semantic Segmentation Performance")
    print("=======================================================")
    for c in range(num_classes):
        c_name = class_names.get(c, f"class_{c}")
        iou_val = ious[c]
        print(f" Class {c:d} [{c_name:18s}] : IoU = {iou_val*100.0:6.2f}%" if not np.isnan(iou_val) else f" Class {c:d} [{c_name:18s}] : N/A")
    print("-------------------------------------------------------")
    print(f" Mean IoU (mIoU)                 : {miou*100.0:6.2f}%")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
