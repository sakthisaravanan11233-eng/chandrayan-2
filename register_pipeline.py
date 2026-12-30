"""
Production Chandrayaan-2 Planetary Image Co-Registration CLI Pipeline.
Executes end-to-end multi-modal, sun-angle-invariant, sub-pixel alignment:
1. Multi-modal feature preparation (Reflectance + Topography + Photometric angles)
2. DeepLabV3+ semantic inference & 128-D dense descriptor extraction
3. Morphology-guided keypoint detection (crater rims/ridges, shadow rejection)
4. Mutual nearest-neighbor descriptor matching
5. MAGSAC++ robust geometric transformation estimation
6. Local phase correlation sub-pixel refinement (< 0.1 pixel accuracy)
7. Quantitative metrics reporting (RMSE in px and meters, spatial uniformity)
8. Diagnostic visualization generation
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import yaml
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from chandrayaan_dl.models.custom_deeplabv3p import DeepLabV3Plus
from chandrayaan_dl.models.feature_extractor import sample_keypoint_descriptors
from chandrayaan_dl.registration.keypoint_matcher import MorphologyGuidedKeypointDetector, KeypointMatcher
from chandrayaan_dl.registration.subpixel_refiner import SubPixelRegistrationEngine
from chandrayaan_dl.registration.metrics import evaluate_registration
from chandrayaan_dl.dataset.geotiff_io import PlanetaryGeoTIFF, save_geotiff
from chandrayaan_dl.utils.helpers import compute_slope_and_aspect, lommel_seeliger_reflectance, robust_percentile_norm
from chandrayaan_dl.utils.visualization import plot_matches, plot_registration_overlay, plot_subpixel_vector_field


def build_6ch_tensor(
    img: np.ndarray,
    sun_azimuth_deg: float = 65.0,
    sun_elevation_deg: float = 45.0,
    cell_size_m: float = 5.48
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """Prepares the 6-channel multi-modal tensor from an input reflectance raster."""
    norm_img = np.ascontiguousarray(robust_percentile_norm(img), dtype=np.float32)
    h, w = norm_img.shape
    
    # Estimate relative elevation via gradient integration
    gx = cv2.Sobel(norm_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm_img, cv2.CV_32F, 0, 1, ksize=3)
    dem_raw = (np.cumsum(gy, axis=0) + np.cumsum(gx, axis=1)) * 0.05
    dem = np.ascontiguousarray(robust_percentile_norm(dem_raw) * 100.0, dtype=np.float32)
    
    slope, aspect = compute_slope_and_aspect(dem, cell_size=cell_size_m)
    sun_zenith_rad = np.radians(90.0 - sun_elevation_deg)
    sun_azimuth_rad = np.radians(sun_azimuth_deg)
    relief = lommel_seeliger_reflectance(slope, aspect, sun_zenith_rad, sun_azimuth_rad)
    
    solar_inc_cos = np.full((h, w), np.cos(sun_zenith_rad), dtype=np.float32)
    solar_az_sin = np.full((h, w), np.sin(sun_azimuth_rad), dtype=np.float32)
    
    stack = np.stack([
        norm_img,
        np.clip(slope / (np.pi / 2.0), 0.0, 1.0).astype(np.float32),
        robust_percentile_norm(dem),
        relief,
        solar_inc_cos,
        solar_az_sin
    ], axis=-1).astype(np.float32)
    
    tensor = torch.from_numpy(stack).permute(2, 0, 1).unsqueeze(0).float()
    return tensor, norm_img, dem, slope


def run_registration(
    ref_img: np.ndarray,
    target_img: np.ndarray,
    model: DeepLabV3Plus,
    device: torch.device,
    config: dict,
    ref_sun_az: float = 65.0,
    ref_sun_el: float = 45.0,
    target_sun_az: float = 120.0,
    target_sun_el: float = 25.0,
    output_dir: str = "registration_outputs"
) -> dict:
    """Executes end-to-end registration on an image pair."""
    os.makedirs(output_dir, exist_ok=True)
    pixel_res_m = config.get("registration", {}).get("pixel_resolution_m", 5.48)
    
    # 1. Prepare 6-channel tensors
    ref_t, ref_norm, _, _ = build_6ch_tensor(ref_img, ref_sun_az, ref_sun_el, pixel_res_m)
    tgt_t, tgt_norm, _, _ = build_6ch_tensor(target_img, target_sun_az, target_sun_el, pixel_res_m)
    
    # 2. DeepLabV3+ Forward Inference
    model.eval()
    with torch.no_grad():
        ref_logits, ref_desc = model(ref_t.to(device))
        tgt_logits, tgt_desc = model(tgt_t.to(device))
        
        ref_probs = F.softmax(ref_logits, dim=1).squeeze(0).cpu().numpy()
        tgt_probs = F.softmax(tgt_logits, dim=1).squeeze(0).cpu().numpy()
        
    # 3. Morphology-Guided Keypoint Detection
    detector = MorphologyGuidedKeypointDetector(
        min_response=config["registration"].get("min_response", 0.05),
        max_keypoints=config["registration"].get("max_keypoints", 1500)
    )
    kps1 = detector.detect(ref_probs, ref_norm)
    kps2 = detector.detect(tgt_probs, tgt_norm)
    
    print(f"[Keypoints] Reference: {len(kps1)} | Target: {len(kps2)}")
    if len(kps1) == 0 or len(kps2) == 0:
        return {"status": "FAILED", "reason": "Zero keypoints detected"}

    # 4. Dense Descriptor Sampling
    desc1 = sample_keypoint_descriptors(ref_desc, kps1, ref_norm.shape)
    desc2 = sample_keypoint_descriptors(tgt_desc, kps2, tgt_norm.shape)
    
    # 5. Matching with Cross-Check
    matcher = KeypointMatcher(
        ratio_threshold=config["registration"].get("match_ratio_thresh", 0.85),
        cross_check=config["registration"].get("cross_check", True)
    )
    matched_pts1, matched_pts2, match_dists = matcher.match(desc1, desc2, kps1, kps2)
    print(f"[Matches] Mutual nearest neighbor matches: {len(matched_pts1)}")
    if len(matched_pts1) < 4:
        return {"status": "FAILED", "reason": f"Insufficient matches ({len(matched_pts1)})"}

    # 6. Outlier Rejection & Sub-Pixel Refinement
    subpixel_engine = SubPixelRegistrationEngine(
        ransac_method=config["registration"]["ransac"].get("method", "MAGSAC"),
        reproj_thresh=config["registration"]["ransac"].get("reproj_threshold", 3.0),
        patch_size=config["registration"]["subpixel"].get("patch_size", 33),
        model_type="homography"
    )
    
    reg_result = subpixel_engine.register(ref_norm, tgt_norm, matched_pts1, matched_pts2)
    if not reg_result["success"]:
        return {"status": "FAILED", "reason": "RANSAC failed to find valid model"}

    H_matrix = reg_result["transform"]
    inlier_mask = reg_result["inliers"]
    refined_pts2 = reg_result["refined_pts2"]
    displacements = reg_result["displacements"]
    
    # 7. Warp Target Image to Reference Frame
    h, w = ref_norm.shape
    tgt_norm_f32 = np.ascontiguousarray(tgt_norm, dtype=np.float32)
    warped_target = cv2.warpPerspective(tgt_norm_f32, H_matrix, (w, h), flags=cv2.INTER_LANCZOS4)
    save_geotiff(os.path.join(output_dir, "registered_target.tif"), warped_target)

    # 8. Compute Quantitative Planetary Metrics
    eval_report = evaluate_registration(
        matched_pts1, refined_pts2, inlier_mask, H_matrix,
        img_shape=(h, w), pixel_resolution_m=pixel_res_m, model_type="homography"
    )

    # 9. Generate Diagnostic Visualizations
    plot_matches(
        ref_norm, tgt_norm, matched_pts1, matched_pts2, inlier_mask,
        save_path=os.path.join(output_dir, "feature_matches.png")
    )
    plt.close()
    
    plot_registration_overlay(
        ref_norm, warped_target,
        save_path=os.path.join(output_dir, "registration_overlay.png")
    )
    plt.close()

    if np.sum(inlier_mask) > 0:
        plot_subpixel_vector_field(
            matched_pts1[inlier_mask], displacements[inlier_mask], (h, w),
            save_path=os.path.join(output_dir, "subpixel_displacement_field.png")
        )
        plt.close()

    eval_report["transform_matrix"] = H_matrix.tolist()
    eval_report["warped_target"] = warped_target
    return eval_report


def main():
    parser = argparse.ArgumentParser(description="Run Chandrayaan-2 Registration Pipeline")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_deeplabv3p_chandrayaan.pt")
    parser.add_argument("--ref-img", type=str, required=True, help="Path to reference image (PNG/TIFF)")
    parser.add_argument("--tgt-img", type=str, required=True, help="Path to target image (PNG/TIFF)")
    parser.add_argument("--output-dir", type=str, default="registration_outputs")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Model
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
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"[Model] Checkpoint loaded from: {args.checkpoint}")

    # Load input rasters (supports GeoTIFF or standard image formats)
    if args.ref_img.lower().endswith((".tif", ".tiff")):
        with PlanetaryGeoTIFF(args.ref_img) as g1:
            ref_img = g1.read_full(band=1)
    else:
        ref_img = cv2.imread(args.ref_img, cv2.IMREAD_GRAYSCALE)
        
    if args.tgt_img.lower().endswith((".tif", ".tiff")):
        with PlanetaryGeoTIFF(args.tgt_img) as g2:
            tgt_img = g2.read_full(band=1)
    else:
        tgt_img = cv2.imread(args.tgt_img, cv2.IMREAD_GRAYSCALE)
    
    ref_img = np.ascontiguousarray(ref_img, dtype=np.float32)
    tgt_img = np.ascontiguousarray(tgt_img, dtype=np.float32)
    
    report = run_registration(ref_img, tgt_img, model, device, config, output_dir=args.output_dir)
    
    print("\n=======================================================")
    print(" Chandrayaan-2 Co-Registration Evaluation Report")
    print("=======================================================")
    print(f" Status                      : {report['status']}")
    print(f" Total Matches               : {report.get('total_matches')}")
    print(f" Inliers                     : {report.get('inlier_count')} ({report.get('inlier_ratio', 0.0):.1%})")
    print(f" RMSE (Pixels)               : {report.get('rmse_pixels', 0.0):.4f} px")
    print(f" RMSE (Ground Meters)        : {report.get('rmse_meters', 0.0):.4f} m (GSD = {report.get('pixel_resolution_m')}m)")
    print(f" MAE (Pixels)                : {report.get('mae_pixels', 0.0):.4f} px")
    print(f" 95th Percentile Error       : {report.get('p95_error_pixels', 0.0):.4f} px")
    print(f" Spatial Uniformity Score    : {report.get('spatial_distribution_score', 0.0):.4f} / 1.000")
    print(f" Output Visuals Saved To     : {args.output_dir}/")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
