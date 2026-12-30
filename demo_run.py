"""
End-to-End Demonstration Script for Chandrayaan-2 Planetary Image Registration (ID26166).
Uses the real ISRO Chandrayaan-2 TMC-2 data in dataSET/:
1. Reads 16-bit raster & PDS4 XML metadata via PDS4Product memmap
2. Crops a rich lunar impact crater field
3. Simulates challenging planetary registration conditions:
   - Severe sun angle change (low sun elevation 18° vs 51°, shifted azimuth)
   - Deep cast shadows and inverted illumination gradients
   - Multi-scale geometric perspective warp (orbital tilt + scale change)
4. Executes DeepLabV3+ multi-modal inference, morphology-guided keypoint extraction,
   dense descriptor matching, MAGSAC++ outlier rejection, and sub-pixel phase correlation.
5. Computes quantitative metrics (RMSE in px and meters, inliers, spatial uniformity)
6. Outputs diagnostic plots to demo_results/
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import yaml
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt

from chandrayaan_dl.dataset.pds4_parser import PDS4Product
from chandrayaan_dl.dataset.augmentations import cast_synthetic_shadows, apply_dynamic_clahe, apply_gamma_jitter
from chandrayaan_dl.models.custom_deeplabv3p import DeepLabV3Plus
from register_pipeline import run_registration


def main():
    print("\n" + "="*70)
    print(" Chandrayaan-2 DeepLabV3+ Planetary Registration Demonstration")
    print(" Hackathon / Project ID26166")
    print("="*70 + "\n")

    output_dir = "demo_results"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Real Chandrayaan-2 PDS4 Product
    xml_path = "dataSET/data/calibrated/20260813/ch2_tmc_ncn_20260813T1023298745_d_img_d18.xml"
    if not os.path.exists(xml_path):
        # Search for any XML
        for root, _, files in os.walk("dataSET"):
            for f in files:
                if f.endswith(".xml") and "brw" not in f and "grd" not in f:
                    xml_path = os.path.join(root, f)
                    break

    print(f"[*] Loading ISRO PDS4 Product: {xml_path}")
    product = PDS4Product(xml_path)
    lines = product.metadata.get("lines", 147741)
    samples = product.metadata.get("samples", 4000)
    res_m = product.metadata.get("pixel_resolution", 5.48)
    sun_az = product.metadata.get("sun_azimuth", 69.6)
    sun_el = product.metadata.get("sun_elevation", 50.8)
    
    print(f"    - Swath Dimensions : {lines:,} lines x {samples:,} samples (16-bit unsigned)")
    print(f"    - GSD Resolution   : {res_m} m/pixel")
    print(f"    - Solar Azimuth    : {sun_az:.2f}° | Solar Elevation: {sun_el:.2f}°")
    print(f"    - Solar Incidence  : {90.0 - sun_el:.2f}°\n")

    # 2. Extract Lunar Impact Crater Tile (768 x 768)
    tile_h, tile_w = 768, 768
    crop_r = 1200
    crop_c = 800
    print(f"[*] Extracting high-texture lunar crater patch at (Row={crop_r}, Col={crop_c})...")
    raw_tile = product.read_tile(crop_r, crop_c, tile_h, tile_w)
    
    # Normalize to [0, 1]
    p1, p99 = np.percentile(raw_tile, (2, 98))
    ref_image = np.clip((raw_tile - p1) / (p99 - p1 + 1e-6), 0.0, 1.0).astype(np.float32)

    # 3. Synthesize Multi-Modal / Multi-Illumination Target Pair
    print("[*] Generating multi-modal target with severe sun angle transitions & perspective tilt...")
    target_sun_el = 16.0
    target_sun_az = (sun_az + 130.0) % 360.0
    
    # Estimate relative elevation for shadowing
    ref_image = np.ascontiguousarray(ref_image, dtype=np.float32)
    gx = cv2.Sobel(ref_image, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(ref_image, cv2.CV_32F, 0, 1)
    dem = (np.cumsum(gy, axis=0) + np.cumsum(gx, axis=1)) * 0.05
    dem = np.ascontiguousarray((dem - dem.min()) / (dem.max() - dem.min() + 1e-6) * 80.0, dtype=np.float32)

    # Cast extreme directional shadows
    shadowed = cast_synthetic_shadows(ref_image, dem, target_sun_el, target_sun_az, shadow_darkness=0.92)
    shadowed = apply_gamma_jitter(shadowed, gamma_min=1.4, gamma_max=1.8)
    shadowed = apply_dynamic_clahe(shadowed, clip_limit=2.5)

    # Ground-truth geometric transformation (Homography)
    angle_rad = np.radians(5.5)
    scale = 1.06
    tx, ty = 22.0, -15.0
    center = (tile_w / 2.0, tile_h / 2.0)
    M_rot = cv2.getRotationMatrix2D(center, np.degrees(angle_rad), scale)
    M_rot[0, 2] += tx
    M_rot[1, 2] += ty
    
    H_ground_truth = np.eye(3, dtype=np.float32)
    H_ground_truth[:2, :] = M_rot
    # Add slight perspective tilt
    H_ground_truth[2, 0] = 0.00008
    H_ground_truth[2, 1] = -0.00005

    shadowed_f32 = np.ascontiguousarray(shadowed, dtype=np.float32)
    target_image = cv2.warpPerspective(shadowed_f32, H_ground_truth, (tile_w, tile_h), flags=cv2.INTER_LANCZOS4)

    # Save original test pairs (both PNG and GeoTIFF)
    cv2.imwrite(os.path.join(output_dir, "ref_lunar_tile.png"), (ref_image * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(output_dir, "target_shadowed_warped.png"), (target_image * 255).astype(np.uint8))
    from chandrayaan_dl.dataset.geotiff_io import save_geotiff
    save_geotiff(os.path.join(output_dir, "ref_lunar_tile.tif"), ref_image)
    save_geotiff(os.path.join(output_dir, "target_shadowed_warped.tif"), target_image)

    # 4. Initialize DeepLabV3+ Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Initializing Multi-Modal DeepLabV3+ on device: {device}")
    with open("configs/default_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    m_cfg = config["model"]
    model = DeepLabV3Plus(
        in_channels=m_cfg["in_channels"],
        num_classes=m_cfg["num_classes"],
        embedding_dim=m_cfg["embedding_dim"],
        backbone="resnet50",
        aspp_dilations=[6, 12, 18, 24],
        pretrained=True
    ).to(device)

    ckpt_path = "checkpoints/best_deeplabv3p_chandrayaan.pt"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
        print(f"[*] Loaded trained checkpoint: {ckpt_path}")

    # 5. Execute End-to-End Registration Pipeline
    print("[*] Executing DeepLabV3+ inference & Sub-Pixel registration...")
    report = run_registration(
        ref_img=ref_image,
        target_img=target_image,
        model=model,
        device=device,
        config=config,
        ref_sun_az=sun_az,
        ref_sun_el=sun_el,
        target_sun_az=target_sun_az,
        target_sun_el=target_sun_el,
        output_dir=output_dir
    )

    # 6. Display Performance Summary
    print("\n" + "="*70)
    print(" REGISTRATION RESULTS & ACCURACY BENCHMARK (ID26166)")
    print("="*70)
    print(f" Status                      : {report.get('status', 'UNKNOWN')}")
    if report.get("status") == "SUCCESS":
        print(f" Total Candidate Matches     : {report.get('total_matches')}")
        print(f" Robust Inliers              : {report.get('inlier_count')} ({report.get('inlier_ratio', 0.0):.1%})")
        print(f" Root Mean Square Error      : {report.get('rmse_pixels', 0.0):.4f} pixels")
        print(f" Physical Planetary Accuracy : {report.get('rmse_meters', 0.0):.4f} meters (Chandrayaan-2 TMC-2 GSD = {res_m}m)")
        print(f" Mean Absolute Error (MAE)   : {report.get('mae_pixels', 0.0):.4f} pixels ({report.get('mae_meters', 0.0):.4f} m)")
        print(f" 95th Percentile Error       : {report.get('p95_error_pixels', 0.0):.4f} pixels")
        print(f" Spatial Uniformity Score    : {report.get('spatial_distribution_score', 0.0):.4f} / 1.000")
    else:
        print(f" Reason                      : {report.get('reason', 'N/A')}")
    print("="*70)
    print(f"[+] All diagnostic visuals and verification plots generated in: {output_dir}/")
    print(f"    - feature_matches.png           (Inlier vs outlier correspondence lines)")
    print(f"    - registration_overlay.png      (Checkerboard & false-color anaglyph)")
    print(f"    - subpixel_displacement_field.png (Sub-pixel quiver vector residuals)\n")


if __name__ == "__main__":
    main()
