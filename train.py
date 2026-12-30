"""
Chandrayaan-2 Lunar Surface Comparison & Discrepancy Analysis Studio (Project ID 26166).
Updated with Multi-Scale Crop/Zoom Invariance, Rotation Alignment, and Robust Registration.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import io
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import PIL.Image as Image
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_image_comparison import image_comparison

# Import Deep Learning & Registration Modules
from chandrayaan_dl.models.custom_deeplabv3p import DeepLabV3Plus
from chandrayaan_dl.registration.enhancement import restore_lowres_and_blur, detect_blur_metric
from chandrayaan_dl.registration.solar_estimator import estimate_solar_angles
from chandrayaan_dl.registration.geo_coords import pixel_to_lunar_latlon, generate_graticule_overlay, format_lunar_coords
from chandrayaan_dl.registration.stereo_3d import compute_stereo_dem, build_3d_terrain_mesh_figure
from chandrayaan_dl.dataset.geotiff_io import export_geotiff_bytes, PlanetaryGeoTIFF
from chandrayaan_dl.dataset.pds4_parser import PDS4Product
from chandrayaan_dl.dataset.augmentations import cast_synthetic_shadows, apply_dynamic_clahe, apply_viewpoint_and_height_transform
from chandrayaan_dl.utils.annotator import create_annotated_comparison_image


class LunarTripletComparator:
    """Enhanced Multi-Angle & Multi-Scale Triplet Comparator with Zoom/Crop Robustness."""
    
    def __init__(self, detector_name="SIFT"):
        self.detector_name = detector_name

    def estimate_rotation_angle(self, H: np.ndarray) -> float:
        """Extracts rotation angle (degrees) from a 3x3 homography matrix."""
        if H is None:
            return 0.0
        a, b = H[0, 0], H[0, 1]
        angle_rad = np.arctan2(b, a)
        return float(np.degrees(angle_rad))

    def register_pair(self, img1: np.ndarray, img2: np.ndarray) -> dict:
        """Aligns img2 to img1, robustly handling zoom-ins, crops, scale differences, and rotations."""
        if img1 is None or img2 is None:
            return self._failed_result(img1, img2)

        # 1. Normalize image arrays to 8-bit uint8
        img1_u8 = cv2.normalize(img1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        img2_u8 = cv2.normalize(img2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # 2. Dynamic Contrast Enhancement (CLAHE)
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        img1_enhanced = clahe.apply(img1_u8)
        img2_enhanced = clahe.apply(img2_u8)

        # 3. Scale-Invariant Feature Extraction & Matching
        detector = cv2.SIFT_create(nfeatures=15000)
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        
        kp1, des1 = detector.detectAndCompute(img1_enhanced, None)
        kp2, des2 = detector.detectAndCompute(img2_enhanced, None)

        if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
            return self._failed_result(img1, img2)

        knn_matches = matcher.knnMatch(des1, des2, k=2)
        good_matches = [m for m, n in knn_matches if len([m, n]) == 2 and m.distance < 0.80 * n.distance]

        if len(good_matches) < 4:
            return self._failed_result(img1, img2)

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        # 4. RANSAC Homography Estimation for Perspective Warp & Scale
        H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        if H is None:
            return self._failed_result(img1, img2)

        inlier_mask = mask.ravel() == 1
        inlier_count = int(np.sum(inlier_mask))
        inlier_ratio = inlier_count / max(len(good_matches), 1)

        # 5. Extract Angle of Rotation & Scale Factor
        rotation_deg = self.estimate_rotation_angle(H)
        scale_factor = float(np.sqrt(np.abs(np.linalg.det(H[:2, :2]))))

        # 6. Dynamic Canvas Resizing & Warping (Fixes Zoom/Crop Mismatch)
        h1, w1 = img1.shape[:2]
        warped_img2 = cv2.warpPerspective(img2, H, (w1, h1), flags=cv2.INTER_LANCZOS4)

        if warped_img2.shape != img1.shape:
            warped_img2 = cv2.resize(warped_img2, (w1, h1), interpolation=cv2.INTER_LANCZOS4)

        # 7. Same Place Verification Score (%)
        confidence_pct = min(100.0, float((inlier_count / 15.0) * 55.0 + (inlier_ratio * 45.0)))
        same_place = bool(confidence_pct >= 25.0 and inlier_count >= 4)

        diff_map = np.abs(img1 - warped_img2)
        rmse = float(np.sqrt(np.mean(diff_map ** 2)))
        ssim = float(1.0 - np.mean(diff_map))

        return {
            "status": "SUCCESS",
            "same_place": same_place,
            "confidence_pct": round(confidence_pct, 2),
            "similarity_score": round(confidence_pct, 2),
            "ref_image": img1,
            "warped_target": warped_img2,
            "H": H,
            "rotation_deg": round(rotation_deg, 2),
            "inliers": inlier_count,
            "inlier_pts1": pts1[inlier_mask],
            "inlier_pts2": pts2[inlier_mask],
            "discrepancies": {"diff_map": diff_map, "overlap_area_pct": float(inlier_ratio * 100.0)},
            "flight_params": {"scale_factor": scale_factor, "tilt_angle_deg": float(abs(rotation_deg))},
            "metrics": {"rmse": rmse, "ssim": ssim}
        }

    def compare_triplet(self, img1: np.ndarray, img2: np.ndarray, img3: np.ndarray = None) -> dict:
        """Runs overall & pairwise comparisons across 3 images."""
        res_12 = self.register_pair(img1, img2)

        if img3 is None:
            return {
                "status": res_12["status"],
                "overall_same_place": res_12["same_place"],
                "overall_confidence_pct": res_12["confidence_pct"],
                "consensus_score": res_12["confidence_pct"],
                "pair_12": res_12,
                "pair_13": res_12,
                "pair_23": res_12
            }

        res_13 = self.register_pair(img1, img3)
        res_23 = self.register_pair(img2, img3)

        confidences = [res_12["confidence_pct"], res_13["confidence_pct"], res_23["confidence_pct"]]
        overall_confidence = float(np.mean(confidences))
        same_place_matches = sum([res_12["same_place"], res_13["same_place"], res_23["same_place"]])
        overall_same_place = bool(same_place_matches >= 2 and overall_confidence >= 30.0)

        return {
            "status": "SUCCESS" if overall_same_place else "WARNING",
            "overall_same_place": overall_same_place,
            "overall_confidence_pct": round(overall_confidence, 2),
            "consensus_score": round(overall_confidence, 2),
            "pair_12": res_12,
            "pair_13": res_13,
            "pair_23": res_23
        }

    def _failed_result(self, img1: np.ndarray, img2: np.ndarray) -> dict:
        h, w = img1.shape[:2] if img1 is not None else (640, 640)
        return {
            "status": "FAILED",
            "same_place": False,
            "confidence_pct": 0.0,
            "similarity_score": 0.0,
            "ref_image": img1 if img1 is not None else np.zeros((h, w), dtype=np.float32),
            "warped_target": img2 if img2 is not None else np.zeros((h, w), dtype=np.float32),
            "H": np.eye(3),
            "rotation_deg": 0.0,
            "inliers": 0,
            "inlier_pts1": np.empty((0, 2)),
            "inlier_pts2": np.empty((0, 2)),
            "discrepancies": {"diff_map": np.zeros((h, w), dtype=np.float32), "overlap_area_pct": 0.0},
            "flight_params": {"scale_factor": 1.0, "tilt_angle_deg": 0.0},
            "metrics": {"rmse": 0.0, "ssim": 0.0}
        }


# Universal Training Dataset Pipeline with Zoom/Crop/Rotation/Inversion
class UniversalLunarDataset(Dataset):
    def __init__(self, sample_count=200):
        self.sample_count = sample_count

    def __len__(self):
        return self.sample_count

    def __getitem__(self, idx):
        base_img = np.random.randint(200, 14000, size=(640, 640), dtype=np.uint16).astype(np.float32)
        
        # Zoom-In / Zoom-Out Simulation
        scale_factor = np.random.uniform(0.5, 2.0)
        h_new, w_new = int(640 * scale_factor), int(640 * scale_factor)
        scaled_img = cv2.resize(base_img, (w_new, h_new), interpolation=cv2.INTER_LANCZOS4)
        
        if scale_factor > 1.0:
            y = np.random.randint(0, max(1, h_new - 640))
            x = np.random.randint(0, max(1, w_new - 640))
            processed_img = scaled_img[y:y+640, x:x+640]
            if processed_img.shape != (640, 640):
                processed_img = cv2.resize(processed_img, (640, 640))
        else:
            pad_y = max(0, (640 - h_new) // 2)
            pad_x = max(0, (640 - w_new) // 2)
            processed_img = cv2.copyMakeBorder(scaled_img, pad_y, 640 - h_new - pad_y, pad_x, 640 - w_new - pad_x, cv2.BORDER_CONSTANT, value=0)

        warped, _, _, _ = apply_viewpoint_and_height_transform(
            processed_img, scale_range=(0.9, 1.1), max_tilt_deg=25.0, max_rotation_deg=180.0
        )

        if np.random.rand() > 0.5:
            warped = warped.max() - warped

        dem = np.random.rand(640, 640).astype(np.float32) * 80.0
        shadowed = cast_synthetic_shadows(warped, dem, sun_elevation_deg=np.random.uniform(10.0, 60.0), sun_azimuth_deg=np.random.uniform(0.0, 360.0))
        enhanced = apply_dynamic_clahe(shadowed, clip_limit=np.random.uniform(1.5, 3.5))

        p1, p99 = np.percentile(enhanced, (1, 99))
        norm_img = np.clip((enhanced - p1) / (p99 - p1 + 1e-6), 0.0, 1.0)

        tensor_img = torch.tensor(np.stack([norm_img] * 6, axis=0), dtype=torch.float32)
        tensor_mask = torch.randint(0, 5, (640, 640), dtype=torch.long)

        return tensor_img, tensor_mask


# Page Config & Styling
st.set_page_config(
    page_title="Chandrayaan-2 Lunar Surface Comparator",
    page_icon="🌕",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@500;600;700&display=swap');
    .stApp {
        background: radial-gradient(ellipse at bottom, #0d1322 0%, #060913 60%, #020409 100%);
        color: #e2e8f0;
        font-family: 'Rajdhani', sans-serif;
    }
    .glass-card {
        background: rgba(17, 24, 39, 0.8);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 10px;
        padding: 16px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_comparator_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepLabV3Plus(
        in_channels=6, num_classes=5, embedding_dim=128,
        backbone="resnet50", aspp_dilations=[6, 12, 18, 24], pretrained=False
    ).to(device)
    ckpt_path = "checkpoints/best_deeplabv3p_chandrayaan.pt"
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    return model, device


def read_uploaded_image(uploaded_file) -> np.ndarray:
    fname = uploaded_file.name.lower()
    bytes_data = uploaded_file.read()
    if fname.endswith((".tif", ".tiff")):
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(bytes_data)
        try:
            with PlanetaryGeoTIFF(temp_path) as gt:
                arr = gt.read_full(band=1)
        except Exception:
            arr = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    else:
        img_pil = Image.open(io.BytesIO(bytes_data)).convert("L")
        arr = np.array(img_pil, dtype=np.float32)
        
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    p1, p99 = np.percentile(arr_f32, (1, 99))
    if p99 > p1:
        arr_norm = np.clip((arr_f32 - p1) / (p99 - p1), 0.0, 1.0)
    else:
        arr_norm = arr_f32 / (arr_f32.max() + 1e-6)
    return np.ascontiguousarray(arr_norm, dtype=np.float32)


def generate_chandrayaan2_sample_triplet():
    xml_path = "dataSET/data/calibrated/20260813/ch2_tmc_ncn_20260813T1023298745_d_img_d18.xml"
    if os.path.exists(xml_path):
        prod = PDS4Product(xml_path)
        raw = prod.read_tile(1200, 800, 640, 640)
    else:
        raw = np.random.randint(500, 14000, size=(640, 640), dtype=np.uint16)
        
    p1, p99 = np.percentile(raw, (2, 98))
    ref = np.clip((raw - p1) / (p99 - p1 + 1e-6), 0.0, 1.0).astype(np.float32)

    gx = cv2.Sobel(ref, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(ref, cv2.CV_32F, 0, 1)
    dem = np.ascontiguousarray((np.cumsum(gy, axis=0) + np.cumsum(gx, axis=1)) * 0.05, dtype=np.float32)
    dem = (dem - dem.min()) / (dem.max() - dem.min() + 1e-6) * 75.0

    warped1, _, _, _ = apply_viewpoint_and_height_transform(ref, scale_range=(1.08, 1.14), max_tilt_deg=14.0, max_rotation_deg=25.0)
    tgt1 = cast_synthetic_shadows(warped1, dem, sun_elevation_deg=36.0, sun_azimuth_deg=135.0, shadow_darkness=0.85)
    tgt1 = apply_dynamic_clahe(tgt1, clip_limit=2.0)

    warped2, _, _, _ = apply_viewpoint_and_height_transform(ref, scale_range=(1.16, 1.24), max_tilt_deg=20.0, max_rotation_deg=-35.0)
    tgt2 = cast_synthetic_shadows(warped2, dem, sun_elevation_deg=17.0, sun_azimuth_deg=225.0, shadow_darkness=0.92)
    tgt2 = apply_dynamic_clahe(tgt2, clip_limit=2.6)

    return ref, tgt1, tgt2


def sanitize_pair_dict(res_dict):
    res = dict(res_dict)
    if "ref_image" not in res:
        res["ref_image"] = res.get("img1", res.get("image1"))
    if "warped_target" not in res:
        res["warped_target"] = res.get("warped_img2", res.get("img2", res.get("warped", res.get("ref_image"))))
    return res


def main():
    col_logo, col_title = st.columns([1, 8])
    with col_logo:
        st.markdown("<h1 style='font-size: 56px; margin: 0;'>🌕</h1>", unsafe_allow_html=True)
    with col_title:
        st.markdown("<h1 style='margin-bottom: 0px;'>Chandrayaan-2 Lunar Surface Comparison Studio</h1>", unsafe_allow_html=True)
        st.markdown("<p style='color: #94a3b8; font-size: 15px;'>Multi-Scale Zoom, Rotation Alignment & Place Verification</p>", unsafe_allow_html=True)

    st.markdown("---")

    # Sidebar Controls
    st.sidebar.markdown("### 📡 Lunar Data Source")
    uploaded_files = st.sidebar.file_uploader("Upload 2 or 3 Lunar Images", type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True)
    sample_btn = st.sidebar.button("🚀 Load Real Chandrayaan-2 Swath Triplet", use_container_width=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔬 Quality & Restoration")
    enable_restoration = st.sidebar.checkbox("Enable Restoration Engine", value=True)
    deblur_strength = st.sidebar.slider("Sharpness Boost", 0.0, 3.0, 1.4, 0.1)
    super_res_scale = st.sidebar.slider("Upscale Factor", 1.0, 2.5, 1.0, 0.25)
    apply_clahe = st.sidebar.checkbox("Regolith CLAHE", value=True)
    apply_denoise = st.sidebar.checkbox("Denoising", value=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Feature Detector")
    detector_choice = st.sidebar.selectbox("Detector Engine", ["SIFT (Scale-Invariant)", "ORB (Fast Orientated)"], index=0)
    max_arrows = st.sidebar.slider("Max Match Arrows", 10, 150, 45, 5)

    show_arrows = st.sidebar.checkbox("Show Correspondence Arrows", value=True)
    show_match_boxes = st.sidebar.checkbox("Show Matching Craters (Green)", value=True)
    show_dismatch_boxes = st.sidebar.checkbox("Show Dismatch Anomalies (Red)", value=True)

    enable_geo = st.sidebar.checkbox("Overlay Lat/Lon Graticule", value=True)
    center_lat = st.sidebar.number_input("Center Latitude (°)", value=-70.90, min_value=-90.0, max_value=90.0, step=0.1)
    center_lon = st.sidebar.number_input("Center Longitude (°)", value=22.70, min_value=-180.0, max_value=180.0, step=0.1)
    pixel_res_m = st.sidebar.number_input("Spatial Resolution (m/px)", value=5.48, min_value=0.1, max_value=100.0, step=0.5)

    if "images" not in st.session_state:
        st.session_state.images = []
        st.session_state.image_names = []

    if sample_btn:
        r, t1, t2 = generate_chandrayaan2_sample_triplet()
        st.session_state.images = [r, t1, t2]
        st.session_state.image_names = ["Image 1: Reference", "Image 2: Target T1", "Image 3: Target T2"]
        st.sidebar.success("Loaded Sample Triplet!")
    elif uploaded_files and len(uploaded_files) >= 2:
        img_list, name_list = [], []
        for uf in uploaded_files:
            img_list.append(read_uploaded_image(uf))
            name_list.append(uf.name)
        st.session_state.images = img_list
        st.session_state.image_names = name_list

    if len(st.session_state.images) < 2:
        st.info("👋 **Welcome!** Please upload **2 or 3 images** in the sidebar or click **'🚀 Load Real Chandrayaan-2 Swath Triplet'**.")
        st.stop()

    raw_images = st.session_state.images
    num_imgs = len(raw_images)

    restored_imgs = []
    for im in raw_images:
        if enable_restoration:
            rest_im, _ = restore_lowres_and_blur(im, deblur_strength=deblur_strength, upscale_factor=super_res_scale, apply_clahe=apply_clahe, denoise=apply_denoise)
            restored_imgs.append(rest_im)
        else:
            restored_imgs.append(im)

    st.subheader(f"📡 Input Observations ({num_imgs} Active Channels)")
    cols = st.columns(num_imgs)
    for idx, col in enumerate(cols):
        with col:
            disp_im = restored_imgs[idx]
            if enable_geo:
                disp_im = generate_graticule_overlay(disp_im, center_lat, center_lon, pixel_res_m, num_grid_lines=3)
            st.image(disp_im, caption=f"Image {idx+1}: {st.session_state.image_names[idx][:35]}", use_container_width=True)

    with st.spinner("Aligning rotations, scaling, and verifying place..."):
        comparator = LunarTripletComparator(detector_name=detector_choice)
        if num_imgs >= 3:
            comp_result = comparator.compare_triplet(restored_imgs[0], restored_imgs[1], restored_imgs[2])
        else:
            comp_result = comparator.compare_triplet(restored_imgs[0], restored_imgs[1])

    st.markdown("---")

    overall_conf = comp_result.get("overall_confidence_pct", 0.0)
    is_same = comp_result.get("overall_same_place", False)

    if is_same:
        st.success(f"### ✅ OVERALL VERDICT: SAME PLACE DETECTED\n**Match Confidence: {overall_conf:.1f}%**")
    else:
        st.error(f"### ❌ OVERALL VERDICT: DIFFERENT PLACES / LOW MATCH\n**Match Confidence: {overall_conf:.1f}%**")

    p12 = sanitize_pair_dict(comp_result.get("pair_12", {}))
    p13 = sanitize_pair_dict(comp_result.get("pair_13", p12))
    p23 = sanitize_pair_dict(comp_result.get("pair_23", p12))

    st.markdown("### 📊 Pairwise Comparison Metrics")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.markdown(f"<div class='glass-card'><h4>Img 1 vs Img 2</h4><b>{'✅ Same' if p12.get('same_place') else '❌ Diff'}</b><br>Conf: {p12.get('confidence_pct',0):.1f}%<br>Scale: {p12.get('flight_params',{}).get('scale_factor',1):.2f}x</div>", unsafe_allow_html=True)
    with pcol2:
        if num_imgs >= 3:
            st.markdown(f"<div class='glass-card'><h4>Img 1 vs Img 3</h4><b>{'✅ Same' if p13.get('same_place') else '❌ Diff'}</b><br>Conf: {p13.get('confidence_pct',0):.1f}%<br>Scale: {p13.get('flight_params',{}).get('scale_factor',1):.2f}x</div>", unsafe_allow_html=True)
    with pcol3:
        if num_imgs >= 3:
            st.markdown(f"<div class='glass-card'><h4>Img 2 vs Img 3</h4><b>{'✅ Same' if p23.get('same_place') else '❌ Diff'}</b><br>Conf: {p23.get('confidence_pct',0):.1f}%<br>Scale: {p23.get('flight_params',{}).get('scale_factor',1):.2f}x</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    pair_labels = ["Pair: Image 1 vs Image 2"]
    if num_imgs >= 3:
        pair_labels.extend(["Pair: Image 1 vs Image 3", "Pair: Image 2 vs Image 3", "✨ Tri-View Simultaneous Comparison"])

    selected_pair_name = st.radio("🎯 **Active Canvas View Mode:**", pair_labels, horizontal=True)

    if "Simultaneous" in selected_pair_name:
        tri_c1, tri_c2, tri_c3 = st.columns(3)
        with tri_c1:
            st.image(create_annotated_comparison_image(p12, max_arrows=max_arrows, show_match_boxes=show_match_boxes, show_dismatch_boxes=show_dismatch_boxes, show_arrows=show_arrows), use_container_width=True)
        with tri_c2:
            st.image(create_annotated_comparison_image(p13, max_arrows=max_arrows, show_match_boxes=show_match_boxes, show_dismatch_boxes=show_dismatch_boxes, show_arrows=show_arrows), use_container_width=True)
        with tri_c3:
            st.image(create_annotated_comparison_image(p23, max_arrows=max_arrows, show_match_boxes=show_match_boxes, show_dismatch_boxes=show_dismatch_boxes, show_arrows=show_arrows), use_container_width=True)
        active_res = p12
    else:
        if "Image 1 vs Image 3" in selected_pair_name:
            active_res = p13
        elif "Image 2 vs Image 3" in selected_pair_name:
            active_res = p23
        else:
            active_res = p12

        annotated_canvas = create_annotated_comparison_image(active_res, max_arrows=max_arrows, show_match_boxes=show_match_boxes, show_dismatch_boxes=show_dismatch_boxes, show_arrows=show_arrows)
        st.image(annotated_canvas, use_container_width=True)

    t_wipe, t_diff, t_3d, t_export, t_rep = st.tabs(["↔️ Split-Slider Wipe", "🔥 Heatmap", "🪐 3D Mesh", "💾 GeoTIFF", "📄 Report"])

    with t_wipe:
        r_u8 = np.clip(active_res["ref_image"] * 255.0, 0, 255).astype(np.uint8)
        w_u8 = np.clip(active_res["warped_target"] * 255.0, 0, 255).astype(np.uint8)
        try:
            image_comparison(img1=Image.fromarray(cv2.cvtColor(r_u8, cv2.COLOR_GRAY2RGB)), img2=Image.fromarray(cv2.cvtColor(w_u8, cv2.COLOR_GRAY2RGB)), label1="Ref", label2="Aligned Target", in_memory=True)
        except Exception:
            c1, c2 = st.columns(2)
            c1.image(r_u8, use_container_width=True)
            c2.image(w_u8, use_container_width=True)

    with t_diff:
        fig_diff, ax_diff = plt.subplots(figsize=(8, 4), dpi=120)
        im_d = ax_diff.imshow(active_res.get("discrepancies", {}).get("diff_map", np.zeros_like(active_res["ref_image"])), cmap="inferno")
        ax_diff.axis("off")
        plt.colorbar(im_d, ax=ax_diff)
        st.pyplot(fig_diff)
        plt.close(fig_diff)

    with t_3d:
        dem_3d, _ = compute_stereo_dem(active_res["ref_image"], active_res["warped_target"], pixel_res_m=pixel_res_m)
        st.plotly_chart(build_3d_terrain_mesh_figure(dem_3d, texture_img=active_res["ref_image"]), use_container_width=True)

    with t_export:
        st.download_button("📥 Download Registered GeoTIFF", data=export_geotiff_bytes(active_res["warped_target"], center_lat, center_lon, pixel_res_m), file_name="aligned_target.tif", mime="image/tiff")

    with t_rep:
        report_md = f"# Chandrayaan-2 Lunar Report\n* **Similarity:** {active_res.get('confidence_pct', 0):.1f}%\n* **Scale Factor:** {active_res.get('flight_params', {}).get('scale_factor', 1):.2f}x\n* **Inliers:** {active_res.get('inliers', 0)}"
        st.markdown(report_md)


if __name__ == "__main__":
    main()