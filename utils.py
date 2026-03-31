"""
utils.py
Yardımcı fonksiyonlar — logging, görselleştirme, veri yükleme.
"""

import logging
import numpy as np
import json
from pathlib import Path
from typing import List, Optional
import cv2

from fragment import RawDetection


def setup_logging(level: str = "INFO") -> None:
    """Pipeline için logging konfigürasyonu."""
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_detections_from_masks(
    mask_dir: str,
    lighting: str,
    encoder_value: float,
    timestamp_ms: float,
    frame_id: int,
    min_area_px: int = 50,
) -> List[RawDetection]:
    """
    Bir dizindeki binary mask dosyalarından RawDetection listesi üret.
    Her mask dosyası = bir tespit.

    mask_dir içindeki PNG dosyaları taranır.
    Dosya adı formatı: mask_001.png, mask_002.png, ...
    """
    detections = []
    mask_path  = Path(mask_dir)

    for mask_file in sorted(mask_path.glob("*.png")):
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        # Kontur bul
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        # En büyük kontur
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area_px:
            continue

        # Bbox
        x, y, w, h = cv2.boundingRect(cnt)

        # Contour noktaları (N, 2)
        contour_pts = cnt.reshape(-1, 2).astype(np.float32)

        # Güven skoru: normalizede alan büyüklüğüne göre basit tahmini
        area_score = min(cv2.contourArea(cnt) / 1000.0, 1.0)

        det = RawDetection(
            frame_id=frame_id,
            lighting=lighting,
            encoder_value=encoder_value,
            timestamp_ms=timestamp_ms,
            mask=mask,
            bbox=(x, y, w, h),
            contour=contour_pts,
            confidence=float(area_score),
        )
        detections.append(det)

    return detections


def save_result_json(result_dict: dict, path: str) -> None:
    """Sonucu JSON dosyasına kaydet."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    logging.getLogger(__name__).info(f"Sonuç kaydedildi: {path}")


def visualize_defects_on_image(
    image: np.ndarray,
    defects_dict: List[dict],
    camera_matrix: np.ndarray,
    camera_pos: np.ndarray,
    camera_rot: np.ndarray,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Defect merkezlerini görüntü üzerinde göster.
    Debug ve doğrulama için.
    """
    vis = image.copy()

    for d in defects_dict:
        center_3d = np.array(d["center_mm"], dtype=np.float64)

        # 3D → 2D projeksiyon
        # Dünya → kamera
        p_cam = camera_rot @ (center_3d - camera_pos)
        if abs(p_cam[2]) < 1e-6:
            continue

        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]

        # Basit pinhole projeksiyon
        u = int(fx * (p_cam[0] / p_cam[2]) + cx)
        v = int(fy * (p_cam[1] / p_cam[2]) + cy)

        if 0 <= u < vis.shape[1] and 0 <= v < vis.shape[0]:
            color = (0, 255, 0) if d["confidence"] > 0.7 else (0, 165, 255)
            cv2.circle(vis, (u, v), 8, color, -1)
            cv2.putText(
                vis,
                f"#{d['id']} {d['length_mm']}mm",
                (u + 10, v),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, color, 1
            )

    if output_path:
        cv2.imwrite(output_path, vis)

    return vis
