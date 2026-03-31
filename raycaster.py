"""
raycaster.py
Piksel koordinatlarını CAD mesh yüzeyine taşır.
RawDetection → Fragment dönüşümünü gerçekleştirir.
"""

from __future__ import annotations
import numpy as np
import cv2
import trimesh
import logging
from typing import Optional, List, Tuple
from skimage.morphology import skeletonize

from config import CameraConfig, EncoderConfig
from fragment import Fragment, RawDetection

logger = logging.getLogger(__name__)


class Raycaster:
    """
    İki görevi var:
    1. Piksel → ray → CAD yüzey noktası (raycasting)
    2. RawDetection maskesini → Fragment polyline'ına dönüştürme

    Çalışma prensibi:
    - Kamera kalibrasyonu ile her piksel bir ray yönüne dönüşür
    - Encoder offset uygulanarak ray origin kaydırılır
    - Trimesh BVH ile ray-mesh kesişimi bulunur
    - Kesişim noktaları CAD koordinatında mm cinsinden döner
    """

    def __init__(
        self,
        mesh_path: str,
        camera_cfg: CameraConfig,
        encoder_cfg: EncoderConfig,
    ):
        logger.info(f"Mesh yükleniyor: {mesh_path}")
        mesh = trimesh.load(mesh_path)

        # Scene gelirse birleştir
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        self.mesh = mesh
        self.camera_cfg = camera_cfg
        self.encoder_cfg = encoder_cfg

        logger.info(
            f"Mesh yüklendi: {len(mesh.vertices):,} vertex, "
            f"{len(mesh.faces):,} yüz"
        )

    # ──────────────────────────────────────────────────────
    # ANA DÖNÜŞÜM: RawDetection → Fragment
    # ──────────────────────────────────────────────────────

    def detection_to_fragment(
        self,
        detection: RawDetection,
        fragment_id: int,
    ) -> Optional[Fragment]:
        """
        Ham tespiti Fragment'e dönüştür.

        Adımlar:
        1. Maskeyi iskeletleştir (skeletonize)
        2. İskelet piksellerini sıralı polyline'a dönüştür
        3. Her pikseli ray'e çevir (undistort + normalize)
        4. Encoder offset uygula
        5. Trimesh ile mesh kesişimi bul
        6. Yüzey noktalarını döndür

        Returns:
            Fragment veya None (mesh çarpmıyorsa)
        """
        # Encoder pulse → mm
        encoder_mm = (
            detection.encoder_value / self.encoder_cfg.pulse_per_mm
        )

        # 1. Maskeyi iskeletleştir
        skeleton_pixels = self._mask_to_skeleton_pixels(detection.mask)

        if len(skeleton_pixels) < 3:
            # Çok az piksel — geçersiz tespit
            logger.debug(
                f"Frame {detection.frame_id}: iskelet çok kısa, atlandı"
            )
            return None

        # 2. Undistort — lens distortion düzelt
        undistorted = self._undistort_pixels(skeleton_pixels)

        # 3. Piksel → ray yönleri
        origins, directions = self._pixels_to_rays(undistorted, encoder_mm)

        # 4. Mesh kesişimi
        surface_points = self._cast_rays_to_mesh(origins, directions)

        if surface_points is None or len(surface_points) < 2:
            logger.debug(
                f"Frame {detection.frame_id}: ray mesh'e çarpmadı"
            )
            return None

        # 5. Noktaları sırala (polyline sırası)
        ordered_points = self._order_points_as_polyline(surface_points)

        return Fragment(
            fragment_id=fragment_id,
            lighting=detection.lighting,
            frame_id=detection.frame_id,
            encoder_mm=encoder_mm,
            timestamp_ms=detection.timestamp_ms,
            confidence=detection.confidence,
            surface_points=ordered_points,
            source_bbox=detection.bbox,
        )

    # ──────────────────────────────────────────────────────
    # ADIM 1: Maske → İskelet pikselleri
    # ──────────────────────────────────────────────────────

    def _mask_to_skeleton_pixels(
        self, mask: np.ndarray
    ) -> np.ndarray:
        """
        Binary maskeyi iskeletleştir ve piksel koordinatlarını döndür.

        Skeletonize: maskenin tam ortasından geçen tek piksel kalınlığında
        çizgiyi bulur. Çizik veya çizgi şeklindeki hataları temsil etmek için.
        """
        # Normalize et (0-1)
        binary = (mask > 127).astype(np.uint8)

        # Küçük gürültü noktalarını temizle
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # İskeletleştir
        skeleton = skeletonize(cleaned.astype(bool)).astype(np.uint8)

        # İskelet piksel koordinatları: (row, col) → (u, v)
        rows, cols = np.where(skeleton > 0)
        if len(rows) == 0:
            return np.array([]).reshape(0, 2)

        # (u, v) formatına çevir
        pixels = np.column_stack([cols, rows]).astype(np.float32)
        return pixels

    # ──────────────────────────────────────────────────────
    # ADIM 2: Distortion düzeltme
    # ──────────────────────────────────────────────────────

    def _undistort_pixels(self, pixels: np.ndarray) -> np.ndarray:
        """
        Lens distortion'ı düzelt.
        cv2.undistortPoints normalize koordinata dönüştürür.
        """
        if len(pixels) == 0:
            return pixels

        K = self.camera_cfg.intrinsic_matrix.astype(np.float32)
        D = self.camera_cfg.dist_coeffs.astype(np.float32)

        pts = pixels.reshape(-1, 1, 2).astype(np.float32)

        # undistortPoints → normalize koordinat (fx,fy,cx,cy uygulanmış)
        undist = cv2.undistortPoints(pts, K, D, P=K)
        return undist.reshape(-1, 2)

    # ──────────────────────────────────────────────────────
    # ADIM 3: Piksel → Ray
    # ──────────────────────────────────────────────────────

    def _pixels_to_rays(
        self,
        pixels: np.ndarray,
        encoder_mm: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Piksel koordinatlarını dünya uzayında ray'lere dönüştür.

        Formül:
          x_norm = (u - cx) / fx
          y_norm = (v - cy) / fy
          dir_cam = [x_norm, y_norm, 1.0]
          dir_world = R @ dir_cam  (normalize edilmiş)
          origin = cam_pos - encoder_offset
        """
        cfg = self.camera_cfg
        fx = cfg.intrinsic_matrix[0, 0]
        fy = cfg.intrinsic_matrix[1, 1]
        cx = cfg.intrinsic_matrix[0, 2]
        cy = cfg.intrinsic_matrix[1, 2]

        n = len(pixels)

        # Normalize koordinatlar
        x_norm = (pixels[:, 0] - cx) / fx
        y_norm = (pixels[:, 1] - cy) / fy

        # Kamera uzayında yön vektörleri: (N, 3)
        dirs_cam = np.column_stack([
            x_norm,
            y_norm,
            np.ones(n)
        ])

        # Dünya uzayına döndür: R @ dir_cam.T → (3, N)
        dirs_world = (cfg.rotation @ dirs_cam.T).T

        # Normalize et
        norms = np.linalg.norm(dirs_world, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        dirs_world = dirs_world / norms

        # Encoder offset: parça o anda encoder_mm kadar ilerlemiş
        # Ray origin'i geri kaydır (mesh sabit kalır)
        offset = np.zeros(3)
        offset[self.encoder_cfg.conveyor_axis] = encoder_mm

        origin = cfg.position - offset
        origins = np.tile(origin, (n, 1))

        return origins, dirs_world

    # ──────────────────────────────────────────────────────
    # ADIM 4: Ray → Mesh kesişimi
    # ──────────────────────────────────────────────────────

    def _cast_rays_to_mesh(
        self,
        origins: np.ndarray,
        directions: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Ray'leri mesh'e fırlat, kesişim noktalarını döndür.

        Trimesh BVH ile O(log N) kesişim testi.
        Her ray için en yakın (ilk) kesişim alınır.

        Returns:
            (M, 3) array — kesişen ray'lerin yüzey noktaları
            None — hiç kesişim yoksa
        """
        if len(origins) == 0:
            return None

        locations, index_ray, index_tri = (
            self.mesh.ray.intersects_location(
                ray_origins=origins,
                ray_directions=directions,
                multiple_hits=True,
            )
        )

        if len(locations) == 0:
            return None

        # Her ray için en yakın kesişimi al
        distances = np.linalg.norm(
            locations - origins[index_ray], axis=1
        )

        unique_rays = np.unique(index_ray)
        closest_pts = []

        for ray_idx in unique_rays:
            mask = index_ray == ray_idx
            ray_dists = distances[mask]
            ray_locs  = locations[mask]
            best      = np.argmin(ray_dists)
            closest_pts.append(ray_locs[best])

        if not closest_pts:
            return None

        return np.array(closest_pts)

    # ──────────────────────────────────────────────────────
    # ADIM 5: Nokta sıralama
    # ──────────────────────────────────────────────────────

    def _order_points_as_polyline(
        self, points: np.ndarray
    ) -> np.ndarray:
        """
        Dağınık yüzey noktalarını polyline sırasına diz.
        Greedy nearest neighbor: en uç noktadan başla,
        her adımda en yakın ziyaret edilmemiş noktaya git.
        """
        if len(points) <= 2:
            return points

        # En uzak iki nokta → başlangıç noktası
        dist_matrix = np.linalg.norm(
            points[:, None] - points[None, :], axis=2
        )
        start_idx = np.unravel_index(
            np.argmax(dist_matrix), dist_matrix.shape
        )[0]

        visited = np.zeros(len(points), dtype=bool)
        order   = [start_idx]
        visited[start_idx] = True

        for _ in range(len(points) - 1):
            current = order[-1]
            dists   = dist_matrix[current].copy()
            dists[visited] = np.inf
            nearest = np.argmin(dists)
            order.append(nearest)
            visited[nearest] = True

        return points[order]

    # ──────────────────────────────────────────────────────
    # Toplu dönüşüm
    # ──────────────────────────────────────────────────────

    def batch_convert(
        self,
        detections: List[RawDetection],
        start_id: int = 0,
    ) -> List[Fragment]:
        """
        Birden fazla RawDetection'ı Fragment'e dönüştür.
        Başarısız olanlar (mesh çarpmayan) atlanır.
        """
        fragments = []
        fid = start_id

        for det in detections:
            frag = self.detection_to_fragment(det, fragment_id=fid)
            if frag is not None:
                fragments.append(frag)
                fid += 1

        logger.info(
            f"{len(detections)} tespit işlendi, "
            f"{len(fragments)} fragment üretildi, "
            f"{len(detections)-len(fragments)} atlandı"
        )
        return fragments
