"""
graph_merger.py
Onaylı izleri alır, skor matrisi + graf ile defect'lere birleştirir.
Sekans tamamlandığında çağrılır.
"""

from __future__ import annotations
import numpy as np
import logging
from typing import List, Tuple, Dict, Set
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN
from scipy.interpolate import splprep, splev

from config import MergerConfig
from tracker import Track
from defect import Defect

logger = logging.getLogger(__name__)


class GraphMerger:
    """
    Onaylı izleri → Defect'e dönüştürür.

    Algoritma:
    1. Her iz çifti için birleşme skoru hesapla
    2. Eşiği geçen skorlardan graf kenarları kur
    3. Bağlı bileşenleri bul (her bileşen = bir defect)
    4. Noktaları birleştir, spline fit et
    5. Defect nesnesi oluştur
    """

    def __init__(self, cfg: MergerConfig):
        self.cfg      = cfg
        self._next_id = 1

    # ──────────────────────────────────────────────────────
    # ANA FONKSİYON
    # ──────────────────────────────────────────────────────

    def merge(self, tracks: List[Track]) -> List[Defect]:
        """
        Onaylı izleri defect'lere birleştir.

        Args:
            tracks: Confirmed durumundaki iz listesi

        Returns:
            Defect listesi
        """
        if not tracks:
            return []

        if len(tracks) == 1:
            return [self._track_to_defect([tracks[0]])]

        # 1. Skor matrisi
        score_matrix = self._compute_score_matrix(tracks)

        # 2. Eşik uygula → adjacency matrisi
        adjacency = (score_matrix < self.cfg.merge_score_threshold).astype(np.int32)
        np.fill_diagonal(adjacency, 0)

        # 3. Bağlı bileşenler
        sparse_adj = csr_matrix(adjacency)
        n_components, labels = connected_components(
            sparse_adj, directed=False
        )

        logger.info(
            f"{len(tracks)} iz → {n_components} bileşen → "
            f"{n_components} defect adayı"
        )

        # 4. Her bileşen → defect
        defects = []
        for comp_id in range(n_components):
            comp_tracks = [
                tracks[i] for i in range(len(tracks))
                if labels[i] == comp_id
            ]
            defect = self._track_to_defect(comp_tracks)
            if defect is not None:
                defects.append(defect)

        return defects

    # ──────────────────────────────────────────────────────
    # SKOR MATRİSİ
    # ──────────────────────────────────────────────────────

    def _compute_score_matrix(
        self, tracks: List[Track]
    ) -> np.ndarray:
        """
        N×N skor matrisi. Düşük = iyi uyum.
        Simetrik: score[i][j] == score[j][i]
        """
        n = len(tracks)
        matrix = np.ones((n, n), dtype=np.float64)

        for i in range(n):
            for j in range(i + 1, n):
                score = self._compute_merge_score(tracks[i], tracks[j])
                matrix[i, j] = score
                matrix[j, i] = score  # simetrik

        return matrix

    def _compute_merge_score(
        self, t1: Track, t2: Track
    ) -> float:
        """
        İki iz arasındaki birleşme skoru.
        0 = mükemmel uyum, 1 = kötü uyum, 1e6 = asla birleştirme.

        Bileşenler:
        A) Uç nokta mesafesi — en kritik, eşik aşılırsa 1e6
        B) Teğet sürekliliği — yön uyumu
        C) Aydınlatma tamamlayıcılığı — bonus/ceza
        """
        # Uç noktaları al
        ep_dist = self._min_endpoint_distance(t1, t2)

        # Sert kural: çok uzaksa asla birleştirme
        if ep_dist > self.cfg.max_endpoint_distance_mm:
            return 1e6

        # A) Uç nokta mesafesi normalize (0-2 arası)
        ep_norm = min(
            ep_dist / self.cfg.max_endpoint_distance_mm, 1.0
        )

        # B) Teğet sürekliliği
        tang_cost = self._tangent_continuity_cost(t1, t2)

        # C) Aydınlatma tamamlayıcılığı
        illum_bonus = self._illumination_bonus(t1, t2)

        score = (
            self.cfg.weight_endpoint    * ep_norm
            + self.cfg.weight_tangent   * tang_cost
            + self.cfg.weight_illumination * 0.5        # nötr başlangıç
            - illum_bonus
        )

        return float(np.clip(score, 0.0, 1.0))

    def _min_endpoint_distance(
        self, t1: Track, t2: Track
    ) -> float:
        """İki iz arasındaki minimum uç nokta mesafesi (mm)."""
        pts1 = t1.all_surface_points
        pts2 = t2.all_surface_points

        if len(pts1) == 0 or len(pts2) == 0:
            return 1e6

        # Her izin başlangıç ve bitiş noktası
        s1, e1 = pts1[0],  pts1[-1]
        s2, e2 = pts2[0],  pts2[-1]

        distances = [
            np.linalg.norm(e1 - s2),
            np.linalg.norm(e1 - e2),
            np.linalg.norm(s1 - s2),
            np.linalg.norm(s1 - e2),
        ]
        return float(min(distances))

    def _tangent_continuity_cost(
        self, t1: Track, t2: Track
    ) -> float:
        """
        Teğet yön uyumu maliyeti (0 = mükemmel, 1 = ters yön).
        En yakın uç nokta çiftinin teğetleri kullanılır.
        """
        pts1 = t1.all_surface_points
        pts2 = t2.all_surface_points

        if len(pts1) < 2 or len(pts2) < 2:
            return 0.5  # Bilinmiyor

        # Teğetleri hesapla
        tang_s1 = self._compute_tangent(pts1, forward=True)
        tang_e1 = self._compute_tangent(pts1, forward=False)
        tang_s2 = self._compute_tangent(pts2, forward=True)
        tang_e2 = self._compute_tangent(pts2, forward=False)

        # 4 kombinasyon — en yakın uç nokta çiftini seç
        s1, e1 = pts1[0], pts1[-1]
        s2, e2 = pts2[0], pts2[-1]

        combos = [
            (np.linalg.norm(e1-s2), tang_e1,  tang_s2),
            (np.linalg.norm(e1-e2), tang_e1,  -tang_e2),
            (np.linalg.norm(s1-s2), -tang_s1,  tang_s2),
            (np.linalg.norm(s1-e2), -tang_s1, -tang_e2),
        ]
        combos.sort(key=lambda x: x[0])
        _, t_a, t_b = combos[0]

        # Nokta çarpımı: 1 = paralel (iyi), -1 = ters (kötü)
        dot = float(np.dot(t_a, t_b))
        return 1.0 - abs(dot)   # abs: yön önemli değil, süreklilik önemli

    def _illumination_bonus(
        self, t1: Track, t2: Track
    ) -> float:
        """
        Aydınlatma tamamlayıcılığı bonusu.
        Farklı aydınlatmalar → bonus (düşük maliyet)
        Aynı aydınlatmalar  → ceza (yüksek maliyet)
        """
        l1 = t1.lightings_seen
        l2 = t2.lightings_seen

        if not l1 or not l2:
            return 0.0

        overlap    = len(l1 & l2)
        total      = len(l1 | l2)
        complement = total - overlap

        if complement > overlap:
            return self.cfg.illumination_bonus     # bonus
        else:
            return -self.cfg.illumination_bonus    # ceza

    # ──────────────────────────────────────────────────────
    # BILEŞEN → DEFECT
    # ──────────────────────────────────────────────────────

    def _track_to_defect(
        self, tracks: List[Track]
    ) -> Defect:
        """
        Bir bileşendeki izleri tek Defect'e dönüştür.

        Adımlar:
        1. Tüm noktaları topla
        2. Polyline sırasına diz
        3. Spline fit et
        4. Defect nesnesi oluştur
        """
        # Tüm noktalar
        all_pts = np.vstack([t.all_surface_points for t in tracks])

        if len(all_pts) < 2:
            center = all_pts[0] if len(all_pts) > 0 else np.zeros(3)
            return Defect(
                defect_id=self._get_next_id(),
                source_tracks=tracks,
                center_mm=center,
                polyline_mm=all_pts,
                confidence=np.mean([t.confidence_score() for t in tracks]),
                length_mm=0.0,
                lightings_seen=self._collect_lightings(tracks),
                source_images=self._collect_images(tracks),
            )

        # Noktaları sırala
        ordered = self._order_points(all_pts)

        # Spline fit
        smooth_pts = self._fit_spline(ordered)

        # Uzunluk
        diffs      = np.diff(smooth_pts, axis=0)
        length_mm  = float(np.sum(np.linalg.norm(diffs, axis=1)))

        # Merkez
        center_mm = smooth_pts.mean(axis=0)

        # Güven skoru
        confidence = float(np.mean([t.confidence_score() for t in tracks]))

        defect = Defect(
            defect_id=self._get_next_id(),
            source_tracks=tracks,
            center_mm=center_mm,
            polyline_mm=smooth_pts,
            confidence=confidence,
            length_mm=length_mm,
            lightings_seen=self._collect_lightings(tracks),
            source_images=self._collect_images(tracks),
        )

        logger.debug(f"Defect oluştu: {defect}")
        return defect

    def _order_points(self, points: np.ndarray) -> np.ndarray:
        """
        Greedy nearest neighbor ile noktaları polyline sırasına diz.
        En uzak iki nokta başlangıç/bitiş seçilir.
        """
        if len(points) <= 2:
            return points

        # Mesafe matrisi
        dist_matrix = np.linalg.norm(
            points[:, None] - points[None, :], axis=2
        )

        # Başlangıç: en uzak iki noktanın biri
        start_idx = np.unravel_index(
            np.argmax(dist_matrix), dist_matrix.shape
        )[0]

        visited = np.zeros(len(points), dtype=bool)
        order   = [start_idx]
        visited[start_idx] = True

        for _ in range(len(points) - 1):
            current    = order[-1]
            dists      = dist_matrix[current].copy()
            dists[visited] = np.inf
            nearest    = int(np.argmin(dists))
            order.append(nearest)
            visited[nearest] = True

        return points[order]

    def _fit_spline(self, points: np.ndarray) -> np.ndarray:
        """
        Sıralı noktalar üzerinden düzeltici spline fit.
        Gürültüyü azaltır, akıcı eğri üretir.
        """
        n = len(points)

        if n < self.cfg.min_points_for_spline:
            return points

        try:
            # splprep: 3D parametrik spline
            # s=smoothing, k=derece
            smoothing = max(n * 0.1, 1.0)
            tck, u = splprep(
                [points[:, 0], points[:, 1], points[:, 2]],
                s=smoothing,
                k=min(3, n - 1)
            )

            # Daha sık örnekle (daha akıcı görünüm)
            u_new      = np.linspace(0, 1, max(n * 2, 20))
            x, y, z    = splev(u_new, tck)
            smooth_pts = np.column_stack([x, y, z])
            return smooth_pts

        except Exception as e:
            logger.warning(f"Spline fit başarısız: {e}, ham noktalar kullanılıyor")
            return points

    # ──────────────────────────────────────────────────────
    # BLOB/PÜTÜR için DBSCAN
    # ──────────────────────────────────────────────────────

    def merge_blobs(self, tracks: List[Track]) -> List[Defect]:
        """
        Nokta tipi hatalar (pütür, göçük) için DBSCAN birleştirme.
        Uzun çizikler için değil, lokal yoğunluklu noktalar için.
        """
        if not tracks:
            return []

        # Tüm iz merkezlerini al
        centers = np.array([t.center for t in tracks])

        # XZ düzleminde kümeleme (konveyör boyutu)
        centers_xz = centers[:, [0, 2]]

        labels = DBSCAN(
            eps=self.cfg.dbscan_eps_mm,
            min_samples=self.cfg.dbscan_min_samples
        ).fit_predict(centers_xz)

        defects = []
        for label in set(labels):
            if label == -1:
                continue  # Gürültü

            comp_tracks = [
                tracks[i] for i in range(len(tracks))
                if labels[i] == label
            ]
            defect = self._track_to_defect(comp_tracks)
            if defect:
                defects.append(defect)

        return defects

    # ──────────────────────────────────────────────────────
    # YARDIMCI
    # ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_tangent(
        points: np.ndarray,
        forward: bool,
        n: int = 4
    ) -> np.ndarray:
        pts = points[:min(n, len(points))] if forward \
              else points[-min(n, len(points)):]
        if len(pts) < 2:
            return np.array([1.0, 0.0, 0.0])
        vec  = pts[-1] - pts[0]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0])

    def _collect_lightings(self, tracks: List[Track]) -> set:
        result = set()
        for t in tracks:
            result |= t.lightings_seen
        return result

    def _collect_images(self, tracks: List[Track]) -> List[dict]:
        images = []
        for t in tracks:
            for frag in t.fragments:
                if frag.source_image_path:
                    images.append({
                        "lighting":   frag.lighting,
                        "path":       frag.source_image_path,
                        "bbox":       frag.source_bbox,
                        "frame_id":   frag.frame_id,
                        "confidence": frag.confidence,
                    })
        return images

    def _get_next_id(self) -> int:
        did = self._next_id
        self._next_id += 1
        return did

    def reset(self) -> None:
        self._next_id = 1
