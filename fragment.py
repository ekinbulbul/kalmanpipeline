"""
fragment.py
Fragment: zebra tespitinden gelen tek bir ham tespit parçası.
CAD yüzeyine taşındıktan sonra bu yapıya dönüşür.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple
import numpy as np


@dataclass
class RawDetection:
    """
    Zebra analizinden gelen ham tespit.
    Henüz CAD yüzeyine taşınmamış, piksel uzayında.
    """
    # Kaynak fotoğraf bilgisi
    frame_id:       int
    lighting:       str          # "zebra_horizontal" | "zebra_vertical" | "white"
    encoder_value:  float        # O andaki encoder pulse değeri
    timestamp_ms:   float        # Çekim zaman damgası

    # Tespit verileri — hepsi piksel uzayında
    mask:    np.ndarray          # Binary maske (H x W, uint8)
    bbox:    Tuple[int,int,int,int]   # (x, y, w, h)
    contour: np.ndarray          # (N, 2) float piksel koordinatları
    confidence: float            # 0.0 - 1.0


@dataclass
class Fragment:
    """
    CAD yüzeyine taşınmış tespit parçası.
    Tüm koordinatlar mm cinsinden, CAD koordinat sisteminde.

    Bir Fragment'in içinde şunlar var:
    - Yüzey üzerindeki polyline (sıralı nokta dizisi)
    - İki uç nokta ve her uçtaki teğet yönü
    - Uzunluk, alan, güven skoru
    - Kaynak fotoğraf bilgisi (hangi aydınlatma, hangi frame)
    """

    fragment_id:  int
    lighting:     str            # Hangi aydınlatmadan geldi
    frame_id:     int            # Kaynak frame numarası
    encoder_mm:   float          # O andaki konveyör pozisyonu (mm)
    timestamp_ms: float          # Çekim zaman damgası
    confidence:   float          # Tespit güven skoru

    # CAD yüzeyinde polyline — (N, 3) array, mm cinsinden
    # Noktalar çizik boyunca sıralı
    surface_points: np.ndarray

    # Kaynak görüntü bilgisi (raporlama için)
    source_image_path: Optional[str] = None
    source_bbox:       Optional[Tuple[int,int,int,int]] = None

    # Görsel patch embedding (opsiyonel — patch_embedder eklenince dolar)
    feature_vec: Optional[np.ndarray] = None

    # ── Hesaplanan özellikler ──────────────────────────────

    @property
    def endpoint_start(self) -> np.ndarray:
        """Polyline'ın başlangıç noktası."""
        return self.surface_points[0]

    @property
    def endpoint_end(self) -> np.ndarray:
        """Polyline'ın bitiş noktası."""
        return self.surface_points[-1]

    @property
    def tangent_start(self) -> np.ndarray:
        """
        Başlangıç noktasındaki teğet yönü.
        İlk birkaç noktaya bakarak hesaplanır.
        """
        return self._compute_tangent(self.surface_points, forward=True)

    @property
    def tangent_end(self) -> np.ndarray:
        """
        Bitiş noktasındaki teğet yönü.
        Son birkaç noktaya bakarak hesaplanır.
        """
        return self._compute_tangent(self.surface_points, forward=False)

    @property
    def center(self) -> np.ndarray:
        """Polyline'ın ağırlık merkezi."""
        return np.mean(self.surface_points, axis=0)

    @property
    def length_mm(self) -> float:
        """Polyline'ın toplam uzunluğu (mm)."""
        if len(self.surface_points) < 2:
            return 0.0
        diffs = np.diff(self.surface_points, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    @property
    def endpoints(self) -> Tuple[np.ndarray, np.ndarray]:
        """(başlangıç, bitiş) uç nokta çifti."""
        return self.endpoint_start, self.endpoint_end

    @property
    def tangents(self) -> Tuple[np.ndarray, np.ndarray]:
        """(başlangıç teğeti, bitiş teğeti) çifti."""
        return self.tangent_start, self.tangent_end

    def min_endpoint_distance_to(self, other: Fragment) -> float:
        """
        Bu fragment ile diğeri arasındaki minimum uç nokta mesafesi.
        4 kombinasyon denenir, en küçüğü döndürülür.
        """
        s0, e0 = self.endpoints
        s1, e1 = other.endpoints

        # 4 uç-uç kombinasyonu
        distances = [
            np.linalg.norm(e0 - s1),   # benim_son → diğer_baş
            np.linalg.norm(e0 - e1),   # benim_son → diğer_son
            np.linalg.norm(s0 - s1),   # benim_baş → diğer_baş
            np.linalg.norm(s0 - e1),   # benim_baş → diğer_son
        ]
        return float(min(distances))

    def best_connection_tangents(
        self, other: Fragment
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        En yakın uç nokta çiftine göre bağlantı teğetlerini döndür.
        Birleşme kararında teğet sürekliliği hesabı için.
        """
        s0, e0 = self.endpoints
        s1, e1 = other.endpoints

        combos = [
            (np.linalg.norm(e0 - s1), self.tangent_end,   other.tangent_start),
            (np.linalg.norm(e0 - e1), self.tangent_end,   -other.tangent_end),
            (np.linalg.norm(s0 - s1), -self.tangent_start, other.tangent_start),
            (np.linalg.norm(s0 - e1), -self.tangent_start, -other.tangent_end),
        ]
        # En yakın kombinasyonun teğetlerini al
        combos.sort(key=lambda x: x[0])
        _, t_self, t_other = combos[0]
        return t_self, t_other

    # ── Yardımcı fonksiyonlar ──────────────────────────────

    @staticmethod
    def _compute_tangent(
        points: np.ndarray,
        forward: bool,
        n_neighbors: int = 4
    ) -> np.ndarray:
        """
        Polyline'ın bir ucundaki teğet yönünü hesapla.
        forward=True → başlangıç teğeti
        forward=False → bitiş teğeti
        """
        if len(points) < 2:
            return np.array([1.0, 0.0, 0.0])

        if forward:
            pts = points[:min(n_neighbors, len(points))]
            vec = pts[-1] - pts[0]
        else:
            pts = points[-min(n_neighbors, len(points)):]
            vec = pts[-1] - pts[0]

        norm = np.linalg.norm(vec)
        if norm < 1e-8:
            return np.array([1.0, 0.0, 0.0])
        return vec / norm

    def __repr__(self) -> str:
        return (
            f"Fragment(id={self.fragment_id}, "
            f"lighting={self.lighting}, "
            f"length={self.length_mm:.1f}mm, "
            f"conf={self.confidence:.2f})"
        )
