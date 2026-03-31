"""
config.py
Tüm sistem parametreleri tek yerde tutulur.
Sahada ayarlanacak değerler buradan değiştirilir.
"""

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


@dataclass
class CameraConfig:
    """Kamera intrinsic ve extrinsic parametreleri."""

    # Kalibrasyon matrisinden gelir — cv2.calibrateCamera() çıktısı
    # [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    intrinsic_matrix: np.ndarray = field(
        default_factory=lambda: np.array([
            [3000.0,    0.0, 640.0],
            [   0.0, 3000.0, 480.0],
            [   0.0,    0.0,   1.0],
        ], dtype=np.float64)
    )

    # Lens distortion katsayıları — cv2.calibrateCamera() çıktısı
    dist_coeffs: np.ndarray = field(
        default_factory=lambda: np.zeros(5, dtype=np.float64)
    )

    # Kameranın dünya koordinatındaki pozisyonu (mm)
    position: np.ndarray = field(
        default_factory=lambda: np.array([68.2, -3.0, -20.8], dtype=np.float64)
    )

    # Kamera → dünya rotasyon matrisi
    # Kamera -X yönüne bakıyorsa bu matris kullanılır
    rotation: np.ndarray = field(
        default_factory=lambda: np.array([
            [ 0,  0, -1],
            [ 0, -1,  0],
            [-1,  0,  0],
        ], dtype=np.float64)
    )

    # Görüntü çözünürlüğü (piksel)
    image_width: int  = 1280
    image_height: int = 960


@dataclass
class EncoderConfig:
    """Konveyör encoder parametreleri."""

    # Kaç pulse = 1 mm
    pulse_per_mm: float = 10.0

    # Konveyör hareket ekseni (0=X, 1=Y, 2=Z)
    conveyor_axis: int = 0

    # Maksimum beklenen bant hızı (mm/s) — Kalman process noise için
    max_speed_mm_per_sec: float = 200.0


@dataclass
class TrackerConfig:
    """ByteTrack + Kalman tracker parametreleri."""

    # Bu kadar adım fragment gelmezse iz kapanır
    # 3 aydınlatma = 1 sekans → 5 adım = 1.5 sekans beklenir
    max_frames_since_hit: int = 5

    # Tentative → Confirmed için gereken minimum fragment sayısı
    min_hits_to_confirm: int = 2

    # Yüksek / düşük güven sınırı
    high_conf_threshold: float = 0.6
    low_conf_threshold: float  = 0.3

    # İki fragment bu mesafeden (mm) uzaksa asla eşleme
    max_match_distance_mm: float = 20.0

    # Mahalanobis mesafesi eşiği (chi-squared %99, 2 dof = 9.21)
    mahalanobis_threshold: float = 9.21

    # Kalman process noise — titreşim modeli
    kalman_process_noise_pos: float = 0.5   # mm²
    kalman_process_noise_vel: float = 2.0   # (mm/adım)²

    # Kalman ölçüm noise — raycasting doğruluğu
    kalman_meas_noise: float = 1.0          # mm²


@dataclass
class MergerConfig:
    """Graf tabanlı defect birleştirme parametreleri."""

    # Uç nokta mesafesi eşiği (mm) — bu üstü asla birleştirme
    max_endpoint_distance_mm: float = 15.0

    # Birleştirme kararı için minimum skor eşiği
    # (skor düşük = iyi uyum, bu değerin altı birleşir)
    merge_score_threshold: float = 0.50

    # Maliyet ağırlıkları
    weight_endpoint:    float = 0.50
    weight_tangent:     float = 0.30
    weight_illumination: float = 0.20

    # Aydınlatma tamamlayıcılığı bonusu
    illumination_bonus: float = 0.05

    # Blob tipi hatalar için DBSCAN parametreleri
    dbscan_eps_mm:      float = 5.0
    dbscan_min_samples: int   = 3

    # Spline fit için minimum nokta sayısı
    min_points_for_spline: int = 4


@dataclass
class PipelineConfig:
    """Ana pipeline konfigürasyonu."""

    camera:  CameraConfig  = field(default_factory=CameraConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    merger:  MergerConfig  = field(default_factory=MergerConfig)

    # CAD mesh dosyası
    mesh_path: str = "model.obj"

    # Aydınlatma sekansı (sıra önemli)
    lighting_sequence: Tuple[str, ...] = (
        "zebra_horizontal",
        "zebra_vertical",
        "white"
    )

    # Minimum hata boyutu — bunun altındakileri filtrele (mm)
    min_defect_length_mm: float = 1.0

    # Çıktı dizini
    output_dir: str = "output"
