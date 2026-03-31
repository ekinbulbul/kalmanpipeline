"""
tracker.py
ByteTrack mantığıyla çalışan fragment iz takipçisi.
Her iz kendi Kalman filtresini taşır.
Fragment → İz dönüşümünü gerçekleştirir.
"""

from __future__ import annotations
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import Enum
from scipy.optimize import linear_sum_assignment

from config import TrackerConfig
from fragment import Fragment

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────
# İZ DURUMU
# ──────────────────────────────────────────────────────────

class TrackState(Enum):
    TENTATIVE = "tentative"   # Yeni, henüz doğrulanmadı
    CONFIRMED = "confirmed"   # Birden fazla fragment gördü
    COASTING  = "coasting"    # Fragment yok ama Kalman bekliyor
    DEAD      = "dead"        # Kapandı


# ──────────────────────────────────────────────────────────
# KALMAN FİLTRESİ
# ──────────────────────────────────────────────────────────

class FragmentKalman:
    """
    Fragment iz takibi için minimal Kalman filtresi.

    Durum: [u, v, du, dv]
      u, v   → CAD yüzeyinde konum (mm)
      du, dv → adım başına konum değişimi (mm/adım)

    Fragment gelince → güncelle (konum ölçümü)
    Fragment gelmeyince → tahmin yürüt (belirsizlik artar)
    """

    def __init__(self, cfg: TrackerConfig):
        q_pos = cfg.kalman_process_noise_pos
        q_vel = cfg.kalman_process_noise_vel
        r     = cfg.kalman_meas_noise

        # Durum geçiş matrisi: sabit hız modeli
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

        # Ölçüm matrisi: sadece konum gözlemleniyor
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        # Process noise — titreşim ve bant hareketi belirsizliği
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel])

        # Ölçüm noise — raycasting doğruluğu
        self.R = np.diag([r, r])

    def initiate(
        self, position: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Yeni iz için başlangıç durumu.
        position: [u, v] veya [u, v, w] (3D → 2D projeksiyon kullanılır)
        """
        # XZ düzlemini kullan (konveyör X, Z derinlik)
        uv = position[[0, 2]]  # X ve Z bileşenleri

        mean = np.array([uv[0], uv[1], 0.0, 0.0])
        cov  = np.diag([2.0, 2.0, 10.0, 10.0])
        return mean, cov

    def predict(
        self,
        mean: np.ndarray,
        cov: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bir adım ilerlet — fragment gelmediğinde çağrılır.
        Belirsizlik (cov) her adımda artar.
        """
        mean_pred = self.F @ mean
        cov_pred  = self.F @ cov @ self.F.T + self.Q
        return mean_pred, cov_pred

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Yeni fragment gelince güncelle.
        measurement: [u, v] — fragment'in CAD koordinatının XZ bileşeni
        """
        S = self.H @ cov @ self.H.T + self.R          # Innovation cov
        K = cov @ self.H.T @ np.linalg.inv(S)         # Kalman gain

        innovation = measurement - self.H @ mean
        mean_upd   = mean + K @ innovation
        cov_upd    = (np.eye(4) - K @ self.H) @ cov

        return mean_upd, cov_upd

    def mahalanobis(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement: np.ndarray
    ) -> float:
        """
        Mahalanobis mesafesi: fragment bu ize ne kadar uyuyor?
        Düz mesafeden farkı: izin belirsizliğini hesaba katıyor.
        İz belirsizse → daha uzak fragmentları da kabul eder.
        İz güvenliyse → sadece yakın fragmentları kabul eder.
        """
        S    = self.H @ cov @ self.H.T + self.R
        diff = measurement - self.H @ mean
        return float(diff @ np.linalg.inv(S) @ diff)


# ──────────────────────────────────────────────────────────
# İZ (TRACK)
# ──────────────────────────────────────────────────────────

@dataclass
class Track:
    """
    Tek bir fiziksel noktayı takip eden iz.
    Birden fazla fragment biriktirir.
    """
    track_id:   int
    state:      TrackState = TrackState.TENTATIVE
    fragments:  List[Fragment] = field(default_factory=list)

    # Kalman durumu
    kf_mean: np.ndarray = field(
        default_factory=lambda: np.zeros(4)
    )
    kf_cov: np.ndarray = field(
        default_factory=lambda: np.eye(4) * 10.0
    )

    hits:              int = 0    # Kaç kez fragment aldı
    age:               int = 0    # Kaç adım geçti (toplam)
    frames_since_hit:  int = 0    # Son fragmenttan bu yana adım sayısı

    # Hangi aydınlatmalardan fragment gördü
    lightings_seen: set = field(default_factory=set)

    # Birleştirilmiş tüm yüzey noktaları
    @property
    def all_surface_points(self) -> np.ndarray:
        if not self.fragments:
            return np.zeros((0, 3))
        return np.vstack([f.surface_points for f in self.fragments])

    @property
    def center(self) -> np.ndarray:
        pts = self.all_surface_points
        if len(pts) == 0:
            return np.zeros(3)
        return pts.mean(axis=0)

    @property
    def kalman_position(self) -> np.ndarray:
        """Kalman'ın tahmin ettiği XZ konumu."""
        return self.kf_mean[:2]

    def add_fragment(self, frag: Fragment) -> None:
        self.fragments.append(frag)
        self.lightings_seen.add(frag.lighting)
        self.hits += 1
        self.frames_since_hit = 0

    def confidence_score(self) -> float:
        """
        İzin genel güven skoru.
        Kaç farklı aydınlatmadan görüldü + fragment güven ortalaması.
        """
        if not self.fragments:
            return 0.0

        n_lightings    = len(self.lightings_seen)
        lighting_score = min(n_lightings / 3.0, 1.0)  # 3 aydınlatma = max

        frag_confs  = [f.confidence for f in self.fragments]
        frag_score  = float(np.mean(frag_confs))

        return 0.5 * lighting_score + 0.5 * frag_score

    def __repr__(self) -> str:
        return (
            f"Track(id={self.track_id}, "
            f"state={self.state.value}, "
            f"hits={self.hits}, "
            f"lightings={self.lightings_seen})"
        )


# ──────────────────────────────────────────────────────────
# BYTETRACK TRACKER
# ──────────────────────────────────────────────────────────

class DefectTracker:
    """
    ByteTrack mantığıyla çalışan fragment takipçisi.

    Her aydınlatma geçişinde update() çağrılır.
    Confirmed izler defect birleştirmeye gönderilir.

    ByteTrack'in püf noktası:
    - Yüksek güvenli fragmentlar → confirmed izlerle eşleş
    - Düşük güvenli fragmentlar → coasting izlerle eşleş
    Bu iki aşama sayesinde iz kaybı minimuma iner.
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg    = cfg
        self.kf     = FragmentKalman(cfg)
        self.tracks: List[Track] = []
        self._next_id = 1

    # ──────────────────────────────────────────────────────
    # ANA GÜNCELLEME
    # ──────────────────────────────────────────────────────

    def update(self, fragments: List[Fragment]) -> List[Track]:
        """
        Yeni fragment listesi geldiğinde çağrılır.
        Her aydınlatma sonrası çağrılmalı.

        Returns:
            O an confirmed durumundaki iz listesi
        """
        # 1. Tüm izler için Kalman predict
        self._predict_all()

        # 2. Fragmentları güvene göre böl
        high_conf = [
            f for f in fragments
            if f.confidence >= self.cfg.high_conf_threshold
        ]
        low_conf = [
            f for f in fragments
            if self.cfg.low_conf_threshold
               <= f.confidence < self.cfg.high_conf_threshold
        ]

        # 3. İzleri duruma göre ayır
        confirmed = [t for t in self.tracks
                     if t.state == TrackState.CONFIRMED]
        tentative = [t for t in self.tracks
                     if t.state == TrackState.TENTATIVE]
        coasting  = [t for t in self.tracks
                     if t.state == TrackState.COASTING]

        # ── Aşama 1: Yüksek güvenli → confirmed izler ──
        matches_a, unmatched_tracks_a, unmatched_frags_a = (
            self._match(high_conf, confirmed)
        )

        # ── Aşama 2: Kalan fragmentlar → diğer izler ──
        remaining_tracks = (
            [confirmed[i] for i in unmatched_tracks_a]
            + tentative
            + coasting
        )
        remaining_frags = (
            [high_conf[i] for i in unmatched_frags_a]
            + low_conf
        )
        matches_b, unmatched_tracks_b, unmatched_frags_b = (
            self._match(remaining_frags, remaining_tracks)
        )

        # 4. Eşleşen izleri güncelle
        for track_idx, frag_idx in matches_a:
            self._update_track(confirmed[track_idx], high_conf[frag_idx])

        for track_idx, frag_idx in matches_b:
            self._update_track(
                remaining_tracks[track_idx],
                remaining_frags[frag_idx]
            )

        # 5. Eşleşemeyen fragmentlar → yeni iz
        for frag_idx in unmatched_frags_b:
            self._create_track(remaining_frags[frag_idx])

        # 6. İz durumlarını güncelle
        self._update_states()

        # 7. Dead izleri temizle
        self.tracks = [
            t for t in self.tracks
            if t.state != TrackState.DEAD
        ]

        return [t for t in self.tracks
                if t.state == TrackState.CONFIRMED]

    # ──────────────────────────────────────────────────────
    # EŞLEME
    # ──────────────────────────────────────────────────────

    def _match(
        self,
        fragments: List[Fragment],
        tracks: List[Track],
    ) -> Tuple[List[Tuple[int,int]], List[int], List[int]]:
        """
        Hungarian algoritması ile fragment-iz eşleme.

        Returns:
            matches:          [(track_idx, frag_idx), ...]
            unmatched_tracks: [track_idx, ...]
            unmatched_frags:  [frag_idx, ...]
        """
        if not fragments or not tracks:
            return [], list(range(len(tracks))), list(range(len(fragments)))

        # Maliyet matrisi: (n_tracks x n_fragments)
        cost_matrix = np.full(
            (len(tracks), len(fragments)),
            fill_value=1e6,
            dtype=np.float64
        )

        for ti, track in enumerate(tracks):
            for fi, frag in enumerate(fragments):
                cost = self._compute_cost(track, frag)
                cost_matrix[ti, fi] = cost

        # Hungarian
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matches          = []
        matched_tracks   = set()
        matched_frags    = set()
        max_cost         = self.cfg.mahalanobis_threshold

        for ri, ci in zip(row_ind, col_ind):
            if cost_matrix[ri, ci] <= max_cost:
                matches.append((ri, ci))
                matched_tracks.add(ri)
                matched_frags.add(ci)

        unmatched_tracks = [i for i in range(len(tracks))
                            if i not in matched_tracks]
        unmatched_frags  = [i for i in range(len(fragments))
                            if i not in matched_frags]

        return matches, unmatched_tracks, unmatched_frags

    def _compute_cost(self, track: Track, frag: Fragment) -> float:
        """
        Bir track-fragment çiftinin eşleme maliyeti.

        Bileşenler:
        1. Mahalanobis mesafesi (Kalman belirsizliğini hesaba katar)
        2. Uç nokta mesafesi (geometrik uyum)
        3. Teğet sürekliliği (yön uyumu)
        """
        # Ölçüm: fragment'in XZ koordinatı
        frag_center  = frag.center
        measurement  = np.array([frag_center[0], frag_center[2]])

        # Mahalanobis mesafesi
        mahal = self.kf.mahalanobis(
            track.kf_mean, track.kf_cov, measurement
        )

        # Uç nokta mesafesi — çok uzaksa erken çık
        if track.fragments:
            last_frag  = track.fragments[-1]
            ep_dist_mm = last_frag.min_endpoint_distance_to(frag)
            if ep_dist_mm > self.cfg.max_match_distance_mm:
                return 1e6
            ep_norm = min(ep_dist_mm / self.cfg.max_match_distance_mm, 1.0)
        else:
            ep_norm = 0.5

        # Teğet sürekliliği
        tang_cost = 0.5
        if track.fragments:
            last_frag = track.fragments[-1]
            t_self, t_other = last_frag.best_connection_tangents(frag)
            tang_cost = float(
                1.0 - abs(np.dot(t_self, t_other))
            )

        # Ağırlıklı toplam
        cost = (
            0.50 * min(mahal / self.cfg.mahalanobis_threshold, 1.0)
            + 0.30 * ep_norm
            + 0.20 * tang_cost
        )
        return cost

    # ──────────────────────────────────────────────────────
    # İZ YÖNETİMİ
    # ──────────────────────────────────────────────────────

    def _predict_all(self) -> None:
        """Tüm izler için Kalman predict."""
        for track in self.tracks:
            track.kf_mean, track.kf_cov = self.kf.predict(
                track.kf_mean, track.kf_cov
            )
            track.age += 1
            track.frames_since_hit += 1

    def _update_track(self, track: Track, frag: Fragment) -> None:
        """Fragment'i ize ekle ve Kalman'ı güncelle."""
        track.add_fragment(frag)

        # Kalman update
        center      = frag.center
        measurement = np.array([center[0], center[2]])
        track.kf_mean, track.kf_cov = self.kf.update(
            track.kf_mean, track.kf_cov, measurement
        )

    def _create_track(self, frag: Fragment) -> Track:
        """Yeni iz aç."""
        track = Track(track_id=self._next_id)
        self._next_id += 1

        # Kalman başlat
        track.kf_mean, track.kf_cov = self.kf.initiate(frag.center)

        # Fragment ekle
        track.add_fragment(frag)
        self.tracks.append(track)

        logger.debug(f"Yeni iz açıldı: {track.track_id}")
        return track

    def _update_states(self) -> None:
        """İz durumlarını güncelle."""
        cfg = self.cfg

        for track in self.tracks:
            if track.state == TrackState.DEAD:
                continue

            if track.frames_since_hit > cfg.max_frames_since_hit:
                track.state = TrackState.DEAD
                logger.debug(f"İz kapandı: {track.track_id}")
                continue

            if track.frames_since_hit > 0:
                if track.state == TrackState.CONFIRMED:
                    track.state = TrackState.COASTING
                elif track.state == TrackState.TENTATIVE:
                    # Tentative coasting'e geçmez, direkt ölür
                    if track.frames_since_hit > 2:
                        track.state = TrackState.DEAD
            else:
                # Fragment aldı
                if (track.state == TrackState.TENTATIVE
                        and track.hits >= cfg.min_hits_to_confirm):
                    track.state = TrackState.CONFIRMED
                    logger.debug(f"İz onaylandı: {track.track_id}")
                elif track.state == TrackState.COASTING:
                    track.state = TrackState.CONFIRMED

    def get_confirmed_tracks(self) -> List[Track]:
        return [t for t in self.tracks
                if t.state == TrackState.CONFIRMED]

    def reset(self) -> None:
        """Yeni parça için tracker'ı sıfırla."""
        self.tracks    = []
        self._next_id  = 1
