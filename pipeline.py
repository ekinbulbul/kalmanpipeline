"""
pipeline.py
Ana pipeline — tüm modülleri bir araya getirir.
Bir çekim sekansı gelince process_sequence() çağrılır.
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from pathlib import Path
import numpy as np

from config import PipelineConfig
from fragment import RawDetection, Fragment
from raycaster import Raycaster
from tracker import DefectTracker, Track
from graph_merger import GraphMerger
from defect import Defect

logger = logging.getLogger(__name__)


@dataclass
class SequenceInput:
    """
    Bir çekim sekansının girdisi.
    3 aydınlatma × 1 kamera = 3 RawDetection listesi.
    """
    part_id: str
    detections: Dict[str, List[RawDetection]]
    # {"zebra_horizontal": [...], "zebra_vertical": [...], "white": [...]}


@dataclass
class PipelineResult:
    """
    Tek bir parça için pipeline çıktısı.
    """
    part_id:          str
    defects:          List[Defect]
    total_fragments:  int
    total_tracks:     int
    processing_ms:    float

    @property
    def defect_count(self) -> int:
        return len(self.defects)

    @property
    def pass_fail(self) -> str:
        return "FAIL" if self.defects else "PASS"

    def summary(self) -> str:
        return (
            f"Parça {self.part_id}: {self.pass_fail} | "
            f"{self.defect_count} hata | "
            f"{self.total_fragments} fragment | "
            f"{self.total_tracks} iz | "
            f"{self.processing_ms:.0f}ms"
        )


class DefectPipeline:
    """
    Ana pipeline sınıfı.

    Kullanım:
        pipeline = DefectPipeline(config)
        result   = pipeline.process_sequence(sequence_input)
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

        logger.info("Pipeline başlatılıyor...")

        # Raycaster
        self.raycaster = Raycaster(
            mesh_path=cfg.mesh_path,
            camera_cfg=cfg.camera,
            encoder_cfg=cfg.encoder,
        )

        # Tracker
        self.tracker = DefectTracker(cfg.tracker)

        # Graph Merger
        self.merger = GraphMerger(cfg.merger)

        # Fragment ID sayacı (parçalar arası sıfırlanmaz)
        self._fragment_counter = 0

        logger.info("Pipeline hazır.")

    # ──────────────────────────────────────────────────────
    # ANA İŞLEM FONKSİYONU
    # ──────────────────────────────────────────────────────

    def process_sequence(
        self, seq: SequenceInput
    ) -> PipelineResult:
        """
        Bir çekim sekansını işle ve defect listesi üret.

        Akış:
        1. Her aydınlatma için:
           a. RawDetection → Fragment (raycasting)
           b. Fragment'leri tracker'a ver
        2. Sekans bitti → confirmed izleri al
        3. Graf birleştirme → defect listesi
        4. Sonuç döndür
        """
        t_start = time.perf_counter()

        self.tracker.reset()
        self.merger.reset()

        all_fragments: List[Fragment] = []
        all_tracks:    List[Track]    = []

        # Her aydınlatmayı sırayla işle
        for lighting in self.cfg.lighting_sequence:
            detections = seq.detections.get(lighting, [])

            if not detections:
                logger.debug(f"{lighting}: tespit yok")
                # Tracker'ı güncelle (boş liste → tüm izler coasting'e geçer)
                self.tracker.update([])
                continue

            logger.debug(
                f"{lighting}: {len(detections)} tespit işleniyor"
            )

            # RawDetection → Fragment
            fragments = self.raycaster.batch_convert(
                detections,
                start_id=self._fragment_counter
            )
            self._fragment_counter += len(fragments)
            all_fragments.extend(fragments)

            # Tracker güncelle
            confirmed = self.tracker.update(fragments)
            logger.debug(
                f"{lighting}: {len(fragments)} fragment → "
                f"{len(confirmed)} confirmed iz"
            )

        # Sekans tamamlandı — final confirmed izleri al
        final_tracks = self.tracker.get_confirmed_tracks()
        all_tracks   = list(self.tracker.tracks)

        logger.info(
            f"Parça {seq.part_id}: {len(final_tracks)} confirmed iz"
        )

        if not final_tracks:
            elapsed = (time.perf_counter() - t_start) * 1000
            return PipelineResult(
                part_id=seq.part_id,
                defects=[],
                total_fragments=len(all_fragments),
                total_tracks=len(all_tracks),
                processing_ms=elapsed,
            )

        # Graf birleştirme → defect
        defects = self.merger.merge(final_tracks)

        # Minimum boyut filtresi
        defects = [
            d for d in defects
            if d.length_mm >= self.cfg.min_defect_length_mm
        ]

        elapsed = (time.perf_counter() - t_start) * 1000

        result = PipelineResult(
            part_id=seq.part_id,
            defects=defects,
            total_fragments=len(all_fragments),
            total_tracks=len(all_tracks),
            processing_ms=elapsed,
        )

        logger.info(result.summary())
        return result

    # ──────────────────────────────────────────────────────
    # ÇIKTI
    # ──────────────────────────────────────────────────────

    def export_result(
        self,
        result: PipelineResult,
        output_dir: Optional[str] = None,
    ) -> dict:
        """
        Sonucu JSON-serializable dict'e dönüştür.
        UI'a veya diske göndermek için.
        """
        out_dir = output_dir or self.cfg.output_dir
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        defect_list = []
        for d in result.defects:
            defect_list.append({
                "id":              d.defect_id,
                "center_mm":       d.center_mm.tolist(),
                "polyline_mm":     d.polyline_mm.tolist(),
                "length_mm":       round(d.length_mm, 2),
                "confidence":      round(d.confidence, 3),
                "lightings_seen":  list(d.lightings_seen),
                "num_observations": d.num_observations,
                "source_images":   d.source_images,
            })

        return {
            "part_id":         result.part_id,
            "pass_fail":       result.pass_fail,
            "defect_count":    result.defect_count,
            "defects":         defect_list,
            "total_fragments": result.total_fragments,
            "total_tracks":    result.total_tracks,
            "processing_ms":   round(result.processing_ms, 1),
        }
