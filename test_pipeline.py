"""
test_pipeline.py
Simüle edilmiş verilerle pipeline'ı uçtan uca test eder.
Gerçek mesh, kamera matrisi ve encoder değerleri kullanılır.
Tespit verileri simüle edilir.

Kullanım:
    python test_pipeline.py --mesh model.obj
"""

import argparse
import numpy as np
import logging
from utils import setup_logging
from config import PipelineConfig, CameraConfig, EncoderConfig
from fragment import RawDetection
from pipeline import DefectPipeline, SequenceInput

setup_logging("INFO")
logger = logging.getLogger("test")


def make_synthetic_mask(
    image_h: int,
    image_w: int,
    line_start: tuple,
    line_end: tuple,
    thickness: int = 4,
) -> np.ndarray:
    """
    Düz çizik simülasyonu için binary maske üret.
    """
    import cv2
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    cv2.line(mask, line_start, line_end, 255, thickness)
    return mask


def make_synthetic_detections(
    lighting: str,
    encoder_value: float,
    timestamp_ms: float,
    frame_id: int,
    image_h: int = 960,
    image_w: int = 1280,
) -> list:
    """
    Aydınlatmaya göre simüle edilmiş tespit oluştur.
    S şeklindeki çiziği üç aydınlatmada parça parça simüle eder.
    """
    import cv2
    from fragment import RawDetection

    detections = []

    # S çiziğinin üç bölümü farklı aydınlatmalarda görünür
    if lighting == "zebra_horizontal":
        # S'in yatay bölümü
        mask = make_synthetic_mask(image_h, image_w,
                                   (400, 450), (650, 460), thickness=5)
        line_pts = np.array([
            [400 + i*5, 450 + i//10] for i in range(50)
        ], dtype=np.float32)
        confidence = 0.88

    elif lighting == "zebra_vertical":
        # S'in dikey bölümü
        mask = make_synthetic_mask(image_h, image_w,
                                   (650, 460), (660, 540), thickness=5)
        line_pts = np.array([
            [650 + i//10, 460 + i*4] for i in range(20)
        ], dtype=np.float32)
        confidence = 0.75

    elif lighting == "white":
        # S'in alt yatay bölümü
        mask = make_synthetic_mask(image_h, image_w,
                                   (660, 540), (900, 550), thickness=5)
        line_pts = np.array([
            [660 + i*6, 540 + i//15] for i in range(40)
        ], dtype=np.float32)
        confidence = 0.82

    else:
        return []

    # Kontur
    contours, _ = __import__('cv2').findContours(
        mask, __import__('cv2').RETR_EXTERNAL,
        __import__('cv2').CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []

    cnt = max(contours, key=__import__('cv2').contourArea)
    x, y, w, h = __import__('cv2').boundingRect(cnt)

    det = RawDetection(
        frame_id=frame_id,
        lighting=lighting,
        encoder_value=encoder_value,
        timestamp_ms=timestamp_ms,
        mask=mask,
        bbox=(x, y, w, h),
        contour=cnt.reshape(-1, 2).astype(np.float32),
        confidence=confidence,
    )
    return [det]


def run_test(mesh_path: str):
    logger.info("=" * 60)
    logger.info("Pipeline testi başlıyor")
    logger.info("=" * 60)

    # Config
    cfg = PipelineConfig(mesh_path=mesh_path)

    # Pipeline
    pipeline = DefectPipeline(cfg)

    # Simüle sekans: 3 aydınlatma
    encoder_values = {
        "zebra_horizontal": 15230.0,  # pulse
        "zebra_vertical":   15287.0,
        "white":            15344.0,
    }
    timestamps = {
        "zebra_horizontal": 0.0,
        "zebra_vertical":   50.0,
        "white":            100.0,
    }

    detections = {}
    for i, lighting in enumerate(cfg.lighting_sequence):
        dets = make_synthetic_detections(
            lighting=lighting,
            encoder_value=encoder_values[lighting],
            timestamp_ms=timestamps[lighting],
            frame_id=i,
        )
        detections[lighting] = dets
        logger.info(f"{lighting}: {len(dets)} simüle tespit")

    # Sekans oluştur
    seq = SequenceInput(part_id="TEST_001", detections=detections)

    # İşle
    result = pipeline.process_sequence(seq)

    # Sonuç
    logger.info("\n" + "=" * 60)
    logger.info("SONUÇ")
    logger.info("=" * 60)
    logger.info(result.summary())

    for d in result.defects:
        logger.info(f"  {d}")

    # Export
    exported = pipeline.export_result(result)
    import json
    logger.info("\nJSON çıktısı:")
    logger.info(json.dumps(exported, indent=2))

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mesh", default="Optix_File.obj",
        help="CAD mesh dosyası yolu"
    )
    args = parser.parse_args()
    run_test(args.mesh)
