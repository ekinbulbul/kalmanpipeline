"""
defect.py
Nihai Defect veri yapısı.
Bir veya birden fazla izin birleşmesinden oluşur.
Kullanıcıya CAD üzerinde gösterilen nesne budur.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from tracker import Track


@dataclass
class Defect:
    """
    Nihai fiziksel hata nesnesi.

    Kullanıcı ekranda bu nesneyi görür:
    - CAD üzerinde bir nokta
    - Tıklayınca fotoğraflar açılır
    - Koordinat ve güven skoru gösterilir
    """

    defect_id: int
    source_tracks: List[Track]       # Hangi izlerden oluştu

    # CAD yüzeyinde konum (mm)
    center_mm: np.ndarray            # (3,) merkez koordinat
    polyline_mm: np.ndarray          # (N, 3) birleşik eğri

    # Metadata
    confidence: float                # 0-1 arası güven skoru
    length_mm: float                 # Toplam uzunluk
    lightings_seen: set              # Hangi aydınlatmalardan görüldü

    # Fotoğraf referansları — her aydınlatma için kaynak image path
    source_images: List[dict] = field(default_factory=list)
    # Örnek: [{"lighting": "zebra_h", "path": "...", "bbox": (...)}]

    @property
    def num_observations(self) -> int:
        """Toplam fragment (gözlem) sayısı."""
        return sum(len(t.fragments) for t in self.source_tracks)

    @property
    def is_high_confidence(self) -> bool:
        """Üç aydınlatmadan da görüldüyse yüksek güven."""
        return len(self.lightings_seen) >= 3

    def __repr__(self) -> str:
        return (
            f"Defect(id={self.defect_id}, "
            f"center={self.center_mm.round(1)}, "
            f"length={self.length_mm:.1f}mm, "
            f"conf={self.confidence:.2f}, "
            f"lightings={self.lightings_seen})"
        )
