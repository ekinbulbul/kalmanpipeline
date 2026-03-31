"""
auto_grouper.py

Fragment listesi alır, defect_id olmadan otomatik gruplar.

Algoritma:
  1. Tüm fragment çiftleri arasında birleşme skoru hesapla
     (uç nokta mesafesi + teğet yönü)
  2. Eşiği geçen çiftler arasında graf kenarı kur
  3. Bağlı bileşenler → her bileşen = bir defect grubu

Hiçbir insan kararı yok. Tamamen geometriden çalışır.
"""

import numpy as np
from collections import defaultdict
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix


def compute_tangent(pts, forward=True, n=5):
    if len(pts) < 2:
        return np.array([1.0, 0.0])
    seg = pts[:min(n, len(pts))] if forward else pts[-min(n, len(pts)):]
    v = seg[-1] - seg[0]
    nm = np.linalg.norm(v)
    return v / nm if nm > 1e-8 else np.array([1.0, 0.0])


def min_endpoint_distance(pts1, pts2):
    """İki polyline arasındaki minimum uç nokta mesafesi."""
    s1, e1 = pts1[0],  pts1[-1]
    s2, e2 = pts2[0],  pts2[-1]
    return float(min(
        np.linalg.norm(e1 - s2),
        np.linalg.norm(e1 - e2),
        np.linalg.norm(s1 - s2),
        np.linalg.norm(s1 - e2),
    ))


def best_tangent_pair(pts1, pts2):
    """En yakın uç nokta çiftinin teğet vektörlerini döndür."""
    s1, e1 = pts1[0], pts1[-1]
    s2, e2 = pts2[0], pts2[-1]
    ts1 = compute_tangent(pts1, True)
    te1 = compute_tangent(pts1, False)
    ts2 = compute_tangent(pts2, True)
    te2 = compute_tangent(pts2, False)

    combos = [
        (np.linalg.norm(e1 - s2),  te1,  ts2),
        (np.linalg.norm(e1 - e2),  te1, -te2),
        (np.linalg.norm(s1 - s2), -ts1,  ts2),
        (np.linalg.norm(s1 - e2), -ts1, -te2),
    ]
    combos.sort(key=lambda x: x[0])
    return combos[0][1], combos[0][2]


def compute_merge_score(pts1, pts2, max_ep_dist: float) -> float:
    """
    İki fragment arasındaki birleşme skoru.
    0   = mükemmel uyum → birleştir
    1   = kötü uyum → ayrı tut
    1e6 = çok uzak → asla birleştirme
    """
    ep = min_endpoint_distance(pts1, pts2)

    # Sert kural: çok uzaksa asla birleştirme
    if ep > max_ep_dist:
        return 1e6

    # Uç nokta mesafesi normalize
    ep_norm = ep / max_ep_dist

    # Teğet sürekliliği
    t_a, t_b = best_tangent_pair(pts1, pts2)
    tang_cost = 1.0 - abs(float(np.dot(t_a, t_b)))

    return float(np.clip(0.60 * ep_norm + 0.40 * tang_cost, 0.0, 1.0))


def auto_group_fragments(
    fragments: list,
    max_ep_dist: float = 200.0,
    score_threshold: float = 0.60,
    verbose: bool = True,
) -> list:
    """
    Fragment listesini otomatik olarak defect gruplarına ayırır.
    defect_id bilgisi kullanılmaz — tamamen geometriden çalışır.

    Args:
        fragments:       Fragment nesneleri listesi (her birinde .pts var)
        max_ep_dist:     Bu mesafeden uzak uçlar asla birleşmez (px)
        score_threshold: Bu eşiğin altındaki skorlar birleşir
        verbose:         Skor matrisini yazdır

    Returns:
        [[frag, frag, ...], [frag, ...], ...]
        Her alt liste bir defect grubunu temsil eder.
    """
    n = len(fragments)
    if n == 0:
        return []
    if n == 1:
        return [fragments]

    # Skor matrisi
    score_matrix = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            pts_i = fragments[i].pts if hasattr(fragments[i], 'pts') \
                    else fragments[i]["points"]
            pts_j = fragments[j].pts if hasattr(fragments[j], 'pts') \
                    else fragments[j]["points"]
            s = compute_merge_score(pts_i, pts_j, max_ep_dist)
            score_matrix[i, j] = s
            score_matrix[j, i] = s

    if verbose:
        print(f"\n  Otomatik gruplama skor matrisi ({n}x{n}):")
        for i in range(n):
            row = []
            for j in range(n):
                if i == j:
                    row.append("  —  ")
                elif score_matrix[i, j] >= 1e5:
                    row.append("  ∞  ")
                else:
                    row.append(f"{score_matrix[i,j]:.3f}")
            fname = (fragments[i].fname if hasattr(fragments[i], 'fname')
                     else fragments[i].get("filename", f"frag_{i}"))
            print(f"    F{i}: {'  '.join(row)}  ({fname})")

        print(f"\n  Eşik: {score_threshold}")
        print("  Birleşecek çiftler:")
        any_merge = False
        for i in range(n):
            for j in range(i + 1, n):
                if score_matrix[i, j] < score_threshold:
                    fn_i = (fragments[i].fname if hasattr(fragments[i], 'fname')
                            else f"frag_{i}")
                    fn_j = (fragments[j].fname if hasattr(fragments[j], 'fname')
                            else f"frag_{j}")
                    print(f"    F{i} ({fn_i}) ←→ F{j} ({fn_j})  "
                          f"skor={score_matrix[i,j]:.3f}")
                    any_merge = True
        if not any_merge:
            print("    (Hiçbir çift eşiği geçmedi)")

    # Adjacency matrisi → bağlı bileşenler
    adjacency = (score_matrix < score_threshold).astype(np.int32)
    np.fill_diagonal(adjacency, 0)

    _, labels = connected_components(
        csr_matrix(adjacency), directed=False
    )

    # Grupları oluştur
    groups = defaultdict(list)
    for i, lbl in enumerate(labels):
        groups[lbl].append(fragments[i])

    result = list(groups.values())

    if verbose:
        print(f"\n  Sonuç: {n} fragment → {len(result)} defect grubu")
        for gi, grp in enumerate(result):
            fnames = [
                (f.fname if hasattr(f, 'fname') else f.get("filename", "?"))
                for f in grp
            ]
            print(f"    Grup {gi + 1}: {fnames}")

    return result
