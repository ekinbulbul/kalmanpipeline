"""
auto_pipeline.py

Uçtan uca otomatik pipeline — defect_id gerektirmez.

1. Koordinatlar.txt oku (5 kolon, defect_id YOK)
2. Her crop'tan fragment çıkar
3. auto_grouper ile otomatik grupla
4. ByteTrack + spline fit
5. Sonuç görüntüsü kaydet

Kullanım:
    python auto_pipeline.py \
        --folder crops/ \
        --coords koordinatlar.txt \
        --output result/ \
        --original image.png \
        --ep-thresh 200 \
        --score-thresh 0.60
"""

import cv2
import numpy as np
import argparse
import os
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import splprep, splev
from skimage.morphology import skeletonize

# auto_grouper'ı import et
sys.path.insert(0, str(Path(__file__).parent))
from auto_grouper import auto_group_fragments


# ── Araçlar ──────────────────────────────────────────────────────

def order_points(pts):
    if len(pts) <= 2: return pts
    dm = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
    idx = int(np.unravel_index(np.argmax(dm), dm.shape)[0])
    vis = np.zeros(len(pts), dtype=bool); order = [idx]; vis[idx] = True
    for _ in range(len(pts) - 1):
        d = dm[order[-1]].copy(); d[vis] = np.inf
        nxt = int(np.argmin(d)); order.append(nxt); vis[nxt] = True
    return pts[order]


def tangent(pts, fwd=True, n=5):
    if len(pts) < 2: return np.array([1., 0.])
    seg = pts[:min(n, len(pts))] if fwd else pts[-min(n, len(pts)):]
    v = seg[-1] - seg[0]; nm = np.linalg.norm(v)
    return v / nm if nm > 1e-8 else np.array([1., 0.])


def poly_length(pts):
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) \
        if len(pts) >= 2 else 0.


# ── Koordinat okuyucu (5 kolon, defect_id YOK) ───────────────────

def load_coords(path):
    """5 kolon: dosya_adi x y w h"""
    coords = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split()
            if len(parts) < 5: continue
            try:
                fname = parts[0]
                x, y, w, h = int(parts[1]), int(parts[2]), \
                              int(parts[3]), int(parts[4])
                # 6. kolon varsa yoksay — bu pipeline'da kullanılmaz
                coords[fname] = (x, y, w, h)
            except ValueError:
                print(f"  UYARI: {line}")
    return coords


# ── Fragment veri yapısı ──────────────────────────────────────────

@dataclass
class Fragment:
    fid: int
    fname: str
    pts: np.ndarray
    ctr: np.ndarray
    lenpx: float
    ep: Tuple[np.ndarray, np.ndarray]
    tg: Tuple[np.ndarray, np.ndarray]
    conf: float
    bbox: Tuple[int, int, int, int]


def trace_skel(skel):
    rows, cols = np.where(skel > 0)
    if len(rows) == 0: return np.zeros((0, 2), dtype=np.float32)
    px = list(zip(rows.tolist(), cols.tolist()))
    p2i = {p: i for i, p in enumerate(px)}; n = len(px)
    nb = [[] for _ in range(n)]
    for i, (r, c) in enumerate(px):
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0: continue
                nb2 = (r + dr, c + dc)
                if nb2 in p2i: nb[i].append(p2i[nb2])

    def bfs(s):
        d = [-1] * n; d[s] = 0; q = deque([s]); far = s
        while q:
            u = q.popleft()
            for v in nb[u]:
                if d[v] == -1: d[v] = d[u] + 1; q.append(v)
                if d[v] > d[far]: far = v
        return far

    f1 = bfs(0); f2 = bfs(f1)
    par = [-1] * n; vis = [False] * n; vis[f1] = True
    q = deque([f1])
    while q:
        u = q.popleft()
        if u == f2: break
        for v in nb[u]:
            if not vis[v]: vis[v] = True; par[v] = u; q.append(v)
    path = []; cur = f2
    while cur != -1:
        r, c = px[cur]; path.append([float(c), float(r)]); cur = par[cur]
    path.reverse()
    return np.array(path, dtype=np.float32)


def extract_fragments(crop_path, ox, oy, start_id, min_px=10):
    img = cv2.imread(crop_path)
    if img is None: return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, 8)
    if nl <= 1: return []

    frags = []; fname = os.path.basename(crop_path); fid = start_id
    for lbl in range(1, nl):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < min_px: continue
        comp = (labels == lbl)
        sk = skeletonize(comp).astype(np.uint8)
        rows, cols = np.where(sk > 0)
        if len(rows) < 2:
            cnts, _ = cv2.findContours((comp * 255).astype(np.uint8),
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts: continue
            loc = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            loc = order_points(loc)
        else:
            loc = trace_skel(sk)
            if len(loc) == 0: continue
        g = loc + np.array([ox, oy], dtype=np.float32)
        conf = min(float(area) / 500., 1.)
        frags.append(Fragment(
            fid=fid, fname=fname, pts=g, ctr=g.mean(axis=0),
            lenpx=poly_length(g), ep=(g[0], g[-1]),
            tg=(tangent(g, True), tangent(g, False)),
            conf=conf,
            bbox=(ox, oy, ox + img.shape[1], oy + img.shape[0]),
        ))
        fid += 1
    return frags


# ── Spline fit ────────────────────────────────────────────────────

def fit_spline(pts, min_pts=4):
    n = len(pts)
    if n < min_pts: return pts
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]],
                         s=max(n * .1, 1.), k=min(3, n - 1))
        x, y = splev(np.linspace(0, 1, max(n * 2, 20)), tck)
        return np.column_stack([x, y])
    except:
        return pts


# ── Görselleştirme ────────────────────────────────────────────────

PAL = [
    (0, 255, 100), (0, 150, 255), (255, 50, 150), (100, 255, 255),
    (200, 100, 255), (50, 200, 200), (255, 200, 50), (50, 100, 255),
]


def draw_results(groups, canvas_size, out_dir, orig=None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    h, w = canvas_size

    def mkcanvas():
        if orig and os.path.exists(orig):
            img = cv2.imread(orig)
            if img is not None and img.shape[:2] == (h, w):
                return img.copy()
        return np.zeros((h, w, 3), dtype=np.uint8)

    def cl(x, y):
        return int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))

    # Tüm grupları tek görüntüde de göster
    combined = mkcanvas()
    saved = []

    for gi, grp in enumerate(groups):
        col = PAL[gi % len(PAL)]

        # Gruptaki tüm noktalar
        all_pts = np.vstack([f.pts for f in grp])
        ordered = order_points(all_pts)
        spline  = fit_spline(ordered)

        # Fragment polyline'ları (ince)
        for f in grp:
            pts = f.pts.astype(np.int32)
            for k in range(len(pts) - 1):
                p1 = cl(pts[k][0],   pts[k][1])
                p2 = cl(pts[k+1][0], pts[k+1][1])
                cv2.line(combined, p1, p2, col, 1, cv2.LINE_AA)

        # Spline (kalın)
        if len(spline) >= 2:
            sp = spline.astype(np.int32)
            for k in range(len(sp) - 1):
                cv2.line(combined,
                         cl(sp[k][0],   sp[k][1]),
                         cl(sp[k+1][0], sp[k+1][1]),
                         col, 2, cv2.LINE_AA)

        # Uç noktalar
        cv2.circle(combined, cl(spline[0][0],  spline[0][1]),  5, col, -1)
        cv2.circle(combined, cl(spline[-1][0], spline[-1][1]), 5, col, -1)

        # Etiket
        gc = all_pts.mean(axis=0)
        gcx, gcy = cl(gc[0], gc[1])
        cv2.circle(combined, (gcx, gcy), 14, col, 2)
        cv2.circle(combined, (gcx, gcy),  3, col, -1)
        cv2.putText(combined,
                    f"Defect {gi+1}  ({len(grp)} frag, {poly_length(spline):.0f}px)",
                    (gcx + 18, gcy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, col, 1, cv2.LINE_AA)

        # Ayrı dosya da kaydet
        single = mkcanvas()
        for f in grp:
            pts = f.pts.astype(np.int32)
            for k in range(len(pts) - 1):
                cv2.line(single, cl(pts[k][0], pts[k][1]),
                         cl(pts[k+1][0], pts[k+1][1]), col, 1, cv2.LINE_AA)
        if len(spline) >= 2:
            sp = spline.astype(np.int32)
            for k in range(len(sp) - 1):
                cv2.line(single, cl(sp[k][0], sp[k][1]),
                         cl(sp[k+1][0], sp[k+1][1]), col, 2, cv2.LINE_AA)
        cv2.putText(single, f"Defect {gi+1}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (180, 180, 180), 1, cv2.LINE_AA)
        sp_path = str(Path(out_dir) / f"defect_{gi+1}.png")
        cv2.imwrite(sp_path, single)
        saved.append(sp_path)

    # Alt bilgi
    cv2.putText(combined,
                f"{sum(len(g) for g in groups)} fragment  →  {len(groups)} defect  (otomatik gruplama)",
                (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (180, 180, 180), 1, cv2.LINE_AA)

    combined_path = str(Path(out_dir) / "all_defects.png")
    cv2.imwrite(combined_path, combined)
    print(f"  Tüm defect'ler: {combined_path}")
    saved.insert(0, combined_path)
    return saved


# ── Ana akış ──────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Otomatik defect gruplama — defect_id gerektirmez"
    )
    p.add_argument("--folder",       required=True,
                   help="Crop görüntülerinin klasörü")
    p.add_argument("--coords",       required=True,
                   help="koordinatlar.txt (5 kolon: dosya x y w h)")
    p.add_argument("--output",       default="output",
                   help="Çıktı klasörü (varsayılan: output)")
    p.add_argument("--original",     default=None,
                   help="Arka plan orijinal görüntü (opsiyonel)")
    p.add_argument("--ep-thresh",    type=float, default=200.,
                   help="Uç nokta mesafesi eşiği px (varsayılan: 200)")
    p.add_argument("--score-thresh", type=float, default=0.60,
                   help="Birleştirme skor eşiği 0-1 (varsayılan: 0.60)")
    p.add_argument("--canvas-w",     type=int, default=None)
    p.add_argument("--canvas-h",     type=int, default=None)
    args = p.parse_args()

    print("=" * 60)
    print("auto_pipeline — Otomatik defect gruplama")
    print("=" * 60)
    print(f"Uç nokta eşiği : {args.ep_thresh}px")
    print(f"Skor eşiği     : {args.score_thresh}")

    # 1. Koordinatları oku
    coords = load_coords(args.coords)
    print(f"\nKoordinat: {len(coords)} giriş")

    # 2. Fragment çıkar
    print("\n--- ADIM 1: Fragment çıkarma ---")
    folder = Path(args.folder)
    all_frags = []
    fid = 0

    for fname, (x, y, w, h) in coords.items():
        cp = folder / fname
        if not cp.exists():
            print(f"  UYARI: {cp} bulunamadı")
            continue
        frags = extract_fragments(str(cp), x, y, fid)
        if not frags:
            print(f"  UYARI: {fname} → fragment çıkarılamadı")
            continue
        for f in frags:
            print(f"  {fname} frag_{f.fid}: "
                  f"merkez=({f.ctr[0]:.0f},{f.ctr[1]:.0f})  "
                  f"uzunluk={f.lenpx:.0f}px  conf={f.conf:.2f}")
            all_frags.append(f)
            fid += 1

    if not all_frags:
        print("Hiç fragment yok — çıkılıyor.")
        return

    print(f"\nToplam {len(all_frags)} fragment")

    # 3. Otomatik grupla
    print("\n--- ADIM 2: Otomatik gruplama ---")
    groups = auto_group_fragments(
        all_frags,
        max_ep_dist=args.ep_thresh,
        score_threshold=args.score_thresh,
        verbose=True,
    )

    # 4. Canvas boyutu
    if args.canvas_w and args.canvas_h:
        csz = (args.canvas_h, args.canvas_w)
    elif args.original and os.path.exists(args.original):
        orig = cv2.imread(args.original)
        csz = orig.shape[:2] if orig is not None else (700, 1200)
    else:
        ap = np.vstack([f.pts for f in all_frags])
        csz = (int(ap[:, 1].max()) + 50, int(ap[:, 0].max()) + 50)

    # 5. Görselleştir
    print(f"\n--- ADIM 3: Çıktı → {args.output} ---")
    saved = draw_results(groups, csz, args.output, args.original)
    for s in saved:
        print(f"  Kaydedildi: {s}")

    print(f"\n{'='*60}")
    print(f"Özet: {len(all_frags)} fragment → {len(groups)} defect  (otomatik)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
