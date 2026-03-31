# """
# merge_crops.py

# Tam pipeline -- 3 asamali:
#   1. Fragment cikarma  (raycaster karsiligi, piksel uzayinda)
#   2. ByteTrack takip    (Kalman + 2-asamali Hungarian, grup icinde)
#   3. Graf birlestirme   (skor matrisi + bagli bilesenler + spline fit)

# Crop dosya adi deseni: crop_{crop_no}_{defect_id}.png
#   Defect gruplaması buna gore yapilir.
#   Ayni defect_id'ye sahip crop'lar ayni defect'e aittir.

# Kullanim:
#     python merge_crops.py --folder crops/images
#                           --coords  crops/koordinats/koordinatlar.txt
#                           --output  result.png
#                           --original image.png
# """

# import cv2
# import numpy as np
# import argparse
# import os
# import re
# from pathlib import Path
# from enum import Enum
# from dataclasses import dataclass, field
# from typing import List, Tuple, Optional
# from collections import defaultdict
# from scipy.optimize import linear_sum_assignment
# from scipy.sparse.csgraph import connected_components
# from scipy.sparse import csr_matrix
# from scipy.interpolate import splprep, splev
# from skimage.morphology import skeletonize


# # ================================================================
# #  ARAÇLAR
# # ================================================================

# def defect_id_from_filename(filename: str, default_id: str = "unknown") -> str:
#     """crop_X_Y.png -> Y (defect id)."""
#     base = os.path.splitext(filename)[0]
#     m = re.match(r'^crop_\d+_(\w+)$', base)
#     return m.group(1) if m else default_id


# def order_points(points: np.ndarray) -> np.ndarray:
#     """Greedy nearest-neighbor ile polyline sirasi."""
#     if len(points) <= 2:
#         return points
#     dm = np.linalg.norm(points[:, None] - points[None, :], axis=2)
#     idx = int(np.unravel_index(np.argmax(dm), dm.shape)[0])
#     visited = np.zeros(len(points), dtype=bool)
#     order = [idx]; visited[idx] = True
#     for _ in range(len(points) - 1):
#         d = dm[order[-1]].copy(); d[visited] = np.inf
#         nxt = int(np.argmin(d)); order.append(nxt); visited[nxt] = True
#     return points[order]


# def compute_tangent(pts, forward=True, n=5):
#     if len(pts) < 2:
#         return np.array([1.0, 0.0])
#     seg = pts[:min(n, len(pts))] if forward else pts[-min(n, len(pts)):]
#     v = seg[-1] - seg[0]
#     nm = np.linalg.norm(v)
#     return v / nm if nm > 1e-8 else np.array([1.0, 0.0])


# def polyline_length(pts):
#     return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) >= 2 else 0.0


# # ================================================================
# #  ADIM 1: FRAGMENT CIKARMA
# # ================================================================

# @dataclass
# class Fragment:
#     fragment_id: int
#     filename: str
#     defect_id: str
#     confidence: float
#     points: np.ndarray
#     center: np.ndarray
#     length_px: float
#     endpoints: Tuple[np.ndarray, np.ndarray]
#     tangents: Tuple[np.ndarray, np.ndarray]
#     bbox: Tuple[int, int, int, int]

#     def min_endpoint_distance_to(self, other: 'Fragment') -> float:
#         s0, e0 = self.endpoints; s1, e1 = other.endpoints
#         return float(min(np.linalg.norm(e0-s1), np.linalg.norm(e0-e1),
#                          np.linalg.norm(s0-s1), np.linalg.norm(s0-e1)))

#     def best_connection_tangents(self, other: 'Fragment'):
#         s0, e0 = self.endpoints; s1, e1 = other.endpoints
#         combos = [
#             (np.linalg.norm(e0-s1),  self.tangents[1],  other.tangents[0]),
#             (np.linalg.norm(e0-e1),  self.tangents[1], -other.tangents[1]),
#             (np.linalg.norm(s0-s1), -self.tangents[0],  other.tangents[0]),
#             (np.linalg.norm(s0-e1), -self.tangents[0], -other.tangents[1]),
#         ]
#         combos.sort(key=lambda x: x[0])
#         return combos[0][1], combos[0][2]


# def _trace_skeleton_path(skeleton: np.ndarray) -> np.ndarray:
#     """İskelet piksellerini graf olarak izleyip en uzun yolu cikar.
#     Dallanma noktalarinda geriye atlama olmaz."""
#     rows, cols = np.where(skeleton > 0)
#     if len(rows) == 0:
#         return np.zeros((0, 2), dtype=np.float32)

#     # Piksel -> index haritasi
#     px_set = set(zip(rows.tolist(), cols.tolist()))
#     px_list = list(px_set)
#     px_to_idx = {p: i for i, p in enumerate(px_list)}
#     n = len(px_list)

#     # 8-baglanti komsuluk
#     neighbors = [[] for _ in range(n)]
#     for i, (r, c) in enumerate(px_list):
#         for dr in [-1, 0, 1]:
#             for dc in [-1, 0, 1]:
#                 if dr == 0 and dc == 0: continue
#                 nb = (r + dr, c + dc)
#                 if nb in px_to_idx:
#                     neighbors[i].append(px_to_idx[nb])

#     # Uc noktalar (1 komsulu) veya hepsi dallanma ise en uzak cift
#     endpoints = [i for i in range(n) if len(neighbors[i]) == 1]
#     if len(endpoints) < 2:
#         # Kapali dongu veya dallanma — en uzak iki noktayi bul
#         endpoints = list(range(n))

#     # BFS ile en uzak uc noktayi bul (baslangic: ilk endpoint)
#     from collections import deque
#     def bfs_farthest(start):
#         dist = [-1] * n
#         dist[start] = 0
#         q = deque([start])
#         farthest = start
#         while q:
#             u = q.popleft()
#             for v in neighbors[u]:
#                 if dist[v] == -1:
#                     dist[v] = dist[u] + 1
#                     q.append(v)
#                     if dist[v] > dist[farthest]:
#                         farthest = v
#         return farthest, dist

#     # Capi bul: iki BFS
#     start = endpoints[0]
#     far1, _ = bfs_farthest(start)
#     far2, dist2 = bfs_farthest(far1)

#     # far1 -> far2 yolunu geri izle
#     parent = [-1] * n
#     visited = [False] * n
#     visited[far1] = True
#     q = deque([far1])
#     while q:
#         u = q.popleft()
#         if u == far2:
#             break
#         for v in neighbors[u]:
#             if not visited[v]:
#                 visited[v] = True
#                 parent[v] = u
#                 q.append(v)

#     # Yolu olustur
#     path = []
#     cur = far2
#     while cur != -1:
#         r, c = px_list[cur]
#         path.append([float(c), float(r)])  # (x, y)
#         cur = parent[cur]
#     path.reverse()
#     return np.array(path, dtype=np.float32)


# def extract_fragments(crop_path, origin_x, origin_y, start_frag_id, min_px=10, default_id="unknown") -> List[Fragment]:
#     img = cv2.imread(crop_path)
#     if img is None: return []
#     gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
#     cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
#     if cleaned.sum() // 255 < min_px: return []

#     num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
#     if num_labels <= 1: return []

#     fragments = []
#     fname = os.path.basename(crop_path)
#     did = defect_id_from_filename(fname, default_id=default_id)
#     frag_id = start_frag_id

#     for label in range(1, num_labels):
#         area = stats[label, cv2.CC_STAT_AREA]
#         if area < min_px: continue

#         comp_mask = (labels == label)
#         skeleton = skeletonize(comp_mask).astype(np.uint8)
#         rows, cols = np.where(skeleton > 0)

#         if len(rows) < 2:
#             contours, _ = cv2.findContours((comp_mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
#             if not contours: continue
#             pts_local = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
#             pts_local = order_points(pts_local)
#         else:
#             pts_local = _trace_skeleton_path(skeleton)
#             if len(pts_local) == 0: continue

#         pts_global = pts_local + np.array([origin_x, origin_y], dtype=np.float32)
#         confidence = min(float(area) / 500.0, 1.0)
        
#         f = Fragment(
#             fragment_id=frag_id, filename=fname,
#             defect_id=did,
#             confidence=confidence, points=pts_global,
#             center=pts_global.mean(axis=0), length_px=polyline_length(pts_global),
#             endpoints=(pts_global[0], pts_global[-1]),
#             tangents=(compute_tangent(pts_global, True), compute_tangent(pts_global, False)),
#             bbox=(origin_x, origin_y, origin_x + img.shape[1], origin_y + img.shape[0]),
#         )
#         fragments.append(f)
#         frag_id += 1

#     return fragments


# # ================================================================
# #  ADIM 2: BYTETRACK IZ TAKIBI  (grup icinde)
# # ================================================================

# class TrackState(Enum):
#     TENTATIVE = "tentative"
#     CONFIRMED = "confirmed"
#     COASTING  = "coasting"
#     DEAD      = "dead"


# class Kalman2D:
#     """Durum: [x, y, dx, dy] — piksel uzayinda."""
#     def __init__(self, q_pos=2.0, q_vel=5.0, r=4.0):
#         self.F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], dtype=np.float64)
#         self.H = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float64)
#         self.Q = np.diag([q_pos, q_pos, q_vel, q_vel])
#         self.R = np.diag([r, r])

#     def initiate(self, pos):
#         return np.array([pos[0], pos[1], 0., 0.]), np.diag([4., 4., 20., 20.])

#     def predict(self, m, c):
#         return self.F @ m, self.F @ c @ self.F.T + self.Q

#     def update(self, m, c, z):
#         S = self.H @ c @ self.H.T + self.R
#         K = c @ self.H.T @ np.linalg.inv(S)
#         return m + K @ (z - self.H @ m), (np.eye(4) - K @ self.H) @ c

#     def mahalanobis(self, m, c, z):
#         S = self.H @ c @ self.H.T + self.R
#         d = z - self.H @ m
#         return float(d @ np.linalg.inv(S) @ d)


# @dataclass
# class Track:
#     track_id: int
#     state: TrackState = TrackState.TENTATIVE
#     fragments: List[Fragment] = field(default_factory=list)
#     kf_mean: np.ndarray = field(default_factory=lambda: np.zeros(4))
#     kf_cov:  np.ndarray = field(default_factory=lambda: np.eye(4) * 10.)
#     hits: int = 0; age: int = 0; frames_since_hit: int = 0

#     @property
#     def all_points(self):
#         return np.vstack([f.points for f in self.fragments]) if self.fragments else np.zeros((0, 2))

#     @property
#     def center(self):
#         pts = self.all_points
#         return pts.mean(axis=0) if len(pts) else np.zeros(2)

#     def add_fragment(self, f):
#         self.fragments.append(f); self.hits += 1; self.frames_since_hit = 0

#     def confidence_score(self):
#         return float(np.mean([f.confidence for f in self.fragments])) if self.fragments else 0.0


# class CropTracker:
#     """ByteTrack — 2 asamali eslesme + Kalman.
#     Tek bir defect grubunun fragment'lerini izler.
#     """
#     def __init__(self, high_thresh=0.5, low_thresh=0.2, max_dist=150.,
#                  mahal_thresh=9.21, min_hits=2, max_coast=3):
#         self.kf = Kalman2D()
#         self.tracks: List[Track] = []
#         self._nid = 1
#         self.high_thresh  = high_thresh
#         self.low_thresh   = low_thresh
#         self.max_dist     = max_dist
#         self.mahal_thresh = mahal_thresh
#         self.min_hits     = min_hits
#         self.max_coast    = max_coast

#     def update(self, fragments: List[Fragment]) -> List[Track]:
#         # Kalman predict
#         for t in self.tracks:
#             t.kf_mean, t.kf_cov = self.kf.predict(t.kf_mean, t.kf_cov)
#             t.age += 1; t.frames_since_hit += 1

#         hi = [f for f in fragments if f.confidence >= self.high_thresh]
#         lo = [f for f in fragments if self.low_thresh <= f.confidence < self.high_thresh]

#         confirmed = [t for t in self.tracks if t.state == TrackState.CONFIRMED]
#         tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]
#         coasting  = [t for t in self.tracks if t.state == TrackState.COASTING]

#         # Asama 1: yuksek guven → confirmed
#         m1, ut1, uf1 = self._match(hi, confirmed)
#         # Asama 2: kalan → diger izler
#         rem_t = [confirmed[i] for i in ut1] + tentative + coasting
#         rem_f = [hi[i] for i in uf1] + lo
#         m2, ut2, uf2 = self._match(rem_f, rem_t)

#         for ti, fi in m1: self._update_track(confirmed[ti], hi[fi])
#         for ti, fi in m2: self._update_track(rem_t[ti], rem_f[fi])
#         for fi in uf2:    self._create_track(rem_f[fi])

#         self._update_states()
#         self.tracks = [t for t in self.tracks if t.state != TrackState.DEAD]
#         return [t for t in self.tracks if t.state == TrackState.CONFIRMED]

#     def _match(self, frags, tracks):
#         if not frags or not tracks:
#             return [], list(range(len(tracks))), list(range(len(frags)))
#         cost = np.full((len(tracks), len(frags)), 1e6)
#         for ti, t in enumerate(tracks):
#             for fi, f in enumerate(frags):
#                 cost[ti, fi] = self._cost(t, f)
#         ri, ci = linear_sum_assignment(cost)
#         matches, mt, mf = [], set(), set()
#         for r, c in zip(ri, ci):
#             if cost[r, c] <= self.mahal_thresh:
#                 matches.append((r, c)); mt.add(r); mf.add(c)
#         return (matches,
#                 [i for i in range(len(tracks)) if i not in mt],
#                 [i for i in range(len(frags))  if i not in mf])

#     def _cost(self, track, frag):
#         mahal = self.kf.mahalanobis(track.kf_mean, track.kf_cov, frag.center)
#         ep_norm = 0.5
#         if track.fragments:
#             ep = track.fragments[-1].min_endpoint_distance_to(frag)
#             if ep > self.max_dist: return 1e6
#             ep_norm = min(ep / self.max_dist, 1.0)
#         tang_cost = 0.5
#         if track.fragments:
#             ta, tb = track.fragments[-1].best_connection_tangents(frag)
#             tang_cost = float(1.0 - abs(np.dot(ta, tb)))
#         return 0.50 * min(mahal / self.mahal_thresh, 1.0) + 0.30 * ep_norm + 0.20 * tang_cost

#     def _update_track(self, track, frag):
#         track.add_fragment(frag)
#         track.kf_mean, track.kf_cov = self.kf.update(track.kf_mean, track.kf_cov, frag.center)

#     def _create_track(self, frag):
#         t = Track(track_id=self._nid); self._nid += 1
#         t.kf_mean, t.kf_cov = self.kf.initiate(frag.center)
#         t.add_fragment(frag); self.tracks.append(t)

#     def _update_states(self):
#         for t in self.tracks:
#             if t.state == TrackState.DEAD: continue
#             if t.frames_since_hit > self.max_coast:
#                 t.state = TrackState.DEAD; continue
#             if t.frames_since_hit > 0:
#                 if t.state == TrackState.CONFIRMED: t.state = TrackState.COASTING
#                 elif t.state == TrackState.TENTATIVE and t.frames_since_hit > 2:
#                     t.state = TrackState.DEAD
#             else:
#                 if   t.state == TrackState.TENTATIVE and t.hits >= self.min_hits:
#                     t.state = TrackState.CONFIRMED
#                 elif t.state == TrackState.COASTING:
#                     t.state = TrackState.CONFIRMED

#     def get_confirmed(self):
#         return [t for t in self.tracks if t.state == TrackState.CONFIRMED]


# # ================================================================
# #  ADIM 3: GRAF BIRLESTIRME
# # ================================================================

# class GraphMerger2D:
#     """Onaylanmis izleri defect'e donusturur — endpoint + tangent skoru."""
#     def __init__(self, max_ep_dist=120., merge_thresh=0.50,
#                  w_ep=0.60, w_tang=0.40, min_pts_spline=4):
#         self.max_ep_dist   = max_ep_dist
#         self.merge_thresh  = merge_thresh
#         self.w_ep = w_ep; self.w_tang = w_tang
#         self.min_pts_spline = min_pts_spline

#     def merge(self, tracks: List[Track]) -> List[List[Track]]:
#         if not tracks: return []
#         if len(tracks) == 1: return [tracks]
#         n = len(tracks)
#         scores = np.ones((n, n))
#         for i in range(n):
#             for j in range(i+1, n):
#                 s = self._score(tracks[i], tracks[j])
#                 scores[i,j] = scores[j,i] = s
#         adj = (scores < self.merge_thresh).astype(np.int32)
#         np.fill_diagonal(adj, 0)
#         _, labels = connected_components(csr_matrix(adj), directed=False)
#         groups = defaultdict(list)
#         for i, lbl in enumerate(labels): groups[lbl].append(tracks[i])
#         return list(groups.values())

#     def _score(self, t1, t2):
#         p1, p2 = t1.all_points, t2.all_points
#         if len(p1) == 0 or len(p2) == 0: return 1e6
#         s1, e1, s2, e2 = p1[0], p1[-1], p2[0], p2[-1]
#         ep = float(min(np.linalg.norm(e1-s2), np.linalg.norm(e1-e2),
#                        np.linalg.norm(s1-s2), np.linalg.norm(s1-e2)))
#         if ep > self.max_ep_dist: return 1e6
#         ep_n = ep / self.max_ep_dist
#         tang = self._tang_cost(p1, p2)
#         return float(np.clip(self.w_ep * ep_n + self.w_tang * tang, 0, 1))

#     def _tang_cost(self, p1, p2):
#         if len(p1) < 2 or len(p2) < 2: return 0.5
#         ts1 = compute_tangent(p1, True);  te1 = compute_tangent(p1, False)
#         ts2 = compute_tangent(p2, True);  te2 = compute_tangent(p2, False)
#         s1,e1,s2,e2 = p1[0],p1[-1],p2[0],p2[-1]
#         combos = [(np.linalg.norm(e1-s2), te1, ts2), (np.linalg.norm(e1-e2), te1, -te2),
#                   (np.linalg.norm(s1-s2),-ts1, ts2), (np.linalg.norm(s1-e2),-ts1,-te2)]
#         combos.sort(key=lambda x: x[0])
#         return 1.0 - abs(float(np.dot(combos[0][1], combos[0][2])))

#     def fit_spline(self, points):
#         n = len(points)
#         if n < self.min_pts_spline: return points
#         try:
#             tck, _ = splprep([points[:,0], points[:,1]],
#                              s=max(n*0.1, 1.0), k=min(3, n-1))
#             u_new = np.linspace(0, 1, max(n*2, 20))
#             x, y = splev(u_new, tck)
#             return np.column_stack([x, y])
#         except Exception:
#             return points


# # ================================================================
# #  YARDIMCILAR
# # ================================================================

# def load_coordinates(path):
#     coords = {}
#     with open(path) as f:
#         for line in f:
#             line = line.strip()
#             if not line or line.startswith("#"): continue
#             parts = line.split()
#             if len(parts) < 5: continue
#             try: coords[parts[0]] = tuple(int(p) for p in parts[1:5])
#             except ValueError: pass
#     return coords


# def _draw_single_defect(dd, canvas_size, color, original_img=None):
#     """Tek bir defect icin goruntu olustur."""
#     h, w = canvas_size
#     if original_img and os.path.exists(original_img):
#         canvas = cv2.imread(original_img)
#         if canvas is None or canvas.shape[:2] != (h, w):
#             canvas = np.zeros((h, w, 3), dtype=np.uint8)
#     else:
#         canvas = np.zeros((h, w, 3), dtype=np.uint8)

#     tracks = dd["tracks"]
#     did    = dd["defect_id"]

#     # Her fragment
#     for track in tracks:
#         for frag in track.fragments:
#             pts = frag.points.astype(np.int32)
#             # Ham polyline (renkli)
#             for k in range(len(pts) - 1):
#                 p1 = (int(np.clip(pts[k][0],   0, w-1)), int(np.clip(pts[k][1],   0, h-1)))
#                 p2 = (int(np.clip(pts[k+1][0], 0, w-1)), int(np.clip(pts[k+1][1], 0, h-1)))
#                 cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)


#     # Defect etiketi
#     all_pts = np.vstack([t.all_points for t in tracks])
#     gc  = all_pts.mean(axis=0)
#     gcx = int(np.clip(gc[0], 0, w-1))
#     gcy = int(np.clip(gc[1], 0, h-1))
#     n_frags  = sum(len(t.fragments) for t in tracks)
#     n_tracks = len(tracks)
#     cv2.circle(canvas, (gcx, gcy), 16, color, 2)
#     cv2.circle(canvas, (gcx, gcy),  4, color, -1)
#     label = f"Defect {did}  ({n_tracks} iz, {n_frags} frag, {dd['length']:.0f}px)"
#     cv2.putText(canvas, label, (gcx+20, gcy+6),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
#     # Alt bilgi
#     cv2.putText(canvas, f"Defect {did}", (10, h-12),
#                 cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180,180,180), 1, cv2.LINE_AA)
#     return canvas


# def draw_defect_images(defect_data, canvas_size, output_dir, original_img=None):
#     """Her defect icin ayri goruntu dosyasi olustur ve kaydet."""
#     Path(output_dir).mkdir(parents=True, exist_ok=True)
#     palette = [(0,255,100),(0,150,255),(255,50,150),(100,255,255),
#                (200,100,255),(50,200,200),(255,200,50),(50,100,255)]
#     saved = []
#     for gi, dd in enumerate(defect_data):
#         color = palette[gi % len(palette)]
#         canvas = _draw_single_defect(dd, canvas_size, color, original_img)
#         out_path = str(Path(output_dir) / f"defect_{dd['defect_id']}.png")
#         cv2.imwrite(out_path, canvas)
#         print(f"  Kaydedildi: {out_path}")
#         saved.append(out_path)
#     return saved


# # ================================================================
# #  ANA AKIS
# # ================================================================

# def main():
#     parser = argparse.ArgumentParser(
#         description="merge_crops: Fragment + ByteTrack + Graf birlestirme"
#     )
#     parser.add_argument("--folder",      required=True)
#     parser.add_argument("--coords",      required=True)
#     parser.add_argument("--output",      default="crops/output",
#                         help="Cikti klasoru (her defect icin ayri PNG uretilir)")
#     parser.add_argument("--original",    default=None)
#     parser.add_argument("--threshold",   type=float, default=0.50,
#                         help="Graf birlestirme esigi (varsayilan: 0.50)")
#     parser.add_argument("--track-dist",  type=float, default=150.,
#                         help="ByteTrack maks eslesme mesafesi px (varsayilan: 150)")
#     parser.add_argument("--merge-dist",  type=float, default=120.,
#                         help="Graf merger maks uc nokta mesafesi px (varsayilan: 120)")
#     parser.add_argument("--canvas-w",    type=int, default=None)
#     parser.add_argument("--canvas-h",    type=int, default=None)
#     parser.add_argument("--default-id",  type=str, default="unknown",
#                         help="Dosya adinda defect id yoksa kullanilacak varsayilan ID")
#     args = parser.parse_args()

#     print("=" * 60)
#     print("Tam Pipeline: Fragment + ByteTrack + Graf Birlestirme")
#     print("Gruplama: dosya adindaki defect_id'ye gore")
#     print("=" * 60)

#     # 1. Koordinatlari oku
#     coords = load_coordinates(args.coords)
#     print(f"\nKoordinat: {len(coords)} giris")

#     # ── ADIM 1: Fragment cikarma ──────────────────────────────
#     print("\n--- ADIM 1: Fragment cikarma ---")
#     folder = Path(args.folder)
#     defect_groups: dict[str, List[Fragment]] = defaultdict(list)
#     frag_id = 0

#     for fname, (x, y, w, h) in coords.items():
#         crop_path = folder / fname
#         if not crop_path.exists():
#             print(f"  UYARI: {crop_path} bulunamadi"); continue
        
#         frags = extract_fragments(str(crop_path), x, y, frag_id, default_id=args.default_id)
#         if not frags:
#             print(f"  UYARI: {fname} -> fragment cikarilamadi"); continue
            
#         for f in frags:
#             defect_groups[f.defect_id].append(f)
#             print(f"  [{f.defect_id}] {fname} (frag_{f.fragment_id}): "
#                   f"merkez=({f.center[0]:.0f},{f.center[1]:.0f})  "
#                   f"uzunluk={f.length_px:.0f}px  conf={f.confidence:.2f}")
#             frag_id += 1

#     if not defect_groups:
#         print("Hic fragment yok — cikiliyor."); return

#     print(f"\nDefect gruplari: {sorted(defect_groups.keys())}")
#     for did, frags in sorted(defect_groups.items()):
#         print(f"  Grup {did}: {[f.filename for f in frags]}")

#     # ── ADIM 2 + 3: Her defect grubu icin ByteTrack + Graf ───
#     all_defect_data = []
#     merger = GraphMerger2D(max_ep_dist=args.merge_dist, merge_thresh=args.threshold)

#     for did in sorted(defect_groups.keys()):
#         frags = defect_groups[did]
#         print(f"\n--- Defect {did}: {len(frags)} fragment ---")

#         # ADIM 2: ByteTrack — hepsi tek batch
#         print(f"  ByteTrack (tum fragmentler tek batch):")
#         tracker = CropTracker(max_dist=args.track_dist, min_hits=1)
#         tracker.update(frags)

#         all_tracks   = list(tracker.tracks)
#         final_tracks = tracker.get_confirmed()
#         print(f"  {len(frags)} fragment -> {len(all_tracks)} iz "
#               f"({len(final_tracks)} confirmed)")
#         for t in all_tracks:
#             fnames = [f.filename for f in t.fragments]
#             print(f"    Track {t.track_id} [{t.state.value}] hits={t.hits}: {fnames}")

#         if not final_tracks:
#             # Hic confirmed yok: tum izleri kullan (kucuk gruplar icin)
#             final_tracks = all_tracks
#             print(f"  (Confirmed yok, tum izler kullaniliyor)")

#         # ADIM 3: Graf birlestirme (grup icinde)
#         print(f"  Graf birlestirme:")
#         sub_groups = merger.merge(final_tracks)
#         print(f"  {len(final_tracks)} iz -> {len(sub_groups)} alt grup")

#         for sg in sub_groups:
#             all_pts = np.vstack([t.all_points for t in sg])
#             ordered = order_points(all_pts)
#             spline  = merger.fit_spline(ordered)
#             length  = polyline_length(spline)
#             n_frags = sum(len(t.fragments) for t in sg)
#             fnames  = [f.filename for t in sg for f in t.fragments]
#             print(f"    Alt grup: {len(sg)} iz, {n_frags} frag, {length:.0f}px — {fnames}")
#             all_defect_data.append({
#                 "defect_id": did,
#                 "tracks":    sg,
#                 "spline":    spline,
#                 "length":    length,
#             })

#     # ── Canvas boyutu ────────────────────────────────────────
#     if args.canvas_w and args.canvas_h:
#         canvas_size = (args.canvas_h, args.canvas_w)
#     elif args.original and os.path.exists(args.original):
#         orig = cv2.imread(args.original)
#         canvas_size = orig.shape[:2] if orig is not None else (700, 1200)
#     else:
#         all_pts = np.vstack([t.all_points for dd in all_defect_data for t in dd["tracks"]])
#         canvas_size = (int(all_pts[:,1].max())+50, int(all_pts[:,0].max())+50)

#     # ── Cikti: her defect icin ayri goruntu ─────────────────
#     print(f"\n--- Cikti goruntuleri: {args.output} ---")
#     saved = draw_defect_images(all_defect_data, canvas_size, args.output, args.original)
#     print(f"Toplam {len(saved)} goruntu kaydedildi.")

#     print(f"\n{'='*60}")
#     total_f = sum(len(fs) for fs in defect_groups.values())
#     print(f"Ozet: {total_f} fragment -> {len(defect_groups)} defect grubu "
#           f"-> {len(all_defect_data)} defect sonucu")
#     print(f"{'='*60}")


# if __name__ == "__main__":
#     main()


"""
merge_crops_final.py - defect_id kolonlu koordinatlar.txt destekli tam pipeline

koordinatlar.txt formati:
    # dosya_adi             x      y      w      h      defect_id
    crop_1.png              245    25     153    213    1
    crop_2.png              380    22     232    167    1
    crop_3.png              379    169    398    271    1

Kullanim:
    python merge_crops_final.py \
        --folder crops/ \
        --coords koordinatlar.txt \
        --output output/ \
        --original image.png
"""

import cv2, numpy as np, argparse, os
from pathlib import Path
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Tuple
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from scipy.interpolate import splprep, splev
from skimage.morphology import skeletonize

# ── Araçlar ──────────────────────────────────────────────────────

def order_points(pts):
    if len(pts) <= 2: return pts
    dm = np.linalg.norm(pts[:,None]-pts[None,:], axis=2)
    idx = int(np.unravel_index(np.argmax(dm), dm.shape)[0])
    vis = np.zeros(len(pts), dtype=bool); order=[idx]; vis[idx]=True
    for _ in range(len(pts)-1):
        d=dm[order[-1]].copy(); d[vis]=np.inf
        nxt=int(np.argmin(d)); order.append(nxt); vis[nxt]=True
    return pts[order]

def tangent(pts, fwd=True, n=5):
    if len(pts)<2: return np.array([1.,0.])
    seg=pts[:min(n,len(pts))] if fwd else pts[-min(n,len(pts)):]
    v=seg[-1]-seg[0]; nm=np.linalg.norm(v)
    return v/nm if nm>1e-8 else np.array([1.,0.])

def length(pts):
    return float(np.sum(np.linalg.norm(np.diff(pts,axis=0),axis=1))) if len(pts)>=2 else 0.

# ── Koordinatlar.txt — 6. kolon defect_id ────────────────────────

def load_coords(path):
    """
    5 kolon → defect_id="1" (hepsi ayni grup)
    6 kolon → defect_id belirtilmis
    """
    coords={}
    with open(path) as f:
        for line in f:
            line=line.strip()
            if not line or line.startswith("#"): continue
            parts=line.split()
            if len(parts)<5: continue
            try:
                fname=parts[0]
                x,y,w,h=int(parts[1]),int(parts[2]),int(parts[3]),int(parts[4])
                did=str(parts[5]) if len(parts)>=6 else "1"
                coords[fname]=(x,y,w,h,did)
            except ValueError:
                print(f"  UYARI: {line}")
    return coords

# ── Fragment ──────────────────────────────────────────────────────

@dataclass
class Fragment:
    fid:int; fname:str; did:str; conf:float
    pts:np.ndarray; ctr:np.ndarray; lenpx:float
    ep:Tuple[np.ndarray,np.ndarray]
    tg:Tuple[np.ndarray,np.ndarray]
    bbox:Tuple[int,int,int,int]

    def min_ep_dist(self, o):
        s0,e0=self.ep; s1,e1=o.ep
        return float(min(np.linalg.norm(e0-s1),np.linalg.norm(e0-e1),
                         np.linalg.norm(s0-s1),np.linalg.norm(s0-e1)))

    def best_tg(self, o):
        s0,e0=self.ep; s1,e1=o.ep
        c=[(np.linalg.norm(e0-s1), self.tg[1], o.tg[0]),
           (np.linalg.norm(e0-e1), self.tg[1],-o.tg[1]),
           (np.linalg.norm(s0-s1),-self.tg[0], o.tg[0]),
           (np.linalg.norm(s0-e1),-self.tg[0],-o.tg[1])]
        c.sort(key=lambda x:x[0]); return c[0][1],c[0][2]

def trace_skel(skel):
    rows,cols=np.where(skel>0)
    if len(rows)==0: return np.zeros((0,2),dtype=np.float32)
    px=list(zip(rows.tolist(),cols.tolist()))
    p2i={p:i for i,p in enumerate(px)}; n=len(px)
    nb=[[] for _ in range(n)]
    for i,(r,c) in enumerate(px):
        for dr in [-1,0,1]:
            for dc in [-1,0,1]:
                if dr==0 and dc==0: continue
                nb2=(r+dr,c+dc)
                if nb2 in p2i: nb[i].append(p2i[nb2])
    def bfs(s):
        d=[-1]*n; d[s]=0; q=deque([s]); far=s
        while q:
            u=q.popleft()
            for v in nb[u]:
                if d[v]==-1: d[v]=d[u]+1; q.append(v)
                if d[v]>d[far]: far=v
        return far
    f1=bfs(0); f2=bfs(f1)
    par=[-1]*n; vis=[False]*n; vis[f1]=True; q=deque([f1])
    while q:
        u=q.popleft()
        if u==f2: break
        for v in nb[u]:
            if not vis[v]: vis[v]=True; par[v]=u; q.append(v)
    path=[]; cur=f2
    while cur!=-1:
        r,c=px[cur]; path.append([float(c),float(r)]); cur=par[cur]
    path.reverse(); return np.array(path,dtype=np.float32)

def extract_frags(crop_path,ox,oy,did,start_id,min_px=10):
    img=cv2.imread(crop_path)
    if img is None: return []
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    _,binary=cv2.threshold(gray,30,255,cv2.THRESH_BINARY)
    nl,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    if nl<=1: return []
    frags=[]; fname=os.path.basename(crop_path); fid=start_id
    for lbl in range(1,nl):
        area=stats[lbl,cv2.CC_STAT_AREA]
        if area<min_px: continue
        comp=(labels==lbl)
        sk=skeletonize(comp).astype(np.uint8)
        rows,cols=np.where(sk>0)
        
        px=list(zip(rows.tolist(),cols.tolist()))
        p2i={p:i for i,p in enumerate(px)}
        nb=np.zeros(len(px),dtype=int)
        for i,(r,c) in enumerate(px):
            for dr in [-1,0,1]:
                for dc in [-1,0,1]:
                    if dr==0 and dc==0: continue
                    if (r+dr,c+dc) in p2i: nb[i]+=1
                    
        for i,(r,c) in enumerate(px):
            if nb[i]>=3: sk[r,c]=0
            
        snl,slabs,_,_=cv2.connectedComponentsWithStats(sk,8)
        for slbl in range(1,snl):
            sub_sk=(slabs==slbl).astype(np.uint8)
            loc=trace_skel(sub_sk)
            if len(loc)<2: continue
            g=loc+np.array([ox,oy],dtype=np.float32)
            conf=min(float(area)/500.,1.)
            frags.append(Fragment(
                fid=fid,fname=fname,did=did,conf=conf,pts=g,
                ctr=g.mean(axis=0),lenpx=length(g),
                ep=(g[0],g[-1]),
                tg=(tangent(g,True),tangent(g,False)),
                bbox=(ox,oy,ox+img.shape[1],oy+img.shape[0]),
            ))
            fid+=1
    return frags

# ── ByteTrack ─────────────────────────────────────────────────────

class TS(Enum):
    T="tentative"; C="confirmed"; CO="coasting"; D="dead"

class Kalman2D:
    def __init__(self,qp=2.,qv=5.,r=4.):
        self.F=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],dtype=np.float64)
        self.H=np.array([[1,0,0,0],[0,1,0,0]],dtype=np.float64)
        self.Q=np.diag([qp,qp,qv,qv]); self.R=np.diag([r,r])
    def init(self,pos): return np.array([pos[0],pos[1],0.,0.]),np.diag([4.,4.,20.,20.])
    def pred(self,m,c): return self.F@m, self.F@c@self.F.T+self.Q
    def upd(self,m,c,z):
        S=self.H@c@self.H.T+self.R; K=c@self.H.T@np.linalg.inv(S)
        return m+K@(z-self.H@m),(np.eye(4)-K@self.H)@c
    def mah(self,m,c,z):
        S=self.H@c@self.H.T+self.R; d=z-self.H@m
        return float(d@np.linalg.inv(S)@d)

@dataclass
class Track:
    tid:int; state:TS=TS.T; frags:List[Fragment]=field(default_factory=list)
    km:np.ndarray=field(default_factory=lambda:np.zeros(4))
    kc:np.ndarray=field(default_factory=lambda:np.eye(4)*10.)
    hits:int=0; age:int=0; fsh:int=0
    @property
    def all_pts(self):
        return np.vstack([f.pts for f in self.frags]) if self.frags else np.zeros((0,2))
    def add(self,f): self.frags.append(f); self.hits+=1; self.fsh=0

class Tracker:
    def __init__(self,hi=.5,lo=.2,md=150.,mh=9.21,mhits=2,mc=3):
        self.kf=Kalman2D(); self.tracks=[]; self._n=1
        self.hi=hi; self.lo=lo; self.md=md; self.mh=mh; self.mhits=mhits; self.mc=mc
    def update(self,frags):
        for t in self.tracks:
            t.km,t.kc=self.kf.pred(t.km,t.kc); t.age+=1; t.fsh+=1
        hi=[f for f in frags if f.conf>=self.hi]
        lo=[f for f in frags if self.lo<=f.conf<self.hi]
        conf=[t for t in self.tracks if t.state==TS.C]
        tent=[t for t in self.tracks if t.state==TS.T]
        coast=[t for t in self.tracks if t.state==TS.CO]
        m1,ut1,uf1=self._match(hi,conf)
        rt=[conf[i] for i in ut1]+tent+coast
        rf=[hi[i] for i in uf1]+lo
        m2,ut2,uf2=self._match(rf,rt)
        for ti,fi in m1: self._upd(conf[ti],hi[fi])
        for ti,fi in m2: self._upd(rt[ti],rf[fi])
        for fi in uf2: self._new(rf[fi])
        self._states()
        self.tracks=[t for t in self.tracks if t.state!=TS.D]
        return [t for t in self.tracks if t.state==TS.C]
    def _match(self,frags,tracks):
        if not frags or not tracks:
            return [],[*range(len(tracks))],[*range(len(frags))]
        cost=np.full((len(tracks),len(frags)),1e6)
        for ti,t in enumerate(tracks):
            for fi,f in enumerate(frags): cost[ti,fi]=self._cost(t,f)
        ri,ci=linear_sum_assignment(cost)
        m,mt,mf=[],set(),set()
        for r,c in zip(ri,ci):
            if cost[r,c]<=self.mh: m.append((r,c)); mt.add(r); mf.add(c)
        return m,[i for i in range(len(tracks)) if i not in mt],[i for i in range(len(frags)) if i not in mf]
    def _cost(self,t,f):
        mah=self.kf.mah(t.km,t.kc,f.ctr); ep_n=0.5
        if t.frags:
            ep=t.frags[-1].min_ep_dist(f)
            if ep>self.md: return 1e6
            ep_n=min(ep/self.md,1.)
        tc=0.5
        if t.frags:
            ta,tb=t.frags[-1].best_tg(f); tc=float(1.-abs(np.dot(ta,tb)))
        return .5*min(mah/self.mh,1.)+.3*ep_n+.2*tc
    def _upd(self,t,f): t.add(f); t.km,t.kc=self.kf.upd(t.km,t.kc,f.ctr)
    def _new(self,f):
        t=Track(tid=self._n); self._n+=1
        t.km,t.kc=self.kf.init(f.ctr); t.add(f); self.tracks.append(t)
    def _states(self):
        for t in self.tracks:
            if t.state==TS.D: continue
            if t.fsh>self.mc: t.state=TS.D; continue
            if t.fsh>0:
                if t.state==TS.C: t.state=TS.CO
                elif t.state==TS.T and t.fsh>2: t.state=TS.D
            else:
                if t.state==TS.T and t.hits>=self.mhits: t.state=TS.C
                elif t.state==TS.CO: t.state=TS.C
    def confirmed(self): return [t for t in self.tracks if t.state==TS.C]

# ── Graf birleştirme ──────────────────────────────────────────────

class Merger:
    def __init__(self,med=120.,mt=0.50,we=0.60,wt=0.40,msp=4):
        self.med=med; self.mt=mt; self.we=we; self.wt=wt; self.msp=msp
    def merge(self,tracks):
        if not tracks: return []
        if len(tracks)==1: return [tracks]
        n=len(tracks); sc=np.ones((n,n))
        for i in range(n):
            for j in range(i+1,n):
                s=self._sc(tracks[i],tracks[j]); sc[i,j]=sc[j,i]=s
        print(f"\n    Skor matrisi ({n}x{n}):")
        for i in range(n):
            row=[]
            for j in range(n):
                if i==j: row.append("  —  ")
                elif sc[i,j]>=1e5: row.append("  ∞  ")
                else: row.append(f"{sc[i,j]:.3f}")
            fnames=[f.fname for f in tracks[i].frags]
            print(f"    T{tracks[i].tid}: {'  '.join(row)}  {fnames}")
        adj=(sc<self.mt).astype(np.int32); np.fill_diagonal(adj,0)
        _,labs=connected_components(csr_matrix(adj),directed=False)
        grps=defaultdict(list)
        for i,l in enumerate(labs): grps[l].append(tracks[i])
        return list(grps.values())
    def _sc(self,t1,t2):
        p1,p2=t1.all_pts,t2.all_pts
        if len(p1)==0 or len(p2)==0: return 1e6
        s1,e1=p1[0],p1[-1]; s2,e2=p2[0],p2[-1]
        ep=float(min(np.linalg.norm(e1-s2),np.linalg.norm(e1-e2),
                     np.linalg.norm(s1-s2),np.linalg.norm(s1-e2)))
        if ep>self.med: return 1e6
        return float(np.clip(self.we*(ep/self.med)+self.wt*self._tc(p1,p2),0,1))
    def _tc(self,p1,p2):
        if len(p1)<2 or len(p2)<2: return .5
        ts1=tangent(p1,True); te1=tangent(p1,False)
        ts2=tangent(p2,True); te2=tangent(p2,False)
        s1,e1=p1[0],p1[-1]; s2,e2=p2[0],p2[-1]
        c=[(np.linalg.norm(e1-s2),te1,ts2),(np.linalg.norm(e1-e2),te1,-te2),
           (np.linalg.norm(s1-s2),-ts1,ts2),(np.linalg.norm(s1-e2),-ts1,-te2)]
        c.sort(key=lambda x:x[0]); return 1.-abs(float(np.dot(c[0][1],c[0][2])))
    def spline(self,pts):
        n=len(pts)
        if n<self.msp: return pts
        try:
            tck,_=splprep([pts[:,0],pts[:,1]],s=max(n*.1,1.),k=min(3,n-1))
            x,y=splev(np.linspace(0,1,max(n*2,20)),tck)
            return np.column_stack([x,y])
        except: return pts

# ── Görselleştirme ────────────────────────────────────────────────

PAL=[(0,255,100),(0,150,255),(255,50,150),(100,255,255),
     (200,100,255),(50,200,200),(255,200,50),(50,100,255)]

def draw_results(results,canvas_size,out_dir,orig=None):
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    h,w=canvas_size
    def mkcanvas():
        return np.zeros((h,w,3),dtype=np.uint8)
    def cl(x,y): return int(np.clip(x,0,w-1)),int(np.clip(y,0,h-1))
    saved=[]
    for gi,dd in enumerate(results):
        col=PAL[gi%len(PAL)]; canvas=mkcanvas()
        tracks=dd["tracks"]; spl=dd["spline"]
        for t in tracks:
            for f in t.frags:
                pts=f.pts.astype(np.int32)
                for k in range(len(pts)-1):
                    cv2.line(canvas,cl(pts[k][0],pts[k][1]),cl(pts[k+1][0],pts[k+1][1]),col,1,cv2.LINE_AA)

        # Algoritmanın birleştirdiği (aynı gruptaki) fragmentlar arasını MST ile bağla
        all_f = [f for t in tracks for f in t.frags]
        if len(all_f) > 1:
            edges = []
            for i in range(len(all_f)):
                for j in range(i+1, len(all_f)):
                    fi, fj = all_f[i], all_f[j]
                    min_d = float('inf'); best = None
                    for ei in fi.ep:
                        for ej in fj.ep:
                            d = float(np.linalg.norm(ei-ej))
                            if d < min_d: min_d = d; best = (ei, ej)
                    if best: edges.append((min_d, i, j, best[0], best[1]))
            edges.sort(key=lambda x: x[0])
            parent = list(range(len(all_f)))
            def find(x):
                if parent[x] == x: return x
                parent[x] = find(parent[x]); return parent[x]
            for d, i, j, p1, p2 in edges:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    cv2.line(canvas, cl(p1[0], p1[1]), cl(p2[0], p2[1]), col, 1, cv2.LINE_AA)

        ap=np.vstack([t.all_pts for t in tracks]); gc=ap.mean(axis=0)
        gcx,gcy=cl(gc[0],gc[1]); nf=sum(len(t.frags) for t in tracks)
        cv2.putText(canvas,f"Defect {dd['did']}  ({len(tracks)} iz, {nf} frag, {dd['len']:.0f}px)",
                    (gcx+20,gcy+6),cv2.FONT_HERSHEY_SIMPLEX,.52,col,1,cv2.LINE_AA)
        cv2.putText(canvas,f"Defect {dd['did']}",(10,h-12),
                    cv2.FONT_HERSHEY_SIMPLEX,.52,(180,180,180),1,cv2.LINE_AA)
        op=str(Path(out_dir)/f"defect_{dd['did']}.png")
        cv2.imwrite(op,canvas); print(f"  Kaydedildi: {op}"); saved.append(op)
    return saved

# ── Ana akış ──────────────────────────────────────────────────────

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",     required=True)
    p.add_argument("--coords",     required=True)
    p.add_argument("--output",     default="output")
    p.add_argument("--original",   default=None)
    p.add_argument("--score-thresh", type=float, default=0.50)
    p.add_argument("--track-dist", type=float, default=150.)
    p.add_argument("--ep-thresh", type=float, default=120.)
    p.add_argument("--canvas-w",   type=int,   default=None)
    p.add_argument("--canvas-h",   type=int,   default=None)
    args=p.parse_args()

    print("="*60)
    print("merge_crops_final — defect_id kolonlu koordinatlar.txt")
    print("="*60)

    coords=load_coords(args.coords)
    print(f"\nKoordinat: {len(coords)} giris")
    id_map=defaultdict(list)
    for fname,(x,y,w,h,did) in coords.items(): id_map[did].append(fname)
    print("Defect gruplari:")
    for did,files in sorted(id_map.items()): print(f"  Defect {did}: {files}")

    print("\n--- ADIM 1: Fragment cikarma ---")
    folder=Path(args.folder); dgroups=defaultdict(list); fid=0
    for fname,(x,y,w,h,did) in coords.items():
        cp=folder/fname
        if not cp.exists(): print(f"  UYARI: {cp} bulunamadi"); continue
        frags=extract_frags(str(cp),x,y,did,fid)
        if not frags: print(f"  UYARI: {fname} → fragment cikarilamadi"); continue
        for f in frags:
            dgroups[did].append(f)
            print(f"  [Defect {did}] {fname} frag_{f.fid}: "
                  f"merkez=({f.ctr[0]:.0f},{f.ctr[1]:.0f}) "
                  f"uzunluk={f.lenpx:.0f}px conf={f.conf:.2f}")
            fid+=1

    if not dgroups: print("Hic fragment yok."); return

    all_results=[]; merger=Merger(med=args.ep_thresh, mt=args.score_thresh)
    global_did = 1

    for did in sorted(dgroups.keys()):
        frags=dgroups[did]
        print(f"\n--- Defect {did}: {len(frags)} fragment ---")
        tracker=Tracker(md=args.track_dist, mhits=1)
        tracker.update(frags)
        all_tracks=list(tracker.tracks)
        final=tracker.confirmed()
        print(f"  {len(frags)} fragment → {len(all_tracks)} iz ({len(final)} confirmed)")
        for t in all_tracks:
            print(f"    Track {t.tid} [{t.state.value}] hits={t.hits}: {[f.fname for f in t.frags]}")
        if not final: final=all_tracks; print("  (Confirmed yok — tum izler kullaniliyor)")
        print(f"  Graf birlestirme (esik={args.score_thresh}):")
        sgs=merger.merge(final)
        print(f"  {len(final)} iz → {len(sgs)} sonuc")
        for sg in sgs:
            ap=np.vstack([t.all_pts for t in sg])
            spl=merger.spline(order_points(ap)); l=length(spl)
            nf=sum(len(t.frags) for t in sg)
            print(f"    → {len(sg)} iz, {nf} frag, {l:.0f}px — {[f.fname for t in sg for f in t.frags]}")
            all_results.append({"did":str(global_did),"orig_did":did,"tracks":sg,"spline":spl,"len":l})
            global_did += 1

    if args.canvas_w and args.canvas_h:
        csz=(args.canvas_h,args.canvas_w)
    elif args.original and os.path.exists(args.original):
        orig=cv2.imread(args.original)
        csz=orig.shape[:2] if orig is not None else (700,1200)
    else:
        ap=np.vstack([t.all_pts for r in all_results for t in r["tracks"]])
        csz=(int(ap[:,1].max())+50, int(ap[:,0].max())+50)

    print(f"\n--- Cikti: {args.output} ---")
    saved=draw_results(all_results, csz, args.output, args.original)
    print(f"\n{'='*60}")
    tf=sum(len(fs) for fs in dgroups.values())
    print(f"Ozet: {tf} fragment → {len(dgroups)} defect grubu → {len(all_results)} sonuc")
    print(f"{'='*60}")

if __name__=="__main__": main()