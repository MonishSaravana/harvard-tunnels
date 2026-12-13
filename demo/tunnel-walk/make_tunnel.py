"""Procedural service tunnel, rendered as a TUM-format RGB-D sequence.

Everything here is computed: geometry by ray casting analytic boxes and
cylinders, colour by simple lighting, depth with a Kinect-like error model.
No photograph is used anywhere.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation

OUT = Path(sys.argv[1]); FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 90
W, H, FX, FY, CX, CY = 640, 480, 520.9, 521.0, 325.1, 249.7      # the camera the loader calibrates
L, HALF, CEIL = 24.0, 1.15, 2.30
rng = np.random.default_rng(7)

# ---- materials: albedo, gloss, texture kind
M = dict(insul=((0.80, 0.73, 0.57), 0.30, "insul"), steel=((0.30, 0.28, 0.26), 0.25, "rust"),
         galv=((0.58, 0.60, 0.61), 0.45, "plain"), paint=((0.47, 0.49, 0.49), 0.15, "plain"),
         red=((0.55, 0.08, 0.06), 0.25, "plain"), black=((0.05, 0.05, 0.05), 0.2, "plain"),
         orange=((0.75, 0.33, 0.08), 0.2, "plain"), box=((0.50, 0.52, 0.52), 0.2, "plain"),
         lamp=((1, 1, 1), 0, "lamp"), step=((0.40, 0.38, 0.34), 0.0, "concrete"),
         yellow=((0.70, 0.58, 0.10), 0.1, "plain"))
cyls, boxes = [], []          # (axis, c0, c1, r, lo, hi, mat) ; (lo3, hi3, mat)
def cyl(axis, c0, c1, r, lo, hi, mat): cyls.append((axis, c0, c1, r, lo, hi, mat))
def box(lo, hi, mat): boxes.append((np.array(lo, np.float32), np.array(hi, np.float32), mat))

PIPES = dict(A=(-0.80, 1.30, 0.23), B=(-0.92, 0.50, 0.13), D=(0.78, 0.80, 0.26), E=(0.86, 1.50, 0.17))
for x, z, r in PIPES.values(): cyl(1, x, z, r, 0, L, "insul")
cyl(1, -1.10, 1.85, 0.03, 0, L, "galv"); cyl(1, -1.10, 1.95, 0.03, 0, L, "galv")
cyl(1, 0.25, 2.08, 0.14, 0, L, "galv"); cyl(1, -0.35, 2.16, 0.07, 0, L, "insul")
cyl(1, 0.42, 1.00, 0.022, 0.6, 20.6, "paint"); cyl(1, 0.42, 0.55, 0.022, 0.6, 20.6, "paint")
for k, m in enumerate(["black", "black", "orange", "black", "orange", "black"]):
    cyl(1, -0.64 + 0.032 * k, 0.022, 0.016, 0, L, m)
for name, off in (("A", 2.2), ("D", 0.9), ("E", 3.4), ("B", 1.5)):
    x, z, r = PIPES[name]
    for y in np.arange(off, L, 4.5): cyl(1, x, z, r + 0.055, y - 0.035, y + 0.035, "steel")
VALVES_D = [3.5, 8.0, 14.5, 19.5]; VALVES_A = [6.0, 16.0]
for y in VALVES_D:                       # valve on the right main: bare body, stem up, handwheel
    x, z, r = PIPES["D"]
    cyl(1, x, z, r + 0.03, y - 0.17, y + 0.17, "steel")
    cyl(2, x, y, 0.03, z + r, z + r + 0.30, "steel"); cyl(2, x, y, 0.13, z + r + 0.30, z + r + 0.325, "red")
for y in VALVES_A:                       # valve on the left main: stem toward the walkway
    x, z, r = PIPES["A"]
    cyl(1, x, z, r + 0.03, y - 0.15, y + 0.15, "steel")
    cyl(0, y, z, 0.025, x + r, x + r + 0.20, "steel"); cyl(0, y, z, 0.12, x + r + 0.20, x + r + 0.222, "red")
for y in np.arange(1.0, 20.7, 1.95): cyl(2, 0.42, y, 0.022, 0, 1.0, "paint")
for y in np.arange(1.6, L, 3.0):
    box((0.62, y - 0.04, 0), (0.94, y + 0.04, 0.55), "steel")            # saddle under the right main
    box((-1.15, y - 0.03, 0.98), (-0.72, y + 0.03, 1.07), "steel")       # bracket under the left main
    box((-1.15, y - 0.03, 0.30), (-0.86, y + 0.03, 0.37), "steel")
for y in (4.6, 11.2, 17.8):
    box((0.99, y, 1.76), (1.15, y + 0.45, 2.22), "box"); box((0.96, y + 0.18, 1.95), (0.99, y + 0.26, 2.05), "red")
LAMPS = np.array([(-0.05, y, 2.17) for y in np.arange(2.0, L, 4.0)], np.float32)
for x, y, z in LAMPS: box((x - 0.06, y - 0.13, 2.20), (x + 0.06, y + 0.13, 2.30), "lamp")
for k in range(3): box((-0.55, 21.0 + 0.3 * k, 0), (0.42, L, 0.18 * (k + 1)), "step")
box((-0.55, 21.0, 0.175), (0.42, 21.04, 0.185), "yellow")

def hash3(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 2147483647) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0
def noise(p, scale):
    q = p * scale; i = np.floor(q).astype(np.int64); f = (q - i).astype(np.float32); f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
    return out
def fbm(p, s): return 0.55 * noise(p, s) + 0.3 * noise(p, s * 2.7) + 0.15 * noise(p, s * 7.1)

def render(T):
    o = T[:3, 3].astype(np.float32)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u)], -1).reshape(-1, 3) @ T[:3, :3].T.astype(np.float32)
    N = len(d); best = np.full(N, np.inf, np.float32); pid = np.full(N, -1, np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        # room shell, hit from the inside
        lo, hi = np.array([-HALF, 0, 0], np.float32), np.array([HALF, L, CEIL], np.float32)
        tt = np.where(d > 0, (hi - o) / d, np.where(d < 0, (lo - o) / d, np.inf))
        ax = tt.argmin(1); best = tt.min(1).astype(np.float32); pid = -(ax + 1) - 3 * (d[np.arange(N), ax] > 0)   # -1..-6
        for n, (a, c0, c1, r, lo_, hi_, mat) in enumerate(cyls):
            p, q = [i for i in range(3) if i != a]
            ox, oy, dx, dy = o[p] - c0, o[q] - c1, d[:, p], d[:, q]
            A = dx * dx + dy * dy; B = ox * dx + oy * dy; C = ox * ox + oy * oy - r * r
            disc = B * B - A * C
            t = (-B - np.sqrt(np.maximum(disc, 0))) / A
            s = o[a] + t * d[:, a]
            t = np.where((disc > 0) & (t > 1e-3) & (s >= lo_) & (s <= hi_), t, np.inf)
            for cap in (lo_, hi_):                      # end caps
                tc = (cap - o[a]) / d[:, a]
                px, py = ox + tc * dx, oy + tc * dy
                t = np.minimum(t, np.where((tc > 1e-3) & (px * px + py * py <= r * r), tc, np.inf))
            m = t < best; best[m] = t[m]; pid[m] = n
        for n, (lo_, hi_, mat) in enumerate(boxes):
            t1, t2 = (lo_ - o) / d, (hi_ - o) / d
            tn, tf = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            t = np.where((tn < tf) & (tn > 1e-3), tn, np.inf)
            m = t < best; best[m] = t[m]; pid[m] = 1000 + n
    P = o + best[:, None] * d
    nrm = np.zeros((N, 3), np.float32); alb = np.zeros((N, 3), np.float32); gloss = np.zeros(N, np.float32); emit = np.zeros(N, bool)
    def paint(m, mat, pts, axis_coord=None):
        base, g, kind = M[mat]; c = np.array(base, np.float32)[None].repeat(len(pts), 0); gloss[m] = g
        if kind == "insul":
            y = axis_coord
            c *= (0.80 + 0.30 * fbm(pts, 3.0))[:, None]
            c *= (0.86 + 0.14 * np.clip(nrm[m][:, 2], -1, 1))[:, None] if False else 1
            seam = (np.mod(y, 0.9) < 0.012); strap = (np.abs(np.mod(y + 0.3, 0.9) - 0.45) < 0.012)
            c[seam] *= 0.45; c[strap] = (0.62, 0.63, 0.64)
            dust = np.clip(nrm[m][:, 2], 0, 1) ** 2 * 0.35 * (0.5 + fbm(pts, 1.3)); c = c * (1 - dust[:, None]) + np.array([0.36, 0.33, 0.28], np.float32) * dust[:, None]
            stain = np.clip(fbm(pts * np.array([1, 0.25, 1], np.float32), 2.2) - 0.62, 0, 1) * 3; c *= (1 - 0.5 * np.clip(stain, 0, 1))[:, None]
        elif kind == "rust":
            k = np.clip(fbm(pts, 9.0) * 1.6 - 0.45, 0, 1)[:, None]; c = c * (1 - k) + np.array([0.36, 0.19, 0.10], np.float32) * k
        elif kind == "concrete":
            c *= (0.7 + 0.6 * fbm(pts, 4.0))[:, None]
        elif kind == "lamp": emit[m] = True
        alb[m] = c
    for s in range(1, 7):                               # shell faces
        m = pid == -s
        if not m.any(): continue
        a = (s - 1) % 3; sign = 1.0 if s <= 3 else -1.0; nrm[m, a] = sign; pts = P[m]
        if a == 2 and s <= 3:                           # floor
            c = np.array([0.40, 0.38, 0.34], np.float32) * (0.62 + 0.7 * fbm(pts, 2.5))[:, None]
            c *= (1 - 0.35 * np.clip(fbm(pts, 0.7) - 0.55, 0, 1) * 4)[:, None]
            edge = np.clip((np.abs(pts[:, 0]) - 0.45) * 2.2, 0, 0.5); c *= (1 - edge)[:, None]
        elif a == 2:                                    # ceiling
            c = np.array([0.36, 0.35, 0.33], np.float32) * (0.7 + 0.5 * fbm(pts, 3.0))[:, None]
        else:                                           # block walls
            row = np.floor(pts[:, 2] / 0.20); mort = (np.mod(pts[:, 2], 0.20) < 0.012) | (np.mod(pts[:, 1 if a == 0 else 0] + 0.2 * np.mod(row, 2), 0.40) < 0.012)
            c = np.array([0.50, 0.48, 0.43], np.float32) * (0.72 + 0.5 * fbm(pts, 5.0))[:, None]; c[mort] *= 0.62
            c *= (1 - 0.45 * np.clip(fbm(pts * np.array([3, 3, 0.4], np.float32), 1.0) - 0.6, 0, 1) * 3)[:, None]
        alb[m] = c
    for n in np.unique(pid[(pid >= 0) & (pid < 1000)]):
        a, c0, c1, r, lo_, hi_, mat = cyls[n]; m = pid == n; pts = P[m]; p, q = [i for i in range(3) if i != a]
        rad = np.stack([pts[:, p] - c0, pts[:, q] - c1], 1); side = np.abs(np.linalg.norm(rad, axis=1) - r) < 2e-3 + 1e-3 * best[m]
        nn = np.zeros((len(pts), 3), np.float32); nn[:, p], nn[:, q] = rad[:, 0] / r, rad[:, 1] / r
        capn = np.zeros(3, np.float32); nn[~side] = 0; nn[~side, a] = np.where(pts[~side, a] < (lo_ + hi_) / 2, -1, 1)
        nrm[m] = nn; paint(m, mat, pts, pts[:, a])
    for n in np.unique(pid[pid >= 1000]):
        lo_, hi_, mat = boxes[n - 1000]; m = pid == n; pts = P[m]
        dl, dh = np.abs(pts - lo_), np.abs(pts - hi_); a = np.minimum(dl, dh).argmin(1)
        nn = np.zeros((len(pts), 3), np.float32); nn[np.arange(len(pts)), a] = np.where(dl[np.arange(len(pts)), a] < dh[np.arange(len(pts)), a], -1, 1)
        nrm[m] = nn; paint(m, mat, pts, pts[:, 1])
    # lighting: ceiling lamps, no shadows, plus a little fill carried with the camera
    view = -d / np.linalg.norm(d, axis=1, keepdims=True)
    lum = np.full(N, 0.055, np.float32); spec = np.zeros(N, np.float32)
    for k, lp in enumerate(LAMPS):
        lv = lp - P; dist2 = (lv * lv).sum(1); lv /= np.sqrt(dist2)[:, None]
        power = 1.25 * (0.75 if k == 3 else 1.0)
        ndl = np.clip((nrm * lv).sum(1), 0, 1); lum += power * (ndl * 0.85 + 0.10) / (dist2 + 0.35)
        h = lv + view; h /= np.linalg.norm(h, axis=1, keepdims=True)
        spec += power * gloss * np.clip((nrm * h).sum(1), 0, 1) ** 40 / (dist2 + 0.35)
    # cheap contact darkening where pipes meet walls and floor
    occ = 1 - 0.35 * np.exp(-np.clip(HALF - np.abs(P[:, 0]), 0, 9) / 0.10) * (pid >= 0) - 0.25 * np.exp(-P[:, 2] / 0.06) * (pid >= 0)
    col = alb * (lum * occ)[:, None] + spec[:, None]
    col[emit] = 4.0
    col = col / (1 + col * 0.55) * 1.55                    # soft shoulder
    img = np.clip(col, 0, 1).reshape(H, W, 3) ** (1 / 2.2)
    bloom = gaussian_filter(np.clip(col.reshape(H, W, 3) - 1.5, 0, 3), (6, 6, 0)) * 0.5
    img = gaussian_filter(np.clip(img + bloom, 0, 1), (0.7, 0.7, 0))
    yy, xx = np.mgrid[0:H, 0:W]; vig = 1 - 0.28 * (((xx - CX) / W) ** 2 + ((yy - CY) / H) ** 2) * 2.2
    img = img * vig[..., None] * np.array([1.0, 0.985, 0.94]) + rng.normal(0, 0.012, (H, W, 3))
    rgb = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    globals()['LAST'] = best.reshape(H, W).copy()
    # depth as a structured-light sensor would return it
    z = best.reshape(H, W).copy(); facing = np.abs((nrm * view).sum(1)).reshape(H, W)
    bad = (z > 8.5) | (z < 0.45) | emit.reshape(H, W)
    bad |= (maximum_filter(z, 5) - minimum_filter(z, 5)) > 0.10 + 0.05 * z            # lost at depth edges
    bad |= (gloss.reshape(H, W) > 0.28) & (facing < 0.22 + 0.1 * rng.random((H, W)))  # glancing off glossy jacketing
    bad |= gaussian_filter(rng.random((H, W)), 4) > 0.548                            # speckle dropouts
    bad[:, :8] = True; bad[:, -6:] = True
    z = z + rng.normal(0, 1, (H, W)) * 0.0014 * z * z
    z[bad] = 0
    return rgb, (z * 5000).astype(np.uint16), (pid.reshape(H, W))

def pose(i, n):
    s = i / (n - 1); y = 0.8 + 18.4 * s
    # square sweep so floor, both walls and the ceiling all pass through the field of view:
    # tilt straight up, pan straight across, tilt straight down, then the same mirrored
    def sm(x): x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)
    c, k = divmod(i / 12.0, 1.0); side = -1.0 if int(c) % 2 == 0 else 1.0
    up = sm(k * 3) - sm(k * 3 - 2); across = sm(k * 3 - 1)
    yaw = np.radians(21) * side * (1 - 2 * across); pitch = np.radians(-13 + 50 * up)
    f = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2] = r, np.cross(f, r), f
    T[:3, 3] = (-0.06 + 0.05 * np.sin(2 * np.pi * i / 40.0), y, 0.62 + 0.012 * np.sin(2 * np.pi * i / 5.0))
    return T

if __name__ == "__main__":
    (OUT / "rgb").mkdir(parents=True, exist_ok=True); (OUT / "depth").mkdir(exist_ok=True)
    rows_rgb, rows_d, rows_gt = [], [], []
    for i in range(FRAMES):
        T = pose(i, FRAMES); stamp = 1000.0 + 0.5 * i
        rgb, depth, _ = render(T)
        Image.fromarray(rgb).save(OUT / "rgb" / f"{stamp:.6f}.png"); Image.fromarray(depth).save(OUT / "depth" / f"{stamp:.6f}.png")
        q = Rotation.from_matrix(T[:3, :3]).as_quat(); t = T[:3, 3]
        rows_rgb.append(f"{stamp:.6f} rgb/{stamp:.6f}.png"); rows_d.append(f"{stamp:.6f} depth/{stamp:.6f}.png")
        rows_gt.append(f"{stamp:.6f} {t[0]:.5f} {t[1]:.5f} {t[2]:.5f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
        if i % 10 == 0: print("frame", i, f"depth valid {np.mean(depth > 0) * 100:.0f}%", flush=True)
    head = "# procedurally generated service tunnel - not a recording\n"
    (OUT / "rgb.txt").write_text(head + "\n".join(rows_rgb) + "\n"); (OUT / "depth.txt").write_text(head + "\n".join(rows_d) + "\n")
    (OUT / "groundtruth.txt").write_text(head + "\n".join(rows_gt) + "\n")
    (OUT / "README.txt").write_text("Procedurally generated service tunnel in TUM RGB-D layout. Geometry, colour and depth are all computed;\n"
                                    "nothing here was recorded. Rendered with the Freiburg 2 camera's intrinsics so the footage loader can read it.\n")
