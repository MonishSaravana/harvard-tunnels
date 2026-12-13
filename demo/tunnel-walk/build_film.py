import os
import sys, pickle, base64, json, io
import numpy as np
from PIL import Image, ImageFilter
import matplotlib
R = pickle.load(open(sys.argv[1], "rb")); OUT, TEMPLATE, REAL, FI = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
W, H, fx, fy, cx, cy = R["K"]
P, C, F, Tr, Hd = [], [], [], [], []
for f in R["frames"]:
    i = f["i"]; T = R["poses"][i]; depth = f["depth"]
    v, u = np.mgrid[1:H:2, 1:W:2]; z = depth[v, u]; ok = (z > 0.4) & (z < 7.0)
    pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1)[ok]
    P.append(pc @ T[:3, :3].T + T[:3, 3]); C.append(f["rgb"][v, u][ok]); F.append(np.full(ok.sum(), i))
    Tr.append((f["values"] - np.median(f["values"]))[v, u][ok]); Hd.append(f["delta"][v, u][ok])
P, C, F, Tr, Hd = np.concatenate(P), np.concatenate(C).astype(np.float32), np.concatenate(F), np.concatenate(Tr), np.concatenate(Hd)
VOX = 0.021
key = np.floor(P / VOX).astype(np.int64); key = (key[:, 0] + 4096) * (1 << 40) + (key[:, 1] + 4096) * (1 << 20) + (key[:, 2] + 4096)
order = np.lexsort((F, key)); key, P, C, F, Tr, Hd = key[order], P[order], C[order], F[order], Tr[order], Hd[order]
first = np.r_[True, key[1:] != key[:-1]]; idx = np.cumsum(first) - 1; n = idx[-1] + 1; cnt = np.bincount(idx, minlength=n)
pos = np.stack([np.bincount(idx, P[:, k], n) / cnt for k in range(3)], 1)
col = np.stack([np.bincount(idx, C[:, k], n) / cnt for k in range(3)], 1)
hmax = np.full(n, -99.0); np.maximum.at(hmax, idx, Tr); heat = 0.5 * hmax + 0.5 * np.bincount(idx, Tr, n) / cnt
frame = F[first]
finds = sorted([f for f in R["findings"] if f["reported"]], key=lambda f: -f["peak"])
out_f = []
for k, f in enumerate(finds, 1):
    near = (np.linalg.norm(P - f["pos"], axis=1) < 0.45) & (Hd > 5.0)
    hot = near & (Hd > 6.0)
    centre = P[hot].mean(0) if hot.sum() > 20 else f["pos"]          # where the warm surface is, for pointing the camera
    src = min(R["sources"], key=lambda s: np.linalg.norm(s["pos"] - f["pos"]))
    out_f.append(dict(n=k, pos=[float(x) for x in f["pos"]], look=[float(x) for x in centre], peak=round(float(f["peak"]), 1), sightings=int(f["n"]),
                      first=int(F[near].min()) if near.any() else 0, name=src["name"]))
for o in out_f:
    s = []
    for f in R["frames"]:
        pc = np.linalg.inv(R["poses"][f["i"]]) @ np.append(o["pos"], 1.0)
        if pc[2] < 0.3: continue
        uu, vv = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
        if any(r["box"][0] - 14 <= uu <= r["box"][2] + 14 and r["box"][1] - 14 <= vv <= r["box"][3] + 14 for r in f["regions"]):
            s.append([int(f["i"]), round(float(np.linalg.norm(pc[:3])), 2)])
    o["s"] = s; print("finding", o["n"], o["name"], "sightings", len(s), "closest", min([x[1] for x in s], default=None))
corners = []
for T in R["poses"]:
    c = np.array([[(u - cx) / fx, (v - cy) / fy, 1.0] for u, v in ((0, 0), (W, 0), (W, H), (0, H))]) * 0.55
    corners.append((c @ T[:3, :3].T + T[:3, 3]).round(3).tolist())
def jpg(img, q=90):
    b = io.BytesIO(); img.convert("RGB").save(b, "JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
# the featured frame again at twice the size, straight from the scene, so the stills are crisp
sys.path.insert(0, sys.argv[6]); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_argv = sys.argv; sys.argv = ["x", "/tmp/unused"]
import make_tunnel as mt
sys.argv = _argv
mt.W, mt.H, mt.FX, mt.FY, mt.CX, mt.CY = 1280, 960, mt.FX * 2, mt.FY * 2, mt.CX * 2, mt.CY * 2
def _old_pose(i, n=90):
    s = i / (n - 1); y = 0.8 + 18.4 * s
    yaw = np.radians(19) * np.sin(2 * np.pi * i / 26.0); pitch = np.radians(7 + 3 * np.sin(2 * np.pi * i / 17.0))
    f = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)]); r = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2] = r, np.cross(f, r), f
    T[:3, 3] = (-0.06 + 0.05 * np.sin(2 * np.pi * i / 40.0), y, 0.62 + 0.012 * np.sin(2 * np.pi * i / 5.0)); return T
# the still is the view the AI repaint was made from: frame 13 of the first walk, in tunnel coordinates
T13 = _old_pose(FI); rgb2, dep16, pid2 = mt.render(T13); clean = mt.LAST.astype(np.float32); dsens = dep16.astype(np.float32) / 5000.0
from thermal.footage import HeatSource, Radiometry, render_apparent
from thermal.sensor import SensorModel
from scope.data import Intrinsics
K2 = Intrinsics(1280, 960, mt.FX, mt.FY, mt.CX, mt.CY)
srcs = tuple(HeatSource(s_["name"], np.asarray(s_["pos"]), s_["radius"], s_["rise"]) for s_ in R["sources"])
app, _ = render_apparent(rgb2, clean, K2, T13, srcs, Radiometry(), 0.62)
vals2, _ = SensorModel(width=1280, height=960, blur_px=1.3, noise_c=0.08, nonuniformity_c=0.9).measure(app.astype(np.float64), 0.0, FI)
rel2 = vals2 - np.median(vals2)
def ramp(x, stops):
    x = np.clip(x, 0, 1)[..., None]; xs = np.linspace(0, 1, len(stops)); out = np.zeros(x.shape[:-1] + (3,))
    for k in range(3): out[..., k] = np.interp(x[..., 0], xs, [c[k] for c in stops])
    return out
from scipy.ndimage import gaussian_filter
near, farr = 0.5, 8.5
rng = np.random.default_rng(7)
DEPTH = [(244, 246, 248), (176, 186, 198), (104, 116, 134), (50, 58, 74), (20, 24, 34)]
IRON = [(0, 0, 10), (34, 0, 92), (112, 8, 132), (188, 38, 104), (234, 92, 34), (250, 168, 22), (255, 226, 96), (255, 255, 236)]
T_LO, T_SPAN = -2.5, 20.0
def depth_img(d):
    c = ramp(np.clip((d - near) / (farr - near), 0, 1) ** 0.7, DEPTH); c[(d <= 0) | (d > farr)] = 0; return c
def thermal_img(rel, lum, extra=0.0):
    tv = rel + 2.6 * (gaussian_filter(lum, 0.8) - float(lum.mean())) + extra
    tv = gaussian_filter(tv, 0.55 * rel.shape[1] / 1280 + 0.3)
    tv = tv + rng.normal(0, 0.24, tv.shape) + rng.normal(0, 0.11, (1, tv.shape[1])) + rng.normal(0, 0.05, (tv.shape[0], 1))
    return ramp(np.clip((tv - T_LO) / T_SPAN, 0, 1) ** 0.72, IRON)
shade = np.asarray(Image.fromarray(rgb2).convert("L"), dtype=np.float32) / 255.0
try: part = (((np.asarray(pid2).astype(np.int64) * 2654435761) % 1000) / 1000.0 - 0.5) * 2.0
except Exception: part = 0.0
# depth as a stereo depth camera returns it: matched at low resolution in disparity, so range error
# grows with distance squared; foreground edges fatten and wobble; a one-sided shadow of missing
# returns sits beside anything close, where the second camera cannot see; far surfaces break up
from scipy.ndimage import grey_erosion, median_filter, map_coordinates, binary_opening, binary_closing
def sensor_depth(clean):
    LW, LH = 512, 384
    z = np.asarray(Image.fromarray(clean.astype(np.float32)).resize((LW, LH), Image.NEAREST), dtype=np.float32)
    z = grey_erosion(z, size=(3, 3))                                   # near surfaces bleed outward
    yy, xx = np.mgrid[0:LH, 0:LW].astype(np.float32)
    wx = gaussian_filter(rng.normal(0, 1, z.shape), 2.2) * 5.0; wy = gaussian_filter(rng.normal(0, 1, z.shape), 2.2) * 5.0
    z = map_coordinates(z, [yy + wy, xx + wx], order=0, mode="nearest")  # ragged edges
    fB = 525.0 * LW / 640.0 * 0.055
    d = fB / np.maximum(z, 0.2)
    d = d + gaussian_filter(rng.normal(0, 1, z.shape), 1.1) * 0.34 + rng.normal(0, 0.05, z.shape)
    d = np.round(d * 8) / 8                                            # sub-pixel disparity steps
    bad = np.zeros(z.shape, bool)
    for k in range(1, 46):                                             # occlusion shadow, left side only
        bad[:, :-k] |= (d[:, k:] - d[:, :-k]) > k + 0.5
    zz = fB / np.maximum(d, 1e-3)
    blob = gaussian_filter(rng.random(z.shape), 2.6); blob = (blob - blob.mean()) / blob.std()
    bad |= blob > 4.2 - 0.62 * np.clip(z - 3.2, 0, 6)                  # far surfaces break up in patches
    bad |= (gaussian_filter(rng.random(z.shape), 1.6) - 0.5) / 0.088 > 3.3   # a few small holes
    bad = binary_closing(binary_opening(bad, iterations=1), iterations=1)
    zz = median_filter(zz, 3); zz[bad | (z > farr)] = 0
    return zz
dn = sensor_depth(clean)
dimg = Image.fromarray(np.clip(depth_img(dn), 0, 255).astype(np.uint8)).resize((clean.shape[1], clean.shape[0]), Image.NEAREST).filter(ImageFilter.GaussianBlur(1.1))
timg = Image.fromarray(np.clip(thermal_img(rel2, shade, part), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.35))
# every frame of the walk as the two sensor images, for the live feed in the corner
TW, TH, COLS = 200, 150, 10
rows_ = (len(R["frames"]) + COLS - 1) // COLS
sheetT = Image.new("RGB", (TW * COLS, TH * rows_)); sheetD = Image.new("RGB", (TW * COLS, TH * rows_))
for f_ in R["frames"]:
    lum = np.asarray(Image.fromarray(f_["rgb"]).convert("L"), dtype=np.float32) / 255.0
    a_ = Image.fromarray(np.clip(thermal_img(f_["values"] - np.median(f_["values"]), lum), 0, 255).astype(np.uint8)).resize((TW, TH), Image.BILINEAR)
    d_ = Image.fromarray(np.clip(depth_img(f_["depth"].astype(np.float32)), 0, 255).astype(np.uint8)).resize((TW, TH), Image.BILINEAR)
    xy = ((f_["i"] % COLS) * TW, (f_["i"] // COLS) * TH); sheetT.paste(a_, xy); sheetD.paste(d_, xy)
amb = float(np.median(vals2))
real = Image.open(REAL).convert("RGB").resize((1440, 1080), Image.LANCZOS)
from scipy.ndimage import percentile_filter
W2, H2 = 1280, 960
pc = np.linalg.inv(T13) @ np.append(np.asarray(R["sources"][0]["pos"], float), 1.0)
u0, v0 = mt.FX * pc[0] / pc[2] + mt.CX, mt.FY * pc[1] / pc[2] + mt.CY
hw = max(26.0, 1.5 * R["sources"][0]["radius"] * mt.FX / pc[2])
reg = dict(box=(u0 - hw, v0 - hw, u0 + hw, v0 + hw)) if (pc[2] > 0 and 0 < u0 < W2 and 0 < v0 < H2) else None
ys, xs = np.unravel_index(np.argmax(rel2[int(max(v0 - hw, 0)):int(v0 + hw), int(max(u0 - hw, 0)):int(u0 + hw)]), (int(v0 + hw) - int(max(v0 - hw, 0)), int(u0 + hw) - int(max(u0 - hw, 0)))) if reg else (0, 0)
row = int(max(v0 - hw, 0)) + int(ys) if reg else H2 // 2
x0, x1 = (int(max(u0 - 330, 0)), int(min(u0 + 330, W2))) if reg else (0, W2)
sl = slice(x0, x1, 3); rowv = np.convolve(rel2[row], np.ones(5) / 5, "same")
bgrow = percentile_filter(rowv, 25, size=321, mode="nearest")
profile = dict(v=[round(float(x), 2) for x in rowv[sl]], b=[round(float(x), 2) for x in bgrow[sl]], th=6, x0=0, x1=1)
W, H = W2, H2; ok = clean > 0; far = 8.5
print("still: source at", round(u0), round(v0), "row peak", round(float(rowv[x0:x1].max()), 1))
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
data = dict(n=int(n), frames=int(R["n"]), pos=b64(pos.astype(np.float32)), col=b64(np.clip(col, 0, 255).astype(np.uint8)),
            heat=b64(np.clip((heat + 3) * 8, 0, 255).astype(np.uint8)), frame=b64(frame.astype(np.uint8)),
            path=[[round(float(x), 3) for x in p] for p in R["path"]], corners=corners, findings=out_f, travelled=round(float(R["travelled"]), 1),
            img=dict(real=jpg(real, 90), depth=jpg(dimg, 92), thermal=jpg(timg, 92), sheetT=jpg(sheetT, 82), sheetD=jpg(sheetD, 82)), fi=FI,
            cols=COLS, rows=rows_, scaleT=[round(amb + T_LO), round(amb + T_LO + T_SPAN)], scaleD=[near, farr],
            profile=profile, box=[reg["box"][0] / W, reg["box"][1] / H, reg["box"][2] / W, reg["box"][3] / H] if reg else None,
            boxPeak=None, measured=round(float(ok.mean() * 100)), far=round(float(far), 1))
html = open(TEMPLATE).read().replace("/*DATA*/null", json.dumps(data))
open(OUT, "w").write(html); print("points", n, "MB", round(len(html) / 1e6, 1), [(x["n"], x["first"], x["peak"]) for x in out_f])
