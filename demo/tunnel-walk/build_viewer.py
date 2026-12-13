import sys, pickle, base64, json
import numpy as np
R = pickle.load(open(sys.argv[1], "rb")); OUT = sys.argv[2]
W, H, fx, fy, cx, cy = R["K"]
P, C, Hd, F, Tr = [], [], [], [], []
rng = np.random.default_rng(3)
for f in R["frames"]:
    i = f["i"]; T = R["poses"][i]; depth = f["depth"]
    v, u = np.mgrid[1:H:3, 1:W:3]; z = depth[v, u]; ok = (z > 0.4) & (z < 7.0)
    pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1)[ok]
    P.append(pc @ T[:3, :3].T + T[:3, 3]); C.append(f["rgb"][v, u][ok]); Hd.append(f["delta"][v, u][ok]); F.append(np.full(ok.sum(), i)); Tr.append((f["values"] - np.median(f["values"]))[v, u][ok])
P, C, Hd, F, Tr = np.concatenate(P), np.concatenate(C).astype(np.float32), np.concatenate(Hd), np.concatenate(F), np.concatenate(Tr)
VOX = 0.035
key = np.floor(P / VOX).astype(np.int64); key = (key[:, 0] + 4096) * (1 << 40) + (key[:, 1] + 4096) * (1 << 20) + (key[:, 2] + 4096)
order = np.lexsort((F, key)); key, P, C, Hd, F, Tr = key[order], P[order], C[order], Hd[order], F[order], Tr[order]
first = np.r_[True, key[1:] != key[:-1]]; idx = np.cumsum(first) - 1; n = idx[-1] + 1
cnt = np.bincount(idx, minlength=n)
pos = np.stack([np.bincount(idx, P[:, k], n) / cnt for k in range(3)], 1)
col = np.stack([np.bincount(idx, C[:, k], n) / cnt for k in range(3)], 1)
hmax = np.full(n, -99.0); np.maximum.at(hmax, idx, Tr)
heat = 0.5 * hmax + 0.5 * np.bincount(idx, Tr, n) / cnt      # mean rise over the frame median, across every sighting
frame = F[first]
finds = sorted([f for f in R["findings"] if f["reported"]], key=lambda f: -f["peak"])
out_f = []
for k, f in enumerate(finds, 1):
    near = (np.linalg.norm(P - f["pos"], axis=1) < 0.45) & (Hd > 5.0)
    src = min(R["sources"], key=lambda s: np.linalg.norm(s["pos"] - f["pos"]))
    out_f.append(dict(n=k, pos=[float(x) for x in f["pos"]], peak=round(float(f["peak"]), 1), sightings=int(f["n"]),
                      first=int(F[near].min()) if near.any() else 0, name=src["name"], err=round(float(np.linalg.norm(src["pos"] - f["pos"])) * 100)))
planted = [dict(name=s["name"], pos=[float(x) for x in s["pos"]], rise=float(s["rise"]),
                found=bool(min(np.linalg.norm(s["pos"] - f["pos"]) for f in finds) < s["radius"] + 0.5)) for s in R["sources"]]
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
data = dict(n=int(n), frames=int(R["n"]), pos=b64(pos.astype(np.float32)), col=b64(np.clip(col, 0, 255).astype(np.uint8)),
            heat=b64(np.clip((heat + 3) * 8, 0, 255).astype(np.uint8)), frame=b64(frame.astype(np.uint8)),
            path=[[float(x) for x in p] for p in R["path"]], findings=out_f, planted=planted,
            travelled=round(float(R["travelled"]), 1))
html = open(sys.argv[3]).read().replace("/*DATA*/null", json.dumps(data))
open(OUT, "w").write(html); print("points", n, "html MB", round(len(html) / 1e6, 1), out_f)
