import os
import pathlib
import sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
from thermal.footage import Footage, FootageSource, plant_sources, score_planted
from thermal.detect import DetectorConfig
from thermal.findings import PlausibleHeightBand
from thermal.pipeline import inspect_frames
from thermal.route import route_from_frames

root, out, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
footage = Footage.load(root, stride=stride)
if len(sys.argv) > 4 and sys.argv[4] == "tunnel":
    from thermal.footage import HeatSource
    PIPES = dict(A=(-0.80, 1.30, 0.23), B=(-0.92, 0.50, 0.13), D=(0.78, 0.80, 0.26), E=(0.86, 1.50, 0.17))
    # The loader re-levels the world from the camera's mean tilt. A camera that looks up on
    # average tilts the whole tunnel, so sources given in tunnel coordinates must be carried
    # into the loader's frame or they land off the pipes.
    import importlib.util as _u
    _sp = _u.spec_from_file_location("mk", str(pathlib.Path(__file__).with_name("make_tunnel.py")))
    _argv = sys.argv; sys.argv = ["x", "/tmp/unused"]; mk = _u.module_from_spec(_sp); _sp.loader.exec_module(mk); sys.argv = _argv
    R_UP = footage.shots[0].T_world_camera[:3, :3] @ mk.pose(footage.shots[0].index, 90)[:3, :3].T
    print("loader tilt applied to sources: %.1f deg" % np.degrees(np.arccos(np.clip((np.trace(R_UP) - 1) / 2, -1, 1))))
    def surf(pipe, y, extra=0.0):
        return R_UP @ surf0(pipe, y, extra)
    def surf0(pipe, y, extra=0.0):
        x, z, r = PIPES[pipe]; t = np.array([-0.05 - x, 0.62 - z]); t /= np.linalg.norm(t)
        return np.array([x + (r + extra) * t[0], y, z + (r + extra) * t[1]])
    sources = (HeatSource("valve, bare body", surf("D", 8.0, 0.03), 0.14, 30.0),
               HeatSource("flange joint", surf("A", 11.2, 0.055), 0.10, 20.0),
               HeatSource("steam trap", surf("B", 6.0, 0.055), 0.08, 16.0),
               HeatSource("wet insulation", surf("E", 16.5), 0.50, 8.0))
else:
    R_UP = np.eye(3)
    sources = plant_sources(footage, 4)
source = FootageSource(footage, sources)
print(source.describe(), flush=True)
frames = list(source)
run = inspect_frames(frames, source.name, DetectorConfig(), route=route_from_frames("stills", frames),
                     height_band=PlausibleHeightBand(enabled=False))
dets = {d.frame_id: d for d in run.detections}
K = footage.intrinsics
P, C, Hh = [], [], []
keep = []
for i, f in enumerate(run.frames):
    d = dets[f.thermal.frame_id]
    rgb, depth, T = f.rgbd.rgb, f.rgbd.depth_m if hasattr(f.rgbd, "depth_m") else f.rgbd.depth, f.rgbd.T_world_camera
    v, u = np.mgrid[0:K.height:2, 0:K.width:2]
    z = depth[v, u]; ok = (z > 0.4) & (z < 6.5)
    pc = np.stack([(u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z], -1)[ok]
    P.append((pc @ T[:3, :3].T + T[:3, 3]).astype(np.float32)); C.append(rgb[v, u][ok]); Hh.append(d.delta[v, u][ok].astype(np.float32))
    keep.append(dict(i=i, frame_id=f.thermal.frame_id, rgb=rgb, depth=depth, values=f.thermal.values, delta=d.delta,
                     regions=[dict(box=r.box_xyxy, peak=r.peak_delta, c=r.centroid_px, area=r.area_px) for r in d.regions]))
finds = [dict(id=f.finding_id, pos=f.position, peak=f.peak_delta, n=f.sightings, reported=f.reported) for f in run.findings]
score = score_planted(sources, run.findings)
print("\n".join(score)); print("detections", sum(len(d) for d in run.detections), "findings", len(finds), "unplaced", len(run.unplaced))
if len(sys.argv) > 5:
    from pathlib import Path
    from thermal.viewer import save_map_view, save_pipeline_strip, save_overview
    o = Path(sys.argv[5]); o.mkdir(parents=True, exist_ok=True)
    busiest = max(run.detections, key=len); shown = next(f for f in run.frames if f.thermal.frame_id == busiest.frame_id)
    note = "Procedurally generated tunnel. Geometry, colour, depth and temperature are all simulated; the detections and map are the pipeline's."
    for fn in (lambda: save_pipeline_strip(shown, busiest, o / "pipeline.png", note=note),
               lambda: save_map_view(run, o / "map-3d.png", provenance="simulated tunnel, simulated thermal"),
               lambda: save_overview(run, o / "overview.png")):
        try: print("wrote", fn())
        except Exception as e: print("figure failed:", repr(e))
    (o / "score.txt").write_text("\n".join(score) + "\n")
_inv = R_UP.T
def _T(T):
    T = np.array(T, dtype=float).copy(); T[:3, :3] = _inv @ T[:3, :3]; T[:3, 3] = _inv @ T[:3, 3]; return T
for _f in finds: _f["pos"] = _inv @ np.asarray(_f["pos"], dtype=float)
pickle.dump(dict(synthetic=len(sys.argv) > 4, name=footage.name, n=len(footage), travelled=footage.travelled_m, duration=footage.duration_s, K=(K.width, K.height, K.fx, K.fy, K.cx, K.cy),
                 P=np.concatenate(P) @ R_UP, C=np.concatenate(C), H=np.concatenate(Hh), frames=keep, findings=finds, score=score,
                 path=np.array([_inv @ s.T_world_camera[:3, 3] for s in footage.shots]), poses=[_T(s.T_world_camera) for s in footage.shots],
                 sources=[dict(name=s.name, pos=_inv @ s.position_m, rise=s.rise_c, radius=s.radius_m) for s in sources],
                 detections=sum(len(d) for d in run.detections), unplaced=len(run.unplaced)), open(out, "wb"))
