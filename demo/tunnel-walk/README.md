# Tunnel walkthrough film

`walkthrough.html` is a 72-second captioned animation of the thermal inspection pipeline in a steam tunnel, made to be screen-recorded and narrated. Open it in a browser. **F** is full screen, **Space** plays and pauses, **R** restarts, **← →** jump between scenes. `voiceover.md` has the captions with their timings.

## What is real and what is not

Nothing in the film was recorded by Spot or in a real tunnel.

- The tunnel is procedural geometry from `make_tunnel.py`, which renders colour and depth for a 90-frame, 18.4 m walk and writes them in the TUM RGB-D layout.
- The temperatures are simulated. Four warm places are planted on the pipes at known positions and the project's own thermal renderer, detector and mapper run over the walk unchanged. All four come back, 5 to 14 cm from where they were planted.
- The opening picture (`opening-frame.png`) is an AI repaint of one simulated frame. It is appearance only; no data is taken from it.
- The depth and thermal stills are the simulation with a sensor model applied: stereo-style depth noise and occlusion shadows, thermal noise.
- "Suspected" and "confirmed" are the film's own display rule: confirmed means flagged in 3 frames with one from within 3 m. The pipeline has no confirmation step.
- The captions about an admin dashboard and about savings for Harvard describe the team's plan and estimate. Nothing in this repository sends findings anywhere or measures savings.

## Rebuilding

From the repository root, with the project's virtual environment:

```bash
.venv/bin/python demo/tunnel-walk/make_tunnel.py data/tunnel_sweep_freiburg2cam 90
```

```bash
.venv/bin/python demo/tunnel-walk/run_footage.py data/tunnel_sweep_freiburg2cam runs/tunnel-walk/run.pkl 1 tunnel runs/tunnel-walk/figures
```

```bash
.venv/bin/python demo/tunnel-walk/build_film.py runs/tunnel-walk/run.pkl demo/tunnel-walk/walkthrough.html demo/tunnel-walk/film.html demo/tunnel-walk/opening-frame.png 13 demo/tunnel-walk
```

The dataset directory name must contain `freiburg2`, because the footage loader picks camera intrinsics from it. `film.html` is the page template; `build_film.py` fills it with the point cloud and images.

One thing the run script works around: `thermal/footage.py` levels the world from the camera's average tilt, which assumes a camera that is level on average. This walk sweeps the camera up to the ceiling, so `run_footage.py` rotates the planted sources into the loader's frame and the results back out.

## Interactive heat map

`build_viewer.py` and `viewer.html` build an older, simpler page: the same point cloud with orbit, zoom and a timeline, no captions. It was last built before the camera sweep and the sensor models were added, so expect to adjust it.

```bash
.venv/bin/python demo/tunnel-walk/build_viewer.py runs/tunnel-walk/run.pkl runs/tunnel-walk/heatmap-3d.html demo/tunnel-walk/viewer.html
```
