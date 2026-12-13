# Voice-over for walkthrough.html

72 seconds, about 180 words. From 0:43 on, the film plays 20% slower. Each line is also the caption on screen for the time shown, so reading the captions at a normal pace keeps you in sync.

To record: open `walkthrough.html`, press **F** (full screen), start the screen recording, press **Space**. There is no on-screen instruction line any more. **R** restarts, **← →** jump between scenes.

| Time | On screen | Say |
|---|---|---|
| 0:00 – 0:04 | Colour image of the tunnel | Inside a steam tunnel: this is the colour image from Spot's cameras. |
| 0:04 – 0:08 | Depth image wipes across, with a near/far scale | This is the depth image from those same cameras: the distance to every pixel. Brighter is closer. |
| 0:08 – 0:12 | Thermal image wipes across, with a temperature scale | And this is the thermal image, from the thermal camera payload: the temperature of every pixel. |
| 0:12 – 0:18 | Whole tunnel from above, ceiling on | Spot's cameras are RGB-D: red, green, blue, and depth. Depth gives this 3D map its shape, |
| 0:18 – 0:22 | Ceiling fades, camera moves in | and the thermal camera gives it temperature. |
| 0:22 – 0:27 | Map builds; live thermal and depth frames in the corner; point counter runs | As Spot walks, we build the map in real time. |
| 0:27 – 0:33 | Down to Spot's eye level, tunnel filling in ahead | As it walks, it confirms suspected hot spots. |
| 0:33 – 0:38 | Hot spot 01 with ordinary-camera, thermal and depth frames and the temperature profile | In this case, a valve 21 degrees hotter than the area around it. |
| 0:39 – 0:43 | Same shot | On a normal camera it looks like any other valve. It takes depth and thermal vision to confirm it. |
| 0:43 – 0:47 | Four criteria appear one by one | We're not looking for one simple temperature threshold. |
| 0:47 – 0:55 | Rest of the tunnel builds | Any region consistently 6 °C above its environment is suspected. Seen up close and verified as an outlier, it is confirmed and flagged as a hot spot. |
| 0:56 – 1:03 | Top-down plan with the walked path: 3 confirmed, 1 suspected | This information is sent to the admin dashboard, along with images of each suspected hot spot. |
| 1:03 – 1:11 | Same shot | With just one walk, we map over 600,000 points, and could save Harvard hundreds of thousands of dollars. |

## Terms you can use, because the code does them

- RGB-D depth camera, radiometric thermal camera
- Pose-registered 3D point cloud
- Local-background anomaly detection (6 °C over the surrounding region, not an absolute temperature)
- Connected-region filter (a patch of pixels, not one pixel)
- Multi-view association (sightings from several frames fuse into one finding)

## What not to say

- **"Leak."** The system flags places warmer than their surroundings. A leak, failed insulation and a stuck steam trap would all look like that. Say "hot spot".
- **"Real footage" or "our tunnels".** Everything in the film is simulated: a procedurally generated tunnel, simulated depth, simulated temperatures. The opening picture is an AI repaint of one simulated frame. The film no longer carries a "Simulation" tag on screen, so the narration or a title card is the only place that gets said. The detections and the map are the real pipeline's output on that simulated input.
- **"It found every problem."** It found the four warm places that were planted, in one simulated walk.

## Numbers in the film

18.4 m walked, 628,915 map points, 45 detections fused into 4 hot spots.

"Suspected" and "confirmed" are this film's display rule, not something the project code decides: a hot spot is confirmed once it has been flagged in at least 3 frames, one of them from within 3 m. The percentage beside it is half sightings (out of 3) and half closeness (7 m down to 3 m). Hot spot 04 was flagged in 2 frames, the nearest from 3.3 m, so it ends the walk as suspected.

| Hot spot | Planted | Read as | Position error |
|---|---|---|---|
| 01 valve, bare body | +30 °C | +21.3 °C | 14 cm |
| 02 flange joint | +20 °C | +19.3 °C | 6 cm |
| 03 steam trap | +16 °C | +14.3 °C | 5 cm |
| 04 wet insulation | +8 °C | +8.1 °C | 6 cm |

## Unsupported claim

- The closing line about saving Harvard hundreds of thousands of dollars is the team's own estimate. Nothing in this repository measures or supports it.
