# Spot thermal payload: what to check on the robot

Checks to run once with the robot and the thermal payload in front of you. Nothing
here has been run on hardware yet; the SDK findings below are read from the
protocol definitions in the local `spot-sdk` checkout (version 5.2.0), not measured.

## Already answered from the SDK

**Per-pixel absolute temperature is available.** `protos/bosdyn/api/spot_cam/logging.proto`
line 134 states that for IR, the temperature at each pixel is `0.1 * the int value in Kelvin`,
returned by `RetrieveRawDataRequest` against a stored log point. So:

    celsius = raw_value * 0.1 - 273.15

**The video stream is not that.** `compositor.proto` line 106 describes the colormap as a
mapping of radiometric data to colour "to make the images easier for people". The WebRTC or
video path gives colourised pixels; measurement must come from the raw log point path.

**The payload reports its own temperature.** `health.proto` exposes `GetTemperature`,
returning named thermometers in millidegrees C. This is separate from the robot's battery
and motor temperatures in `robot_state.proto`.

**The IR camera has its own PTZ model.** `ptz.proto` line 39 notes that IR and PTZ models
differ in tilt range, so the IR pointing angle must be read separately.

## To check with the robot

### 1. Raw IR retrieval works end to end
Store a log point with something hot in frame, retrieve the raw data, and confirm the
decoded values land near a temperature you can verify independently.

Record: the image dimensions, the dtype, and the decoded value for a known-temperature
object.

**Byte order, at the same time.** `logging.proto` line 134 gives the 0.1 K scale and says
nothing about endianness, so the decoder assumes big-endian and has no way to know whether
that is right. Print the first few raw `uint16` values of one frame read both ways and record
which gives a sane room temperature. One frame and a print statement, and it cannot be
settled afterwards from a recording.

`thermal/spot_source.py` rejects a frame whose median or hot end is physically impossible and
names byte order as the likely cause, but a uniform frame can pass that check, so the answer
has to come from here.

### 2. Capture cadence
The raw path is store-then-retrieve, not a continuous stream. Measure how long a
store-and-retrieve cycle takes.

This decides the whole operating model: continuous capture while walking, or stop at
inspection points and capture there. Record the measured cycle time.

### 3. IR PTZ angle
Confirm the IR pointing angle can be read, and that it can be read close in time to a
capture. Without it, a finding cannot be placed.

Record: whether angle and capture can be correlated, and how.

### 4. Timestamps and clock
Check which clock IR captures are stamped in, and whether it matches the clock on robot
state. A mismatch has to be resolved before any finding can be located.

### 5. Depth alongside thermal
Capture a depth image and an IR capture together and measure the gap between their capture
times. SCOPE refuses visual and depth pairs more than 0.15 s apart; note what is achievable
here.

### 6. Robot and payload temperatures populate
Confirm `GetTemperature` on the payload and the battery and motor temperatures in robot
state return real values. Record the readings at a known room temperature as a baseline for
the heat abort.

### 7. Fiducial detection
Print an AprilTag, place it on a wall, and confirm Spot reports it through the world object
service with a pose. This is the basis of route-relative localisation.

### 8. Emissivity baseline
Point the camera at a container of boiling water, then at a shiny metal surface at the same
temperature, with a contact thermometer for truth. A strip of matte tape on the metal gives
a high-emissivity reference patch beside the bare surface.

Record all three readings. The gap between them is the emissivity error this project has to
work around, measured on the actual hardware rather than assumed.

## Order

Checks 1 to 3 first, together, since they decide the architecture. The rest can follow.
