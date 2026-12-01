#!/bin/zsh
# Start a thermal tunnel inspection run.
#
# Which of these two paragraphs applies depends on the choice made below, and
# getting that wrong at the robot is the mistake this file exists to prevent.
#
# CHOICES 1 TO 5 NEVER MOVE THE ROBOT. They take no lease and never send the
# robot anywhere. You drive with the tablet. They own no E-stop either, until
# you ask the page for one, and then:
#   not holding an E-stop  closing this window stops the recording, nothing else.
#   holding an E-stop      closing this window stops the robot a few seconds
#                          later, because the endpoint it was answering for dies
#                          with it. Cutting motor power drops a standing Spot.
# The page says at the top which of those two you are in. Read it before closing
# this window, because the consequence is opposite in each.
#
# CHOICE 6 DRIVES. It takes a lease and commands motion, so that window IS the
# class E-stop: it runs the SDK's estop_nogui.py and holds the E-stop for as long
# as it is open. Quitting it stops the robot and closes the page.
#
# For choices 1 to 5, quitting (q or Ctrl-C) finishes the recording and writes
# the report. For choice 6 it does that and stops the robot, as above.
set -u
setopt no_bg_nice

cd -- "$(dirname -- "$0")"
host="${SPOT_HOST:-192.168.80.3}"
user_name="${SPOT_USER:-user}"
service="SCOPE Spot"          # the same Keychain entry the SCOPE console uses
runs="${THERMAL_RUNS:-runs}"
python=".venv/bin/python"

pause() { read -r '?Press Return to close…'; }
fail() { echo; echo "$@"; pause; exit 1; }

# 1. This laptop: environment, SDK, and no second copy already running.
if [[ ! -x "$python" ]]; then
    fail "No Python environment yet. In this folder run:" \
         "  python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
fi
if ! "$python" -c 'import bosdyn.client, numpy, scipy, PIL, rerun' 2>/dev/null; then
    fail "The Python environment is missing packages this needs. Run:" \
         "  .venv/bin/python -m pip install -r requirements.txt"
fi
if pgrep -f 'python -m thermal (live|bringup)' >/dev/null 2>&1; then
    fail "A thermal run is already going in another window. Quit that one first."
fi

# 2. What to run. Everything stays on this machine; nothing is fetched or uploaded.
echo
echo "Thermal inspection. Choices 1 to 5 never move the robot: no lease, no"
echo "movement commands. The page can hold an E-stop if you ask it to, and"
echo "then closing it stops Spot. Choice 6 drives, and says so where offered."
echo "  Power on and stand the robot from the tablet. You drive; this watches."
echo "  Ctrl-C finishes the recording and writes everything it has."
echo "  It stops itself if the payload or the robot gets too hot."
echo
echo "  Where are you?"
echo "  1  In a room      (default) a classroom, lab, workshop, anywhere indoors."
echo "                    Warm things at any height are reported, so a laptop on a"
echo "                    desk counts. No AprilTag needed."
echo "  2  In a tunnel    a steam tunnel with pipework overhead. Only findings"
echo "                    between 1.0 and 2.1 m off the floor are reported; the rest"
echo "                    are set aside, with the reason kept."
echo
echo "  Other things this can do:"
echo "  3  Repeat visit   measure against a route saved on an earlier run."
echo "  4  Show me first  no robot at all. Renders a simulated room and writes the"
echo "                    same pictures a real run writes, so you can see the output"
echo "                    before you need it."
echo "  5  Open the page  a browser console on this laptop: the same choices as"
echo "                    buttons, the knobs with a note on each, and the numbers"
echo "                    worth watching while it runs. It reads only."
echo "  6  Drive and record  the same page, plus W A S D driving from this laptop."
echo "                    THIS ONE MOVES THE ROBOT. This window becomes the class"
echo "                    E-stop and must stay open: space stops, r releases, q"
echo "                    quits and closes the page. Needs the Spot SDK checkout."
echo
read -r "choice?Press Return for a room, or 2 / 3 / 4 / 5 / 6: "
echo

# 3. The offline demo touches nothing and needs no robot, so it runs here.
if [[ "$choice" == "4" ]]; then
    "$python" -m thermal demo --place room ${=THERMAL_ARGS:-}
    exit_code=$?
    pause
    exit $exit_code
fi

# 3b. The browser console. It decides for itself whether a robot is involved, so
# it is started before the reachability check: the offline demo is one of its
# choices and needs no robot. The password is saved first all the same, because
# a prompt that appears in this window while you are looking at the page is a
# prompt nobody sees.
if [[ "$choice" == "5" ]]; then
    if ! security find-generic-password -s "$service" -a "$user_name" >/dev/null 2>&1; then
        echo "Save the Spot password for '$user_name' once, so the page does not have to ask."
        echo "It goes in your macOS Keychain, not in any file. Press Return to skip if you"
        echo "only want the offline demo."
        security add-generic-password -s "$service" -a "$user_name" -w || true
    fi
    echo
    echo "Opening the console. This window keeps it running: closing it closes the page."
    echo "This window is not an E-stop. The page is not one either until you ask it to"
    echo "hold one, and while it does, closing either stops the robot a few seconds"
    echo "later: cutting motor power drops a standing Spot. The page says which."
    echo
    "$python" -m thermal console
    exit_code=$?
    pause
    exit $exit_code
fi

# 3c. Driving. This is the only choice in this file that can move the robot, so
# it is also the only one that takes on the class E-stop. The pattern is the
# SCOPE launcher's: this window runs the SDK's own estop_nogui.py in the
# foreground and holds the E-stop for as long as it is open, while the console
# runs behind it. Quitting here closes the console.
#
# The E-stop is the SDK's rather than ours on purpose. It is the one piece of
# this that must work the first time, Boston Dynamics wrote and tested it, and
# an E-stop nobody has exercised is worse than requiring a checkout.
if [[ "$choice" == "6" ]]; then
    estop="spot-sdk/python/examples/estop/estop_nogui.py"
    if [[ ! -f "$estop" ]]; then
        fail "Driving needs the Spot SDK checkout for its E-stop, and it is not here." \
             "  Put the SDK at ./spot-sdk so that $estop exists." \
             "  Without it this cannot offer an E-stop, and without an E-stop it will" \
             "  not drive. Choice 5 records without driving and needs none of this."
    fi
    if ! security find-generic-password -s "$service" -a "$user_name" >/dev/null 2>&1; then
        echo "Save the Spot password for '$user_name' once. It goes in your macOS Keychain."
        security add-generic-password -s "$service" -a "$user_name" -w || { pause; exit 1; }
    fi
    password="$(security find-generic-password -s "$service" -a "$user_name" -w)" || { pause; exit 1; }

    echo "Looking for Spot at $host…"
    if ! nc -z -G 3 "$host" 443 >/dev/null 2>&1; then
        unset password
        fail "Spot at $host is not reachable. Join Spot's Wi-Fi and run this again."
    fi

    logs="$HOME/Library/Logs/HarvardTunnels"
    mkdir -p "$logs"
    echo "Starting the operator console (log: $logs/console.log)…"
    SPOT_PASSWORD="$password" "$python" -m drive --host "$host" --user "$user_name" \
        >"$logs/console.log" 2>&1 &
    app=$!
    trap 'kill $app 2>/dev/null; wait $app 2>/dev/null' EXIT INT TERM
    sleep 2
    if ! kill -0 "$app" 2>/dev/null; then
        echo "The console stopped right after starting. Last lines:"
        tail -n 15 "$logs/console.log"
        unset password
        fail "Fix the problem above, then run this again."
    fi

    echo
    echo "THIS WINDOW IS THE E-STOP. Keep it open while the robot is powered."
    echo "  space = STOP    r = release    q = quit (also closes the page)"
    echo
    echo "The page cannot stop the robot. This window can. Driving on the page stays"
    echo "locked until the E-stop is released and Spot is standing still."
    echo
    BOSDYN_CLIENT_USERNAME="$user_name" BOSDYN_CLIENT_PASSWORD="$password" \
        "$python" "$estop" "$host"
    exit_code=$?
    unset password
    if (( exit_code != 0 )); then
        echo
        echo "The E-stop stopped (exit $exit_code), so the console was closed too."
        echo "  MotorsOnError: Spot's motors are on from the tablet. Power them off there."
        echo "  InvalidLoginError: wrong saved password. Fix it with:"
        echo "    security delete-generic-password -s \"$service\" -a \"$user_name\""
    fi
    pause
    exit $exit_code
fi

# 4. The robot: reachable on this network before anything starts.
echo "Looking for Spot at $host…"
if ! nc -z -G 3 "$host" 443 >/dev/null 2>&1; then
    fail "Spot at $host is not reachable." \
         "  Join Spot's Wi-Fi (the network name is printed on the robot), then run this again." \
         "  If the robot has another address, run: SPOT_HOST=<address> zsh \"Start Thermal Inspection.command\"" \
         "  To see what the output looks like without a robot, run this again and choose 4."
fi

# 5. The password: the same Keychain entry the console saves, asked for once.
if ! security find-generic-password -s "$service" -a "$user_name" >/dev/null 2>&1; then
    echo "Save the Spot password for '$user_name' once. It goes in your macOS Keychain, not in any file."
    security add-generic-password -s "$service" -a "$user_name" -w || { pause; exit 1; }
fi
password="$(security find-generic-password -s "$service" -a "$user_name" -w)" || { pause; exit 1; }

if [[ "$choice" == "3" ]]; then
    if [[ -n "${THERMAL_ROUTE:-}" ]]; then
        echo "Measuring against the saved route $THERMAL_ROUTE."
        route_args=(--route "$THERMAL_ROUTE")
    else
        echo "No saved route given, so this run saves its own for next time."
        echo "  To compare with a previous visit: THERMAL_ROUTE=runs/<run>/route.json THERMAL_PREVIOUS=runs/<run>"
        route_args=()
    fi
    previous_args=()
    if [[ -n "${THERMAL_PREVIOUS:-}" ]]; then
        previous_args=(--previous "$THERMAL_PREVIOUS")
        echo "Comparing against $THERMAL_PREVIOUS."
    fi
    echo
    SPOT_PASSWORD="$password" "$python" -m thermal live \
        --host "$host" --user "$user_name" \
        "${route_args[@]}" "${previous_args[@]}" ${=THERMAL_ARGS:-}
elif [[ "$choice" == "2" ]]; then
    echo "Tunnel: the plausible-height band for pipework is on."
    echo
    SPOT_PASSWORD="$password" "$python" -m thermal bringup \
        --host "$host" --user "$user_name" --tunnel ${=THERMAL_ARGS:-}
else
    echo "Room: every height is reported, and no AprilTag is expected."
    echo
    SPOT_PASSWORD="$password" "$python" -m thermal bringup \
        --host "$host" --user "$user_name" --room ${=THERMAL_ARGS:-}
fi
exit_code=$?
unset password

if (( exit_code != 0 )); then
    echo
    echo "That ended with exit $exit_code, which means something that had to work did not."
    echo "  The bring-up folder printed above has the console, every traceback and the"
    echo "  telemetry. That folder is the whole diagnosis; nothing else is needed."
    echo "  InvalidLoginError: wrong saved password. Fix it with:"
    echo "    security delete-generic-password -s \"$service\" -a \"$user_name\""
    echo "  Robot unreachable: join Spot's Wi-Fi and check the address ($host)."
    echo "  Nothing was ever sent to the robot, so it is where you left it."
fi
pause
