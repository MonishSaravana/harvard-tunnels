# Project preferences

- This repository is the thermal tunnel inspection application and an independent project, not a
  Boston Dynamics product. Present it as a practical engineering repository, not a product pitch.
  It is in two halves and the distinction is load-bearing: `thermal/` reads and cannot move the
  robot, `drive/` moves it and cannot be reached from `thermal/`.
- Keep the README useful to someone trying to understand or run the current code: start with what
  works and its limits, give copyable setup and launch commands, and explain findings and limits in
  concrete units. Separate what has been run here, what the offline demo does, and future plans.
- Write human like, natural copy. Avoid generic introductions, marketing adjectives, filler,
  repeated summaries, personal backstory, and capabilities the code does not show.
- Be precise about evidence. This application has never been run on a robot or in a tunnel.
  Distinguish what is measured against synthetic fixtures, what is read from the Spot SDK protocol
  definitions, what was reported in conversation by Harvard's utilities staff, and what is still
  unchecked. Do not let a figure quietly change category.
- `scope/` is a copy of nine modules from the SCOPE console, a separate project, used here as a
  library. Keep the copy faithful: fix it in the console and bring the fix across rather than
  letting the two drift. Nothing in `scope/` or `thermal/` may command the robot.
- Keep the Spot SDK and third-party model bundles out of the project history unless their
  redistribution terms are resolved. Preserve the independent-project attribution and avoid
  language implying Boston Dynamics endorsement. Never put credentials, environment files, logs, or
  private camera captures in the repository.

## Commit history

- Do not add `Co-Authored-By` or other agent attribution trailers to commit messages, and do not add
  "Generated with" lines to pull request descriptions. Commits are authored by the maintainer only.
- Use short, natural subjects that name the actual change, such as `Add offline camera demo` or
  `Clarify E-stop setup`. Avoid vague subjects, inflated claims, invented work, and dates in the
  subject.

## Safety

- The recording half never moves the robot: `thermal/` takes no lease and sends no movement
  command. `test_no_module_imports_a_command_or_lease_service` in `tests/test_thermal_live.py`
  walks every import in `thermal/` and fails if any of them could move the robot, and a test in
  `tests/test_drive.py` fails if anything in `thermal/` imports `drive`, which would reach them
  at one remove. Keep both and do not weaken them.
- `thermal/` may claim an E-stop, and claims none until the operator asks for one. This rule used
  to forbid it outright, written when the tablet was assumed present and the only way to stop Spot
  from the laptop was a second terminal running `estop_nogui.py`. Without a tablet that left the
  operator watching a page that could not stop the robot. An E-stop endpoint can only ever stop
  Spot and never move it, which is the whole reason this is allowed where a lease is not. The
  import guard narrowed to match rather than being switched off: `estop` came off the forbidden
  list, and `test_only_the_stopping_half_of_the_estop_api_is_imported` allowlists the names
  (`EstopClient`, `EstopEndpoint`, `EstopKeepAlive`, `estop_pb2`) so nothing else arrives under the
  same banner. Widen that allowlist only on purpose.
- Registering an E-stop must never displace one already held. `force_simple_setup` in the SDK
  replaces the whole configuration with a single endpoint and would silently deregister the
  `estop_nogui.py` window; `thermal/estop_hold.py` appends instead, reads the robot's status back,
  and refuses — restoring what it found — if anything registered before has gone. Two E-stops that
  are really one is invisible from the page, so that refusal stays.
- Say what holding an E-stop costs, wherever it is offered. Cutting motor power drops a standing
  robot, so once the console holds an endpoint, closing the page or losing the laptop puts Spot on
  the floor after the timeout. That is the fail-safe working as intended and it is also a new way
  to fell the robot by closing a browser tab. The page, the launcher and the docs all say so, and
  none of them may stop saying it.
- The driving half commands the robot and is held to the behaviour it was ported with: nothing
  moves until a fresh reading says Spot is standing still, every command expires at the robot
  after 0.35 s, and velocity goes to zero on key release, on disarm, when the page stops
  reporting, on any failure and on shutdown. `drive/` requires the class E-stop and never claims
  or releases it.
- The class E-stop belongs to the launcher window that runs the SDK's own `estop_nogui.py`, which
  only the driving choice starts. Every other launcher window is not an E-stop. The browser page
  is not one either until the operator asks it to hold an endpoint, and the rule that outlived the
  change is the one underneath: no document, label or control may claim a stopping power it does
  not have. A control that offers to stop the robot without being wired to something that can is
  the worst object that can appear on that page, which is why
  `tests/test_thermal_console.py` scans every button, exempts three ids by id rather than by
  label, and separately asserts those controls exist and really call their routes.
- Preserve the heat abort. The payload is rated lower than the robot, so the run stops when the
  payload or robot temperatures pass the limit, and also when those readings stop arriving: an
  unanswered reading is not a safe one.
- Keep output units and limits visible. A finding says delta-T above its surroundings and where it
  is; nothing in the output may claim to identify what a warm thing is.

## Checks before committing

- `.venv/bin/python -m unittest discover` from the repository root. The suite is offline and needs
  no robot.
- Check visual changes with the offline demo, `python -m thermal demo`. Do not use a live robot for
  output formatting.
- For the browser console, drive the page rather than reading the markup, and check it at a laptop
  size. Every defect found in it so far was found that way and none by the suite: a start button
  that moved between the glance and the click, a layout 693 px past one screen, a placeholder
  painting over live frames, a retired label the script put back at runtime, and a driving panel
  rendering on the read-only console.
- When you check whether something is on screen, measure whether it renders, not what its
  attribute says. `element.hidden === true` reports the attribute; a CSS rule that sets `display`
  on the element's class overrides it, and the element is visible anyway. That gap hid the driving
  panel bug from two people reading the same markup. `getBoundingClientRect().height > 0` or
  `getComputedStyle(el).display` is the question worth asking.
