# Project preferences

- This repository is the thermal tunnel inspection application: a read-only Spot payload
  application and an independent project, not a Boston Dynamics product. Present it as a practical
  engineering repository, not a product pitch.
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

- This application reads only: no lease, no E-stop claim, no movement commands. The operator drives
  with the tablet and the tablet keeps the E-stop.
  `test_no_module_imports_a_command_lease_or_estop_service` in `tests/test_thermal_live.py` walks
  every import in `thermal/` and fails if any of them could move the robot. Keep that test and do
  not weaken it.
- The launcher window is not an E-stop, and no document or label may suggest otherwise.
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
