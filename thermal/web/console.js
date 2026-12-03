/* The thermal console page.
 *
 * Polls one state endpoint and redraws from it. There is no client-side model
 * of the run: whatever the server says is what is shown, so a reloaded page and
 * a page that has been open the whole time look the same.
 *
 * Nothing here can command the robot. The only two things it sends are "start"
 * and "end the run".
 */
'use strict';

const TOKEN = document.body.dataset.token;
const POLL_MS = Number(document.body.dataset.poll) || 700;

const $ = (id) => document.getElementById(id);


const FILE_NOTES = {
  'thermal-frame.png': 'one frame, with a scale and the hottest point marked',
  'pipeline.png': 'one frame at all four stages, measured beside computed',
  'map-3d.png': 'the 3D map as a still: the room, the walk, the places',
  'overview.png': 'the walk from above, findings numbered',
  'report.md': 'the written version, with the caveats attached',
  'findings.json': 'every finding, including the ones set aside',
  'route.json': 'the route, to measure a later visit against',
  'console.txt': 'everything the run printed',
  'diagnostics.json': 'every stage, and any traceback',
  'inspection.rrd': 'the full view — open with .venv/bin/rerun',
};

let place = 'room';
let lastFrame = '';
let polling = null;

/* ---------- talking to the server ---------- */

async function api(path, body) {
  const options = {
    headers: { 'X-Thermal-Token': TOKEN },
  };
  if (body !== undefined) {
    options.method = 'POST';
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `request failed (${response.status})`);
  return payload;
}

/* ---------- setup ---------- */

function choosePlace(next) {
  place = next;
  for (const button of document.querySelectorAll('#place button')) {
    const on = button.dataset.place === next;
    button.classList.toggle('on', on);
    button.setAttribute('aria-checked', String(on));
  }
  const demo = next === 'demo';
  const footage = next === 'footage';
  // Two of the four places touch no robot, and the robot fields follow that
  // rather than following the word "demo".
  const offline = demo || footage;
  // Every variant is already in the page; showing one is a class, not a
  // rewrite, so the block keeps the height of its longest line and the start
  // button below it never moves.
  for (const stack of document.querySelectorAll('.stack')) {
    for (const line of stack.children) {
      line.classList.toggle('on', line.dataset.place === next);
    }
  }
  // The robot field is dimmed rather than removed, for the same reason.
  for (const node of document.querySelectorAll('.robot-only')) {
    node.classList.toggle('dimmed', offline);
    for (const field of node.querySelectorAll('input')) field.disabled = offline;
  }
  for (const node of document.querySelectorAll('.demo-only')) node.classList.toggle('hidden', !demo);
  // The footage path has nowhere to go unless footage is what is being run, so
  // it is removed rather than dimmed: an empty box on screen reads as something
  // you forgot to fill in.
  for (const node of document.querySelectorAll('.footage-only')) node.classList.toggle('hidden', !footage);
  // "Start the run" reads as "start moving" next to a robot, which is why the
  // markup says "Start recording". Setting it here used to put the old label
  // back at runtime, so the page said one thing while the test read another.
  $('start').textContent = demo ? 'Show me'
    : footage ? 'Run the footage' : 'Start recording';
}

function settings() {
  const number = (id) => {
    const raw = $(id).value.trim();
    return raw === '' ? null : Number(raw);
  };
  return {
    place,
    host: $('host').value.trim(),
    user: $('user').value.trim(),
    frames: number('frames'),
    period: number('period'),
    chunk: number('chunk'),
    delta: number('delta'),
    mode: $('mode').value,
    max_payload_c: number('max_payload_c'),
    max_battery_c: number('max_battery_c'),
    max_motor_c: number('max_motor_c'),
    realistic: $('realistic').checked,
    footage_path: $('footage_path').value.trim(),
    stride: number('stride'),
  };
}

/* ---------- drawing ---------- */

function setNumber(id, value, suffix) {
  $(id).textContent = value === null || value === undefined ? '—' : `${value}${suffix || ''}`;
}

function drawNumbers(state) {
  setNumber('n-captures', state.captures ? `${state.captures}/${state.wanted}` : null);
  setNumber('n-cycle', state.cycle_s);
  setNumber('n-depth', state.depth_percent);
  setNumber('n-payload', state.payload_c);
  setNumber('n-battery', state.battery_c);
  setNumber('n-findings', state.running || state.result ? state.findings : null);

  // A heat number within 3 C of where the run stops itself is worth seeing early.
  const near = (value, limit) => value !== null && limit && value >= limit - 3;
  $('n-payload').parentElement.classList.toggle('warn', near(state.payload_c, state.limits.payload));
  $('n-battery').parentElement.classList.toggle('warn', near(state.battery_c, state.limits.battery));

  // Four of these can only be filled by a robot. In the offline demo they stay
  // empty, which is correct and looks identical to broken unless it is said.
  const note = $('numbers-note');
  for (const tile of document.querySelectorAll('[data-needs-robot]')) {
    tile.classList.toggle('unavailable', Boolean(state.offline));
  }
  if (state.offline) {
    note.hidden = false;
    note.textContent = state.place === 'footage'
      ? 'This contacts no robot, so the timing, depth and temperature readings stay empty. The geometry below was recorded by somebody else\u2019s camera; every temperature on this page was invented over it.'
      : 'The offline demo contacts no robot, so the timing, depth and temperature readings stay empty. Everything else is real output.';
  } else if (state.running || state.result) {
    note.hidden = false;
    note.textContent = 'Under 1 s per capture means you can walk and capture. Several seconds means stop at points. Below about 30% with depth, hot spots will not place.';
  } else {
    note.hidden = true;
  }

  const share = state.wanted ? Math.min(1, state.captures / state.wanted) : 0;
  $('progress').style.width = `${share * 100}%`;
}

function drawStages(state) {
  const list = $('stages');
  const failed = state.stages.filter((stage) => !stage.ok && !stage.optional).length;
  $('stage-count').textContent = state.stages.length
    ? (failed ? `— ${failed} of ${state.stages.length} did not work` : `— ${state.stages.length} ok`)
    : '';
  // A failure is the one thing worth pulling the operator's eye by itself.
  const stagesTab = document.querySelector('.tab[data-tab="stages"]');
  if (failed && !stagesTab.dataset.shown) {
    stagesTab.dataset.shown = '1';
    showTab('stages');
  }
  if (!state.stages.length) {
    // The offline demo touches no robot, so it has nothing to check. Saying so
    // beats an empty list that reads like something failed.
    const item = document.createElement('li');
    item.className = 'none';
    item.textContent = state.offline
      ? 'nothing to check: there is no robot in this run'
      : 'nothing yet';
    list.textContent = '';
    list.append(item);
    return;
  }
  list.textContent = '';
  for (const stage of state.stages) {
    const item = document.createElement('li');
    const mark = document.createElement('span');
    const ok = stage.ok;
    const absent = !ok && stage.optional;
    mark.className = `mark ${ok ? 'ok' : absent ? 'absent' : 'fail'}`;
    mark.textContent = ok ? 'ok' : absent ? '--' : 'FAIL';
    const body = document.createElement('span');
    const name = document.createElement('span');
    name.className = 'stage-name';
    name.textContent = stage.name;
    body.append(name);
    if (stage.detail || stage.error) {
      const detail = document.createElement('span');
      detail.className = 'stage-detail';
      detail.textContent = ` ${stage.detail || stage.error}`;
      body.append(detail);
    }
    if (!ok && stage.consequence) {
      const why = document.createElement('span');
      why.className = 'stage-consequence';
      why.textContent = stage.consequence;
      body.append(why);
    }
    item.append(mark, body);
    list.append(item);
  }
}

/* The two maps used to be one panel behind a plan/3D toggle, and the 3D view
 * went unfound twice by the person who asked for it. That is a fact about the
 * control: a view behind a chip is a view you have to already know is there.
 * They are two panels now and both are drawn, because they answer the same
 * question differently — what the room is, and where in it you are. */
function drawMap(state) {
  const canvas = $('map');
  const context = canvas.getContext('2d');
  // The backing store follows the box. It used to keep the aspect its
  // attributes were written with, which was fine when the plan had a panel
  // to itself and wrong once it shared one: at 400px wide it claimed 272px
  // of a 290px body and pushed the histogram below a fold nothing said was
  // there. Everything below fits the walk to the canvas with one scale for
  // both axes, so the shape of the canvas is free to change.
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = canvas.clientWidth || 560;
  const height = canvas.clientHeight || 380;
  if (canvas.width !== Math.round(width * ratio)
      || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const route = state.route || [];
  const marks = state.marks || [];
  if (route.length < 2) {
    context.fillStyle = '#848d92';
    context.font = '12px system-ui, sans-serif';
    context.fillText('the walk appears here once there is one', 14, 24);
    return;
  }

  const xs = route.map((p) => p[0]).concat(marks.map((m) => m.x));
  const ys = route.map((p) => p[1]).concat(marks.map((m) => m.y));
  const pad = 26;
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  // One scale for both axes, so a metre is the same length either way.
  const scale = Math.min((width - pad * 2) / Math.max(maxX - minX, 0.5),
                         (height - pad * 2) / Math.max(maxY - minY, 0.5));
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  const sx = (x) => width / 2 + (x - midX) * scale;
  const sy = (y) => height / 2 - (y - midY) * scale;

  context.strokeStyle = '#3ecf9b';
  context.lineWidth = 2;
  context.lineJoin = 'round';
  context.beginPath();
  route.forEach(([x, y], index) => (index ? context.lineTo(sx(x), sy(y)) : context.moveTo(sx(x), sy(y))));
  context.stroke();

  // Where it is now.
  const [lastX, lastY] = route[route.length - 1];
  context.fillStyle = '#3ecf9b';
  context.beginPath();
  context.arc(sx(lastX), sy(lastY), 4.5, 0, Math.PI * 2);
  context.fill();

  for (const mark of marks) {
    const x = sx(mark.x);
    const y = sy(mark.y);
    // The row picked in the list, marked here: the list says what, the map
    // says where, and without this the two are read separately.
    if (pickedFinding === mark.n) {
      context.beginPath();
      context.arc(x, y, 15, 0, Math.PI * 2);
      context.lineWidth = 2;
      context.strokeStyle = '#fcffa4';
      context.stroke();
    }
    context.beginPath();
    context.arc(x, y, 9, 0, Math.PI * 2);
    context.lineWidth = 1.6;
    context.strokeStyle = '#f0b44c';
    if (mark.reported) {
      context.fillStyle = '#f0b44c';
      context.fill();
    }
    context.stroke();
    context.fillStyle = mark.reported ? '#1a1206' : '#f0b44c';
    context.font = '600 10px ui-monospace, Menlo, monospace';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(String(mark.n), x, y);
  }

  // A metre bar, so the plan view carries a unit rather than a vibe.
  context.textAlign = 'left';
  context.textBaseline = 'alphabetic';
  context.strokeStyle = '#848d92';
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(14, height - 16);
  context.lineTo(14 + scale, height - 16);
  context.stroke();
  context.fillStyle = '#848d92';
  context.font = '10px system-ui, sans-serif';
  context.fillText('1 m', 14, height - 21);
}

/* An <img src> cannot carry the session token, so the picture is fetched with
 * the token like everything else and handed to the element as a blob. The old
 * blob is revoked once the new one is in place, or a long run leaks one object
 * URL per frame. */
const objectUrls = new Map();

/* The same fetch-with-token-and-blob path as the live views, for the stills a
 * finished run wrote. These are fetched once each, not per frame, so there is
 * no URL to revoke on a timer. */
async function loadOutput(name, element) {
  try {
    const response = await fetch(`/api/output/${encodeURIComponent(name)}`, {
      headers: { 'X-Thermal-Token': TOKEN },
      cache: 'no-store',
    });
    if (!response.ok) {
      element.hidden = true;
      return;
    }
    element.src = URL.createObjectURL(await response.blob());
  } catch (error) {
    element.hidden = true;
  }
}

async function loadView(kind, element) {
  try {
    const response = await fetch(`/api/view/${kind}.jpg`, {
      headers: { 'X-Thermal-Token': TOKEN },
      cache: 'no-store',
    });
    if (!response.ok) {
      element.hidden = true;
      return;
    }
    const url = URL.createObjectURL(await response.blob());
    const old = objectUrls.get(element);
    element.src = url;
    element.hidden = false;
    element.parentElement.classList.add('filled');
    objectUrls.set(element, url);
    if (old) URL.revokeObjectURL(old);
  } catch (error) {
    /* The state poll is what reports a console that has stopped answering. */
  }
}

/* Which cells are on screen, and therefore which views are worth fetching.
 * All of them now: one is large and the rest are small, and a thumbnail that
 * never updates is worse than no thumbnail. */
function shownViews() {
  return ['visual', 'thermal', 'overlay', 'depth'];
}

/* What each view is called, where a panel header has to name it. The cells
 * name themselves in their own captions; this is for the header above the
 * slot, which has to say what it is currently holding. */
const VIEW_NAMES = {
  room: 'The room', plan: 'From above', overlay: 'Overlay',
  thermal: 'Thermal', depth: 'Depth', visual: 'Visual',
};

/* Swap a view into the big slot, and send whatever was there to exactly the
 * place the incoming one came from.
 *
 * Moving the elements rather than copying what is in them is what makes this
 * safe: the thermal cell carries the readout crosshair, the probe and the
 * colour scale, and the room and plan cells carry canvases with their own
 * backing stores. All of that travels with the node, and the listeners bound
 * to it keep working, which none of it would if the slots held copies.
 */
function swapBig(view) {
  const slot = $('bigslot');
  const incoming = document.querySelector(`.cell[data-view="${view}"]`);
  const outgoing = slot.firstElementChild;
  if (!incoming || !outgoing || incoming === outgoing) return;
  // Read where the incoming one sat before moving it, or there is nothing
  // left to put the outgoing one back into.
  const home = incoming.parentElement;
  const after = incoming.nextElementSibling;
  slot.append(incoming);
  home.insertBefore(outgoing, after);
  applyBig();
}

/* The two named slots say what they are holding. Read from the page rather
 * than from a variable tracking it: the page is where the views actually
 * are, and a second copy of that fact is a second thing to get wrong. */
function nameOfViewIn(container) {
  const cell = container && container.querySelector(':scope > .cell');
  return cell ? (VIEW_NAMES[cell.dataset.view] || 'View') : '';
}

/* Both canvases are redrawn after a swap because each sizes its backing
 * store from a box that has just changed. */
function applyBig() {
  $('big-name').textContent = nameOfViewIn($('bigslot'));
  $('plan-name').textContent = nameOfViewIn(document.querySelector('.planbody'));
  drawCloud();
  if (lastState) drawMap(lastState);
}

function drawViews(state) {
  if (!state.has_frame) return;
  const shown = shownViews();
  if (state.frame_id === lastFrame) return;
  lastFrame = state.frame_id;
  if (shown.includes('thermal')) loadView('thermal', $('img-thermal'));
  if (!state.has_visual) return;
  if (shown.includes('visual')) loadView('visual', $('img-visual'));
  if (shown.includes('overlay')) loadView('overlay', $('img-overlay'));
  if (shown.includes('depth')) loadView('depth', $('img-depth'));
}

/* ---------- the point cloud ---------- */

let cloudBusy = false;
let lastMapNote = '';

async function drawCloud() {
  if (cloudBusy) return;
  cloudBusy = true;
  try {
    const { points, route, map, heat } = await api('/api/cloud');
    lastMapNote = (map && map.note) || '';
    paintCloud(points || [], route || [], heat || null);
  } catch (error) {
    /* Nothing to draw; the state poll reports a console that has stopped. */
  } finally {
    cloudBusy = false;
  }
}

/* Where warmth starts showing and where it is at full colour, both as a
 * fraction of the detector's own threshold.
 *
 * These were set by looking rather than by taste. At a fifth of the threshold
 * a quarter of the classroom's points carried some colour and the room read
 * as uniformly pink, which says nothing: an ordinary wall is a degree warmer
 * in places. At half, it is about one point in fifteen, and the picture is a
 * grey room with the warm things lit — which is what the run's own still
 * does, where only voxels a detection actually touched are drawn in colour.
 *
 * Half the threshold is also a defensible place to start showing something:
 * it is halfway to being reported, and full colour arrives exactly where the
 * detector would call it a hot region. */
const WARM_FLOOR = 0.5;
const WARM_MIX = 1.0;

function paintCloud(points, route, heat) {
  const canvas = $('cloud');
  const context = canvas.getContext('2d');
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = canvas.clientWidth || 560;
  const height = canvas.clientHeight || 360;
  // Both dimensions, not just the width. The panel can be dragged taller or
  // shorter without changing its width, and a backing store left at the old
  // height keeps whatever was drawn below the new one: clearing only covers
  // the logical page, so the previous render's scale bar and legend stayed on
  // screen underneath the current ones.
  if (canvas.width !== Math.round(width * ratio)
      || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.fillStyle = '#0a0714';
  context.fillRect(0, 0, width, height);

  const behind = lastMapNote;
  $('cloud-count').textContent = behind
    ? behind
    : points.length
      ? `${points.length.toLocaleString()} points, thinned`
      : 'the walk so far';
  $('cloud-count').classList.toggle('behind', Boolean(behind));
  if (!points.length) {
    context.fillStyle = '#6c6286';
    context.font = '12px system-ui, sans-serif';
    context.fillText('the room appears here as it is walked', 16, 28);
    return;
  }

  // A fixed three-quarter view. The world is Z-up, so this is a rotation about
  // Z followed by a tilt, written out rather than carried in a matrix library.
  const yaw = -0.62;
  const tilt = 0.52;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  const flat = (x, y, z) => {
    const rx = x * cy - y * sy;
    const ry = x * sy + y * cy;
    return [rx, ry * st - z * ct];
  };

  const marks = (lastState && lastState.marks) || [];
  // The extent covers the room, the walk and every mark, so nothing a person
  // is looking for can sit outside the picture.
  const corners = points.map((p) => flat(p[0], p[1], p[2]));
  for (const [x, y] of route) corners.push(flat(x, y, 0));
  for (const m of marks) corners.push(flat(m.x, m.y, m.height_m || 0));

  const xs = corners.map((p) => p[0]);
  const ys = corners.map((p) => p[1]);
  const pad = 26;
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const scale = Math.min((width - pad * 2) / Math.max(maxX - minX, 0.5),
                         (height - pad * 2 - 16) / Math.max(maxY - minY, 0.5));
  const ox = width / 2 - ((minX + maxX) / 2) * scale;
  const oy = height / 2 - ((minY + maxY) / 2) * scale;
  const at = (x, y, z) => {
    const [px, py] = flat(x, y, z);
    return [ox + px * scale, oy + py * scale];
  };

  // The floor, on a one-metre grid. Without it the points float in nothing and
  // there is no way to read a distance off the picture at all.
  const wx = points.map((p) => p[0]);
  const wy = points.map((p) => p[1]);
  const floorX = [Math.floor(Math.min(...wx)), Math.ceil(Math.max(...wx))];
  const floorY = [Math.floor(Math.min(...wy)), Math.ceil(Math.max(...wy))];
  context.lineWidth = 1;
  context.strokeStyle = 'rgba(124, 110, 160, 0.17)';
  for (let x = floorX[0]; x <= floorX[1]; x += 1) {
    const a = at(x, floorY[0], 0), b = at(x, floorY[1], 0);
    context.beginPath();
    context.moveTo(a[0], a[1]);
    context.lineTo(b[0], b[1]);
    context.stroke();
  }
  for (let y = floorY[0]; y <= floorY[1]; y += 1) {
    const a = at(floorX[0], y, 0), b = at(floorX[1], y, 0);
    context.beginPath();
    context.moveTo(a[0], a[1]);
    context.lineTo(b[0], b[1]);
    context.stroke();
  }

  // Surfaces. Each point carries how far above its local surroundings the
  // thermal camera read it, and that is what decides its colour; height does
  // the work only where the IR camera never looked, so unmeasured structure
  // still reads as structure rather than as cold.
  //
  // Most of a room is unremarkable, and painting all of it in hot colours
  // says nothing, so the ramp stays grey until WARM_FLOOR and reaches full
  // colour at WARM_MIX. What is left is a grey room with the warm things lit.
  const zs = points.map((p) => p[2]);
  const lowZ = Math.min(...zs), highZ = Math.max(...zs);
  const spanZ = Math.max(highZ - lowZ, 0.4);
  const screen = points.map((p) => at(p[0], p[1], p[2]));
  const order = points.map((_, index) => index)
    .sort((a, b) => screen[b][1] - screen[a][1]);
  // How far apart the points land on this canvas, not how many there are: the
  // panel can be dragged from a third of a column to most of the window, and a
  // size fixed to the count left a large panel looking like dust.
  const spread = Math.sqrt((width * height) / points.length);
  const size = Math.max(1.2, Math.min(3.0, spread * 0.45));
  const threshold = heat && heat.threshold > 0 ? heat.threshold : 0;
  const ceiling = heat && heat.span > threshold ? heat.span / threshold : 1;
  const hot = [];
  for (const index of order) {
    const grey = Math.round(70 + ((points[index][2] - lowZ) / spanZ) * 115);
    let tint = [Math.round(grey * 0.82), Math.round(grey * 0.86), grey];
    let alpha = 0.72;
    const delta = points[index][3];
    if (threshold && typeof delta === 'number') {
      const share = delta / threshold;
      if (share >= WARM_FLOOR) {
        const place = share <= 1
          ? 0.45 + 0.33 * ((share - WARM_FLOOR) / (1 - WARM_FLOOR))
          : 0.78 + 0.22 * Math.min((share - 1) / Math.max(ceiling - 1, 0.001), 1);
        // 0.45 is where inferno stops being a dark purple that disappears
        // into this background; below it the coolest warm point would read as
        // a hole rather than as warmth.
        const weight = Math.min((share - WARM_FLOOR) / (WARM_MIX - WARM_FLOOR), 1);
        const lit = infernoRgb(place);
        tint = tint.map((v, k) => Math.round(v + (lit[k] - v) * weight));
        alpha = 0.72 + 0.28 * weight;
        if (share >= 1) hot.push([index, place]);
      }
    }
    context.fillStyle = `rgba(${tint[0]}, ${tint[1]}, ${tint[2]}, ${alpha})`;
    context.fillRect(screen[index][0], screen[index][1], size, size);
  }
  // Anything over the threshold again, on top and a little larger. In a
  // three-quarter view a hot surface is often the far side of something, and
  // the near grey points drawn after it would otherwise bury the one thing
  // the panel exists to show.
  for (const [index, place] of hot) {
    const lit = infernoRgb(place);
    context.fillStyle = `rgba(${lit[0]}, ${lit[1]}, ${lit[2]}, 0.95)`;
    context.fillRect(screen[index][0] - 0.5, screen[index][1] - 0.5,
                     size + 1.4, size + 1.4);
  }

  // The walk, at the floor, where the robot stood.
  if (route.length > 1) {
    context.strokeStyle = '#3ecf9b';
    context.lineWidth = 2.2;
    context.lineJoin = 'round';
    context.beginPath();
    route.forEach(([x, y], index) => {
      const [px, py] = at(x, y, 0);
      return index ? context.lineTo(px, py) : context.moveTo(px, py);
    });
    context.stroke();
    const [sx0, sy0] = at(route[0][0], route[0][1], 0);
    context.fillStyle = '#3ecf9b';
    context.beginPath();
    context.arc(sx0, sy0, 3.4, 0, Math.PI * 2);
    context.fill();
  }

  // Findings last, over everything, each with a line dropped to the floor.
  // Without the drop line a circle in a three-quarter view could be anywhere
  // along that direction, which is the one question the picture is asked.
  const hottest = Math.max((lastState && lastState.hottest) || 0, 1);
  for (const mark of marks) {
    const height = typeof mark.height_m === 'number' ? mark.height_m : 0;
    const [px, py] = at(mark.x, mark.y, height);
    const [fx, fy] = at(mark.x, mark.y, 0);
    context.strokeStyle = mark.reported ? 'rgba(245, 165, 36, 0.45)' : 'rgba(154, 144, 178, 0.4)';
    context.lineWidth = 1;
    context.setLineDash([3, 3]);
    context.beginPath();
    context.moveTo(px, py);
    context.lineTo(fx, fy);
    context.stroke();
    context.setLineDash([]);

    const radius = mark.reported ? 8 + 3 * Math.min(mark.delta / hottest, 1) : 7;
    context.beginPath();
    context.arc(px, py, radius, 0, Math.PI * 2);
    if (mark.reported) {
      context.fillStyle = inferno(0.3 + 0.7 * Math.min(mark.delta / hottest, 1));
      context.fill();
    }
    context.lineWidth = 1.6;
    context.strokeStyle = mark.reported ? 'rgba(10, 7, 20, 0.6)' : '#9a90b2';
    context.stroke();
    context.fillStyle = mark.reported ? '#140b02' : '#9a90b2';
    context.font = '600 10px ui-monospace, Menlo, monospace';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(String(mark.n), px, py);
  }
  context.textAlign = 'left';
  context.textBaseline = 'alphabetic';

  // A colour that cannot be read is decoration. The strip says what the warm
  // colours are worth, in the units the frame was measured in, with a tick at
  // the threshold the detector is actually using. Everything past the right
  // edge is drawn at the right edge, and the label says so.
  if (threshold) {
    const unit = heat.units === 'celsius' ? ' \u00b0C' : '';
    const strip = Math.min(116, Math.max(72, width * 0.3));
    const left = width - strip - 12;
    const top = height - 26;
    // Over a dark room the strip is legible; over a bright patch of it the
    // labels are not. The backing costs nothing and the panel is small.
    context.fillStyle = 'rgba(10, 7, 20, 0.72)';
    context.fillRect(left - 6, top - 15, strip + 12, 36);
    for (let step = 0; step <= strip; step += 1) {
      const share = (step / strip) * ceiling;
      const place = share <= 1
        ? 0.45 + 0.33 * Math.max((share - WARM_FLOOR) / (1 - WARM_FLOOR), 0)
        : 0.78 + 0.22 * Math.min((share - 1) / Math.max(ceiling - 1, 0.001), 1);
      const lit = share < WARM_FLOOR ? [116, 122, 142] : infernoRgb(place);
      context.fillStyle = `rgb(${lit[0]}, ${lit[1]}, ${lit[2]})`;
      context.fillRect(left + step, top, 1.4, 7);
    }
    const tick = left + strip / ceiling;
    context.strokeStyle = 'rgba(240, 236, 250, 0.9)';
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(tick, top - 2);
    context.lineTo(tick, top + 9);
    context.stroke();
    context.fillStyle = 'rgba(154, 144, 178, 0.95)';
    context.font = '9px ui-monospace, Menlo, monospace';
    context.textAlign = 'right';
    context.fillText('above its surroundings', left + strip, top - 5);
    context.fillText(`\u2265${heat.span}${unit}`, left + strip, top + 17);
    context.textAlign = 'left';
    context.fillText('0', left, top + 17);
    context.textAlign = 'center';
    context.fillText(`${threshold}${unit}`, tick, top + 17);
    context.textAlign = 'left';
  }

  // A metre, so a distance can be read off rather than guessed at.
  const bar = Math.abs(at(1, 0, 0)[0] - at(0, 0, 0)[0]);
  context.strokeStyle = 'rgba(154, 144, 178, 0.75)';
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(12, height - 10);
  context.lineTo(12 + bar, height - 10);
  context.stroke();
  context.fillStyle = 'rgba(154, 144, 178, 0.9)';
  context.font = '10px ui-monospace, Menlo, monospace';
  context.fillText('1 m', 12, height - 15);
}

let resultSignature = '';

function drawResult(state) {
  const tab = document.querySelector('.tab[data-tab="result"]');
  if (!state.result || state.running) {
    tab.hidden = true;
    resultSignature = '';
    return;
  }
  // Appears only once there is something written, and takes the eye once,
  // because at that point the run is over and the files are the point.
  const firstTime = tab.hidden;
  tab.hidden = false;
  if (firstTime) showTab('result');
  const files = state.result.files || {};
  // Built once per result, not once per poll. This runs on every state poll,
  // so rebuilding regardless re-fetched all three stills about four times a
  // second for as long as the page stayed open, and `loadOutput` makes an
  // object URL per fetch that nothing revokes — the comment above it saying
  // these are fetched once each was describing an intention, not this code.
  const signature = JSON.stringify([state.result.output, Object.keys(files)]);
  if (signature === resultSignature) return;
  resultSignature = signature;
  const list = $('files');
  list.textContent = '';
  for (const [name, path] of Object.entries(files)) {
    const item = document.createElement('li');
    const label = document.createElement('span');
    label.className = 'fname';
    label.textContent = name;
    const what = document.createElement('span');
    what.className = 'fwhat';
    what.textContent = FILE_NOTES[name] || '';
    item.append(label, what);
    // A picture named and not shown is a picture nobody looks at. The 3D map
    // is written on every run and was reachable only by going to find the file.
    if (name.endsWith('.png')) {
      const figure = document.createElement('div');
      figure.className = 'fshot';
      const image = document.createElement('img');
      image.alt = FILE_NOTES[name] || name;
      figure.append(image);
      item.append(figure);
      loadOutput(name, image);
    }
    list.append(item);
  }
  $('rerun-note').textContent = files['inspection.rrd']
    ? `The full view: .venv/bin/rerun ${files['inspection.rrd']}`
    : `Everything is in ${state.result.output}`;
}

function drawState(state) {
  const dot = $('dot');
  const text = $('state-text');
  dot.className = 'dot';
  if (state.running) {
    dot.classList.add('live');
    const phase = state.phase_name ? `${state.phase}. ${state.phase_name}` : 'starting';
    text.textContent = state.stopping ? 'ending the run' : phase;
  } else if (state.error) {
    dot.classList.add('bad');
    text.textContent = state.error;
  } else if (state.result) {
    dot.classList.add('done');
    text.textContent = 'finished';
  } else {
    text.textContent = 'not started';
  }

  // A page opened or reloaded while a run is going shows that run's choice,
  // not the default, so the two never disagree about what is happening.
  // Only while it is going. The run's place outlives the run in the state, so
  // without the `running` test the poll put the finished run's choice back
  // under the pointer every 700 ms and the next run could not be set up at all
  // without reloading the page.
  if (state.running && state.place && state.place !== place) choosePlace(state.place);

  document.body.classList.toggle('running', state.running);

  // A run in progress or finished is something to show, so the sheet gets out
  // of the way; an idle page has nothing to show and offers setup instead.
  if (state.running && !$('sheet').hidden) showSetup(false);
  if (!state.running && !state.result && !setupDismissed && $('sheet').hidden
      && !document.body.dataset.openedOnce) {
    document.body.dataset.openedOnce = '1';
    showSetup(true);
  }

  const where = { room: 'In a room', tunnel: 'In a tunnel', demo: 'Offline demo',
                  footage: 'Over footage' }[state.place] || '';
  if (state.running) {
    $('sum-place').textContent = where;
    const parts = [`${state.wanted} captures`];
    // Only where there is a robot to stop. The limits are sent whatever the
    // place, so an offline run was summarising itself as stopping at a payload
    // temperature nothing was going to measure.
    if (state.limits.payload && !state.offline) {
      parts.push(`stops at ${state.limits.payload} °C payload`);
    }
    $('sum-knobs').textContent = parts.join(' · ');
  } else if (state.result) {
    $('sum-place').textContent = 'Finished';
    $('sum-knobs').textContent = where;
  } else {
    $('sum-place').textContent = 'Not started';
    $('sum-knobs').textContent = where || 'setup required';
  }

  // The rail carries the two numbers worth seeing without looking down.
  const payload = $('chip-payload'), rate = $('chip-rate');
  payload.hidden = state.payload_c === null || state.payload_c === undefined;
  if (!payload.hidden) $('chip-payload-v').textContent = `${state.payload_c} °C`;
  rate.hidden = !state.cycle_s;
  if (!rate.hidden) $('chip-rate-v').textContent = state.cycle_s;

  // Hidden rather than disabled: a greyed Start beside a live End is two
  // controls where there is one choice, and the wrong one is the bigger target.
  $('start').hidden = state.running;
  $('start').disabled = state.running;
  $('stop').hidden = !state.running;
  for (const node of document.querySelectorAll('#setup-form input, #setup-form select, #place button')) {
    node.disabled = state.running;
  }
  // Re-apply the demo's own dimming, which the line above would otherwise undo.
  if (!state.running) {
    for (const node of document.querySelectorAll('.robot-only')) {
      for (const field of node.querySelectorAll('input')) field.disabled = place === 'demo';
    }
  }

  lastState = state;
  drawNumbers(state);
  drawGauges(state);
  drawStages(state);
  drawFindings(state);
  drawDiagnostics(state);
  drawCloud();
  drawMap(state);
  drawViews(state);
  drawResult(state);
  // The pictures are fetched only when they are on screen; the numbers behind
  // them follow the same rule, and a frame nobody points at costs nothing.
  if (state.has_frame && shownViews().includes('thermal')) ensureReadings(state.frame_id);

  const log = $('transcript');
  const pane = log.parentElement;
  const text_ = (state.transcript || []).join('\n');
  if (log.textContent !== text_) {
    const atBottom = pane.scrollTop + pane.clientHeight >= pane.scrollHeight - 24;
    log.textContent = text_;
    if (atBottom) pane.scrollTop = pane.scrollHeight;
  }
}

/* ---------- what was found ---------- */

/* The list is what the run is for. The page carried a count of it and numbered
 * marks on the map, which between them say how many and roughly where, and
 * nothing at all about what: not the difference, not the address you would
 * walk to, not how many frames agreed, not why one was set aside. All of that
 * is already in the finding record. It just had nowhere to go.
 *
 * Rows degrade rather than guess. Until the server sends the whole record,
 * each mark carries n/x/y/delta/reported and the rest of the row is left out.
 */
let findFilter = 'reported';
let pickedFinding = null;
let lastState = null;

/* Inferno, sampled from the ramp `thermal/viewer.py:false_colour` paints the
 * pictures with, so a row's colour and the frame's colour mean the same thing. */
const RAMP = [[0, 0, 4], [27, 12, 65], [74, 12, 107], [120, 28, 109], [165, 44, 96],
              [207, 68, 70], [237, 105, 37], [251, 155, 6], [247, 209, 61], [252, 255, 164]];

function infernoRgb(t) {
  const u = Math.min(Math.max(t, 0), 1) * (RAMP.length - 1);
  const i = Math.min(Math.floor(u), RAMP.length - 2);
  const f = u - i;
  const a = RAMP[i], b = RAMP[i + 1];
  return a.map((v, k) => Math.round(v + (b[k] - v) * f));
}

function inferno(t) {
  return `rgb(${infernoRgb(t).join(',')})`;
}

function unitWord(state) {
  return (state.units || 'celsius') === 'celsius' ? '°C' : '';
}

function addStat(into, text) {
  const span = document.createElement('span');
  span.textContent = text;
  into.append(span);
}

function findingRow(mark, state) {
  const row = document.createElement('li');
  row.className = mark.reported ? 'frow' : 'frow aside';
  row.dataset.n = String(mark.n);
  if (pickedFinding === mark.n) row.classList.add('picked');

  const number = document.createElement('span');
  number.className = 'fnum';
  number.textContent = String(mark.n);
  if (mark.reported) {
    // Against the warmest thing this run found, so the column reads as an
    // ordering within the walk rather than against an absolute scale this
    // system does not have.
    const top = Math.max(state.hottest || 0, mark.delta, 1);
    number.style.background = inferno(0.25 + 0.75 * (mark.delta / top));
  }

  const body = document.createElement('div');
  const delta = document.createElement('div');
  delta.className = 'fdelta';
  const figure = document.createElement('b');
  figure.textContent = `+${Number(mark.delta).toFixed(1)}`;
  delta.append(figure, document.createTextNode(
    ` ${unitWord(state)} above the surface around it`.replace('  ', ' ')));
  body.append(delta);

  if (mark.where) {
    const where = document.createElement('div');
    where.className = 'fwhere';
    where.textContent = mark.where;
    body.append(where);
  }

  const stats = document.createElement('div');
  stats.className = 'fstats';
  if (mark.sightings) addStat(stats, `seen ${mark.sightings}×`);
  if (typeof mark.sigma_m === 'number') addStat(stats, `±${mark.sigma_m.toFixed(2)} m`);
  if (typeof mark.range_m === 'number') addStat(stats, `${mark.range_m.toFixed(1)} m away`);
  if (typeof mark.height_m === 'number' && !mark.where) {
    addStat(stats, `${mark.height_m.toFixed(2)} m up`);
  }
  if (stats.childElementCount) body.append(stats);

  if (!mark.reported) {
    const why = document.createElement('div');
    why.className = 'faside';
    why.textContent = mark.why || mark.set_aside
      || 'set aside, and kept in the record with its reason';
    body.append(why);
  }

  if (pickedFinding === mark.n) body.append(findingDetail(mark, state));

  row.append(number, body);
  row.addEventListener('click', () => {
    pickedFinding = pickedFinding === mark.n ? null : mark.n;
    if (lastState) drawFindings(lastState);
    if (lastState) drawMap(lastState);
  });
  return row;
}

/* What the row leaves out until it is asked for.
 *
 * Everything here is from the one sighting that saw this place most clearly,
 * which is said rather than left to be assumed: the position on the row is
 * several sightings fused, and the size and the pictures are not. Averaging
 * two boxes measured from different angles would give a box nobody measured.
 *
 * The absolute figure is shown last and smallest on purpose. The payload is
 * uncalibrated and rated to ±5 °C, so the difference above the surroundings
 * is the number this system claims and the reading is context for it.
 */
function findingDetail(mark, state) {
  const detail = document.createElement('div');
  detail.className = 'fdetail';
  const unit = unitWord(state);

  if (mark.shots && mark.shots.length) {
    const shots = document.createElement('div');
    shots.className = 'fshots';
    for (const kind of mark.shots) {
      const figure = document.createElement('figure');
      const image = document.createElement('img');
      image.alt = kind === 'visual'
        ? 'the colour camera at this place' : 'the thermal camera at this place';
      image.loading = 'lazy';
      loadShot(mark.n, kind, image);
      const caption = document.createElement('figcaption');
      caption.textContent = kind === 'visual' ? 'what is there' : 'how it read';
      figure.append(image, caption);
      shots.append(figure);
    }
    detail.append(shots);
    const note = document.createElement('p');
    note.className = 'fshotnote';
    note.textContent = 'The same place in both cameras, from the frame that saw '
      + 'it hottest. They are different lenses: a near thing sits at a slightly '
      + 'different place in each.';
    detail.append(note);
  }

  const facts = document.createElement('dl');
  const add = (key, value) => {
    if (value === null || value === undefined) return;
    const name = document.createElement('dt');
    name.textContent = key;
    const said = document.createElement('dd');
    said.textContent = value;
    facts.append(name, said);
  };
  add('hottest', `+${Number(mark.delta).toFixed(1)} ${unit} over its surroundings`);
  if (typeof mark.median_delta === 'number') {
    add('typical', `+${mark.median_delta.toFixed(1)} ${unit} across the patch`);
  }
  if (typeof mark.across_m === 'number') {
    const size = mark.size_m
      ? `${mark.across_m.toFixed(2)} m across (${mark.size_m.map((v) => v.toFixed(2)).join(' × ')} m)`
      : `${mark.across_m.toFixed(2)} m across`;
    add('size', size);
  }
  if (typeof mark.area_px === 'number') {
    add('pixels', `${mark.area_px.toLocaleString()} thermal`
      + (mark.depth_px ? `, ${mark.depth_px.toLocaleString()} with depth` : ''));
  }
  if (typeof mark.seen_from_m === 'number') {
    add('measured from', `${mark.seen_from_m.toFixed(1)} m away`);
  }
  if (mark.sightings) add('agreed in', `${mark.sightings} frames`);
  if (typeof mark.sigma_m === 'number') {
    add('position', `± ${mark.sigma_m.toFixed(2)} m`);
  }
  if (typeof mark.background === 'number') {
    add('reading', `about ${(mark.background + mark.delta).toFixed(0)} ${unit} `
      + `against ${mark.background.toFixed(0)} around it — uncalibrated, ±5 °C`);
  }
  if (mark.frame) add('frame', mark.frame);
  if (facts.childElementCount) detail.append(facts);
  return detail;
}

/* The pictures carry the session token like every other image here, so they
 * are fetched rather than pointed at. A place with no picture is a place the
 * run could not photograph, which is not an error worth saying out loud. */
async function loadShot(number, kind, element) {
  try {
    const response = await fetch(`/api/finding/${number}/${kind}.jpg`, {
      headers: { 'X-Thermal-Token': TOKEN },
      cache: 'no-store',
    });
    if (!response.ok) { element.closest('figure').hidden = true; return; }
    const url = URL.createObjectURL(await response.blob());
    const old = objectUrls.get(element);
    element.src = url;
    objectUrls.set(element, url);
    if (old) URL.revokeObjectURL(old);
  } catch (error) {
    /* The state poll is what reports a console that has stopped answering. */
  }
}

/* Both lists below are rebuilt from scratch when they change and left alone
 * when they have not. At one poll every 700 ms, rebuilding regardless threw
 * away the rows under the pointer several times a second, which loses a
 * half-made text selection and makes a long list flicker. */
let findSignature = '';
let diagSignature = '';

function drawFindings(state) {
  const list = $('findlist');
  const marks = state.marks || [];
  const checkNote = (state.checks && state.checks.note) || '';
  const signature = JSON.stringify([marks, findFilter, pickedFinding, state.units,
                                    state.running, checkNote]);
  if (signature === findSignature) return;
  findSignature = signature;
  const aside = marks.filter((m) => !m.reported).length;
  const shown = findFilter === 'all' ? marks : marks.filter((m) => m.reported);

  $('find-behind').textContent = checkNote;
  $('find-count').textContent = marks.length
    ? (aside ? `${marks.length - aside} reported · ${aside} set aside` : `${marks.length}`)
    : '';

  list.textContent = '';
  if (!shown.length) {
    const none = document.createElement('li');
    none.className = 'none';
    none.textContent = marks.length
      ? 'Every place found was set aside by the height band. Switch to “With set aside” to read them and the reason each was.'
      : (state.running
        ? 'Nothing yet. Places warmer than their surroundings appear here as frames are checked.'
        : 'Places warmer than their surroundings appear here as they are confirmed.');
    list.append(none);
  } else {
    for (const mark of shown) list.append(findingRow(mark, state));
  }

  $('find-note').textContent = (state.units || 'celsius') === 'celsius'
    ? 'Every figure is a difference from the surface around it in the same frame, never an absolute temperature.'
    : 'This run captured a colourised stream, so the figures order the findings and are not degrees.';
}

/* ---------- the reading under the pointer ---------- */

/* A false-colour JPEG cannot be read back to degrees — the ramp is not
 * invertible once it has been written to a lossy image, and the low and high
 * it was scaled against are not in the file either. So the numbers come down
 * separately, on a coarser grid than the sensor's, which is all a pointer can
 * resolve anyway.
 *
 * Both the reading and the local background arrive, because the difference
 * between them is the only quantity this system claims. The absolute figure is
 * shown beside it with its offset stated rather than dropped.
 */
let readings = null;
let readingsFor = '';
let readingsBusy = false;
let readingsOff = false;
let readingsNextTry = 0;

async function ensureReadings(frameId) {
  if (readingsOff || !frameId || readingsFor === frameId || readingsBusy) return;
  // A frame is claimed on success only, and a failure buys a few seconds of
  // quiet instead. Claiming it before the request did stop the retry storm,
  // and it also made one transient 403 blank the readout for the rest of a
  // finished run, because the last frame never changes and so was never
  // asked for again.
  if (performance.now() < readingsNextTry) return;
  readingsBusy = true;
  try {
    const data = await api('/api/frame/values');
    if (data && data.frame_id) {
      readings = data;
      readingsFor = data.frame_id;
      const scale = $('scale');
      const degrees = data.units === 'celsius';
      scale.hidden = false;
      $('scale-low').textContent = degrees ? `${data.low.toFixed(0)} °C` : 'cool';
      $('scale-high').textContent = degrees ? `${data.high.toFixed(0)} °C` : 'warm';
      $('thermal-units').textContent = `${data.full_width}×${data.full_height} — point at it for a reading`;
      drawHistogram();
    }
  } catch (error) {
    /* No frame, or a console that does not serve readings. The picture still
       shows; it just carries no numbers, which is the honest fallback. */
    readings = null;
    $('scale').hidden = true;
    hideProbe();
    // A console that has no such endpoint is asked once, not once per frame.
    if (/not found/i.test(error.message || '')) readingsOff = true;
    readingsNextTry = performance.now() + 3000;
    drawHistogram();
  } finally {
    readingsBusy = false;
  }
}

/* The shape of the comparison the detector makes, for the frame on screen.
 *
 * The threshold was a number in a form with a sentence of advice attached, and
 * no way to see whether it suited the room you were standing in. This is every
 * pixel's difference from the surface around it, counted into bins, with the
 * threshold drawn across it: a wall of cloud to the right of the line means
 * the frame is about to fill with regions, and nothing near it means the
 * threshold is too high for what is in front of the robot.
 *
 * The count axis is logarithmic. It has to be: the overwhelming majority of a
 * frame is wall sitting at no difference at all, and on a linear axis a warm
 * laptop is one pixel high beside it.
 */
const HIST_LOW = -8;
const HIST_HIGH = 44;
const HIST_BINS = 104;

function drawHistogram() {
  const canvas = $('hist');
  const context = canvas.getContext('2d');
  // Unlike the map, this canvas is given a CSS height rather than an aspect
  // ratio, so its backing store has to be sized to match or the bars are drawn
  // at one scale and squashed to another.
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = canvas.clientWidth || 700;
  const height = canvas.clientHeight || 86;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const note = $('hist-note');

  if (!readings || !readings.values) {
    note.textContent = readingsOff ? 'readings not served' : 'no frame yet';
    context.fillStyle = '#6c6286';
    context.font = '12px system-ui, sans-serif';
    context.fillText('the spread of this frame appears here', 12, 26);
    return;
  }

  const degrees = readings.units === 'celsius';
  const differences = new Float64Array(readings.values.length);
  let hottest = -Infinity;
  let coldest = Infinity;
  for (let i = 0; i < readings.values.length; i += 1) {
    const difference = readings.values[i] - readings.background[i];
    differences[i] = difference;
    if (difference > hottest) hottest = difference;
    if (difference < coldest) coldest = difference;
  }
  // Degrees get a fixed axis, so the shape of one frame can be compared with
  // the shape of the next. A colourised stream has no degrees and no stable
  // range at all — it is rescaled per frame — so its axis comes from the frame
  // and is labelled as an ordering rather than as a number.
  const low = degrees ? HIST_LOW : coldest;
  const high = degrees ? HIST_HIGH : Math.max(hottest, coldest + 1e-3);
  const span = high - low;
  const bins = new Array(HIST_BINS).fill(0);
  for (let i = 0; i < differences.length; i += 1) {
    const slot = Math.floor(((differences[i] - low) / span) * HIST_BINS);
    bins[Math.min(HIST_BINS - 1, Math.max(0, slot))] += 1;
  }
  const tallest = Math.max(...bins, 1);
  const floor = height - 16;
  const barWidth = width / HIST_BINS;

  for (let i = 0; i < HIST_BINS; i += 1) {
    if (!bins[i]) continue;
    const share = Math.log10(1 + bins[i]) / Math.log10(1 + tallest);
    const middle = low + ((i + 0.5) / HIST_BINS) * span;
    context.fillStyle = inferno(0.18 + 0.82 * Math.min(Math.max(middle, 0) / 30, 1));
    const tall = Math.max(1, share * (floor - 10));
    context.fillRect(i * barWidth, floor - tall, Math.max(1, barWidth - 0.6), tall);
  }

  const across = (value) => ((value - low) / span) * width;
  const atZero = across(0);
  if (atZero >= 0 && atZero <= width) {
    context.strokeStyle = '#3d3059';
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(atZero, 4);
    context.lineTo(atZero, floor);
    context.stroke();
  }

  const threshold = readings.threshold;
  if (typeof threshold === 'number' && across(threshold) <= width - 2) {
    const at = across(threshold);
    context.strokeStyle = '#f5a524';
    context.setLineDash([4, 3]);
    context.beginPath();
    context.moveTo(at, 4);
    context.lineTo(at, floor);
    context.stroke();
    context.setLineDash([]);
    context.fillStyle = '#f5a524';
    context.font = '10px ui-monospace, Menlo, monospace';
    context.fillText(`+${threshold}`, Math.min(at + 4, width - 26), 13);
  }

  context.fillStyle = '#6c6286';
  context.font = '10px ui-monospace, Menlo, monospace';
  context.fillText(degrees ? `${HIST_LOW}` : 'cooler', 2, height - 4);
  if (degrees && atZero > 20) context.fillText('0', atZero - 3, height - 4);
  context.textAlign = 'right';
  context.fillText(degrees ? `+${HIST_HIGH}` : 'warmer', width - 2, height - 4);
  context.textAlign = 'left';

  note.textContent = degrees && isFinite(hottest)
    ? `hottest ${hottest >= 0 ? '+' : ''}${hottest.toFixed(1)} °C over its background`
    : 'relative units';
}

function hideProbe() {
  $('probe').hidden = true;
  $('crosshair').hidden = true;
}

/* `object-fit: contain` letterboxes the picture inside its box, so the pointer
 * has to be mapped against the drawn image rather than against the element, or
 * every reading near an edge is the wrong pixel. */
function drawnBox(host, aspect) {
  const rect = host.getBoundingClientRect();
  let width = rect.width;
  let height = rect.height;
  if (rect.width / rect.height > aspect) width = rect.height * aspect;
  else height = rect.width / aspect;
  return { rect, width, height,
           left: rect.left + (rect.width - width) / 2,
           top: rect.top + (rect.height - height) / 2 };
}

function probeAt(event) {
  const host = event.currentTarget;
  if (!readings || !readings.values) return hideProbe();
  const box = drawnBox(host, readings.width / readings.height);
  const u = (event.clientX - box.left) / box.width;
  const v = (event.clientY - box.top) / box.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return hideProbe();

  const column = Math.min(readings.width - 1, Math.floor(u * readings.width));
  const line = Math.min(readings.height - 1, Math.floor(v * readings.height));
  const index = line * readings.width + column;
  const value = readings.values[index];
  const background = readings.background[index];
  if (value === undefined || background === undefined) return hideProbe();

  const degrees = readings.units === 'celsius';
  const difference = value - background;
  const sign = difference >= 0 ? '+' : '−';
  $('probe-delta').textContent = `${sign}${Math.abs(difference).toFixed(1)}${degrees ? ' °C' : ''}`;
  $('probe-delta').style.color = inferno(0.3 + 0.7 * Math.min(Math.abs(difference) / 30, 1));
  $('probe-abs').textContent = degrees
    ? `${value.toFixed(1)} over ${background.toFixed(1)}`
    : 'relative, not degrees';

  const vertical = $('crosshair').querySelector('.ch-v');
  const horizontal = $('crosshair').querySelector('.ch-h');
  vertical.style.left = `${event.clientX - box.rect.left}px`;
  horizontal.style.top = `${event.clientY - box.rect.top}px`;
  $('crosshair').hidden = false;
  $('probe').hidden = false;
}

/* ---------- the heat ceilings ---------- */

function drawGauges(state) {
  const limits = state.limits || {};
  const pairs = [['payload', state.payload_c, limits.payload],
                 ['battery', state.battery_c, limits.battery]];
  const any = pairs.some(([, value]) => typeof value === 'number');
  $('gauges').hidden = !any;
  if (!any) return;
  for (const [name, value, limit] of pairs) {
    const gauge = document.querySelector(`[data-gauge="${name}"]`);
    if (typeof value !== 'number' || !limit) {
      gauge.classList.remove('near', 'over');
      $(`g-${name}`).textContent = '—';
      $(`gf-${name}`).style.width = '0';
      continue;
    }
    // From 20 °C, not from zero: a bar that starts at absolute zero never
    // moves, and the part worth seeing is the last few degrees.
    const share = Math.min(1, Math.max(0, (value - 20) / Math.max(limit - 20, 1)));
    $(`g-${name}`).textContent = `${value.toFixed(1)} / ${limit} °C`;
    $(`gf-${name}`).style.width = `${share * 100}%`;
    gauge.classList.toggle('near', value >= limit - 3 && value < limit);
    gauge.classList.toggle('over', value >= limit);
  }
}

/* ---------- diagnostics ---------- */

/* What the run knows about itself, and the three things it does not. These
 * were written to the recording and nowhere else, which meant reading a file
 * to answer "what threshold was that at" about a run still going. */
function addRow(list, term, value, weak) {
  const dt = document.createElement('dt');
  dt.textContent = term;
  const dd = document.createElement('dd');
  dd.textContent = value;
  if (weak) dd.className = 'weak';
  list.append(dt, dd);
}

// Only the parts that change when a check finishes. `running` flips several
// times a run and `note` is already on the findings panel, and either would
// rebuild this whole list on a poll that changed nothing in it.
function checkSignature(state) {
  const checks = state.checks;
  return checks ? [checks.passes, checks.seconds, checks.frames, checks.superseded] : null;
}

function drawDiagnostics(state) {
  const signature = JSON.stringify([state.place, state.captures, state.wanted, state.mode,
                                    state.units, state.cycle_s, state.depth_percent,
                                    Math.round(state.elapsed_s || 0), state.sightings,
                                    state.findings, state.map, checkSignature(state),
                                    state.output, state.limits,
                                    state.unplaced, state.mispointed]);
  if (signature === diagSignature) return;
  diagSignature = signature;
  const list = $('diag');
  list.textContent = '';
  const where = { room: 'a room, every height reported',
                  tunnel: 'a tunnel, 1.00 to 2.10 m reported',
                  demo: 'offline demo, no robot contacted',
                  footage: 'recorded footage, thermal invented over it' }[state.place];
  if (where) addRow(list, 'place', where);
  addRow(list, 'captures', state.wanted ? `${state.captures} of ${state.wanted}` : '—');
  if (state.mode) addRow(list, 'stream', state.mode);
  addRow(list, 'units', (state.units || 'celsius') === 'celsius'
    ? 'celsius, as differences' : 'relative, an ordering only');
  if (state.cycle_s) addRow(list, 's / capture', String(state.cycle_s));
  if (typeof state.depth_percent === 'number') {
    addRow(list, 'with depth', `${state.depth_percent}%`);
  }
  if (state.elapsed_s) {
    const seconds = Math.round(state.elapsed_s);
    addRow(list, 'elapsed', seconds < 90 ? `${seconds} s`
      : `${Math.floor(seconds / 60)} min ${String(seconds % 60).padStart(2, '0')} s`);
  }
  if (state.sightings) addRow(list, 'sightings', `${state.sightings} fused into ${state.findings}`);
  // The gap between the detector firing and a finding coming out. It was
  // written to the recording and nowhere else, so mid-run the only evidence
  // that something warm had been seen and dropped was its absence.
  const unplaced = state.unplaced || {};
  const dropped = Object.values(unplaced).reduce((total, n) => total + n, 0);
  if (dropped) {
    addRow(list, 'seen, not placed', String(dropped));
    for (const [reason, count] of Object.entries(unplaced)) {
      addRow(list, '', `${count} × ${reason}`, true);
    }
  }
  if (state.mispointed) {
    addRow(list, 'mispointed', `${state.mispointed} frames, nothing placed from them`);
  }
  if (state.map) {
    addRow(list, 'map', `${state.map.points} points from ${state.map.integrated} frames`
      + (state.map.behind ? `, ${state.map.behind} behind` : ''));
  }
  // What the chunked findings check costs, which is the one number that says
  // whether checking every N frames is still a sensible interval: it grows
  // with the run, because each check starts from every frame again.
  if (state.checks && state.checks.passes) {
    addRow(list, 'last check', `${state.checks.seconds} s over `
      + `${state.checks.frames} frames`
      + (state.checks.superseded ? `, ${state.checks.superseded} overtaken` : ''));
  }
  if (state.output) addRow(list, 'writing to', state.output);

  const limits = state.limits || {};
  if (limits.payload) {
    addRow(list, 'stops at', `payload ${limits.payload} °C · battery ${limits.battery} °C · motor ${limits.motor} °C`);
  }

  const caveat = document.createElement('p');
  caveat.className = 'sub';
  caveat.textContent = 'What no setting fixes: the thermal and depth cameras are '
    + 'treated as sharing one lens, so a finding\'s 3D position carries an unknown '
    + 'offset and the route address is the one to trust; absolute temperature is '
    + 'uncalibrated, which is why findings are differences; bare metal reads colder '
    + 'than it is and a polished surface can read hot while being at ambient; and '
    + 'nothing here recognises objects.';
  list.append(caveat);
}

/* ---------- the loop ---------- */

async function poll() {
  try {
    drawState(await api('/api/state'));
  } catch (error) {
    $('state-text').textContent = 'the console stopped answering';
    $('dot').className = 'dot bad';
  }
}

function startPolling() {
  if (polling) return;
  polling = setInterval(poll, POLL_MS);
}

/* ---------- wiring ---------- */

for (const button of document.querySelectorAll('#place button')) {
  button.addEventListener('click', () => {
    choosePlace(button.dataset.place);
    rememberSoon();
  });
}

$('start').addEventListener('click', async () => {
  $('start').disabled = true;
  try {
    await api('/api/start', settings());
    await poll();
  } catch (error) {
    $('state-text').textContent = error.message;
    $('dot').className = 'dot bad';
    $('start').disabled = false;
  }
});

$('stop').addEventListener('click', async () => {
  $('stop').disabled = true;
  try {
    await api('/api/stop', {});
  } catch (error) {
    $('state-text').textContent = error.message;
  } finally {
    $('stop').disabled = false;
  }
});

/* ---------- the setup sheet ----------
 *
 * It opens itself when the page has nothing to show and the operator has not
 * dismissed it, closes when a run starts, and comes back from the gear in the
 * rail. Dismissal is remembered for the life of the page only: reloading while
 * idle should offer setup again, because that is the state it is for.
 */
let setupDismissed = false;

function showSetup(open) {
  $('sheet').hidden = !open;
  $('sheet-backdrop').hidden = !open;
  if (open) {
    setupDismissed = false;
    const first = $('sheet').querySelector('#place button.on');
    if (first) first.focus();
  }
}

function showTab(name) {
  for (const tab of document.querySelectorAll('.tab')) {
    tab.classList.toggle('on', tab.dataset.tab === name);
  }
  for (const pane of document.querySelectorAll('.pane')) {
    pane.classList.toggle('on', pane.dataset.pane === name);
  }
}

for (const tab of document.querySelectorAll('.tab[data-tab]')) {
  tab.addEventListener('click', () => showTab(tab.dataset.tab));
}

// One opener now. The second was the gear on the Run panel's header, and the
// Run panel has become the strip, where the rail's gear is already in reach.
$('open-setup').addEventListener('click', () => showSetup(true));
$('sheet-later').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
$('sheet-done').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
$('sheet-backdrop').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !$('sheet').hidden) {
    setupDismissed = true;
    showSetup(false);
  }
});

for (const button of document.querySelectorAll('.chip-btn[data-findfilter]')) {
  button.addEventListener('click', () => {
    findFilter = button.dataset.findfilter;
    for (const other of document.querySelectorAll('.chip-btn[data-findfilter]')) {
      other.classList.toggle('on', other.dataset.findfilter === findFilter);
    }
    if (lastState) drawFindings(lastState);
  });
}

/* The readout follows the pointer over the thermal cell only. The overlay is
 * drawn in the visual camera's frame with the thermal warped into it, so a
 * pixel there does not index the thermal grid and a reading taken from it
 * would be confidently wrong. */
const probeHost = $('cell-thermal').querySelector('.shot');
probeHost.addEventListener('mousemove', probeAt);
probeHost.addEventListener('mouseleave', hideProbe);

/* Clicking a small view brings it up to the big slot. This used to be a
 * dropdown beside a pair of chips — three controls for a thing the picture
 * itself is the obvious target for — and the large view was a fifth picture
 * in a different panel that nothing could put a camera into. */
for (const cell of document.querySelectorAll('.cell')) {
  cell.addEventListener('click', () => swapBig(cell.dataset.view));
}

/* ---------- settings that outlive a run ---------- */

/* Nobody should retype the threshold they chose last time. The server keeps
 * them beside the runs; the page writes them back whenever one changes, so
 * closing the tab is not a way to lose them. */
const REMEMBERED = ['host', 'user', 'frames', 'period', 'chunk', 'delta', 'mode',
                    'max_payload_c', 'max_battery_c', 'max_motor_c',
                    'footage_path', 'stride'];

let saveTimer = null;

function rememberSoon() {
  // Typing a three-digit number should be one save, not three.
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    api('/api/settings', settings()).catch(() => {
      /* A preference that fails to save is not worth interrupting anyone for. */
    });
  }, 600);
}

async function applyRemembered() {
  let saved;
  try {
    ({ saved } = await api('/api/settings'));
  } catch (error) {
    return;
  }
  if (!saved || !Object.keys(saved).length) return;
  for (const key of REMEMBERED) {
    const field = $(key);
    if (!field) continue;
    const value = saved[key];
    if (value === null || value === undefined) continue;
    field.value = String(value);
  }
  if (typeof saved.realistic === 'boolean') $('realistic').checked = saved.realistic;
  if (saved.place) choosePlace(saved.place);
}

for (const key of REMEMBERED) {
  const field = $(key);
  if (field) field.addEventListener('change', rememberSoon);
}
$('realistic').addEventListener('change', rememberSoon);

/* ---------- driving ----------
 *
 * Ported from the SCOPE console's key handling, which has been used on a
 * robot. The parts that matter are not the key map but the five ways movement
 * is given up without the operator saying so: a key released, the window
 * losing focus, the tab being hidden, the page going away, and the repeat
 * stopping. Each of those ends with the robot being told, not merely with this
 * page forgetting.
 */

const DRIVING = document.body.dataset.drive === '1';
const held = new Set();
let driveState = null;

function keyName(event) {
  const key = event.key.toLowerCase();
  return {arrowup: 'w', arrowleft: 'a', arrowdown: 's', arrowright: 'd'}[key]
    || ('wasd'.includes(key) && key.length === 1 ? key : null);
}

function canDrive() {
  return DRIVING && driveState && driveState.armed && !document.hidden
    && !['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName);
}

function paintHeld() {
  for (const key of document.querySelectorAll('.key')) {
    key.classList.toggle('held', held.has(key.dataset.key));
  }
}

async function sendKeys(released = false) {
  if (!DRIVING || !driveState?.armed) return;
  try {
    driveState = await api('/api/drive/keys', {keys: [...held], released});
  } catch (error) {
    held.clear();
    paintHeld();
    $('drive-state').textContent = error.message;
    $('drive-state').className = 'muted locked';
  }
}

function clearMovement() {
  if (!held.size) return;
  held.clear();
  paintHeld();
  sendKeys(true);
}

function drawDrive(state) {
  if (!DRIVING) return;
  driveState = state;
  const label = $('drive-state');
  label.className = 'muted' + (state.armed ? ' ready' : state.error ? ' locked' : '');
  label.textContent = state.error ? state.error
    : state.armed ? `armed · ${state.speed_ms.toFixed(2)} m/s`
    : state.connected ? 'connected, locked' : 'not connected';
  $('drive-arm').hidden = state.armed;
  $('drive-disarm').hidden = !state.armed;
  if (!state.armed && held.size) { held.clear(); paintHeld(); }
}

async function pollDrive() {
  if (!DRIVING) return;
  try {
    drawDrive(await api('/api/drive'));
  } catch (error) {
    /* The state poll reports a console that has stopped answering. */
  }
}

if (DRIVING) {
  $('drive').hidden = false;
  // Said before the first poll rather than after it. The markup ships the
  // read-only wording, and a page that can drive must not spend its first
  // second claiming it cannot.
  $('railnote').textContent = 'Drives and records. The class E-stop is the launcher\'s window.';
  $('estop-say').innerHTML = 'This page drives the robot and records. <b>End recording</b> stops capturing and writes the report &mdash; it does nothing to the robot. Nothing on this page can stop Spot until it holds an E-stop; the class one is the launcher&rsquo;s window.';

  document.addEventListener('keydown', (event) => {
    const key = keyName(event);
    if (!key || !canDrive()) return;
    event.preventDefault();
    if (!held.has(key)) { held.add(key); paintHeld(); sendKeys(); }
  });
  document.addEventListener('keyup', (event) => {
    const key = keyName(event);
    if (!key || !held.has(key)) return;
    event.preventDefault();
    held.delete(key);
    paintHeld();
    sendKeys(true);
  });
  window.addEventListener('blur', clearMovement);
  window.addEventListener('pagehide', clearMovement);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) clearMovement();
  });

  // Re-sending while a key is held is also how the server knows somebody is
  // still here. Stop sending and it locks movement on its own.
  setInterval(() => { if (held.size && canDrive()) sendKeys(); }, 100);
  setInterval(pollDrive, 500);

  $('drive-arm').addEventListener('click', async () => {
    $('drive-arm').disabled = true;
    try {
      drawDrive(await api('/api/drive/arm', {}));
    } catch (error) {
      $('drive-state').textContent = error.message;
      $('drive-state').className = 'muted locked';
    } finally {
      $('drive-arm').disabled = false;
    }
  });
  $('drive-disarm').addEventListener('click', async () => {
    clearMovement();
    try {
      drawDrive(await api('/api/drive/disarm', {why: 'locked from the page'}));
    } catch (error) {
      /* The poll will show where it ended up. */
    }
  });
  $('drive-speed').addEventListener('input', () => {
    const speed = Number($('drive-speed').value) / 100;
    $('drive-speed-label').textContent = `${speed.toFixed(2)} m/s`;
  });
  $('drive-speed').addEventListener('change', async () => {
    try {
      await api('/api/drive/speed', {speed: Number($('drive-speed').value) / 100});
    } catch (error) {
      /* The readout shows the limit the server actually applied. */
    }
  });
  pollDrive();
}

/* ---------- the E-stop ----------
 *
 * Two controls that must never be mistaken for each other. "End recording"
 * stops capturing. STOP cuts motor power, and exists on the page only while
 * this console holds an E-stop endpoint.
 *
 * The rail is written from the server's answer every time, never from what
 * this page just asked for. A STOP that reports success because the click
 * handler ran, rather than because the robot was told, is the exact failure
 * this whole control exists to avoid.
 */
let estopState = {held: false, cut: false, acquiring: false};
/* The tip's own markup, captured before anything overwrites it. The script
 * rewrites this element in three of its four states, and one of those writes
 * used to destroy the <span id="estop-timeout"> living inside it. */
const ESTOP_TIP_HTML = $('estop-tip').innerHTML;

function drawEstop(state) {
  estopState = state;
  const held = !!state.held, cut = !!state.cut, busy = !!state.acquiring;
  const dot = $('estop-dot'), text = $('estop-text'), chip = $('chip-estop');

  chip.classList.toggle('held', held && !cut);
  chip.classList.toggle('cut', cut);
  dot.className = 'dot' + (cut ? ' bad' : held ? ' good' : '');
  text.textContent = cut ? 'POWER CUT by this page'
    : held ? 'E-stop held by this page'
    : busy ? 'taking the E-stop…'
    : 'E-stop not held';

  // Visible whenever an E-stop is held, including after a cut: the control that
  // cut power is the only one that can give it back, and hiding it would leave
  // the tip telling you to press a button that is not there.
  $('estop-stop').hidden = !held;
  $('estop-stop').textContent = cut ? 'ALLOW POWER' : 'STOP';
  $('estop-stop').classList.toggle('allow', cut);
  $('estop-hold').hidden = held || busy;
  $('estop-release').hidden = !held;
  $('estop-hold').textContent = busy ? 'taking it…' : 'Hold the E-stop';
  $('estop-hold').disabled = busy;

  // Two entry points share this page and only one of them can move the
  // robot. The markup carries the read-only wording, which is what that
  // console needs and a false claim on the other — and it was a false claim
  // sitting directly above the keys that move Spot once the controls moved
  // into the strip.
  $('railnote').textContent = DRIVING
    ? held
      ? 'Drives and records, and holds an E-stop. Closing this page drops a standing robot.'
      : 'Drives and records. The class E-stop is the launcher\'s window.'
    : held
      ? 'Records only, and holds an E-stop. Closing this page drops a standing robot.'
      : 'Records only. It takes no lease and sends no movement command.';

  // "it may sit down where it is" was here, and it was the comfortable half of
  // the truth: cutting motor power does not sit Spot down, it drops it. The
  // script writes over the markup, so a sentence softened here is the one the
  // operator actually reads however careful index.html is.
  $('estop-say').innerHTML = cut
    ? 'Motor power is <b>cut</b>. If Spot was standing it has fallen, and it will not move until you allow power again. Check the robot before you do.'
    : held
      ? 'This console is holding an E-stop. <b>STOP</b> at the top cuts motor power, which drops a standing robot &mdash; sit it down from the tablet first if you can. <b>End recording</b> is a different button and does nothing to the robot.'
      : DRIVING
        ? 'This page drives the robot and records. <b>End recording</b> stops capturing and writes the report &mdash; it does nothing to the robot. Nothing on this page can stop Spot until it holds an E-stop; the class one is the launcher&rsquo;s window.'
        : 'This page never moves the robot. <b>End recording</b> stops capturing and writes the report &mdash; it does nothing to the robot. Nothing here can stop Spot until this console holds an E-stop.';

  const problem = state.error || '';
  $('estop-tip').classList.toggle('bad', !!problem);
  if (problem) $('estop-tip').textContent = problem;
  // Names the button by the label it is actually wearing. It said "press STOP
  // again" while the control had already renamed itself to ALLOW POWER, which
  // is the markup and the script disagreeing in the state where somebody is
  // standing over a robot on the floor.
  else if (cut) $('estop-tip').textContent = 'Press ALLOW POWER when the robot is clear and you are ready for it to take weight again.';
  // While an endpoint is held, the paragraph above already says what cutting
  // power does, so this says the other consequence instead of repeating that
  // one. Repeating it cost 16px and pushed the side column 25px past one
  // screen at 1280x800 — in the one state no offline demo can reach.
  else if (held) $('estop-tip').innerHTML =
    'Closing this page or losing this laptop also stops the robot, after '
    + '<span id="estop-timeout">5</span> seconds of silence.';
  // Restored rather than left alone. Once a cut had written over this, the tip
  // went on telling the operator to press ALLOW POWER long after power had
  // been allowed again.
  else $('estop-tip').innerHTML = ESTOP_TIP_HTML;

  // Last, and looked up again each time, because every branch above can
  // replace the element this lives inside. Writing it first threw on a null
  // element the moment a cut had rewritten the tip, and `pollEstop` swallows
  // that: the chip and the buttons kept updating while the paragraph beneath
  // them stayed frozen on "it has fallen" after power was allowed again.
  const timeout = $('estop-timeout');
  if (state.timeout_s && timeout) timeout.textContent = String(state.timeout_s);
}

async function pollEstop() {
  try {
    drawEstop(await api('/api/estop'));
  } catch (error) {
    /* The console answering nothing at all is already shown by the run state. */
  }
}

$('estop-stop').addEventListener('click', async () => {
  const cutting = !estopState.cut;
  try {
    drawEstop(await api(cutting ? '/api/estop/stop' : '/api/estop/allow', {}));
  } catch (error) {
    $('estop-tip').textContent = error.message;
    $('estop-tip').classList.add('bad');
  }
});

$('estop-hold').addEventListener('click', async () => {
  try {
    drawEstop(await api('/api/estop/hold', {host: $('host').value.trim(),
                                            user: $('user').value.trim()}));
  } catch (error) {
    $('estop-tip').textContent = error.message;
    $('estop-tip').classList.add('bad');
  }
});

$('estop-release').addEventListener('click', async () => {
  try {
    drawEstop(await api('/api/estop/release', {}));
  } catch (error) {
    $('estop-tip').textContent = error.message;
    $('estop-tip').classList.add('bad');
  }
});

/* ---------- the board ----------
 *
 * Panels can be moved, resized and hidden, and the arrangement is remembered.
 *
 * The default is deliberately not a free layout. Untouched, the page is the
 * grid above, which is the arrangement measured to hold one screen at every
 * size that matters. The first drag or resize switches to free placement,
 * seeded from exactly where the panels already are, so nothing jumps under
 * the pointer. "Put everything back" throws the saved arrangement away and
 * returns to the grid — which is why the reset is guaranteed to fit one
 * screen rather than having to be made to.
 *
 * Hiding is where the `[hidden]` trap lives: a rule that sets `display` on a
 * class or an id beats the user agent's, and `element.hidden === true` is not
 * evidence of anything. `.panel[hidden]` has carried that guard since the
 * driving panel rendered on the read-only console, and the suite checks the
 * list rather than trusting it.
 */
/* The key carries a version because a saved arrangement is a set of pixel
 * boxes for a set of panel ids. The run and driving panels became the strip
 * and the histogram moved into the plan panel, so an arrangement saved under
 * the old key places panels that are gone and leaves the new ones stacked at
 * the origin. Bumping it is the honest way to retire one: the old value is
 * left where it is rather than read and half-understood. */
const BOARD_KEY = 'thermal-console-board-v2';
const PANELS = [['mapwrap', 'The room'], ['telemetry', 'From above'],
                ['findings', 'Findings'], ['dock', 'Camera streams'],
                ['record', 'Record']];
const PANEL_MIN = {width: 220, height: 92};
let board = {free: false, panels: {}};

function boardLoad() {
  try {
    const saved = JSON.parse(localStorage.getItem(BOARD_KEY) || 'null');
    if (saved && typeof saved === 'object' && saved.panels) board = saved;
  } catch (error) {
    /* A private window, blocked site data, or something else's key. The board
       works without it; only the memory of it is lost. */
  }
}

function boardSave() {
  try {
    localStorage.setItem(BOARD_KEY, JSON.stringify(board));
  } catch (error) {
    /* Storage can be full or refused. Losing the arrangement is not a reason
       to stop the arrangement working for the rest of this session. */
  }
}

/* Which panels exist on this page. Driving used to be one and is now part of
 * the strip, which is why this no longer has to reason about it: the strip is
 * not arrangeable, and the control that stops Spot is not something a saved
 * arrangement may put somewhere else or hide. */
function boardPanels() {
  return PANELS.map(([id, name]) => [id, name, $(id)]).filter(([, , node]) => node);
}

/* Free placement is in pixels, so an arrangement made on a wide screen is
 * nonsense on a narrow one — panels off the right-hand edge, or stacked over
 * each other below the breakpoint where the page gives up on one screen and
 * stacks. Below that width the grid is used regardless, and the saved
 * arrangement is kept rather than discarded: it is still right for the screen
 * it was made on, and that screen is usually the one coming back. */
function boardFits() {
  return board.free && window.innerWidth > 1000;
}

function boardApply() {
  document.body.classList.toggle('free', boardFits());
  const main = document.querySelector('main');
  const room = main.getBoundingClientRect().width;
  for (const [id, , node] of boardPanels()) {
    const saved = board.panels[id] || {};
    node.hidden = Boolean(saved.hidden);
    if (boardFits() && !node.hidden && typeof saved.x === 'number') {
      // Pulled back into view if the window has narrowed since, so a panel
      // cannot end up somewhere there is no way to grab it from.
      const width = Math.min(saved.width, Math.max(room - 16, PANEL_MIN.width));
      const x = Math.min(saved.x, Math.max(room - 40, 0));
      node.style.left = `${x}px`;
      node.style.top = `${saved.y}px`;
      node.style.width = `${width}px`;
      node.style.height = `${saved.height}px`;
    } else if (!boardFits()) {
      node.style.left = node.style.top = node.style.width = node.style.height = '';
    }
  }
  boardMenu();
}

/* Freeze the panels exactly where the grid has them, then switch to free
 * placement. Reading every rect before writing any is deliberate: writing as
 * it goes would reflow the grid and every later measurement would be of a
 * layout that no longer exists. */
function boardFreeze() {
  if (board.free) return;
  const main = document.querySelector('main');
  const origin = main.getBoundingClientRect();
  const rects = boardPanels().map(([id, , node]) => [id, node.getBoundingClientRect()]);
  for (const [id, rect] of rects) {
    board.panels[id] = Object.assign(board.panels[id] || {}, {
      x: Math.round(rect.left - origin.left),
      y: Math.round(rect.top - origin.top),
      width: Math.round(rect.width),
      height: Math.round(rect.height),
    });
  }
  board.free = true;
  boardApply();
}

function boardMenu() {
  const list = $('pmlist');
  list.textContent = '';
  for (const [id, name, node] of boardPanels()) {
    const row = document.createElement('label');
    row.className = 'pmrow';
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = !node.hidden;
    box.addEventListener('change', () => {
      board.panels[id] = Object.assign(board.panels[id] || {}, {hidden: !box.checked});
      boardApply();
      boardSave();
      boardRedraw();
    });
    const label = document.createElement('span');
    label.textContent = name;
    row.append(box, label);
    list.append(row);
  }
}

/* Anything drawn to a canvas is sized from its box, so a panel that changed
 * size has to be told. Cheap, and only on the way out of a drag. */
function boardRedraw() {
  drawHistogram();
  drawCloud();
  if (lastState) drawMap(lastState);
}

function boardPointer(event) {
  const grip = event.target.closest('[data-grip]');
  const head = event.target.closest('.phead');
  if (!grip && !head) return;
  // A control in the header is a control, not a handle.
  if (!grip && event.target.closest('button, input, select, a')) return;
  const node = event.target.closest('.panel');
  if (!node || !node.id) return;

  event.preventDefault();
  boardFreeze();
  const main = document.querySelector('main');
  const origin = main.getBoundingClientRect();
  const start = board.panels[node.id];
  const fromX = event.clientX;
  const fromY = event.clientY;
  const resizing = Boolean(grip);
  node.classList.add('dragging');

  // Measured from where the gesture began rather than accumulated step by
  // step, so a dropped or coalesced move event cannot leave the panel
  // permanently offset from the pointer.
  const started = {x: start.x, y: start.y, width: start.width, height: start.height};
  const onMove = (step) => {
    const dx = step.clientX - fromX;
    const dy = step.clientY - fromY;
    if (resizing) {
      start.width = Math.max(PANEL_MIN.width, Math.round(started.width + dx));
      start.height = Math.max(PANEL_MIN.height, Math.round(started.height + dy));
    } else {
      // Clamped so a panel cannot be dropped somewhere it cannot be grabbed
      // back from. A strip of it stays reachable on every side.
      start.x = Math.round(Math.min(Math.max(started.x + dx, 30 - started.width),
                                    origin.width - 40));
      start.y = Math.round(Math.min(Math.max(started.y + dy, 0),
                                    origin.height - 34));
    }
    node.style.left = `${start.x}px`;
    node.style.top = `${start.y}px`;
    node.style.width = `${start.width}px`;
    node.style.height = `${start.height}px`;
  };
  const onUp = () => {
    window.removeEventListener('pointermove', onMove);
    node.classList.remove('dragging');
    boardSave();
    boardRedraw();
  };
  window.addEventListener('pointermove', onMove);
  window.addEventListener('pointerup', onUp, {once: true});
}

function boardSetUp() {
  boardLoad();
  for (const [, , node] of boardPanels()) {
    const head = node.querySelector('.phead');
    if (!head || head.querySelector('[data-grip]')) continue;
    const hide = document.createElement('button');
    hide.type = 'button';
    hide.dataset.panelHide = node.id;
    hide.title = 'Hide this panel';
    hide.setAttribute('aria-label', `Hide ${node.id}`);
    hide.textContent = '×';
    hide.addEventListener('click', () => {
      board.panels[node.id] = Object.assign(board.panels[node.id] || {}, {hidden: true});
      boardApply();
      boardSave();
      boardRedraw();
    });
    head.append(hide);
    const grip = document.createElement('span');
    grip.dataset.grip = node.id;
    grip.title = 'Drag to resize';
    node.append(grip);
  }
  document.querySelector('main').addEventListener('pointerdown', boardPointer);
  // Nothing re-read the window's width, so a free arrangement made wide stayed
  // absolutely positioned when the window was dragged narrow, which is the
  // case `boardFits` exists to catch. It also gives the canvases the redraw
  // they need at a new size, which they were not getting on a plain resize.
  let settling = 0;
  window.addEventListener('resize', () => {
    clearTimeout(settling);
    settling = setTimeout(() => {
      boardApply();
      boardRedraw();
    }, 160);
  });
  boardApply();
}

$('open-panels').addEventListener('click', () => {
  const menu = $('panelmenu');
  const open = menu.hidden;
  menu.hidden = !open;
  $('open-panels').setAttribute('aria-expanded', String(open));
  if (open) boardMenu();
});

$('panels-reset').addEventListener('click', () => {
  board = {free: false, panels: {}};
  try {
    localStorage.removeItem(BOARD_KEY);
  } catch (error) {
    /* Nothing to remove, or nowhere to remove it from. */
  }
  boardApply();
  boardRedraw();
});

document.addEventListener('click', (event) => {
  if ($('panelmenu').hidden) return;
  if (event.target.closest('#panelmenu, #open-panels')) return;
  $('panelmenu').hidden = true;
  $('open-panels').setAttribute('aria-expanded', 'false');
});

choosePlace('room');
drawHistogram();
// Called rather than assumed: the markup puts one cell in the big slot and
// this file names the same one, and a default changed in one without the
// other would leave the header naming a view that is somewhere else.
applyBig();
boardSetUp();
applyRemembered();
startPolling();
pollEstop();
setInterval(pollEstop, 1000);
