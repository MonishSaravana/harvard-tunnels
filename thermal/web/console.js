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
let layout = 'grid';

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
    node.classList.toggle('dimmed', demo);
    for (const field of node.querySelectorAll('input')) field.disabled = demo;
  }
  for (const node of document.querySelectorAll('.demo-only')) node.classList.toggle('hidden', !demo);
  // "Start the run" reads as "start moving" next to a robot, which is why the
  // markup says "Start recording". Setting it here used to put the old label
  // back at runtime, so the page said one thing while the test read another.
  $('start').textContent = demo ? 'Show me' : 'Start recording';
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
    tile.classList.toggle('unavailable', Boolean(state.demo));
  }
  if (state.demo) {
    note.hidden = false;
    note.textContent = 'The offline demo contacts no robot, so the timing, depth and temperature readings stay empty. Everything else is real output.';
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
    item.textContent = state.demo
      ? 'the offline demo checks nothing: there is no robot to check'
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

function drawMap(state) {
  const canvas = $('map');
  const context = canvas.getContext('2d');
  const { width, height } = canvas;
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

/* Which cells are on screen, and therefore which views are worth fetching. */
function shownViews() {
  if (layout === 'one') return [$('single-pick').value];
  return ['visual', 'thermal', 'overlay', 'depth'];
}

/* The point cloud used to be a fifth camera stream, reachable only by choosing
 * "One large" and then finding it in a dropdown. It is a map, so it lives in
 * the map panel behind a plan/3D toggle, where someone looking for a map
 * looks. */
let mapMode = 'plan';

function applyMapMode() {
  for (const button of document.querySelectorAll('[data-mapmode]')) {
    button.classList.toggle('on', button.dataset.mapmode === mapMode);
  }
  const cloud = mapMode === 'cloud';
  $('map').hidden = cloud;
  $('cloud').hidden = !cloud;
  $('cloud-count').hidden = !cloud;
  $('map-note').hidden = cloud;
  if (cloud) drawCloud();
}

function applyLayout() {
  $('grid').classList.toggle('one', layout === 'one');
  const shown = shownViews();
  for (const cell of document.querySelectorAll('.cell')) {
    cell.hidden = !shown.includes(cell.dataset.view);
  }
  // Scoped to the dock's own chips: the map panel's plan/3D pair share the
  // class, and an unscoped query here switched them off.
  for (const button of document.querySelectorAll('[data-layout]')) {
    button.classList.toggle('on', button.dataset.layout === layout);
  }
  $('single-pick').hidden = layout !== 'one';
  lastFrame = '';          // force a refetch of whatever just became visible
  poll();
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
    const { points, route, map } = await api('/api/cloud');
    lastMapNote = (map && map.note) || '';
    paintCloud(points || [], route || []);
  } catch (error) {
    /* Nothing to draw; the state poll reports a console that has stopped. */
  } finally {
    cloudBusy = false;
  }
}

function paintCloud(points, route) {
  const canvas = $('cloud');
  const context = canvas.getContext('2d');
  const { width, height } = canvas;
  context.fillStyle = '#0a0714';
  context.fillRect(0, 0, width, height);
  // What the caption says is the map's own account of itself: how much it has,
  // and whether it is behind. A room drawn from a backlog is a room that
  // stopped being current, and saying so is the whole point of the worker.
  const behind = lastMapNote;
  $('cloud-count').textContent = behind
    ? behind
    : points.length
      ? `${points.length.toLocaleString()} points, thinned`
      : 'the walk so far';
  $('cloud-count').classList.toggle('behind', Boolean(behind));
  if (!points.length) {
    context.fillStyle = '#848d92';
    context.font = '20px system-ui, sans-serif';
    context.fillText('the room appears here as it is walked', 28, 44);
    return;
  }

  // A fixed three-quarter view. The world is Z-up, so this is a rotation about
  // Z followed by a tilt, written out rather than carried in a matrix library.
  const yaw = -0.62;
  const tilt = 0.52;
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const ct = Math.cos(tilt);
  const st = Math.sin(tilt);
  const flat = ([x, y, z]) => {
    const rx = x * cy - y * sy;
    const ry = x * sy + y * cy;
    return [rx, ry * st - z * ct];
  };

  const screen = points.map((p) => flat(p));
  const xs = screen.map((p) => p[0]);
  const ys = screen.map((p) => p[1]);
  const pad = 30;
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const scale = Math.min((width - pad * 2) / Math.max(maxX - minX, 0.5),
                         (height - pad * 2) / Math.max(maxY - minY, 0.5));
  const ox = width / 2 - ((minX + maxX) / 2) * scale;
  const oy = height / 2 - ((minY + maxY) / 2) * scale;

  // Far points first, so near surfaces end up drawn over the ones behind them.
  const order = points.map((p, index) => index)
    .sort((a, b) => screen[b][1] - screen[a][1]);
  const size = Math.max(1.4, Math.min(3.2, 140 / Math.sqrt(points.length)));
  for (const index of order) {
    const [sxp, syp] = screen[index];
    const [, , , r, g, b] = points[index];
    context.fillStyle = `rgb(${r},${g},${b})`;
    context.fillRect(ox + sxp * scale, oy + syp * scale, size, size);
  }

  if (route.length > 1) {
    context.strokeStyle = '#3ecf9b';
    context.lineWidth = 2.4;
    context.lineJoin = 'round';
    context.beginPath();
    route.forEach(([x, y], index) => {
      // The walk is drawn at the floor, which is where the robot stood.
      const [sxp, syp] = flat([x, y, 0]);
      const px = ox + sxp * scale;
      const py = oy + syp * scale;
      return index ? context.lineTo(px, py) : context.moveTo(px, py);
    });
    context.stroke();
  }
}

function drawResult(state) {
  const tab = document.querySelector('.tab[data-tab="result"]');
  if (!state.result || state.running) {
    tab.hidden = true;
    return;
  }
  // Appears only once there is something written, and takes the eye once,
  // because at that point the run is over and the files are the point.
  const firstTime = tab.hidden;
  tab.hidden = false;
  if (firstTime) showTab('result');
  const files = state.result.files || {};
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
  if (state.place && state.place !== place) choosePlace(state.place);

  document.body.classList.toggle('running', state.running);

  // A run in progress or finished is something to show, so the sheet gets out
  // of the way; an idle page has nothing to show and offers setup instead.
  if (state.running && !$('sheet').hidden) showSetup(false);
  if (!state.running && !state.result && !setupDismissed && $('sheet').hidden
      && !document.body.dataset.openedOnce) {
    document.body.dataset.openedOnce = '1';
    showSetup(true);
  }

  const where = { room: 'In a room', tunnel: 'In a tunnel', demo: 'Offline demo' }[state.place] || '';
  if (state.running) {
    $('sum-place').textContent = where;
    const parts = [`${state.wanted} captures`];
    if (state.limits.payload) parts.push(`stops at ${state.limits.payload} °C payload`);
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
  $('stop-top').hidden = true;
  for (const node of document.querySelectorAll('#setup-form input, #setup-form select, #place button')) {
    node.disabled = state.running;
  }
  // Re-apply the demo's own dimming, which the line above would otherwise undo.
  if (!state.running) {
    for (const node of document.querySelectorAll('.robot-only')) {
      for (const field of node.querySelectorAll('input')) field.disabled = place === 'demo';
    }
  }

  drawNumbers(state);
  drawStages(state);
  if (mapMode === 'cloud') drawCloud(); else drawMap(state);
  drawViews(state);
  drawResult(state);

  const log = $('transcript');
  const pane = log.parentElement;
  const text_ = (state.transcript || []).join('\n');
  if (log.textContent !== text_) {
    const atBottom = pane.scrollTop + pane.clientHeight >= pane.scrollHeight - 24;
    log.textContent = text_;
    if (atBottom) pane.scrollTop = pane.scrollHeight;
  }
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

for (const button of document.querySelectorAll('[data-mapmode]')) {
  button.addEventListener('click', () => {
    mapMode = button.dataset.mapmode;
    applyMapMode();
  });
}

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

for (const opener of ['open-setup', 'open-setup-2']) {
  const node = $(opener);
  if (node) node.addEventListener('click', () => showSetup(true));
}
$('sheet-later').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
$('sheet-done').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
$('sheet-backdrop').addEventListener('click', () => { setupDismissed = true; showSetup(false); });
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !$('sheet').hidden) {
    setupDismissed = true;
    showSetup(false);
  }
});

$('stop-top').addEventListener('click', () => $('stop').click());

// `.chip-btn`, not `.chip`: the port renamed these buttons and `.chip` now
// means the rail's status pills, which have no data-layout. Binding the old
// selector left All four / One large doing nothing, silently.
for (const button of document.querySelectorAll('.chip-btn[data-layout]')) {
  button.addEventListener('click', () => {
    layout = button.dataset.layout;
    applyLayout();
  });
}
$('single-pick').addEventListener('change', applyLayout);

/* ---------- settings that outlive a run ---------- */

/* Nobody should retype the threshold they chose last time. The server keeps
 * them beside the runs; the page writes them back whenever one changes, so
 * closing the tab is not a way to lose them. */
const REMEMBERED = ['host', 'user', 'frames', 'period', 'chunk', 'delta', 'mode',
                    'max_payload_c', 'max_battery_c', 'max_motor_c'];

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

choosePlace('room');
applyLayout();
applyRemembered();
startPolling();
