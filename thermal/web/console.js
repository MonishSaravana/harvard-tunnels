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

const PLACES = {
  room: 'A classroom, lab, workshop, anywhere indoors. Warm things at any height are reported, so a laptop on a desk counts. No AprilTag expected.',
  tunnel: 'A steam tunnel with pipework overhead. Only findings 1.00 to 2.10 m off the floor are reported. The rest are set aside with the reason kept, not deleted.',
  demo: 'No robot at all. Renders a simulated room and writes the same pictures a real run writes, so you can see the output before you need it.',
};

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
  $('place-explain').textContent = PLACES[next];
  const demo = next === 'demo';
  for (const node of document.querySelectorAll('.robot-only')) node.classList.toggle('hidden', demo);
  for (const node of document.querySelectorAll('.demo-only')) node.classList.toggle('hidden', !demo);
  $('go-note').textContent = demo
    ? 'No robot is touched. Everything is written to a folder on this laptop.'
    : 'Nothing is sent anywhere. Everything is written to a folder on this laptop.';
  $('start').textContent = demo ? 'Show me' : 'Start the run';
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

  const share = state.wanted ? Math.min(1, state.captures / state.wanted) : 0;
  $('progress').style.width = `${share * 100}%`;
}

function drawStages(state) {
  const list = $('stages');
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
    objectUrls.set(element, url);
    if (old) URL.revokeObjectURL(old);
  } catch (error) {
    /* The state poll is what reports a console that has stopped answering. */
  }
}

function drawViews(state) {
  if (!$('views').open || !state.has_frame) return;
  if (state.frame_id === lastFrame) return;
  lastFrame = state.frame_id;
  loadView('thermal', $('img-thermal'));
  if (state.has_visual) {
    loadView('visual', $('img-visual'));
    loadView('overlay', $('img-overlay'));
  }
}

function drawResult(state) {
  const box = $('result');
  if (!state.result || state.running) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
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

  $('start').disabled = state.running;
  $('stop').hidden = !state.running;
  for (const node of document.querySelectorAll('#setup input, #setup select, #place button')) {
    node.disabled = state.running;
  }

  drawNumbers(state);
  drawStages(state);
  drawMap(state);
  drawViews(state);
  drawResult(state);

  const log = $('transcript');
  const text_ = (state.transcript || []).join('\n');
  if (log.textContent !== text_) {
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
    log.textContent = text_;
    if (atBottom) log.scrollTop = log.scrollHeight;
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

for (const button of document.querySelectorAll('#place button')) {
  button.addEventListener('click', () => choosePlace(button.dataset.place));
}

$('start').addEventListener('click', async () => {
  $('start').disabled = true;
  try {
    await api('/api/start', settings());
    $('views').open = true;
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

$('views').addEventListener('toggle', () => {
  lastFrame = '';
  poll();
});

choosePlace('room');
poll();
startPolling();
