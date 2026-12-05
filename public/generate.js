// Protected Edits: generate with a cloud editor, keep the people, show receipts.
// The studio hands over its photograph, visitor and prompt through
// sessionStorage (see sendToGenerator in studio.js).

const $ = (id) => document.getElementById(id);
const files = { scene: null, visitor: null, generated: null };
let last = null; // last successful response

// ------------------------------------------------------------------ tabs
function selectTab(which) {
  for (const t of ['edit', 'how']) {
    $(`tab-${t}`).setAttribute('aria-selected', String(t === which));
    $(`panel-${t}`).hidden = t !== which;
  }
}
$('tab-edit').onclick = () => selectTab('edit');
$('tab-how').onclick = () => selectTab('how');

// ------------------------------------------------------------------ mode
const mode = () => document.querySelector('input[name="mode"]:checked').value;
function applyMode() {
  const m = mode();
  for (const el of document.querySelectorAll('[data-mode]')) el.hidden = el.dataset.mode !== m;
  $('prompt').placeholder = m === 'scene'
    ? 'turn the scene into golden hour · replace the sculpture with a disco ball…'
    : 'standing at the right end of the group, matching the sunlight…';
  $('go-label').textContent = m === 'scene' ? 'Restyle & protect' : 'Generate & protect';
}
for (const r of document.querySelectorAll('input[name="mode"]')) r.onchange = applyMode;

// ------------------------------------------------------------------ files
function attach(dropId, inputId, key, previewId) {
  const drop = $(dropId);
  const set = (file) => {
    if (!file) return;
    files[key] = file;
    $(previewId).src = URL.createObjectURL(file);
    drop.classList.add('filled');
  };
  $(inputId).onchange = (e) => set(e.target.files[0]);
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('drag'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault(); drop.classList.remove('drag');
    set(e.dataTransfer.files[0]);
  });
}
attach('drop-scene', 'scene-file', 'scene', 'scene-preview');
attach('drop-visitor', 'visitor-file', 'visitor', 'visitor-preview');
attach('drop-generated', 'generated-file', 'generated', 'generated-preview');

async function loadHandoff() {
  if (new URLSearchParams(location.search).get('from') !== 'studio') return;
  const raw = sessionStorage.getItem('step-generate');
  if (!raw) return;
  const { scene, visitor, prompt } = JSON.parse(raw);
  const fromDataUrl = async (url) => (await fetch(url)).blob();
  if (scene) {
    files.scene = await fromDataUrl(scene);
    $('scene-preview').src = URL.createObjectURL(files.scene);
    $('drop-scene').classList.add('filled');
  }
  if (visitor) {
    files.visitor = await fromDataUrl(visitor);
    $('visitor-preview').src = URL.createObjectURL(files.visitor);
    $('drop-visitor').classList.add('filled');
  }
  if (prompt) $('prompt').value = prompt;
}

async function loadSample(key, url, dropId, previewId) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url}`);
  files[key] = await r.blob();
  $(previewId).src = URL.createObjectURL(files[key]);
  $(dropId).classList.add('filled');
}
for (const b of document.querySelectorAll('[data-sample-scene]'))
  b.onclick = async () => {
    try {
      await loadSample('scene', b.dataset.sampleScene, 'drop-scene', 'scene-preview');
      if (b.dataset.prompt && !$('prompt').value) $('prompt').value = b.dataset.prompt;
      status(`Photograph loaded: ${b.textContent}.`);
    } catch (e) { status(e.message, true); }
  };
for (const b of document.querySelectorAll('[data-sample-visitor]'))
  b.onclick = async () => {
    try {
      await loadSample('visitor', b.dataset.sampleVisitor, 'drop-visitor', 'visitor-preview');
      status(`Visitor loaded: ${b.textContent}.`);
    } catch (e) { status(e.message, true); }
  };
// The group-photo sample is local-only (never in the repo): show its chip only if present.
fetch('samples/group.jpg', { method: 'HEAD' })
  .then((r) => { if (r.ok) $('chip-group').hidden = false; })
  .catch(() => {});

// ------------------------------------------------------------------ misc ui
$('band').oninput = () => ($('band-out').value = `${Number($('band').value).toFixed(1)}%`);
function status(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}
const fmt = (v, d = 2) => (v === null || v === undefined ? '–' : typeof v === 'number' ? v.toFixed(d) : v);

// ------------------------------------------------------------------ compare slider
function setSlider(pct) {
  // The top layer is the result; clip it from the LEFT so it occupies the right
  // side of the divider — the side its label names.
  const c = $('compare');
  c.querySelector('.top').style.clipPath = `inset(0 0 0 ${pct}%)`;
  $('handle').style.left = `calc(${pct}% - 1px)`;
}
$('slider').oninput = (e) => setSlider(Number(e.target.value));

function showLayer(name) {
  if (!last) return;
  for (const b of document.querySelectorAll('.lay'))
    b.setAttribute('aria-pressed', String(b.dataset.layer === name));
  const src = name === 'protected'
    ? (last.images.protected_face || last.images.protected)
    : last.images[name];
  $('img-top').src = src;
  const label = { protected: 'Result', generative: 'AI draft', region: 'Changed areas',
                  background: 'Background change' }[name];
  $('tag-right').textContent = label;
  $('cap-layer').textContent = label.toLowerCase();
}
for (const b of document.querySelectorAll('.lay')) b.onclick = () => showLayer(b.dataset.layer);

// ------------------------------------------------------------------ render
function kpi(value, label) {
  return `<div class="kpi"><b>${value}</b><span>${label}</span></div>`;
}

function render(body) {
  last = body;
  $('empty').hidden = true;
  $('results').hidden = false;
  $('img-base').src = body.images.original;
  document.querySelector('.lay[data-layer="background"]').hidden = !body.images.background;
  showLayer('protected');
  setSlider(50);
  $('slider').value = 50;
  $('dl-protected').href = body.images.protected_face || body.images.protected;
  $('dl-generative').href = body.images.generative;
  $('dl-metrics').href = URL.createObjectURL(
    new Blob([JSON.stringify(body.metrics ?? body, null, 2)], { type: 'application/json' }));

  const m = body.metrics;
  const a = m.alignment || {};
  const align = a.method === 'homography' ? `${a.residual_px} px alignment` : 'resize alignment';
  const engine = body.info?.endpoint
    ? `${body.info.endpoint}${body.info.cached ? ' · cached' : body.info.seconds ? ` · ${body.info.seconds}s` : ''}`
    : 'generated elsewhere';

  if (body.scene_mode) {
    const sims = m.arcface_restored || [];
    const worst = sims.length ? Math.min(...sims) : null;
    $('badge').textContent = sims.length ? `${sims.length} faces measured` : 'people restored';
    $('headline').textContent =
      `The whole scene took the edit; ${m.people} people were written back` +
      (m.graded ? ', graded into the new look' : ', bit-exact') +
      (worst !== null ? `. Identity after restoration: ${fmt(worst, 3)}–${fmt(Math.max(...sims), 3)} (1.0 = identical).` : '.');
    $('kpis').innerHTML =
      kpi(`${(100 * (1 - m.restored_fraction)).toFixed(1)}%`, 'of the picture is the edit') +
      kpi(`${m.people}`, 'people restored') +
      (worst !== null ? kpi(fmt(worst, 3), 'lowest identity score') : '') +
      kpi(m.graded ? 'graded' : 'bit-exact', 'restoration');
    $('people-wrap').hidden = !sims.length;
    $('people').innerHTML = sims.length
      ? `<thead><tr><th>Person</th><th>ArcFace, restored vs original</th></tr></thead>` +
        sims.map((s, i) => `<tr><td>Person ${i + 1}</td><td class="good">${fmt(s, 3)}</td></tr>`).join('')
      : '';
    $('faces-figure').hidden = true;
  } else {
    const s = m.summary || {};
    $('badge').textContent = s.faces ? `${s.faces} faces measured` : 'people restored';
    let line;
    if (!m.volunteer_found) {
      line = 'No new person was found in the generated picture, so nothing was taken from it.';
    } else if (s.faces) {
      const lost = s.faces_lost_by_generative ? `, and lost ${s.faces_lost_by_generative} of them entirely` : '';
      line = m.mode === 'faces'
        ? `The AI redrew the original faces to an average identity of ${fmt(s.mean_arcface_generative)}${lost}; with their real faces put back, ${fmt(s.mean_arcface_protected)}.`
        : `The AI moved the original faces to an average identity of ${fmt(s.mean_arcface_generative)}${lost}; protected, they stay at ${fmt(s.mean_arcface_protected)}.`;
      const vf = m.visitor_face;
      if (vf?.pasted && vf.arcface_after !== null)
        line += ` The visitor, with their own face pasted back: ${fmt(vf.arcface_after)} resemblance to their photo.`;
      else if (vf && vf.pasted === false && vf.reason)
        line += ` Real face not pasted — ${vf.reason}.`;
      else if (m.visitor?.arcface_protected != null)
        line += ` The visitor resembles their photo at ${fmt(m.visitor.arcface_protected)}.`;
    } else {
      line = `The original people changed by ${fmt(s.mean_pixel_mad_generative, 1)} levels in the AI's picture and ${fmt(s.mean_pixel_mad_protected, 1)} protected; no face was large enough to measure identity.`;
    }
    const bg = m.background?.generative ? m.background : null;
    $('kpis').innerHTML =
      kpi(`${(100 * m.changed_area_fraction).toFixed(1)}%`, 'of the picture came from the AI') +
      (s.faces ? kpi(fmt(s.mean_arcface_generative), 'identity, AI raw') +
                 kpi(fmt(s.mean_arcface_protected), 'identity, protected') : '') +
      (m.mode === 'faces' ? kpi(`${s.faces_pasted ?? 0}`, 'real faces put back')
                          : kpi(`${m.band_px}px`, 'blending band')) +
      (bg ? kpi(fmt(bg.generative.ssim, 3), 'background similarity, AI raw') +
            kpi(fmt(bg.protected.ssim, 3), `background similarity, ${m.background.restored ? 'restored' : 'kept'}`) +
            kpi(`${(100 * bg.generative.content_changed_fraction).toFixed(1)}%`, 'of the background redrawn by the AI')
          : '');
    if (bg) line += ` Background: the AI shifted its colours by ${fmt(bg.generative.delta_e, 1)} ΔE on average and redrew ` +
      `${(100 * bg.generative.content_changed_fraction).toFixed(1)}% of it` +
      (m.background.restored ? `; the original background is back (similarity ${fmt(bg.protected.ssim, 3)}).` : '; kept as the AI drew it.');
    $('headline').textContent = line;
    const rows = (m.original_people || []).map((p) =>
      `<tr><td>Person ${p.person}${p.face_covered ? ' (face behind visitor)' : ''}</td>
       <td>${p.face_px ?? '–'}</td>
       <td>${p.face_px ? (p.arcface_generative === null ? 'lost' : fmt(p.arcface_generative, 3)) : '–'}</td>
       <td class="good">${fmt(p.arcface_protected, 3)}</td>
       <td>${fmt(p.pixel_mad_generative, 1)}</td><td>${fmt(p.pixel_mad_protected, 1)}</td></tr>`).join('');
    $('people-wrap').hidden = !rows;
    $('people').innerHTML = rows
      ? `<thead><tr><th>Original person</th><th>Face px</th><th>Identity, AI raw</th><th>Identity, protected</th><th>Pixels moved, AI</th><th>protected</th></tr></thead>${rows}`
      : '';
    $('faces-figure').hidden = !body.images.faces;
    if (body.images.faces) $('img-faces').src = body.images.faces;
  }
  renderFaces(body.images.people_faces || []);
  $('details').textContent = `Engine: ${engine}. Alignment: ${align}` +
    (a.inliers ? ` (${a.inliers} matched points, scale ${a.scale})` : '') + '.';
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ------------------------------------------------------------------ face check
let faceList = [];
function renderFaces(list) {
  faceList = list;
  $('facecheck').hidden = !list.length;
  if (!list.length) return;
  $('facebar').innerHTML = list.map((p, i) =>
    `<button type="button" class="lay" data-face="${i}" aria-pressed="false">Person ${p.person}</button>`).join('');
  for (const b of $('facebar').querySelectorAll('button'))
    b.onclick = () => showFace(Number(b.dataset.face));
  showFace(0);
}
function showFace(i) {
  for (const b of $('facebar').querySelectorAll('button'))
    b.setAttribute('aria-pressed', String(Number(b.dataset.face) === i));
  const p = faceList[i];
  const sc = (v) => (v === null || v === undefined) ? '–' : v.toFixed(3);
  $('triptych').innerHTML =
    `<div class="ftile"><img src="${p.original}" alt="original face, person ${p.person}">
       <b>Original</b><span>as photographed</span></div>
     <div class="ftile">
       <div class="fcompare">
         <img src="${p.generative}" alt="AI draft face, person ${p.person}">
         <div class="top"><img src="${p.protected}" alt="protected face, person ${p.person}"></div>
         <div class="handle"><div class="knob">⇆</div></div>
         <span class="tag l">AI draft</span><span class="tag r">Result</span>
         <input type="range" min="0" max="100" value="50" aria-label="compare the AI draft and the result for person ${p.person}">
       </div>
       <b>AI draft ⇆ Result — drag to compare</b>
       <span>identity ${sc(p.arcface_generative)} → ${sc(p.arcface_protected)} (1.0 = same person)</span>
     </div>`;
  const fc = $('triptych').querySelector('.fcompare');
  const top = fc.querySelector('.top');
  const handle = fc.querySelector('.handle');
  const set = (pct) => {  // top = Result, kept on the right of the divider
    top.style.clipPath = `inset(0 0 0 ${pct}%)`;
    handle.style.left = `calc(${pct}% - 1px)`;
  };
  fc.querySelector('input').oninput = (e) => set(Number(e.target.value));
  set(50);
}

// ------------------------------------------------------------------ submit
async function go(e) {
  e.preventDefault();
  const m = mode();
  if (!files.scene) return status('Choose the photograph first.', true);
  if (m === 'visitor' && !files.visitor && !files.generated)
    return status('Choose the person to add (or a picture you already generated).', true);
  if (m === 'scene' && !$('prompt').value.trim() && !files.generated)
    return status('Describe the edit, e.g. “turn the scene into golden hour”.', true);

  const form = new FormData();
  form.append('scene', files.scene, 'scene.jpg');
  if (m === 'visitor' && files.visitor) form.append('visitor', files.visitor, 'visitor.jpg');
  if (files.generated) form.append('generated', files.generated, 'generated.png');
  form.append('prompt', $('prompt').value);
  form.append('model', $('model').value);
  form.append('mode', m);
  if (m === 'scene') form.append('grade', $('grade').checked ? '1' : '0');
  else {
    form.append('band', String(Number($('band').value) / 100));
    form.append('visitor_face', $('visitor-face').checked ? '1' : '0');
    form.append('keep', $('faces-only').checked ? 'faces' : 'people');
    form.append('background', $('keep-background').checked ? '1' : '0');
  }

  const btn = $('go');
  btn.disabled = true;
  btn.classList.add('busy');
  document.title = 'Working… · Protected Edits';
  const start = performance.now();
  const engine = $('model').selectedOptions[0].text;
  const tick = setInterval(() => {
    const s = Math.round((performance.now() - start) / 1000);
    status(files.generated ? `Finding the people and measuring… ${s}s`
                           : `${engine} is drawing, then protecting… ${s}s`);
  }, 500);
  try {
    const response = await fetch('/api/generate-protected', { method: 'POST', body: form });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    status(`Done in ${Math.round((performance.now() - start) / 1000)}s.`);
    render(body);
  } catch (error) {
    status(error.message, true);
  } finally {
    clearInterval(tick);
    btn.disabled = false;
    btn.classList.remove('busy');
    document.title = 'Protected Edits';
  }
}
$('form').addEventListener('submit', go);

// ------------------------------------------------------------------ boot
async function start() {
  applyMode();
  try {
    const s = await (await fetch('/api/status')).json();
    const notes = [];
    if (!s.protect) notes.push('Protection models are missing: run python -m server.weights --model protect.');
    if (!s.generative_api && !s.gemini_api)
      notes.push('No FAL_KEY, OPENAI_API_KEY or GEMINI_API_KEY on the server: only “a picture you already generated” works.');
    if (notes.length) status(notes.join(' '), true);
    $('engine-chip').hidden = false;
    $('engine-name').textContent = s.generative_api || s.gemini_api ? 'ready' : 'key missing';
  } catch { /* status chip stays hidden */ }
  await loadHandoff();
}
start();
