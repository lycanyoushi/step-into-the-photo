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
// The group-photo sample is local-only (never in the repo): show the row only if it is present.
fetch('samples/group.jpg', { method: 'HEAD' })
  .then((r) => { if (r.ok) $('scene-samples').hidden = false; })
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

// Each view is a pair: what sits left of the handle and what sits right of it.
// All three pictures share the original's frame, so any pair lines up.
function showLayer(name) {
  if (!last) return;
  for (const b of document.querySelectorAll('.lay'))
    b.setAttribute('aria-pressed', String(b.dataset.layer === name));
  const im = last.images;
  const result = im.protected_face || im.protected;
  const [left, leftLabel, right, rightLabel] = {
    protected: [im.original, 'Your photo', result, 'Result'],
    generative: [im.generative, 'AI draft', result, 'Result'],
    region: [im.original, 'Your photo', im.region, 'Changed areas'],
    background: [im.original, 'Your photo', im.background, 'Background change'],
  }[name];
  $('img-base').src = left;
  $('img-top').src = right;
  $('tag-left').textContent = leftLabel;
  $('tag-right').textContent = rightLabel;
  $('cap-left').textContent = leftLabel === 'Your photo' ? 'your original photo' : 'the AI draft';
  $('cap-layer').textContent = rightLabel.toLowerCase();
  $('slider').setAttribute('aria-label', `compare ${leftLabel.toLowerCase()} with ${rightLabel.toLowerCase()}`);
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
      ? `<thead><tr><th>Person</th><th>Match to their original face</th></tr></thead>` +
        sims.map((s, i) => `<tr><td>Person ${i + 1}</td><td class="good">${fmt(s, 3)}</td></tr>`).join('')
      : '';
  } else {
    const s = m.summary || {};
    const facesOnly = m.mode === 'faces';
    const people = m.original_people || [];
    const added = m.visitors || [];
    const pasted = added.filter((v) => v.pasted);
    const moved = s.people_moved || 0;
    const measured = (s.faces || 0) + added.filter((v) => v.arcface_before !== null).length;
    $('badge').textContent = measured ? `${measured} ${measured === 1 ? 'face' : 'faces'} measured` : 'people restored';
    const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
    const parts = [];
    const matchLine = () => {
      const lost = s.faces_lost_by_generative ? ` (${s.faces_lost_by_generative} lost entirely)` : '';
      parts.push(`People from your photo: match to their real face ${fmt(s.mean_arcface_generative)} in the AI draft${lost} → ${fmt(s.mean_arcface_protected)} in the result.`);
    };
    const addedLines = () => {
      if (!added.length) return;
      const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
      if (pasted.length) {
        const before = pasted.filter((v) => v.arcface_before !== null).map((v) => v.arcface_before);
        const after = pasted.filter((v) => v.arcface_after !== null).map((v) => v.arcface_after);
        parts.push(`${plural(added.length, 'person', 'people')} added; ${pasted.length === added.length ? (added.length === 1 ? 'their real face was' : 'all real faces were') : `${pasted.length} real ${pasted.length === 1 ? 'face was' : 'faces were'}`} pasted in` +
          (before.length && after.length ? ` (match ${fmt(mean(before))} → ${fmt(mean(after))}).` : '.'));
      }
      const kept = added.filter((v) => !v.pasted);
      if (kept.length)
        parts.push(`${plural(kept.length, 'added person keeps', 'added people keep')} the AI’s face: ${kept[0].reason || 'no reason recorded'}.`);
    };
    if (facesOnly) {
      // Faces only: the picture is the AI's, and every real face it can place goes back on.
      const back = people.filter((p) => p.pasted).length;
      parts.push(people.length
        ? `The result keeps the AI’s drawing and puts the real faces from your photo back on it (${back} of ${people.length} restored).`
        : 'The result keeps the AI’s drawing. No face was found in your photo, so there was none to put back.');
      if (s.faces) matchLine();
      addedLines();
    } else if (!m.volunteer_found && !moved) {
      parts.push('No new person was found in the AI’s picture, so nothing was taken from it.');
    } else {
      if (moved) {
        parts.push(`The AI moved or resized ${plural(moved, 'person', 'people')} who ${moved === 1 ? 'was' : 'were'} already in your photo, ` +
          `so the result keeps the AI’s arrangement and puts ${moved === 1 ? 'their' : 'each'} real face back ` +
          `(${s.moved_faces_restored} of ${moved} restored).`);
      }
      if (s.faces) {
        matchLine();
      } else if (s.mean_pixel_mad_generative !== undefined) {
        parts.push(`The original people changed by ${fmt(s.mean_pixel_mad_generative, 1)} levels in the AI draft and ${fmt(s.mean_pixel_mad_protected, 1)} in the result; no face was large enough to measure.`);
      }
      addedLines();
    }
    // The background is measured whenever the AI's whole picture is kept (faces only).
    const bg = m.background?.generative ? m.background : null;
    if (bg) parts.push(`Background: the AI shifted its colours by ${fmt(bg.generative.delta_e, 1)} ΔE on average and redrew ` +
      `${(100 * bg.generative.content_changed_fraction).toFixed(1)}% of it` +
      (bg.restored ? `; your original background is back (similarity ${fmt(bg.protected.ssim, 3)}).` : '; it is kept as the AI drew it.'));
    $('headline').textContent = parts.join(' ');
    $('kpis').innerHTML =
      kpi(`${(100 * m.changed_area_fraction).toFixed(1)}%`, 'of the picture came from the AI') +
      (s.faces ? kpi(fmt(s.mean_arcface_generative), 'face match, AI draft') +
                 kpi(fmt(s.mean_arcface_protected), 'face match, result') : '') +
      (added.length ? kpi(`${pasted.length}/${added.length}`, 'added people with their real face') : '') +
      (facesOnly ? kpi(`${people.filter((p) => p.pasted).length}/${people.length}`, 'original people with their real face back')
                 : kpi(`${m.band_px}px`, 'blending band')) +
      (bg ? kpi(fmt(bg.generative.ssim, 3), 'background similarity, AI draft') +
            kpi(fmt(bg.protected.ssim, 3), `background similarity, ${bg.restored ? 'restored' : 'kept'}`) +
            kpi(`${(100 * bg.generative.content_changed_fraction).toFixed(1)}%`, 'of the background redrawn by the AI')
          : '');
    const how = (p) => facesOnly
      ? (p.pasted ? (p.region === 'head' ? 'real head put back' : 'real face put back')
                  : p.arcface_generative === null ? 'not found in the AI draft' : 'AI face kept')
      : p.moved ? (p.face_restored ? 'moved by AI · real face put back' : 'moved by AI · AI face kept')
      : p.face_covered ? 'face behind a new person' : 'original pixels';
    const pixels = (p) => p.pixel_mad_generative == null ? '–'
      : `${fmt(p.pixel_mad_generative, 1)} → ${fmt(p.pixel_mad_protected, 1)}`;
    const rows = (m.original_people || []).map((p) =>
      `<tr><td>Person ${p.person}</td><td>${how(p)}</td>
       <td>${p.face_px ? (p.arcface_generative === null ? 'lost' : fmt(p.arcface_generative, 3)) : '–'}</td>
       <td class="good">${fmt(p.arcface_protected, 3)}</td>
       <td>${pixels(p)}</td></tr>`).join('') +
      added.map((v) =>
      `<tr><td>Added person${added.length > 1 ? ` ${v.visitor}` : ''}</td><td>${v.pasted ? 'real face pasted' : 'AI face kept'}</td>
       <td>${fmt(v.arcface_before, 3)}</td>
       <td class="good">${fmt(v.pasted ? v.arcface_after : v.arcface_before, 3)}</td><td>–</td></tr>`).join('');
    $('people-wrap').hidden = !rows;
    $('people').innerHTML = rows
      ? `<thead><tr><th>Person</th><th>What happened</th><th>Face match, AI draft</th><th>Face match, result</th><th title="Average pixel difference from your photo, on a 0–255 scale: in the AI draft, then in the result">Pixel change</th></tr></thead>${rows}`
      : '';
  }
  renderFaces(body.images.people_faces || []);
  $('details').textContent = `Engine: ${engine}. Alignment: ${align}` +
    (a.inliers ? ` (${a.inliers} matched points, scale ${a.scale})` : '') + '.';
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ------------------------------------------------------------------ face check
// One entry per person, from the server: label, kind, status, note, three face
// crops (before / draft / result — each centred on that person's own face) and
// two scores (match to their real face in the AI draft and in the result).
const FACE_STATUS = {
  kept: ['Untouched', () => 'These are the original pixels from your photo.'],
  covered: ['Partly hidden', () => 'A new person stands in front of this face. What you can still see is your original photo.'],
  moved: ['Moved by the AI · real face put back',
    () => 'The AI moved or resized this person, so the body is the AI’s drawing. The face was taken from your original photo.'],
  moved_ai_face: ['Moved by the AI · AI face kept',
    (p) => `The AI moved or resized this person, and their real face could not be put back: ${p.note || 'the pose did not match'}.`],
  restored_head: ['Real head put back',
    () => 'The body is the AI’s drawing. The whole head — face, hair and ears — was taken from your original photo.'],
  restored_face: ['Real face put back',
    () => 'The body, the hair and the outline of the head are the AI’s drawing. The face was taken from your original photo.'],
  pasted: ['Real face pasted', () => 'The body is the AI’s drawing. The face was taken from the photo you gave.'],
  ai_face: ['AI face kept', (p) => `This face is the AI’s drawing: ${p.note || 'the real face could not be used'}.`],
  missing: ['Not in the picture', (p) => `${p.note || 'This person was not found in the result'}.`],
  graded: ['Original, colour-matched', () => 'Their own pixels from your photo, tinted to match the new scene.'],
};
let faceList = [];
function renderFaces(list) {
  faceList = list;
  $('facecheck').hidden = !list.length;
  if (!list.length) return;
  $('facebar').innerHTML = list.map((p, i) =>
    `<button type="button" class="facebtn" data-face="${i}" aria-pressed="false">
       ${p.before ? `<img src="${p.before}" alt="">` : ''}
       <span><b>${p.label}</b><small>${FACE_STATUS[p.status][0]}</small></span></button>`).join('');
  for (const b of $('facebar').querySelectorAll('button'))
    b.onclick = () => showFace(Number(b.dataset.face));
  showFace(0);
}
function showFace(i) {
  for (const b of $('facebar').querySelectorAll('button'))
    b.setAttribute('aria-pressed', String(Number(b.dataset.face) === i));
  const p = faceList[i];
  const [title, text] = FACE_STATUS[p.status];
  const ok = ['kept', 'moved', 'pasted', 'graded', 'restored_head', 'restored_face'].includes(p.status);
  const source = p.kind === 'visitor' ? 'the photo you gave' : 'your original photo';
  const bar = (name, v) => (v === null || v === undefined) ? '' :
    `<div class="fbar"><span>${name}</span>
       <div class="track"><i style="width:${Math.max(0, Math.min(1, v)) * 100}%"></i></div><b>${v.toFixed(2)}</b></div>`;
  const compare = p.draft && p.result
    ? `<figure class="ftile">
         <div class="fcompare">
           <img src="${p.draft}" alt="${p.label}: the AI draft's face">
           <div class="top"><img src="${p.result}" alt="${p.label}: the face in the result"></div>
           <div class="handle"><div class="knob">⇆</div></div>
           <span class="tag l">AI draft</span><span class="tag r">Result</span>
           <input type="range" min="0" max="100" value="50" aria-label="compare the AI draft and the result for ${p.label}">
         </div>
         <figcaption><b>AI draft ⇆ Result</b><span>drag the handle to compare</span></figcaption>
       </figure>` : '';
  $('facecard').innerHTML =
    `<div class="fstatus ${ok ? 'ok' : 'warn'}"><b>${title}</b><span>${text(p)}</span></div>
     <div class="triptych">
       ${p.before ? `<figure class="ftile"><img src="${p.before}" alt="${p.label}: their real face">
         <figcaption><b>Real face</b><span>from ${source}</span></figcaption></figure>` : ''}
       ${compare}
       <div class="fscores">
         <b>Match to their real face</b>
         ${bar('AI draft', p.score_draft)}${bar('Result', p.score_result)}
         <span>Measured by a face-recognition model against ${source}. 1.00 is an identical face; higher is closer.</span>
       </div>
     </div>`;
  const fc = $('facecard').querySelector('.fcompare');
  if (!fc) return;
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
