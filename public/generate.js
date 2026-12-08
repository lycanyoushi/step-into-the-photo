// Protected Edits: send an edit to an image model, put back what should not have
// changed, and show the measurements. The studio hands over its photograph,
// visitor and prompt through sessionStorage (see sendToGenerator in studio.js).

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

// ------------------------------------------------------------------ settings
const mode = () => document.querySelector('input[name="mode"]:checked').value;
const keep = () => document.querySelector('input[name="keep"]:checked').value;
// data-mode shows a control for one kind of edit; data-keep for one of the two
// ways of treating the people already in the photo (only when adding people).
function applyMode() {
  const m = mode();
  const k = keep();
  for (const el of document.querySelectorAll('[data-mode],[data-keep]'))
    el.hidden = (el.dataset.mode && el.dataset.mode !== m) ||
                (el.dataset.keep && (m !== 'visitor' || el.dataset.keep !== k));
  $('prompt').placeholder = m === 'scene'
    ? 'For example: golden-hour light, or replace the sculpture with a fountain'
    : 'For example: standing at the right end of the group, in the same light';
  $('go-label').textContent = files.generated ? 'Process this picture' : 'Generate';
}
for (const r of document.querySelectorAll('input[name="mode"],input[name="keep"]')) r.onchange = applyMode;

// ------------------------------------------------------------------ files
const SLOT = {
  scene: ['drop-scene', 'scene-preview'],
  visitor: ['drop-visitor', 'visitor-preview'],
  generated: ['drop-generated', 'generated-preview'],
};
function setFile(key, file, name) {
  const drop = $(SLOT[key][0]);
  const title = drop.querySelector('.txt b');
  const sub = drop.querySelector('.txt span');
  title.dataset.empty ??= title.textContent;
  sub.dataset.empty ??= sub.textContent;
  files[key] = file;
  drop.classList.toggle('filled', Boolean(file));
  if (file) $(SLOT[key][1]).src = URL.createObjectURL(file);
  title.textContent = file ? (name || file.name || 'Picture chosen') : title.dataset.empty;
  sub.textContent = file ? 'Select or drop another to replace it.' : sub.dataset.empty;
  if (key === 'generated') {
    $('generated-note').hidden = !file;
    applyMode();
  }
}
for (const key of Object.keys(SLOT)) {
  const drop = $(SLOT[key][0]);
  const input = drop.querySelector('input');
  input.onchange = () => input.files[0] && setFile(key, input.files[0]);
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('drag'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('drag');
    if (e.dataTransfer.files[0]) setFile(key, e.dataTransfer.files[0]);
  });
}
$('clear-generated').onclick = () => {
  $('generated-file').value = '';
  setFile('generated', null);
};

async function loadHandoff() {
  if (new URLSearchParams(location.search).get('from') !== 'studio') return;
  const raw = sessionStorage.getItem('step-generate');
  if (!raw) return;
  const { scene, visitor, prompt } = JSON.parse(raw);
  const fromDataUrl = async (url) => (await fetch(url)).blob();
  if (scene) setFile('scene', await fromDataUrl(scene), 'Photo from the studio');
  if (visitor) setFile('visitor', await fromDataUrl(visitor), 'Visitor from the studio');
  if (prompt) $('prompt').value = prompt;
}

async function loadSample(key, button, url) {
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Could not load ${url}.`);
    setFile(key, await r.blob(), `Sample: ${button.textContent}`);
    status('');
  } catch (e) { status(e.message, true); }
}
for (const b of document.querySelectorAll('[data-sample-scene]'))
  b.onclick = () => loadSample('scene', b, b.dataset.sampleScene);
for (const b of document.querySelectorAll('[data-sample-visitor]'))
  b.onclick = () => loadSample('visitor', b, b.dataset.sampleVisitor);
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

// ------------------------------------------------------------------ split view
// One frame, two pictures, a divider. The left picture fills the frame and the
// right one is cut away left of the divider, so each stays on its own side.
// Drag or click anywhere to move the divider; the range input gives it arrow
// keys, Home and End.
function makeSplit(root) {
  const input = root.querySelector('input');
  const [tagLeft, tagRight] = [root.querySelector('.tag.l'), root.querySelector('.tag.r')];
  let at = 50;
  const set = (pct) => {
    at = Math.max(0, Math.min(100, pct));
    root.style.setProperty('--x', `${at}%`);
    input.value = Math.round(at);
    // A label disappears once the divider reaches it, so it never sits on the other picture.
    const x = root.clientWidth * at / 100;
    tagLeft.style.opacity = x < tagLeft.offsetLeft + tagLeft.offsetWidth + 8 ? 0 : 1;
    tagRight.style.opacity = x > tagRight.offsetLeft - 8 ? 0 : 1;
  };
  const follow = (e) => {
    const box = root.getBoundingClientRect();
    set(100 * (e.clientX - box.left) / box.width);
  };
  let dragging = false;
  root.addEventListener('pointerdown', (e) => {
    if (e.button) return;
    dragging = true;
    try { root.setPointerCapture(e.pointerId); } catch { /* the drag still works inside the frame */ }
    follow(e);
    input.focus({ preventScroll: true });
  });
  root.addEventListener('pointermove', (e) => { if (dragging) follow(e); });
  for (const end of ['pointerup', 'pointercancel']) root.addEventListener(end, () => { dragging = false; });
  input.addEventListener('input', () => set(Number(input.value)));
  new ResizeObserver(() => set(at)).observe(root);
  set(50);
  return set;
}
const setSplit = makeSplit($('compare'));

// ------------------------------------------------------------------ viewer
// Which picture is on each side, and whether they share one frame or sit side by side.
const FIRST_VIEW = { left: 'generative', right: 'result' };
const view = { ...FIRST_VIEW, layout: 'slider' };
try { if (localStorage.getItem('protected-edits-layout') === 'side') view.layout = 'side'; } catch { /* private mode */ }

function pictureName(key) {
  return {
    original: 'Original', generative: 'AI draft', result: 'Result', background: 'Background change',
    region: last?.scene_mode ? 'People put back' : 'AI areas',
  }[key];
}
function picture(key) {
  const im = last.images;
  return key === 'result' ? (im.protected_face || im.protected) : im[key];
}
function legend() {
  if (view.right === 'background')
    return 'Brighter means the AI changed the background more, after its overall colour shift is removed. People are striped and are not measured.';
  if (view.right !== 'region') return '';
  if (last.scene_mode) return 'Green outlines mark the people put back from your photo.';
  return 'Orange marks what was taken from the AI. The rest is your photo.' +
    (last.metrics.mode === 'faces' ? '' : ' The people from your photo are outlined in blue.');
}
function showView() {
  if (!last) return;
  $('pick-left').value = view.left;
  $('pick-right').value = view.right;
  for (const b of document.querySelectorAll('[data-layout]')) b.setAttribute('aria-pressed', String(b.dataset.layout === view.layout));
  const sides = [[view.left, 'a', '.tag.l'], [view.right, 'b', '.tag.r']];
  for (const [key, slot, tag] of sides) {
    const name = pictureName(key);
    for (const img of [$(`img-${slot}`), $(`pair-${slot}`)]) { img.src = picture(key); img.alt = name; }
    $('compare').querySelector(tag).textContent = name;
    $(`pair-${slot}-name`).textContent = name;
  }
  $('compare').querySelector('input').setAttribute('aria-label',
    `Divider between ${pictureName(view.left)} on the left and ${pictureName(view.right)} on the right`);
  $('compare').hidden = view.layout !== 'slider';
  $('pair').hidden = view.layout !== 'side';
  $('legend').textContent = legend();
}
$('img-a').onload = (e) => $('compare').style.setProperty('--ar', e.target.naturalWidth / e.target.naturalHeight);
$('pick-left').onchange = (e) => { view.left = e.target.value; showView(); };
$('pick-right').onchange = (e) => { view.right = e.target.value; showView(); };
for (const b of document.querySelectorAll('[data-layout]'))
  b.onclick = () => {
    view.layout = b.dataset.layout;
    try { localStorage.setItem('protected-edits-layout', view.layout); } catch { /* private mode */ }
    showView();
  };

// ------------------------------------------------------------------ render
const stat = (label, value) => `<div><dt>${label}</dt><dd>${value}</dd></div>`;
const change = (a, b, d = 2) => `${fmt(a, d)} <i>→</i> ${fmt(b, d)}`;
const percent = (v) => `${(100 * v).toFixed(1)}%`;
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function render(body) {
  last = body;
  $('empty').hidden = true;
  $('results').hidden = false;
  // The background picture only exists for some runs; a disabled option also covers browsers
  // that still list a hidden one.
  const background = $('pick-right').querySelector('[value="background"]');
  background.hidden = background.disabled = !body.images.background;
  $('pick-right').querySelector('[value="region"]').textContent = pictureName('region');
  Object.assign(view, FIRST_VIEW);
  showView();
  setSplit(50);
  $('dl-protected').href = picture('result');
  $('dl-generative').href = body.images.generative;
  $('dl-metrics').href = URL.createObjectURL(
    new Blob([JSON.stringify(body.metrics ?? body, null, 2)], { type: 'application/json' }));

  const m = body.metrics;
  if (body.scene_mode) renderScene(m);
  else renderPeople(m);
  renderFaces(body.images.people_faces || []);

  const a = m.alignment || {};
  const align = a.method === 'homography' ? `${a.residual_px} px` : 'by resizing';
  const engine = body.info?.endpoint
    ? `${body.info.endpoint}${body.info.cached ? ' (cached)' : body.info.seconds ? `, ${body.info.seconds} s` : ''}`
    : 'picture supplied';
  $('details').textContent = `Model: ${engine}. Alignment: ${align}` +
    (a.inliers ? ` (${a.inliers} matched points, scale ${a.scale})` : '') + '.';
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Restyle the scene: the edit is kept, the people are put back.
function renderScene(m) {
  const sims = m.arcface_restored || [];
  const worst = sims.length ? Math.min(...sims) : null;
  $('headline').textContent =
    `The edit was applied to the whole scene and ${count(m.people, 'person was', 'people were')} put back from your photo` +
    (m.graded ? ', matched to the new lighting.' : ', unchanged.') +
    (worst === null ? '' : ` Face match to the original is ${sims.length > 1 ? `${fmt(worst, 3)} to ${fmt(Math.max(...sims), 3)}` : fmt(worst, 3)}, where 1.00 is identical.`);
  $('kpis').innerHTML =
    stat('Taken from the edit', percent(1 - m.restored_fraction)) +
    stat('People put back', m.people) +
    (worst !== null ? stat('Lowest face match', fmt(worst, 3)) : '') +
    stat('Matched to the new lighting', m.graded ? 'Yes' : 'No');
  $('people-wrap').hidden = !sims.length;
  $('people').innerHTML = sims.length
    ? '<thead><tr><th>Person</th><th class="num">Face match to the original</th></tr></thead>' +
      sims.map((s, i) => `<tr><td>Person ${i + 1}</td><td class="num res">${fmt(s, 3)}</td></tr>`).join('')
    : '';
}

// Add people: either the AI picture with real faces put back, or the photo with
// only the added people taken from the AI.
function renderPeople(m) {
  const s = m.summary || {};
  const facesOnly = m.mode === 'faces';
  const people = m.original_people || [];
  const added = m.visitors || [];
  const pasted = added.filter((v) => v.pasted);
  const moved = s.people_moved || 0;
  const restored = people.filter((p) => p.pasted).length;
  const before = pasted.filter((v) => v.arcface_before !== null).map((v) => v.arcface_before);
  const after = pasted.filter((v) => v.arcface_after !== null).map((v) => v.arcface_after);
  const bg = m.background?.generative ? m.background : null;

  const parts = [];
  const matchLine = () => {
    const lost = s.faces_lost_by_generative ? ` (${s.faces_lost_by_generative} lost entirely)` : '';
    parts.push(`For the people from your photo, face match went from ${fmt(s.mean_arcface_generative)} in the AI draft${lost} to ${fmt(s.mean_arcface_protected)} in the result.`);
  };
  const addedLines = () => {
    if (!added.length) return;
    if (pasted.length)
      parts.push(`${count(added.length, 'person was', 'people were')} added and ` +
        (pasted.length === added.length ? (added.length === 1 ? 'got their real face' : 'all got their real face')
                                        : `${pasted.length} got their real face`) +
        (before.length && after.length ? ` (face match ${fmt(mean(before))} to ${fmt(mean(after))}).` : '.'));
    const left = added.filter((v) => !v.pasted);
    if (left.length)
      parts.push(`${count(left.length, 'added person keeps', 'added people keep')} the face the AI drew: ${left[0].reason || 'no reason recorded'}.`);
  };
  if (facesOnly) {
    parts.push(people.length
      ? `The result is the AI picture with the real faces from your photo put back (${restored} of ${people.length}).`
      : 'The result is the AI picture. No face was found in your photo, so there was none to put back.');
    if (s.faces) matchLine();
    addedLines();
  } else if (!m.volunteer_found && !moved) {
    parts.push('No added person was found in the AI picture, so nothing was taken from it.');
  } else {
    if (m.volunteer_found) parts.push('The result is your photo with the added people taken from the AI.');
    if (moved)
      parts.push(`The AI moved or resized ${count(moved, 'person', 'people')} from your photo, so its drawing of ` +
        `${moved === 1 ? 'that person' : 'them'} is kept and the real ${moved === 1 ? 'face is' : 'faces are'} put back ` +
        `(${s.moved_faces_restored} of ${moved}).`);
    if (s.faces) matchLine();
    else if (s.mean_pixel_mad_generative !== undefined)
      parts.push(`The people from your photo differ from it by ${fmt(s.mean_pixel_mad_generative, 1)} levels in the AI draft and ${fmt(s.mean_pixel_mad_protected, 1)} in the result. No face was large enough to measure.`);
    addedLines();
  }
  // The background is measured whenever the AI picture is the base (faces mode).
  if (bg) parts.push(`The AI shifted the background colours by ${fmt(bg.generative.delta_e, 1)} ΔE on average and redrew ` +
    `${percent(bg.generative.content_changed_fraction)} of it. ` +
    (bg.restored ? 'Your original background was put back.' : 'It is kept as the AI drew it.'));
  $('headline').textContent = parts.join(' ');

  $('kpis').innerHTML =
    stat('Taken from the AI', percent(m.changed_area_fraction)) +
    (s.faces ? stat('Face match, original people', change(s.mean_arcface_generative, s.mean_arcface_protected)) : '') +
    (before.length && after.length ? stat('Face match, added people', change(mean(before), mean(after))) : '') +
    (facesOnly ? stat('Original faces put back', `${restored} of ${people.length}`) : '') +
    (added.length ? stat('Added faces replaced', `${pasted.length} of ${added.length}`) : '') +
    (facesOnly ? '' : stat('Blended edge', `${m.band_px} px`)) +
    (bg ? stat('Background similarity', change(bg.generative.ssim, bg.protected.ssim, 3)) +
          stat('Background redrawn', percent(bg.generative.content_changed_fraction))
        : '');

  const how = (p) => facesOnly
    ? (p.pasted ? (p.region === 'head' ? 'Real head put back' : 'Real face put back')
                : p.arcface_generative === null ? 'Not found in the AI draft' : 'AI face kept')
    : p.moved ? (p.face_restored ? 'Moved by the AI, real face put back' : 'Moved by the AI, AI face kept')
    : p.face_covered ? 'Face behind an added person' : 'Unchanged';
  const showPixels = people.some((p) => p.pixel_mad_generative != null);
  const pixels = (p) => !showPixels ? ''
    : `<td class="num">${p.pixel_mad_generative == null ? '–' : `${fmt(p.pixel_mad_generative, 1)} → ${fmt(p.pixel_mad_protected, 1)}`}</td>`;
  const rows = people.map((p) =>
    `<tr><td>Person ${p.person}</td><td>${how(p)}</td>
     <td class="num">${p.face_px ? (p.arcface_generative === null ? 'lost' : fmt(p.arcface_generative, 3)) : '–'}</td>
     <td class="num res">${fmt(p.arcface_protected, 3)}</td>${pixels(p)}</tr>`).join('') +
    added.map((v) =>
    `<tr><td>Added person${added.length > 1 ? ` ${v.visitor}` : ''}</td><td>${v.pasted ? 'Real face put on' : 'AI face kept'}</td>
     <td class="num">${fmt(v.arcface_before, 3)}</td>
     <td class="num res">${fmt(v.pasted ? v.arcface_after : v.arcface_before, 3)}</td>${showPixels ? '<td class="num">–</td>' : ''}</tr>`).join('');
  $('people-wrap').hidden = !rows;
  $('people').innerHTML = rows
    ? `<thead><tr><th>Person</th><th>What was done</th><th class="num">Face match, AI draft</th><th class="num">Face match, result</th>` +
      (showPixels ? '<th class="num" title="Average difference from your photo on a 0 to 255 scale: in the AI draft, then in the result">Pixel difference</th>' : '') +
      `</tr></thead>${rows}`
    : '';
}

// ------------------------------------------------------------------ faces
// One entry per person, from the server: label, kind, status, note, three face
// crops (before / draft / result, each centred on that person's own face) and
// two scores (match to their real face in the AI draft and in the result).
const FACE_STATUS = {
  kept: ['Unchanged', () => 'These are the original pixels from your photo.'],
  covered: ['Partly hidden', () => 'An added person stands in front of this face. What you can still see is your original photo.'],
  moved: ['Moved by the AI, real face put back',
    () => 'The AI moved or resized this person, so the body is the AI’s drawing. The face was taken from your original photo.'],
  moved_ai_face: ['Moved by the AI, AI face kept',
    (p) => `The AI moved or resized this person, and their real face could not be put back: ${p.note || 'the pose did not match'}.`],
  restored_head: ['Real head put back',
    () => 'The body is the AI’s drawing. The whole head (face, hair and ears) was taken from your original photo.'],
  restored_face: ['Real face put back',
    () => 'The body, the hair and the outline of the head are the AI’s drawing. The face was taken from your original photo.'],
  pasted: ['Real face put on', () => 'The body is the AI’s drawing. The face was taken from the photo you gave.'],
  ai_face: ['AI face kept', (p) => `This face is the AI’s drawing: ${p.note || 'the real face could not be used'}.`],
  missing: ['Not in the picture', (p) => `${p.note || 'This person was not found in the result'}.`],
  graded: ['Original, matched to the lighting', () => 'Their own pixels from your photo, tinted to match the new scene.'],
};
let faceList = [];
function renderFaces(list) {
  faceList = list;
  $('facecheck').hidden = !list.length;
  if (!list.length) return;
  $('facebar').innerHTML = list.map((p, i) =>
    `<button type="button" class="facebtn" data-face="${i}" aria-pressed="false">
       ${p.before ? `<img src="${p.before}" alt="">` : ''}${p.label}</button>`).join('');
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
  const bar = (name, v, cls = '') => (v === null || v === undefined) ? '' :
    `<div class="fbar ${cls}"><span>${name}</span>
       <div class="track"><i style="width:${Math.max(0, Math.min(1, v)) * 100}%"></i></div><b>${v.toFixed(2)}</b></div>`;
  const split = p.draft && p.result
    ? `<div class="cmp face">
         <img class="a" src="${p.draft}" alt="${p.label} in the AI draft">
         <img class="b" src="${p.result}" alt="${p.label} in the result">
         <span class="tag l">AI draft</span><span class="tag r">Result</span>
         <input type="range" min="0" max="100" value="50" aria-label="Divider between the AI draft on the left and the result on the right, for ${p.label}">
         <div class="divider"><span class="grip"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 7-5 5 5 5M15 7l5 5-5 5"/></svg></span></div>
       </div>` : '';
  $('facecard').innerHTML =
    `<p class="fstatus ${ok ? '' : 'warn'}"><b>${title}.</b> ${text(p)}</p>
     <div class="frow">
       ${p.before ? `<div class="ftile"><img src="${p.before}" alt="${p.label} in ${source}"><span class="tag l">Reference</span></div>` : ''}
       ${split}
       <div class="fscores">
         <h3>Face match to the reference</h3>
         ${bar('AI draft', p.score_draft)}${bar('Result', p.score_result, 'res')}
         <p class="hint">ArcFace similarity to the face in ${source}. 1.00 is an identical face.</p>
       </div>
     </div>`;
  const root = $('facecard').querySelector('.cmp');
  if (root) makeSplit(root);
}

// ------------------------------------------------------------------ submit
async function go(e) {
  e.preventDefault();
  const m = mode();
  if (!files.scene) return status('Choose a photo first.', true);
  if (m === 'visitor' && !files.visitor && !files.generated)
    return status('Choose who to add, or a picture that is already edited.', true);
  if (m === 'scene' && !$('prompt').value.trim() && !files.generated)
    return status('Describe the edit, for example “golden-hour light”.', true);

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
    form.append('keep', keep());
    form.append('background', $('keep-background').checked ? '1' : '0');
  }

  const btn = $('go');
  btn.disabled = true;
  btn.classList.add('busy');
  document.title = 'Working… · Protected Edits';
  const start = performance.now();
  const seconds = () => Math.round((performance.now() - start) / 1000);
  const engine = $('model').selectedOptions[0].text;
  const tick = setInterval(() => status(files.generated
    ? `Finding the people and measuring… ${seconds()} s`
    : `Generating with ${engine}, then restoring… ${seconds()} s`), 500);
  try {
    const response = await fetch('/api/generate-protected', { method: 'POST', body: form });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    status(`Done in ${seconds()} s.`);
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

// An option's explanation opens while its info button is hovered or focused; Escape closes it.
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.activeElement?.closest('.info')) document.activeElement.blur();
});

// ------------------------------------------------------------------ boot
async function start() {
  applyMode();
  try {
    const s = await (await fetch('/api/status')).json();
    const notes = [];
    if (!s.protect) notes.push('The people and face models are missing. Run: python -m server.weights --model protect');
    if (!s.generative_api && !s.gemini_api) {
      notes.push('No FAL_KEY, OPENAI_API_KEY or GEMINI_API_KEY is set on the server, so only a picture that is already edited can be used.');
      $('key-note').hidden = false;
    }
    if (notes.length) status(notes.join(' '), true);
  } catch { /* the form still works; the server reports its own errors */ }
  await loadHandoff();
}
start();
