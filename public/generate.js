// Generate a composite with a cloud editor, then keep the original people.
// The studio hands over its photograph, visitor and prompt through
// sessionStorage (see sendToGenerator in studio.js).

const $ = (id) => document.getElementById(id);
const files = { scene: null, visitor: null, generated: null };

function show(img, blob) {
  img.src = URL.createObjectURL(blob);
}

async function fromDataUrl(url) {
  return (await fetch(url)).blob();
}

async function loadHandoff() {
  if (new URLSearchParams(location.search).get('from') !== 'studio') return;
  const raw = sessionStorage.getItem('step-generate');
  if (!raw) return;
  const { scene, visitor, prompt } = JSON.parse(raw);
  if (scene) show($('scene-preview'), (files.scene = await fromDataUrl(scene)));
  if (visitor) show($('visitor-preview'), (files.visitor = await fromDataUrl(visitor)));
  if (prompt) $('prompt').value = prompt;
}

function bindFile(id, key, preview) {
  $(id).onchange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    files[key] = file;
    if (preview) show($(preview), file);
  };
}

function status(text, error = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', error);
}

const fmt = (v, digits = 2) => (v === null || v === undefined ? '–' : typeof v === 'number' ? v.toFixed(digits) : v);

function render({ metrics, images, info }) {
  $('results').hidden = false;
  for (const name of ['generative', 'protected', 'original', 'region']) $(`img-${name}`).src = images[name];
  // With the visitor's own face pasted, that is the final picture.
  const own = images.protected_face;
  if (own) $('img-protected').src = own;
  $('cap-protected').innerHTML = own
    ? '<b>Protected</b>: the original people’s pixels restored, and the visitor’s own face'
    : '<b>Protected</b>: the original people’s pixels restored';
  $('dl-protected-face').hidden = !own;
  if (own) $('dl-protected-face').href = own;
  $('faces-figure').hidden = !images.faces;
  if (images.faces) $('img-faces').src = images.faces;
  $('dl-protected').href = images.protected;
  $('dl-generative').href = images.generative;
  $('dl-metrics').href = URL.createObjectURL(new Blob([JSON.stringify({ info, metrics }, null, 2)], { type: 'application/json' }));

  const rows = metrics.original_people
    .map(
      (p) => `<tr><td>Person ${p.person}${p.face_covered ? ' (face behind visitor)' : ''}</td>
      <td>${p.face_px ?? '–'}</td>
      <td>${p.face_px ? (p.arcface_generative === null ? 'lost' : fmt(p.arcface_generative, 3)) : '–'}</td>
      <td>${fmt(p.arcface_protected, 3)}</td>
      <td>${fmt(p.pixel_mad_generative, 1)}</td><td>${fmt(p.pixel_mad_protected, 1)}</td>
      <td>${p.covered_by_visitor ? Math.round(100 * p.covered_by_visitor) + '%' : '0%'}</td></tr>`
    )
    .join('');
  $('people').innerHTML = `<tr><th>Original person</th><th>Face (px)</th><th>ArcFace, generative</th><th>ArcFace, protected</th>
    <th>MAD, generative</th><th>MAD, protected</th><th>Covered by visitor</th></tr>${rows}`;

  const s = metrics.summary || {};
  const v = metrics.visitor || {};
  let line;
  if (!metrics.volunteer_found) {
    line = 'No new person was found in the generated picture, so nothing was taken from it.';
  } else if (s.faces) {
    const lost = s.faces_lost_by_generative ? `, and lost ${s.faces_lost_by_generative} of them entirely` : '';
    line = `The generative model moved the original faces to an average ArcFace similarity of ${fmt(s.mean_arcface_generative, 2)}${lost}; protected, they stay at ${fmt(s.mean_arcface_protected, 2)}.`;
    const vf = metrics.visitor_face;
    if (vf?.pasted && vf.arcface_after !== null)
      line += ` The model’s version of the visitor resembles their photo at ${fmt(vf.arcface_before, 2)}; with their own face pasted back, ${fmt(vf.arcface_after, 2)}.`;
    else if (v.arcface_protected !== undefined && v.arcface_protected !== null)
      line += ` The visitor still resembles their photo (${fmt(v.arcface_protected, 2)}).`;
  } else {
    line = `The original people changed by ${fmt(s.mean_pixel_mad_generative, 1)} levels on average in the generative picture, and by ${fmt(s.mean_pixel_mad_protected, 1)} protected. No face was large enough to measure identity.`;
  }
  $('headline').textContent = line;
  const a = metrics.alignment;
  $('details').textContent =
    `${info.endpoint ? `Model: ${info.endpoint}${info.cached ? ' (cached result)' : info.seconds ? `, ${info.seconds} s` : ''}. ` : 'Generated elsewhere. '}` +
    `Alignment: ${a.method}${a.inliers ? `, ${a.inliers} matched points, ${a.residual_px} px residual, scale ${a.scale}` : ''}. ` +
    `Taken from the model: ${(100 * metrics.changed_area_fraction).toFixed(1)}% of the picture (band ${metrics.band_px} px).`;
  $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function go() {
  if (!files.scene) return status('Choose the photograph first.', true);
  if (!files.visitor && !files.generated) return status('Choose the visitor’s photo.', true);
  const form = new FormData();
  form.append('scene', files.scene, 'scene.jpg');
  if (files.visitor) form.append('visitor', files.visitor, 'visitor.jpg');
  if (files.generated) form.append('generated', files.generated, 'generated.png');
  form.append('prompt', $('prompt').value);
  form.append('model', $('model').value);
  form.append('band', String(Number($('band').value) / 100));
  form.append('visitor_face', $('visitor-face').checked ? '1' : '0');
  $('go').disabled = true;
  const start = performance.now();
  const tick = setInterval(() => {
    const s = Math.round((performance.now() - start) / 1000);
    status(files.generated ? `Finding the people and measuring… ${s} s` : `Generating with ${$('model').selectedOptions[0].text}, then measuring… ${s} s`);
  }, 500);
  try {
    const response = await fetch('/api/generate-protected', { method: 'POST', body: form });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    status(`Done in ${Math.round((performance.now() - start) / 1000)} s.`);
    render(body);
  } catch (error) {
    status(error.message, true);
  } finally {
    clearInterval(tick);
    $('go').disabled = false;
  }
}

async function start() {
  bindFile('scene-file', 'scene', 'scene-preview');
  bindFile('visitor-file', 'visitor', 'visitor-preview');
  bindFile('generated-file', 'generated', null);
  $('band').oninput = () => ($('band-out').value = `${Number($('band').value).toFixed(1)}%`);
  $('go').onclick = go;
  try {
    const s = await (await fetch('/api/status')).json();
    const notes = [];
    if (!s.protect) notes.push('Protection models are missing: run python -m server.weights --model protect.');
    if (!s.generative_api) notes.push('Neither FAL_KEY nor OPENAI_API_KEY is set on the server, so only “a picture you already generated” works.');
    $('api-note').textContent = notes.join(' ');
  } catch {}
  await loadHandoff();
}

start();
