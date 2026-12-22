let selectedMode = 'auto';

const resultBox = document.getElementById('result');
const loadingEl = document.getElementById('loading');
const errorEl = document.getElementById('error-msg');
const imageInput = document.getElementById('image-input');
const dropArea = document.getElementById('drop-area');
const dropPlaceholder = document.getElementById('drop-placeholder');
const previewWrap = document.getElementById('upload-preview-wrap');
const previewImg = document.getElementById('upload-preview');
const filenameEl = document.getElementById('upload-filename');

document.querySelectorAll('.mode-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.mode-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    selectedMode = tab.dataset.mode;
  });
});

function showUploadPreview(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    filenameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    dropPlaceholder.classList.add('hidden');
    previewWrap.classList.remove('hidden');
  };
  reader.readAsDataURL(file);
}

document.getElementById('browse-btn').addEventListener('click', () => imageInput.click());
dropArea.addEventListener('click', () => imageInput.click());
dropArea.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') imageInput.click(); });
imageInput.addEventListener('change', () => showUploadPreview(imageInput.files[0]));

['dragenter', 'dragover'].forEach(ev => dropArea.addEventListener(ev, e => {
  e.preventDefault(); dropArea.classList.add('dragover');
}));
['dragleave', 'drop'].forEach(ev => dropArea.addEventListener(ev, e => {
  e.preventDefault(); dropArea.classList.remove('dragover');
}));
dropArea.addEventListener('drop', e => {
  const files = e.dataTransfer.files;
  if (files && files.length) {
    imageInput.files = files;
    showUploadPreview(files[0]);
  }
});

function showResult(data) {
  errorEl.textContent = '';
  resultBox.classList.remove('hidden');

  const warnBox = document.getElementById('warning-box');
  if (data.warnings && data.warnings.length) {
    warnBox.classList.remove('hidden');
    warnBox.innerHTML = '<strong>Note:</strong><ul>' +
      data.warnings.map(w => `<li>${w}</li>`).join('') + '</ul>';
  } else {
    warnBox.classList.add('hidden');
  }

  document.getElementById('disease-badge').textContent = data.disease_title;
  document.getElementById('prediction').textContent = data.prediction;
  document.getElementById('model-used').textContent = data.model_used;
  document.getElementById('confidence-val').textContent = `${(data.confidence * 100).toFixed(1)}%`;

  const sev = (data.info && data.info.severity) || 'Info';
  const sevEl = document.getElementById('severity-badge');
  sevEl.textContent = `Risk: ${sev}`;
  sevEl.className = 'sev sev-' + sev.toLowerCase().replace(/[^a-z]+/g, '-');

  document.getElementById('prob-bars').innerHTML = Object.entries(data.probabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([name, p], i) => `<div class="bar-row ${i === 0 ? 'top' : ''}">
      <span>${name}</span>
      <div class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></div>
      <span>${(p * 100).toFixed(1)}%</span>
    </div>`).join('');

  document.getElementById('info-summary').textContent = (data.info && data.info.summary) || '';
  document.getElementById('info-advice').textContent =
    data.info && data.info.advice ? `Advice: ${data.info.advice}` : '';

  document.getElementById('img-original').src = data.original;
  document.getElementById('img-enhanced').src = data.enhanced;
  document.getElementById('cap-enhanced').textContent = data.enhanced_label || 'OpenCV Enhanced';
  document.getElementById('img-gradcam').src = data.gradcam;
}

async function analyze(options) {
  errorEl.textContent = '';
  loadingEl.classList.remove('hidden');
  try {
    const res = await fetch('/api/classify', options);
    const data = await res.json();
    if (!res.ok) { errorEl.textContent = data.error || 'Error'; return; }
    showResult(data);
  } catch (err) {
    errorEl.textContent = 'Request failed: ' + err.message;
  } finally {
    loadingEl.classList.add('hidden');
  }
}

document.getElementById('upload-form').addEventListener('submit', e => {
  e.preventDefault();
  const file = imageInput.files[0];
  if (!file) { errorEl.textContent = 'Please select an image first.'; return; }
  const form = new FormData();
  form.append('image', file);
  form.append('disease', selectedMode);
  analyze({ method: 'POST', body: form });
});

document.querySelectorAll('.sample').forEach(btn => btn.addEventListener('click', () => {
  analyze({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ disease: btn.dataset.disease, real_sample: btn.dataset.key }),
  });
}));
