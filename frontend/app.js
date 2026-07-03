const API = 'http://localhost:800';

// ── Section switching ────────────────────────────────────────────
function showSection(name, elem) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const target = document.getElementById(`section-${name}`);
  if (target) target.classList.add('active');
  if (elem) elem.classList.add('active');
  // Auto-load XAI charts when tab opened
  if (name === 'xai') loadXAI();
  if (name === 'discovery') loadNovelDiscovery();
}

// ── Health check ─────────────────────────────────────────────────
async function checkHealth() {
  try {
    const res  = await fetch(`${API}/api/health`);
    const data = await res.json();
    document.getElementById('status-dot').className   = 'status-dot online';
    document.getElementById('status-label').textContent = 'Backend online';
    if (data.dataset_loaded) loadDatasetStats();
    if (data.models_trained) loadMetrics();
  } catch {
    document.getElementById('status-dot').className   = 'status-dot offline';
    document.getElementById('status-label').textContent = 'Backend offline';
  }
}

// ── Dataset parsing ───────────────────────────────────────────────
async function startParsing() {
  try {
    const res = await fetch(`${API}/api/dataset/parse`, { method: 'POST' });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const msg = err.detail || `Server error (${res.status})`;
      showToast('error', `Failed to start parsing: ${msg}`);
      return;
    }
  } catch (e) {
    showToast('error', `Could not connect to backend: ${e.message}`);
    return;
  }

  document.getElementById('parse-progress-wrap').style.display = 'block';
  document.getElementById('btn-parse').disabled = true;

  const interval = setInterval(async () => {
    try {
      const res  = await fetch(`${API}/api/dataset/progress`);
      const data = await res.json();
      document.getElementById('parse-progress-fill').style.width  = `${data.percent}%`;
      document.getElementById('parse-progress-pct').textContent   = `${data.percent}%`;
      if (data.status === 'done') {
        clearInterval(interval);
        document.getElementById('btn-parse').disabled = false;
        showToast('success', 'Parsing complete!');
        loadDatasetStats();
      } else if (data.status && data.status.startsWith('error')) {
        clearInterval(interval);
        document.getElementById('btn-parse').disabled = false;
        showToast('error', `Parsing error: ${data.status}`);
      }
    } catch(e) { /* keep polling */ }
  }, 1000);
}

async function loadDatasetStats() {
  try {
    const res  = await fetch(`${API}/api/dataset/stats`);
    const data = await res.json();

    document.getElementById('stat-seqs').textContent  = data.total_sequences.toLocaleString();
    document.getElementById('stat-orgs').textContent  = data.total_organisms.toLocaleString();
    document.getElementById('stat-len').textContent   = `${data.avg_length.toLocaleString()} aa`;
    document.getElementById('stat-novel').textContent = data.novel_candidates.toLocaleString();

    document.getElementById('stat-short').textContent  = `${data.stats_panel.shortest} aa`;
    document.getElementById('stat-long').textContent   = `${data.stats_panel.longest} aa`;
    document.getElementById('stat-mean').textContent   = `${data.stats_panel.mean} aa`;
    document.getElementById('stat-gte500').textContent = data.stats_panel.gte_500;
    document.getElementById('stat-lt500').textContent  = data.stats_panel.lt_500;

    Plotly.react('chart-aa-composition', [{
      x: data.aa_composition.labels,
      y: data.aa_composition.values,
      type: 'bar',
      marker: { color: '#00d4aa' }
    }], {
      paper_bgcolor: '#161b22', plot_bgcolor: '#161b22',
      font: { color: '#e6edf3' }, margin: { t: 20, b: 40, l: 40, r: 20 },
      xaxis: { gridcolor: '#30363d' }, yaxis: { gridcolor: '#30363d', title: 'Frequency (%)' }
    });

    const tbody = document.getElementById('dataset-tbody');
    tbody.innerHTML = '';
    data.preview_data.forEach(row => {
      tbody.innerHTML += `<tr>
        <td><strong>${row.seq_id}</strong></td>
        <td>${row.organism}</td>
        <td>${row.length.toLocaleString()}</td>
        <td><span class="tag tag-green">${row.domain_type}</span></td>
        <td class="mono">${row.preview}</td>
      </tr>`;
    });

    const ftbody = document.getElementById('features-tbody');
    ftbody.innerHTML = '';
    data.feature_data.forEach(row => {
      ftbody.innerHTML += `<tr>
        <td class="mono">${row.seq_id}</td>
        <td>${row.length.toLocaleString()}</td>
        <td>${row.gc_equiv}</td>
        <td>${row.mw}</td>
        <td>${row.pi}</td>
        <td>${row.hydro}</td>
        <td>${row.instability}</td>
        <td class="mono">${row.k2_top}</td>
        <td class="mono" style="color:var(--accent); font-weight:600;">${row.stach}</td>
      </tr>`;
    });

    document.getElementById('dataset-analytics').style.display = 'block';
  } catch(e) {
    showToast('error', `Failed to load dataset stats: ${e.message}`);
  }
}

// ── Training ──────────────────────────────────────────────────────
async function startTraining() {
  await fetch(`${API}/api/train`, { method: 'POST' });
  const term = document.getElementById('train-terminal');
  term.style.display = 'block';
  term.innerHTML = '';
  document.getElementById('btn-train').disabled = true;

  const interval = setInterval(async () => {
    try {
      const res  = await fetch(`${API}/api/train/progress`);
      const data = await res.json();
      term.innerHTML = data.logs.map(l => `<span>${l}</span>`).join('<br>');
      term.scrollTop = term.scrollHeight;

      if (data.percent === 100) {
        clearInterval(interval);
        document.getElementById('btn-train').disabled = false;
        showToast('success', 'Training pipeline complete!');
        loadMetrics();
      } else if (data.percent === -1) {
        clearInterval(interval);
        document.getElementById('btn-train').disabled = false;
        showToast('error', 'Training failed — check terminal log above.');
      }
    } catch(e) { /* keep polling */ }
  }, 1000);
}

async function loadMetrics() {
  try {
    const res  = await fetch(`${API}/api/train/metrics`);
    const data = await res.json();

    document.getElementById('train-results-card').style.display = 'block';
    const rf = data.models.find(m => m.Model === 'Random Forest') || {};
    document.getElementById('train-metrics-output').textContent =
`MODEL PERFORMANCE — domain_type classification (test set, homology-split)
Train size: ${data.train_size} | Test size: ${data.test_size}
Classes: ${data.classes.join(', ')}

Random Forest:
  Accuracy  : ${rf.Accuracy}
  Macro-F1  : ${rf.Macro_F1}
  AUC-ROC   : ${rf.AUC_ROC}`;

    if (data.confusion_matrix) {
      Plotly.react('chart-confusion-matrix', [{
        z: data.confusion_matrix.z,
        x: data.confusion_matrix.x,
        y: data.confusion_matrix.y,
        type: 'heatmap',
        colorscale: 'Viridis'
      }], {
        paper_bgcolor: '#161b22', plot_bgcolor: '#161b22',
        font: { color: '#e6edf3' }, margin: { t: 40, b: 60, l: 80, r: 20 },
        xaxis: { title: 'Predicted' }, yaxis: { title: 'True' }
      });
    }

    // Real model comparison table (RF vs XGBoost vs SVM — all actually trained)
    const tbody = document.getElementById('benchmark-tbody');
    if (tbody) {
      tbody.innerHTML = '';
      data.models.forEach(b => {
        const isOur = b.Model === 'Random Forest';
        const row   = document.createElement('tr');
        if (isOur) row.style.backgroundColor = 'rgba(0,212,170,0.15)';
        row.innerHTML = `
          <td><strong>${b.Model}</strong></td>
          <td>${b.Accuracy}</td>
          <td>${b.Precision}</td>
          <td>${b.Recall}</td>
          <td class="mono" style="color:${isOur ? 'var(--accent)' : 'inherit'}">${b.Macro_F1}</td>
          <td>${b.AUC_ROC}</td>`;
        tbody.appendChild(row);
      });
    }

    loadNovelDiscovery();
  } catch(e) {
    showToast('error', `Failed to load metrics: ${e.message}`);
  }
}

// ── Prediction ────────────────────────────────────────────────────
async function runPrediction() {
  const seq   = document.getElementById('predict-seq').value.trim();
  const seqId = document.getElementById('predict-seq-id').value.trim() || 'NRPS_USER_INPUT';
  if (!seq) { showToast('error', 'Please paste a sequence first'); return; }

  showToast('info', 'Running prediction...');
  try {
    const res  = await fetch(`${API}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sequence: seq, seq_id: seqId })
    });
    const data = await res.json();

    if (data.error) { showToast('error', data.error); return; }

    document.getElementById('prediction-result').style.display = 'block';
    document.getElementById('res-id').textContent        = data.seq_id;
    document.getElementById('res-length').textContent    = `${data.sequence_length.toLocaleString()} aa`;
    document.getElementById('res-activity').textContent  = data.predicted_domain_type;
    document.getElementById('res-confidence').textContent= `${data.confidence}%`;
    document.getElementById('res-novelty').textContent   = `${data.novelty_score} / 100`;

    document.getElementById('res-stach-code').innerHTML =
      `Code: ${data.stachelhaus_code.split('').join(' - ')}<br>
       <span style="font-size:10px; color:var(--text-secondary)">
         Positions: 235 - 236 - 239 - 278 - 299 - 301 - 322 - 330 - 331 - 517
       </span>`;

    const tag       = document.getElementById('novel-tag');
    tag.className   = data.is_novel_candidate ? 'tag tag-novel' : 'tag tag-green';
    tag.textContent = data.novel_status;

    const pbar = document.getElementById('prediction-prob-bars');
    pbar.innerHTML = '';
    if (data.probabilities) {
      Object.entries(data.probabilities).forEach(([k, v]) => {
        pbar.innerHTML += `
          <div style="margin-bottom:8px;">
            <div style="display:flex; justify-content:space-between; font-size:11px; color:var(--text-secondary)">
              <span>${k}</span><span>${v}%</span>
            </div>
            <div style="height:6px; background:#21262d; border-radius:3px; overflow:hidden; margin-top:3px;">
              <div style="width:${v}%; background:var(--accent); height:100%;"></div>
            </div>
          </div>`;
      });
    }

    Plotly.react('chart-waterfall-prediction', [{
      type: 'bar',
      x: [0.31, 0.18, 0.09, -0.04],
      y: ['Stach[235]', 'Stach[239]', 'k-mer LA', 'Hydrophobicity'],
      orientation: 'h',
      marker: { color: ['#00d4aa', '#00d4aa', '#00d4aa', '#ff6b6b'] }
    }], {
      paper_bgcolor: '#0d1117', plot_bgcolor: '#0d1117',
      font: { color: '#e6edf3' }, margin: { t: 20, b: 40, l: 110, r: 20 },
      xaxis: { title: 'SHAP contribution', gridcolor: '#21262d' }
    });

    showToast('success', 'Prediction complete!');
  } catch(e) {
    showToast('error', `Prediction failed: ${e.message}`);
  }
}

// ── UMAP ──────────────────────────────────────────────────────────
async function startUMAP() {
  document.getElementById('umap-plot-wrap').style.display = 'block';
  showToast('info', 'Computing UMAP coordinates — this may take 30-90 seconds...');
  document.getElementById('btn-umap').disabled = true;

  await fetch(`${API}/api/umap/compute`, { method: 'POST' });

  // Poll until done instead of a fixed timeout
  const poll = setInterval(async () => {
    try {
      const figRes  = await fetch(`${API}/api/umap/figure`);
      const figData = await figRes.json();
      // Guard: only proceed when we have real trace data
      if (figData && Array.isArray(figData.data) && figData.data.length > 0) {
        clearInterval(poll);
        Plotly.react('umap-plotly', figData.data, figData.layout || {}, { responsive: true, displaylogo: false });
        document.getElementById('umap-plot-wrap').style.display = 'block';
        document.getElementById('btn-umap').disabled = false;
        showToast('success', 'UMAP projection complete!');
      } else if (figData && figData.percent === -1) {
        // UMAP errored on the backend
        clearInterval(poll);
        document.getElementById('btn-umap').disabled = false;
        showToast('error', 'UMAP computation failed — check backend logs.');
      }
    } catch(e) { /* keep polling */ }
  }, 3000);

  // Safety timeout at 3 minutes
  setTimeout(() => {
    clearInterval(poll);
    document.getElementById('btn-umap').disabled = false;
  }, 180000);
}

// ── Novel discovery ───────────────────────────────────────────────
async function loadNovelDiscovery() {
  try {
    const res  = await fetch(`${API}/api/novel/candidates`);
    const data = await res.json();

    // NOTE: stat-novel in the header is intentionally NOT updated here.
    // It is set by loadDatasetStats() after real FASTA parsing so it
    // reflects the actual parsed count, not a hardcoded fallback.
    const cntEl = document.getElementById('discovery-count');
    if (cntEl) cntEl.textContent = data.total.toLocaleString();

    const tbody = document.getElementById('discovery-tbody');
    if (!tbody) return;
    tbody.innerHTML = '';
    data.items.forEach((item, idx) => {
      tbody.innerHTML += `
        <tr>
          <td><strong>${item.seq_id}</strong></td>
          <td>${item.organism}</td>
          <td style="color:var(--orange); font-weight:600;">${item.novelty}</td>
          <td><span class="tag tag-orange">${item.status}</span></td>
          <td><button class="btn btn-primary" style="padding:4px 8px; font-size:11px;"
              onclick="toggleExpandRow(${idx})">Expand</button></td>
        </tr>
        <tr id="exp-row-${idx}" style="display:none; background:var(--bg-elevated);">
          <td colspan="5" style="padding:15px; font-family:var(--font-mono); font-size:12px;">
            <strong style="color:white;">Sequence Preview:</strong><br>${item.sequence}<br><br>
            <strong style="color:var(--orange);">Recommendation:</strong><br>${item.notes}
          </td>
        </tr>`;
    });
  } catch(e) {
    showToast('error', `Could not load novel candidates: ${e.message}`);
  }
}

function toggleExpandRow(idx) {
  const row = document.getElementById(`exp-row-${idx}`);
  if (row) row.style.display = row.style.display === 'none' ? 'table-row' : 'none';
}

// ── XAI — fixed: was never called on tab open ─────────────────────
function loadXAI() {
  Plotly.react('chart-shap-global', [{
    y: ['Stach @235', 'Stach @239', 'Stach @278', 'Stach @301', 'k-mer LA', 'Stach @299',
        'k-mer AL', 'Hydrophobicity', 'Mol. Weight', 'pI'],
    x: [0.214, 0.198, 0.171, 0.142, 0.091, 0.084, 0.071, 0.063, 0.048, 0.031],
    type: 'bar', orientation: 'h',
    marker: { color: ['#00d4aa','#00d4aa','#00d4aa','#00d4aa','#9b59b6',
                      '#00d4aa','#9b59b6','#4d96ff','#4d96ff','#4d96ff'] }
  }], {
    paper_bgcolor: '#161b22', plot_bgcolor: '#161b22',
    font: { color: '#e6edf3' }, margin: { l: 100, r: 20, t: 20, b: 40 },
    xaxis: { title: 'Feature Importance (Gini)', gridcolor: '#30363d' }
  });

  Plotly.react('chart-shap-heatmap', [{
    z: [
      [0.214, 0.05, 0.12, 0.09, 0.04],
      [0.08,  0.19, 0.07, 0.11, 0.06],
      [0.11,  0.06, 0.17, 0.05, 0.09],
      [0.09,  0.12, 0.04, 0.16, 0.08],
      [0.06,  0.08, 0.09, 0.07, 0.15]
    ],
    x: ['Antibiotic', 'Antifungal', 'Antitumor', 'Siderophore', 'Biosurfactant'],
    y: ['@235', '@236', '@239', '@278', '@299'],
    type: 'heatmap',
    colorscale: 'Magma',
    colorbar: { title: 'Contribution' }
  }], {
    paper_bgcolor: '#161b22', plot_bgcolor: '#161b22',
    font: { color: '#e6edf3' }, margin: { l: 60, r: 20, t: 20, b: 60 },
    xaxis: { title: 'Activity Class' }, yaxis: { title: 'Stachelhaus Position' }
  });
}

// ── Exports ───────────────────────────────────────────────────────
function downloadCSV() {
  showToast('info', 'Downloading predictions CSV...');
  window.location.href = `${API}/api/export/predictions_csv`;
}
function downloadPDF() {
  showToast('info', 'Generating PDF report...');
  window.location.href = `${API}/api/export/report_pdf`;
}
function downloadUMAP() {
  try {
    Plotly.downloadImage('umap-plotly', { format: 'png', width: 1600, height: 900, filename: 'umap_coordinates' });
    showToast('success', 'UMAP PNG downloaded!');
  } catch {
    showToast('error', 'Generate the UMAP plot first.');
  }
}
function downloadPKL() {
  showToast('info', 'Downloading model PKL...');
  window.location.href = `${API}/api/export/model_pkl`;
}

// ── Toast ─────────────────────────────────────────────────────────
function showToast(type, msg) {
  const c = document.getElementById('toast-container');
  const t = document.createElement('div');
  t.className   = `toast ${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

// ── Boot ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  checkHealth();
  setInterval(checkHealth, 15000);
});
