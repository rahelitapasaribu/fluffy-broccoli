"""
Aplikasi web lokal untuk pelabelan sentimen manual berbasis keyboard shortcut.
Membaca file CSV berkolom 'label_manual' di folder data/processed/ dan menyimpan
setiap perubahan secara langsung ke file asli.
"""

import os
import json
import socket
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs
import pandas as pd

DATA_DIR = os.path.join("data", "processed")
DEFAULT_FILES = [
    "test_1500.csv",
    "train_seed_1500.csv",
    "dev_pool_7000.csv",
]

HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Anotasi Sentimen Komentar YouTube</title>
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; display: flex; justify-content: center; }
  .container { width: 100%; max-width: 820px; }
  .topbar { display: flex; gap: 12px; align-items: center; justify-content: space-between; margin-bottom: 16px; flex-wrap: wrap; }
  select, button.nav-btn { background: #1e293b; color: #f8fafc; border: 1px solid #334155; padding: 8px 12px; border-radius: 8px; font-size: 14px; cursor: pointer; }
  select:focus, button:focus { outline: 2px solid #38bdf8; }
  .stats { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 14px 18px; margin-bottom: 16px; }
  .progress-bg { background: #334155; height: 10px; border-radius: 999px; overflow: hidden; margin: 10px 0; }
  .progress-fill { background: #38bdf8; height: 100%; width: 0%; transition: width 0.2s; }
  .counts { display: flex; gap: 16px; font-size: 13px; color: #94a3b8; flex-wrap: wrap; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 22px; margin-bottom: 16px; }
  .meta { font-size: 12px; color: #94a3b8; margin-bottom: 8px; display: flex; justify-content: space-between; }
  .video-title { background: #0f172a; border-left: 3px solid #38bdf8; padding: 10px 12px; border-radius: 6px; font-size: 13px; color: #cbd5e1; margin-bottom: 12px; }
  .parent-box { background: #0f172a; border-left: 3px solid #a855f7; padding: 10px 12px; border-radius: 6px; font-size: 13px; color: #d8b4fe; margin-bottom: 12px; }
  .comment-box { font-size: 19px; line-height: 1.55; color: #f8fafc; background: #0f172a; padding: 18px; border-radius: 10px; border: 1px solid #334155; white-space: pre-wrap; word-break: break-word; min-height: 110px; }
  .current-badge { display: inline-block; margin-top: 12px; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; background: #334155; }
  .actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px; }
  .btn-label { border: none; border-radius: 10px; padding: 16px 12px; font-size: 16px; font-weight: 700; cursor: pointer; color: #fff; transition: transform 0.06s, opacity 0.15s; }
  .btn-label:active { transform: scale(0.98); }
  .btn-neg { background: #dc2626; }
  .btn-net { background: #475569; }
  .btn-pos { background: #16a34a; }
  .nav-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 16px; }
  .guide { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 14px 18px; font-size: 13px; color: #cbd5e1; line-height: 1.5; }
  .guide b { color: #f8fafc; }
  kbd { background: #0f172a; border: 1px solid #475569; border-radius: 4px; padding: 1px 6px; font-size: 12px; }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div>
      <label for="fileSelect" style="font-size:13px;color:#94a3b8;margin-right:6px;">Dataset:</label>
      <select id="fileSelect"></select>
    </div>
    <div>
      <label style="font-size:13px;color:#cbd5e1;cursor:pointer;">
        <input type="checkbox" id="unlabeledOnly" checked> Hanya yang belum dilabeli
      </label>
    </div>
  </div>

  <div class="stats">
    <div style="display:flex;justify-content:space-between;font-size:14px;font-weight:600;">
      <span id="progressText">Memuat...</span>
      <span id="saveStatus" style="color:#4ade80;font-weight:400;">Siap</span>
    </div>
    <div class="progress-bg"><div class="progress-fill" id="progressBar"></div></div>
    <div class="counts" id="classCounts"></div>
  </div>

  <div class="card">
    <div class="meta">
      <span id="rowInfo">Baris -</span>
      <span id="commentId">ID: -</span>
    </div>
    <div class="video-title"><strong>Judul Video:</strong> <span id="videoTitle">-</span></div>
    <div class="parent-box" id="parentWrapper" style="display:none;"><strong>Membalas Komentar:</strong> <span id="parentText"></span></div>
    <div class="comment-box" id="commentText">-</div>
    <div><span class="current-badge" id="currentLabelBadge">Label saat ini: Belum dilabeli</span></div>
  </div>

  <div class="actions">
    <button class="btn-label btn-neg" onclick="submitLabel('Negatif')">[1] Negatif</button>
    <button class="btn-label btn-net" onclick="submitLabel('Netral')">[2] Netral</button>
    <button class="btn-label btn-pos" onclick="submitLabel('Positif')">[3] Positif</button>
  </div>

  <div class="nav-row">
    <button class="nav-btn" onclick="prevRow()">← Sebelumnya (<kbd>Z</kbd>)</button>
    <button class="nav-btn" onclick="clearLabel()">Hapus Label (<kbd>0</kbd>)</button>
    <button class="nav-btn" onclick="nextRow()">Lewati → (<kbd>S</kbd>)</button>
  </div>

  <div class="guide">
    <b>Panduan Singkat Konsistensi Label:</b><br>
    • <b>Negatif (1):</b> Kritik, marah, kecewa, ejekan, sarkasme mencela, keluhan.<br>
    • <b>Netral (2):</b> Pertanyaan murni (<i>"menit berapa?"</i>), informasi/fakta tanpa emosi, kutipan isi video. Jangan ikutkan aura negatif judul video jika komentarnya murni bertanya/informatif.<br>
    • <b>Positif (3):</b> Pujian, dukungan, doa baik, rasa syukur, apresiasi positif.
  </div>
</div>

<script>
let rows = [];
let currentIdx = 0;

async function init() {
  const res = await fetch('/api/files');
  const files = await res.json();
  const sel = document.getElementById('fileSelect');
  files.forEach(f => {
    const opt = document.createElement('option');
    opt.value = f; opt.textContent = f;
    sel.appendChild(opt);
  });
  sel.addEventListener('change', () => loadFile(sel.value));
  document.getElementById('unlabeledOnly').addEventListener('change', () => jumpToFirstRelevant(0));
  if (files.length > 0) await loadFile(files[0]);
}

async function loadFile(filename) {
  const res = await fetch('/api/data?file=' + encodeURIComponent(filename));
  rows = await res.json();
  updateStats();
  jumpToFirstRelevant(0);
}

function jumpToFirstRelevant(startIdx) {
  const onlyUnlabeled = document.getElementById('unlabeledOnly').checked;
  if (!onlyUnlabeled) {
    currentIdx = Math.min(Math.max(0, startIdx), Math.max(0, rows.length - 1));
    render();
    return;
  }
  for (let i = startIdx; i < rows.length; i++) {
    if (!rows[i].label_manual) { currentIdx = i; render(); return; }
  }
  for (let i = 0; i < startIdx; i++) {
    if (!rows[i].label_manual) { currentIdx = i; render(); return; }
  }
  currentIdx = 0;
  render();
}

function updateStats() {
  const total = rows.length;
  let neg = 0, net = 0, pos = 0;
  rows.forEach(r => {
    if (r.label_manual === 'Negatif') neg++;
    else if (r.label_manual === 'Netral') net++;
    else if (r.label_manual === 'Positif') pos++;
  });
  const done = neg + net + pos;
  const pct = total ? ((done / total) * 100).toFixed(1) : 0;
  document.getElementById('progressText').textContent = `Progres: ${done} / ${total} (${pct}%)`;
  document.getElementById('progressBar').style.width = pct + '%';
  document.getElementById('classCounts').innerHTML =
    `<span>Negatif: <b>${neg}</b></span>` +
    `<span>Netral: <b>${net}</b></span>` +
    `<span>Positif: <b>${pos}</b></span>` +
    `<span>Sisa: <b>${total - done}</b></span>`;
}

function render() {
  if (!rows.length) return;
  const r = rows[currentIdx];
  document.getElementById('rowInfo').textContent = `Baris ${currentIdx + 1} dari ${rows.length}`;
  document.getElementById('commentId').textContent = `ID: ${r.comment_id || '-'}`;
  document.getElementById('videoTitle').textContent = r.video_title || '(Tanpa judul)';
  const pWrap = document.getElementById('parentWrapper');
  if (r.parent_comment && r.parent_comment.trim() !== '') {
    pWrap.style.display = 'block';
    document.getElementById('parentText').textContent = r.parent_comment;
  } else {
    pWrap.style.display = 'none';
  }
  document.getElementById('commentText').textContent = r.comment_original || r.clean_text || '';
  const badge = document.getElementById('currentLabelBadge');
  badge.textContent = r.label_manual ? `Label saat ini: ${r.label_manual}` : 'Label saat ini: Belum dilabeli';
  badge.style.background = r.label_manual === 'Negatif' ? '#991b1b' :
                           r.label_manual === 'Netral' ? '#334155' :
                           r.label_manual === 'Positif' ? '#166534' : '#1e293b';
}

async function submitLabel(lbl) {
  if (!rows.length) return;
  const filename = document.getElementById('fileSelect').value;
  rows[currentIdx].label_manual = lbl;
  updateStats();
  render();
  document.getElementById('saveStatus').textContent = 'Menyimpan...';
  await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file: filename, index: currentIdx, label: lbl })
  });
  document.getElementById('saveStatus').textContent = 'Tersimpan';
  if (document.getElementById('unlabeledOnly').checked) {
    jumpToFirstRelevant(currentIdx + 1);
  } else if (currentIdx < rows.length - 1) {
    currentIdx++;
    render();
  }
}

function clearLabel() { submitLabel(''); }
function prevRow() { if (currentIdx > 0) { currentIdx--; render(); } }
function nextRow() { if (currentIdx < rows.length - 1) { currentIdx++; render(); } }

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.key === '1') submitLabel('Negatif');
  else if (e.key === '2') submitLabel('Netral');
  else if (e.key === '3') submitLabel('Positif');
  else if (e.key === '0') clearLabel();
  else if (e.key === 'z' || e.key === 'Z' || e.key === 'ArrowLeft') prevRow();
  else if (e.key === 's' || e.key === 'S' || e.key === 'ArrowRight') nextRow();
});

init();
</script>
</body>
</html>
"""

DATA_CACHE = {}

def get_available_files():
    existing = [f for f in DEFAULT_FILES if os.path.exists(os.path.join(DATA_DIR, f))]
    others = sorted([
        f for f in os.listdir(DATA_DIR)
        if f.endswith(".csv") and f not in existing
    ])
    return existing + others

def load_df(filename):
    safe_name = os.path.basename(filename)
    path = os.path.join(DATA_DIR, safe_name)
    if safe_name not in DATA_CACHE:
        df = pd.read_csv(path, dtype=str).fillna("")
        if "label_manual" not in df.columns:
            df["label_manual"] = ""
        DATA_CACHE[safe_name] = (path, df)
    return DATA_CACHE[safe_name]

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/files":
            self._send_json(get_available_files())
        elif parsed.path == "/api/data":
            qs = parse_qs(parsed.query)
            fname = qs.get("file", [""])[0]
            _, df = load_df(fname)
            cols = [c for c in ["comment_id", "video_title", "parent_comment", "comment_original", "clean_text", "label_manual"] if c in df.columns]
            self._send_json(df[cols].to_dict(orient="records"))
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/save":
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            path, df = load_df(data["file"])
            idx = int(data["index"])
            df.at[idx, "label_manual"] = str(data["label"])
            df.to_csv(path, index=False)
            self._send_json({"ok": True})
        else:
            self.send_error(404)

def find_free_port(start=8501):
    for port in range(start, start + 15):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start

if __name__ == "__main__":
    port = find_free_port()
    url = f"http://127.0.0.1:{port}"
    print(f"Aplikasi anotasi berjalan di: {url}")
    print("Tekan Ctrl+C di terminal untuk menghentikan server setelah selesai melabeli.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()