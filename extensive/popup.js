const API = "http://127.0.0.1:8000/detect";

function render(url, data) {
  const levelEl = document.getElementById("level");
  const probEl = document.getElementById("prob");
  const urlEl = document.getElementById("url");
  const list = document.getElementById("evidences");

  urlEl.textContent = url || "";
  probEl.textContent = (data?.probability ?? 0).toFixed(3);

  const level = (data?.risk_level ?? "Low");
  levelEl.textContent = level;
  levelEl.className = `level ${level.toLowerCase()}`;

  list.innerHTML = "";
  (data?.evidences ?? []).forEach(ev => {
    const li = document.createElement("li");
    const snippet = ev.snippet ? ` — ${ev.snippet}` : "";
    li.textContent = `[${ev.type}] ${ev.message}${snippet}`;
    list.appendChild(li);
  });
}

function getActiveTab(cb) {
  chrome.tabs.query({ active: true, currentWindow: true }, tabs => {
    cb(tabs && tabs[0]);
  });
}

function getStored(tabId, cb) {
  chrome.storage.local.get(`risk:${tabId}`, store => {
    cb(store[`risk:${tabId}`] || null);
  });
}

function detect(url, cb) {
  fetch(API, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url })
  })
    .then(res => res.json())
    .then(data => cb(data))
    .catch(() => cb(null));
}

document.addEventListener("DOMContentLoaded", () => {
  getActiveTab(tab => {
    if (!tab) return;
    getStored(tab.id, cached => {
      if (cached) {
        render(cached.url, cached.result);
      } else {
        detect(tab.url, data => {
          render(tab.url, data || { probability: 0, risk_level: "Low", evidences: [] });
        });
      }
    });
  });
});