const API = "http://127.0.0.1:8000/detect";

function badge(level, tabId) {
  let text = "L", color = "#2e7d32";
  if (level === "Medium") { text = "M"; color = "#f57c00"; }
  if (level === "High") { text = "H"; color = "#d32f2f"; }
  try {
    chrome.action.setBadgeText({ text, tabId });
    chrome.action.setBadgeBackgroundColor({ color, tabId });
  } catch (e) {
    chrome.action.setBadgeText({ text });
    chrome.action.setBadgeBackgroundColor({ color });
  }
}

function storeResult(tabId, url, data) {
  const key = `risk:${tabId}`;
  chrome.storage.local.set({ [key]: { url, result: data, ts: Date.now() } });
}

async function detect(url, tabId) {
  try {
    const res = await fetch(API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url })
    });
    const data = await res.json();
    badge(data.risk_level, tabId);
    storeResult(tabId, url, data);
  } catch (e) {
    badge("!", tabId);
  }
}

chrome.webNavigation.onCommitted.addListener(details => {
  if (details.frameId !== 0) return;
  detect(details.url, details.tabId);
});

chrome.tabs.onRemoved.addListener(tabId => {
  chrome.storage.local.remove(`risk:${tabId}`);
});