'use strict';

const DEFAULT_SERVER = 'http://127.0.0.1:8000';

function normalizeServerUrl(raw) {
  let s = String(raw || '').trim();
  if (!s) return DEFAULT_SERVER;
  if (!/^https?:\/\//i.test(s)) {
    const isLocalLike = /^(127\.|localhost|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(s);
    s = `${isLocalLike ? 'http' : 'https'}://${s}`;
  }
  return s.replace(/\/+$/, '');
}

async function getStoredServerUrl() {
  const { serverUrl = DEFAULT_SERVER } = await chrome.storage.local.get({ serverUrl: DEFAULT_SERVER });
  return normalizeServerUrl(serverUrl);
}

chrome.runtime.onInstalled.addListener(async () => {
  const cur = await chrome.storage.local.get({ clipCount: 0, serverUrl: DEFAULT_SERVER });
  await chrome.storage.local.set({
    clipCount: cur.clipCount || 0,
    serverUrl: normalizeServerUrl(cur.serverUrl || DEFAULT_SERVER),
  });
  await chrome.action.setBadgeBackgroundColor({ color: '#e25822' });
});

async function handleClipSent(nextCount) {
  const stored = await chrome.storage.local.get({ clipCount: 0 });
  const count = typeof nextCount === 'number' ? nextCount : (stored.clipCount || 0) + 1;
  await chrome.storage.local.set({ clipCount: count });
  await chrome.action.setBadgeBackgroundColor({ color: '#e25822' });
  await chrome.action.setBadgeText({ text: count > 0 ? String(count) : '' });
}

async function proxyApiRequest(message) {
  const serverUrl = await getStoredServerUrl();
  const path = String(message.path || '');
  if (!path.startsWith('/api/')) {
    throw new Error('Đường dẫn API không hợp lệ');
  }
  const init = {
    method: message.method || 'GET',
    headers: {},
  };
  if (message.body !== undefined && init.method !== 'GET') {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(message.body);
  }
  const res = await fetch(`${serverUrl}${path}`, init);
  const text = await res.text();
  let data = null;
  try {
    data = JSON.parse(text);
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    throw new Error(data?.detail || `Máy chủ báo lỗi (${res.status})`);
  }
  return data;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || !message.type) return false;

  if (message.type === 'CLIP_SENT') {
    (async () => {
      try {
        await handleClipSent(message.count);
        sendResponse({ ok: true });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (message.type === 'API_REQUEST') {
    (async () => {
      try {
        const data = await proxyApiRequest(message);
        sendResponse({ ok: true, data });
      } catch (err) {
        sendResponse({
          ok: false,
          error: err.message || 'Không kết nối được tới máy chủ NAM-PM đã cấu hình.',
        });
      }
    })();
    return true;
  }

  if (message.type === 'GET_SERVER_URL') {
    (async () => {
      try {
        const serverUrl = await getStoredServerUrl();
        sendResponse({ ok: true, serverUrl });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (message.type === 'SET_SERVER_URL') {
    (async () => {
      try {
        const serverUrl = normalizeServerUrl(message.serverUrl);
        await chrome.storage.local.set({ serverUrl });
        sendResponse({ ok: true, serverUrl });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (message.type === 'START_CROSS_SEARCH') {
    (async () => {
      try {
        const pending = {
          target: message.target || null,
          platform: message.platform || 'Shopee',
          keyword: message.keyword || '',
          createdAt: Date.now(),
        };
        await chrome.storage.local.set({ pendingAutoScan: pending });
        const tab = await chrome.tabs.create({ url: message.searchUrl });
        sendResponse({ ok: true, tabId: tab?.id || null });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (message.type === 'CONSUME_PENDING_SCAN') {
    (async () => {
      try {
        const { pendingAutoScan = null } = await chrome.storage.local.get({ pendingAutoScan: null });
        if (!pendingAutoScan) {
          sendResponse({ ok: true, pending: null });
          return;
        }
        const ageMs = Date.now() - Number(pendingAutoScan.createdAt || 0);
        if (ageMs > 90000) {
          await chrome.storage.local.remove('pendingAutoScan');
          sendResponse({ ok: true, pending: null });
          return;
        }
        await chrome.storage.local.remove('pendingAutoScan');
        sendResponse({ ok: true, pending: pendingAutoScan });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  return false;
});
