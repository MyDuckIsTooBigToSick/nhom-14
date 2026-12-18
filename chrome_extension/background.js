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

async function loadBundledConfig() {
  try {
    const res = await fetch(chrome.runtime.getURL('server_config.json'));
    if (res.ok) {
      const cfg = await res.json();
      return {
        defaultServerUrl: normalizeServerUrl(cfg.defaultServerUrl || DEFAULT_SERVER),
        cloudServerUrl: cfg.cloudServerUrl ? normalizeServerUrl(cfg.cloudServerUrl) : '',
      };
    }
  } catch {
    // fallback to localhost default
  }
  return { defaultServerUrl: DEFAULT_SERVER, cloudServerUrl: '' };
}

async function getStoredServerUrl() {
  const cfg = await loadBundledConfig();
  const { serverUrl = '', userCustomServer = false } = await chrome.storage.local.get({
    serverUrl: '',
    userCustomServer: false,
  });
  if (userCustomServer && serverUrl) {
    return normalizeServerUrl(serverUrl);
  }
  if (cfg.cloudServerUrl) {
    return cfg.cloudServerUrl;
  }
  return normalizeServerUrl(serverUrl || cfg.defaultServerUrl || DEFAULT_SERVER);
}

chrome.runtime.onInstalled.addListener(async () => {
  const cfg = await loadBundledConfig();
  const cur = await chrome.storage.local.get({ clipCount: 0, serverUrl: '', userCustomServer: false });
  const nextUrl = (cur.userCustomServer && cur.serverUrl)
    ? normalizeServerUrl(cur.serverUrl)
    : (cfg.cloudServerUrl || normalizeServerUrl(cur.serverUrl || cfg.defaultServerUrl));
  await chrome.storage.local.set({
    clipCount: cur.clipCount || 0,
    serverUrl: nextUrl,
    userCustomServer: Boolean(cur.userCustomServer),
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
        const userCustomServer = message.userCustomServer !== undefined ? Boolean(message.userCustomServer) : true;
        await chrome.storage.local.set({ serverUrl, userCustomServer });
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
