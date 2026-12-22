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
        discoveryUrl: String(cfg.discoveryUrl || '').trim(),
        discoveryFallbackUrl: String(cfg.discoveryFallbackUrl || '').trim(),
      };
    }
  } catch {
    // fallback to localhost default
  }
  return {
    defaultServerUrl: DEFAULT_SERVER,
    cloudServerUrl: '',
    discoveryUrl: '',
    discoveryFallbackUrl: '',
  };
}

async function discoverLiveServerUrl(force = false) {
  const cfg = await loadBundledConfig();
  if (!cfg.discoveryUrl && !cfg.discoveryFallbackUrl) return '';

  const cached = await chrome.storage.local.get({ discoveredServerUrl: '', discoveredAt: 0 });
  const ageMs = Date.now() - Number(cached.discoveredAt || 0);
  if (!force && cached.discoveredServerUrl && ageMs < 90000) {
    return normalizeServerUrl(cached.discoveredServerUrl);
  }

  let foundUrl = '';
  if (cfg.discoveryUrl) {
    try {
      const res = await fetch(cfg.discoveryUrl, {
        headers: { Accept: 'application/vnd.github.raw+json' },
        cache: 'no-store',
      });
      if (res.ok) {
        const data = await res.json();
        if (data?.serverUrl) foundUrl = normalizeServerUrl(data.serverUrl);
      }
    } catch {
      // fall through to raw fallback
    }
  }
  if (!foundUrl && cfg.discoveryFallbackUrl) {
    try {
      const sep = cfg.discoveryFallbackUrl.includes('?') ? '&' : '?';
      const res = await fetch(`${cfg.discoveryFallbackUrl}${sep}t=${Date.now()}`, { cache: 'no-store' });
      if (res.ok) {
        const data = await res.json();
        if (data?.serverUrl) foundUrl = normalizeServerUrl(data.serverUrl);
      }
    } catch {
      // ignore offline
    }
  }
  if (foundUrl) {
    await chrome.storage.local.set({
      discoveredServerUrl: foundUrl,
      discoveredAt: Date.now(),
    });
    return foundUrl;
  }
  return cached.discoveredServerUrl ? normalizeServerUrl(cached.discoveredServerUrl) : '';
}

async function isUrlReachable(url, timeoutMs = 1500) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const res = await fetch(`${url}/api/health`, { signal: ctrl.signal });
    return res.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function getStoredServerUrl(forceDiscover = false) {
  const cfg = await loadBundledConfig();
  const { serverUrl = '', userCustomServer = false, discoveredServerUrl = '' } = await chrome.storage.local.get({
    serverUrl: '',
    userCustomServer: false,
    discoveredServerUrl: '',
  });
  if (userCustomServer && serverUrl) {
    return normalizeServerUrl(serverUrl);
  }
  if (cfg.cloudServerUrl) {
    return cfg.cloudServerUrl;
  }
  if (!forceDiscover && serverUrl && serverUrl !== DEFAULT_SERVER) {
    return normalizeServerUrl(serverUrl);
  }
  if (!forceDiscover && discoveredServerUrl) {
    return normalizeServerUrl(discoveredServerUrl);
  }
  // Prefer localhost immediately if the user is on the host laptop itself
  if (await isUrlReachable(DEFAULT_SERVER, 650)) {
    return DEFAULT_SERVER;
  }
  const discovered = await discoverLiveServerUrl(forceDiscover);
  if (discovered) {
    await chrome.storage.local.set({ serverUrl: discovered, userCustomServer: false });
    return discovered;
  }
  return normalizeServerUrl(serverUrl || cfg.defaultServerUrl || DEFAULT_SERVER);
}

chrome.runtime.onInstalled.addListener(async () => {
  const cfg = await loadBundledConfig();
  const cur = await chrome.storage.local.get({ clipCount: 0, serverUrl: '', userCustomServer: false });
  let nextUrl = cur.userCustomServer && cur.serverUrl
    ? normalizeServerUrl(cur.serverUrl)
    : (cfg.cloudServerUrl || '');
  if (!nextUrl) {
    const discovered = await discoverLiveServerUrl(true);
    nextUrl = discovered || normalizeServerUrl(cur.serverUrl || cfg.defaultServerUrl);
  }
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
  let serverUrl = await getStoredServerUrl(false);
  const path = String(message.path || '');
  if (!path.startsWith('/api/')) {
    throw new Error('Đường dẫn API không hợp lệ');
  }
  const init = {
    method: message.method || 'GET',
    headers: {},
  };
  const { apiKey = '' } = await chrome.storage.local.get({ apiKey: '' });
  if (apiKey && String(apiKey).trim()) {
    init.headers['X-API-Key'] = String(apiKey).trim();
  }
  if (message.body !== undefined && init.method !== 'GET') {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(message.body);
  }

  let res;
  try {
    res = await fetch(`${serverUrl}${path}`, init);
  } catch (firstErr) {
    // Auto-heal: silently re-discover latest team server URL (or localhost) and retry once!
    const { userCustomServer = false } = await chrome.storage.local.get({ userCustomServer: false });
    if (userCustomServer) throw firstErr;
    const freshUrl = (await isUrlReachable(DEFAULT_SERVER, 600))
      ? DEFAULT_SERVER
      : await discoverLiveServerUrl(true);
    if (!freshUrl || freshUrl === serverUrl) throw firstErr;
    serverUrl = freshUrl;
    await chrome.storage.local.set({ serverUrl: freshUrl, userCustomServer: false });
    res = await fetch(`${serverUrl}${path}`, init);
  }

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
        const serverUrl = await getStoredServerUrl(Boolean(message.forceDiscover));
        sendResponse({ ok: true, serverUrl });
      } catch (err) {
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (message.type === 'DISCOVER_SERVER') {
    (async () => {
      try {
        let serverUrl = '';
        if (await isUrlReachable(DEFAULT_SERVER, 650)) {
          serverUrl = DEFAULT_SERVER;
        } else {
          serverUrl = await discoverLiveServerUrl(Boolean(message.force));
        }
        if (serverUrl) {
          await chrome.storage.local.set({ serverUrl, userCustomServer: false });
        }
        sendResponse({ ok: Boolean(serverUrl), serverUrl });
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
