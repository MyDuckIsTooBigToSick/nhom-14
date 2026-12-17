'use strict';

chrome.runtime.onInstalled.addListener(async () => {
  await chrome.storage.local.set({ clipCount: 0, serverUrl: 'http://127.0.0.1:8000' });
  await chrome.action.setBadgeBackgroundColor({ color: '#e25822' });
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === 'CLIP_SENT') {
    (async () => {
      await handleClipSent(message.count);
      sendResponse({ ok: true });
    })();
    return true;
  }
  return false;
});

async function handleClipSent(nextCount) {
  const stored = await chrome.storage.local.get({ clipCount: 0 });
  const count = typeof nextCount === 'number' ? nextCount : (stored.clipCount || 0) + 1;
  await chrome.storage.local.set({ clipCount: count });
  await chrome.action.setBadgeBackgroundColor({ color: '#e25822' });
  await chrome.action.setBadgeText({ text: count > 0 ? String(count) : '' });
}
