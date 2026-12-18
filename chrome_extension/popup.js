'use strict';

const SERVER_URL = 'http://127.0.0.1:8000';

const state = {
  extracted: {
    title: '',
    variant: '',
    available_variants: [],
    image_url: '',
    image_data: '',
    price: '',
    source: 'Trình duyệt',
    page_url: '',
    is_search_page: false,
    batch_items: [],
  },
  activeTarget: null,
  serverReady: false,
  lastWorkbenchUrl: SERVER_URL,
};

const $ = (id) => document.getElementById(id);

function esc(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function setStatus(msg, kind = '') {
  const box = $('status-box');
  if (!msg) {
    box.classList.add('hidden');
    return;
  }
  box.textContent = msg;
  box.className = `status-box${kind ? ` ${kind}` : ''}`;
}

function setButtonsDisabled(disabled) {
  for (const id of ['btn-search', 'btn-slot-a', 'btn-slot-b', 'btn-batch-ingest', 'btn-scan-page', 'btn-find-shopee', 'btn-find-lazada']) {
    const el = $(id);
    if (el) el.disabled = disabled;
  }
}

function buildCleanSearchKeyword(rawTitle) {
  let s = (rawTitle || '')
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/\([^)]*\)/g, ' ')
    .replace(/[-–—|/•·]+/g, ' ')
    .replace(/\b(chính hãng|freeship|hàng chính hãng|giá rẻ|siêu rẻ|hot|deal|voucher|tặng kèm|fs|auth|mall)\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  const words = s.split(' ').filter((w) => w.length >= 2);
  return words.slice(0, 7).join(' ');
}

async function checkServer() {
  const el = $('server-status');
  try {
    const [hRes, tRes] = await Promise.all([
      fetch(`${SERVER_URL}/api/health`),
      fetch(`${SERVER_URL}/api/target`),
    ]);
    if (!hRes.ok) throw new Error('offline');
    const data = await hRes.json();
    state.serverReady = true;
    el.textContent = `Sẵn sàng · ${data.catalog_size} sản phẩm (${data.device.toUpperCase()})`;
    el.className = 'brand-sub ok';

    if (tRes.ok) {
      const tData = await tRes.json();
      state.activeTarget = tData.target || null;
      if (state.activeTarget) {
        $('active-target-box').classList.remove('hidden');
        $('active-target-title').textContent = state.activeTarget.title;
      }
    }
  } catch {
    state.serverReady = false;
    el.textContent = 'Chưa bật máy chủ cục bộ (cổng 8000)';
    el.className = 'brand-sub err';
    setStatus('Hãy mở file Mo_App_ThucTe_Nhom14.bat trên máy trước khi gửi sản phẩm.', 'err');
  }
}

/**
 * Injected into active browser tab:
 *  - On search/category pages: class-agnostic structural product card extractor (up to 40 live shops).
 *  - On product pages: extracts title, hero image, hero price, active selected variant AND ALL available "Loại" options.
 */
function scrapeActivePage() {
  const cleanText = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const host = window.location.hostname.toLowerCase();
  const path = window.location.pathname.toLowerCase();
  const href = window.location.href;

  let source = host.replace(/^www\./, '');
  if (host.includes('shopee')) source = 'Shopee';
  else if (host.includes('lazada')) source = 'Lazada';
  else if (host.includes('tiki')) source = 'Tiki';

  const isSearchUrl =
    path.includes('/search') ||
    path.includes('/catalog') ||
    href.includes('keyword=') ||
    href.includes('?q=') ||
    href.includes('&q=');

  // ---- A. Structural Search-Grid Card Extractor (works even with obfuscated Shopee/Lazada CSS classes!) ----
  const batchItems = [];
  const seenKeys = new Set();
  const anchors = Array.from(document.querySelectorAll('a[href]'));
  for (const a of anchors) {
    const link = a.href || '';
    if (!link.startsWith('http')) continue;
    const looksLikeProductLink =
      link.includes('-i.') ||
      link.includes('/products/') ||
      link.includes('/product/') ||
      /-p\d+\.html/i.test(link) ||
      a.getAttribute('data-sqe') === 'link';
    if (!looksLikeProductLink) continue;

    const rect = a.getBoundingClientRect();
    if (rect.width < 120 || rect.height < 140) continue;

    // Find best product image inside this card
    const imgs = Array.from(a.querySelectorAll('img'));
    let bestImg = null;
    let bestImgW = 0;
    for (const im of imgs) {
      const r = im.getBoundingClientRect();
      const src = im.currentSrc || im.src || im.getAttribute('data-src') || '';
      if (!src || src.startsWith('data:image/svg') || r.width < 80 || r.height < 80) continue;
      if (r.width > bestImgW) {
        bestImgW = r.width;
        bestImg = im;
      }
    }
    if (!bestImg) continue;
    let imgUrl = bestImg.currentSrc || bestImg.src || bestImg.getAttribute('data-src') || '';
    if (imgUrl.startsWith('//')) imgUrl = `https:${imgUrl}`;

    // Extract clean product title from card leaf/near-leaf nodes or img alt
    let title = '';
    const nodes = a.querySelectorAll('div, span, h2, h3, p');
    for (const el of nodes) {
      if (el.children.length > 2) continue;
      const t = cleanText(el.getAttribute('title') || el.textContent || '');
      if (
        t.length >= 15 &&
        t.length <= 200 &&
        !/^[\d.,₫đ\s%kK+\-()]+$/.test(t) &&
        !/^(Đã bán|Yêu thích|Mall|Giảm|Rẻ vô địch|Flash Sale)/i.test(t)
      ) {
        if (t.length > title.length) title = t;
      }
    }
    if (!title && bestImg.alt && bestImg.alt.length >= 12) {
      title = cleanText(bestImg.alt);
    }
    if (!title) continue;

    // Extract price inside card
    let price = '';
    const cardTxt = cleanText(a.textContent || '');
    const pm = cardTxt.match(/[₫đ]\s*[\d.,]{4,}|[\d.,]{4,}\s*[₫đ]/i);
    if (pm) price = pm[0].replace(/\s+/g, '');

    const key = `${title.toLowerCase().slice(0, 42)}|${link.split('?')[0]}`;
    if (!seenKeys.has(key)) {
      seenKeys.add(key);
      batchItems.push({
        title: title.slice(0, 180),
        image_url: imgUrl,
        price,
        source,
        page_url: link,
      });
    }
    if (batchItems.length >= 40) break;
  }

  // ---- B. Single Product Detail Page Extraction ----
  let ldTitle = '';
  let ldImage = '';
  let ldPrice = '';
  try {
    for (const sc of document.querySelectorAll('script[type="application/ld+json"]')) {
      const parsed = JSON.parse(sc.textContent || '{}');
      const list = Array.isArray(parsed) ? parsed : [parsed];
      for (const obj of list) {
        if (obj && (obj['@type'] === 'Product' || obj['@type']?.includes?.('Product'))) {
          if (obj.name && !ldTitle) ldTitle = cleanText(obj.name);
          if (obj.image && !ldImage) {
            ldImage = Array.isArray(obj.image) ? obj.image[0] : (typeof obj.image === 'string' ? obj.image : obj.image.url || '');
          }
          if (obj.offers && !ldPrice) {
            const off = Array.isArray(obj.offers) ? obj.offers[0] : obj.offers;
            const rawP = off?.lowPrice || off?.price;
            if (rawP) {
              const num = Number(rawP);
              ldPrice = Number.isFinite(num) ? `${num.toLocaleString('vi-VN')}₫` : String(rawP);
            }
          }
        }
      }
    }
  } catch {
    // ignore invalid JSON-LD
  }

  const ogTitle = document.querySelector('meta[property="og:title"]')?.getAttribute('content') || '';
  const h1 = document.querySelector('h1')?.textContent || '';
  let title = cleanText(h1) || ldTitle || cleanText(ogTitle) || cleanText(document.title);
  title = title.replace(/\s*\|\s*(Shopee Việt Nam|Lazada\.vn|Tiki\.vn).*$/i, '').trim();

  // ---- C. Scrape ALL Available "Loại" / "Phân loại" Options AND Active Selected Option ----
  const availableVariants = [];
  let selectedVariant = '';
  const seenVar = new Set();

  // Strategy 1: Find the variation group section labeled "Loại", "Phân loại", "Màu sắc", "Dung tích", "Kích cỡ"
  const varLabels = Array.from(document.querySelectorAll('h2, h3, label, div, span')).filter((el) => {
    if (el.children.length > 0) return false;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.top < 120 || r.top > 950) return false;
    const txt = cleanText(el.textContent || '');
    return /^(Loại|Phân loại|Phân loại hàng|Màu sắc|Màu|Dung tích|Mẫu|Size|Kích cỡ|Phiên bản)$/i.test(txt);
  });

  for (const lbl of varLabels) {
    const container = lbl.parentElement?.parentElement || lbl.parentElement;
    if (!container) continue;
    const btns = container.querySelectorAll('button, [role="radio"], [role="option"], .sku-variable-name');
    for (const b of btns) {
      const r = b.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const vt = cleanText(b.getAttribute('aria-label') || b.getAttribute('title') || b.textContent || '');
      if (!vt || vt.length < 2 || vt.length > 60) continue;
      if (/^(Thêm vào giỏ|Mua ngay|Mua với|Số lượng|Chat|Xem shop|\+|\-|\d+)$/i.test(vt)) continue;
      if (!seenVar.has(vt.toLowerCase())) {
        seenVar.add(vt.toLowerCase());
        availableVariants.push(vt);
      }
      const cls = String(b.className || '').toLowerCase();
      const isSelected =
        b.getAttribute('aria-checked') === 'true' ||
        b.getAttribute('aria-pressed') === 'true' ||
        cls.includes('selected') ||
        cls.includes('active');
      if (isSelected && !selectedVariant) {
        selectedVariant = vt;
      }
    }
  }

  // Fallback for active selected button if label wasn't matched
  if (!selectedVariant) {
    for (const el of document.querySelectorAll('button.product-variation--selected, button[aria-checked="true"], .sku-variable-name-selected')) {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.top > 950) continue;
      const vt = cleanText(el.getAttribute('aria-label') || el.textContent || '');
      if (vt && vt.length <= 60) {
        selectedVariant = vt;
        if (!seenVar.has(vt.toLowerCase())) availableVariants.push(vt);
        break;
      }
    }
  }

  // Hero product image (strictly skip transparent Shopee VOUCHER XTRA / sticker / frame PNG overlays!)
  const ogImg = document.querySelector('meta[property="og:image"]')?.getAttribute('content') || '';
  let bestImgEl = null;
  let bestScore = -1;
  for (const img of document.querySelectorAll('img')) {
    const rect = img.getBoundingClientRect();
    const w = img.naturalWidth || rect.width;
    const h = img.naturalHeight || rect.height;
    const src = img.currentSrc || img.src || '';
    if (!src || src.startsWith('data:image/svg') || w < 180 || h < 180) continue;
    if (rect.top < 0 || rect.top > 780 || rect.width < 150) continue;
    const lowerSrc = src.toLowerCase();
    const cls = String(img.className || '').toLowerCase();
    const style = window.getComputedStyle(img);
    // Skip sticker / voucher / overlay frames layered on top of product photos!
    if (
      /voucher|sticker|overlay|badge|frame|tag|promo|banner|logo/.test(lowerSrc) ||
      /overlay|sticker|badge|frame/.test(cls) ||
      style.pointerEvents === 'none'
    ) {
      continue;
    }
    const isPhoto = /\.(jpe?g|webp)(\?|$)/i.test(lowerSrc) || !lowerSrc.includes('.png');
    const area = rect.width * rect.height;
    const score = area * (isPhoto ? 1.5 : 0.4);
    if (score > bestScore) {
      bestScore = score;
      bestImgEl = img;
    }
  }

  let imageUrl = (bestImgEl && (bestImgEl.currentSrc || bestImgEl.src)) || ldImage || ogImg || '';
  if (imageUrl.startsWith('//')) imageUrl = `https:${imageUrl}`;

  let imageData = '';
  if (bestImgEl && bestImgEl.complete && bestImgEl.naturalWidth > 0) {
    try {
      const canvas = document.createElement('canvas');
      const maxSide = 440;
      const scale = Math.min(1, maxSide / Math.max(bestImgEl.naturalWidth, bestImgEl.naturalHeight));
      canvas.width = Math.max(1, Math.round(bestImgEl.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(bestImgEl.naturalHeight * scale));
      canvas.getContext('2d').drawImage(bestImgEl, 0, 0, canvas.width, canvas.height);
      imageData = canvas.toDataURL('image/jpeg', 0.88);
    } catch {
      imageData = '';
    }
  }

  // Hero price inside top fold with large font
  let price = '';
  let bestPriceSize = 0;
  for (const el of document.querySelectorAll('div, span, p')) {
    if (el.children.length > 1) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.top < 80 || rect.top > 680) continue;
    const txt = cleanText(el.textContent || '');
    if (txt.length > 32) continue;
    if (!/[₫đ]/i.test(txt) || !/^[₫đ]?\s*[\d.,]{4,}(\s*-\s*[₫đ]?\s*[\d.,]{4,})?\s*[₫đ]?$/i.test(txt)) continue;
    const style = window.getComputedStyle(el);
    if (style.textDecorationLine.includes('line-through')) continue;
    const fs = parseFloat(style.fontSize) || 0;
    if (fs >= 18 && fs > bestPriceSize) {
      bestPriceSize = fs;
      price = txt;
    }
  }
  if (!price) price = ldPrice;

  return {
    title,
    variant: selectedVariant,
    available_variants: availableVariants.slice(0, 20),
    image_url: imageUrl,
    image_data: imageData,
    price,
    source,
    page_url: href,
    is_search_page: isSearchUrl && batchItems.length >= 3,
    batch_items: batchItems,
  };
}

async function extractFromCurrentTab() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id || !tab.url || !tab.url.startsWith('http')) {
      setStatus('Hãy mở một trang sản phẩm hoặc trang tìm kiếm Shopee, Lazada, Tiki.', 'err');
      return;
    }

    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: scrapeActivePage,
    });
    const data = results?.[0]?.result;
    if (!data) return;

    state.extracted = data;

    if (data.is_search_page && data.batch_items.length >= 3) {
      $('batch-card').classList.remove('hidden');
      $('single-card').classList.add('hidden');
      $('single-actions').classList.add('hidden');
      $('batch-title').textContent = `Trang tìm kiếm ${data.source}`;
      $('batch-count').textContent = `${data.batch_items.length} shop`;
      $('btn-scan-page').textContent = `Quét & xếp hạng ${data.batch_items.length} shop trang này`;
      $('btn-batch-ingest').textContent = `Chỉ nạp ${data.batch_items.length} shop này vào kho`;
    } else {
      $('batch-card').classList.add('hidden');
      $('single-card').classList.remove('hidden');
      $('single-actions').classList.remove('hidden');
    }

    $('prod-source').textContent = data.source || 'Trình duyệt';
    $('prod-price').textContent = data.price || '';
    $('prod-title').value = data.title || '';
    $('prod-variant').value = data.variant || '';

    const vNote = $('variants-found-note');
    if (data.available_variants && data.available_variants.length >= 2) {
      vNote.classList.remove('hidden');
      vNote.textContent = `Phát hiện ${data.available_variants.length} phân loại Loại: ${data.available_variants.slice(0, 4).join(', ')}${data.available_variants.length > 4 ? '...' : ''}`;
    } else {
      vNote.classList.add('hidden');
    }

    const imgSrc = data.image_data || data.image_url;
    if (imgSrc) $('prod-img').src = imgSrc;
  } catch {
    setStatus('Không thể đọc nội dung tab hiện tại. Hãy thử tải lại trang.', 'err');
  }
}

async function saveCurrentProductAsTarget() {
  let title = $('prod-title').value.trim();
  const variant = $('prod-variant').value.trim();
  if (variant && !title.toLowerCase().includes(variant.toLowerCase())) {
    title = `${title} [Phân loại: ${variant}]`.trim();
  }
  const res = await fetch(`${SERVER_URL}/api/clips`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title,
      image_url: state.extracted.image_url || null,
      image_data: state.extracted.image_data || null,
      price: state.extracted.price || '',
      source: state.extracted.source || 'Trình duyệt',
      page_url: state.extracted.page_url || '',
      variants: state.extracted.available_variants || [],
      slot: 'target',
      add_to_catalog: true,
    }),
  });
  if (!res.ok) throw new Error('Không lưu được sản phẩm mẫu');
  return await res.json();
}

async function openCrossPlatformSearch(platform) {
  if (!state.serverReady) {
    await checkServer();
    if (!state.serverReady) return;
  }
  const rawTitle = $('prod-title').value.trim();
  if (!rawTitle) {
    setStatus('Chưa có tiêu đề sản phẩm để tìm kiếm.', 'err');
    return;
  }
  setButtonsDisabled(true);
  setStatus(`Đang lưu mẫu chuẩn và mở tìm kiếm trên ${platform}...`);
  try {
    await saveCurrentProductAsTarget();
    const kw = buildCleanSearchKeyword(rawTitle);
    const url =
      platform === 'Shopee'
        ? `https://shopee.vn/search?keyword=${encodeURIComponent(kw)}`
        : `https://www.lazada.vn/catalog/?q=${encodeURIComponent(kw)}`;
    await chrome.tabs.create({ url });
  } catch (err) {
    setStatus(err.message || 'Lỗi khi lưu sản phẩm mẫu.', 'err');
  } finally {
    setButtonsDisabled(false);
  }
}

async function scanLiveSearchPage() {
  if (!state.serverReady) {
    await checkServer();
    if (!state.serverReady) return;
  }
  const items = state.extracted.batch_items || [];
  if (!items.length) return;

  setButtonsDisabled(true);
  setStatus(`Đang chạy NAM-PM trên GPU cho ${items.length} shop trang này...`);
  try {
    const res = await fetch(`${SERVER_URL}/api/scan-page`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target_id: state.activeTarget?.id || null,
        items,
        save_to_catalog: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Quét trang thất bại');

    const harv = data.harvest_detail?.harvested_total || 0;
    const harvNote = harv > 0 ? ` · Tự thu thập ${harv} cặp học mới` : '';
    setStatus(`Đã chấm ${data.total_scanned} shop trong ${data.elapsed_ms} ms — tìm thấy ${data.matched_count} shop khớp${harvNote}.`, 'ok');
    state.lastWorkbenchUrl = data.workbench_url || `${SERVER_URL}/?mode=live_scan`;
    await chrome.tabs.create({ url: state.lastWorkbenchUrl });
  } catch (err) {
    setStatus(err.message || 'Lỗi khi quét trang tìm kiếm.', 'err');
  } finally {
    setButtonsDisabled(false);
  }
}

async function sendBatchToWorkbench() {
  if (!state.serverReady) {
    await checkServer();
    if (!state.serverReady) return;
  }
  const items = state.extracted.batch_items || [];
  if (!items.length) return;

  setButtonsDisabled(true);
  setStatus(`Đang nạp ${items.length} sản phẩm vào kho cục bộ...`);
  try {
    const res = await fetch(`${SERVER_URL}/api/clips/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không thể nạp hàng loạt');
    const harv = data.harvested || 0;
    const harvNote = harv > 0 ? ` · Tự thu thập ${harv} cặp huấn luyện mới` : '';
    setStatus(`Đã nạp thêm ${data.added} SP vào Live Data Lake (tổng kho: ${data.catalog_size} SP)${harvNote}.`, 'ok');
    await chrome.runtime.sendMessage({ type: 'CLIP_SENT', count: data.clips_count });
    await checkServer();
  } catch (err) {
    setStatus(err.message || 'Lỗi khi nạp trang tìm kiếm.', 'err');
  } finally {
    setButtonsDisabled(false);
  }
}

async function sendToWorkbench(slot) {
  if (!state.serverReady) {
    await checkServer();
    if (!state.serverReady) return;
  }

  let title = $('prod-title').value.trim();
  const variant = $('prod-variant').value.trim();
  if (variant && !title.toLowerCase().includes(variant.toLowerCase())) {
    title = `${title} [Phân loại: ${variant}]`.trim();
  }
  if (!title && !state.extracted.image_url && !state.extracted.image_data) {
    setStatus('Chưa có tiêu đề hoặc ảnh sản phẩm để gửi.', 'err');
    return;
  }

  setButtonsDisabled(true);
  setStatus(slot === 'search' ? 'Đang gửi và quét kho 3 tầng...' : `Đang gửi vào ô ${slot}...`);

  try {
    const res = await fetch(`${SERVER_URL}/api/clips`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        title,
        image_url: state.extracted.image_url || null,
        image_data: state.extracted.image_data || null,
        price: state.extracted.price || '',
        source: state.extracted.source || 'Trình duyệt',
        page_url: state.extracted.page_url || '',
        variants: state.extracted.available_variants || [],
        slot,
        add_to_catalog: true,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Gửi thất bại');

    state.lastWorkbenchUrl = data.workbench_url || SERVER_URL;
    await chrome.runtime.sendMessage({ type: 'CLIP_SENT' });

    if (slot === 'search' && Array.isArray(data.quick_matches)) {
      const top = data.quick_matches[0];
      if (top && top.is_match) {
        setStatus(`Tìm thấy sản phẩm khớp (${(top.nampm_prob * 100).toFixed(1)}%) trong ${data.telemetry?.stage2_ms || '--'} ms.`, 'ok');
      } else {
        const bestPct = top ? `${(top.nampm_prob * 100).toFixed(1)}%` : '0%';
        setStatus(`Kho cục bộ chưa có mẫu trùng (${bestPct}). Hãy bấm "Tìm shop trên Shopee/Lazada" ở trên rồi quét thẳng trang kết quả.`, '');
      }
      renderQuickMatches(data.quick_matches);
    } else {
      setStatus(`Đã đặt vào ô ${slot}. Đang mở Workbench...`, 'ok');
      await chrome.tabs.create({ url: state.lastWorkbenchUrl });
    }
  } catch (err) {
    setStatus(err.message || 'Không kết nối được tới máy chủ cổng 8000.', 'err');
  } finally {
    setButtonsDisabled(false);
  }
}

function renderQuickMatches(matches) {
  const box = $('matches-box');
  const list = $('matches-list');
  if (!matches.length) {
    box.classList.add('hidden');
    return;
  }
  box.classList.remove('hidden');
  list.innerHTML = matches
    .map(
      (m) => `
    <div class="match-item">
      <img class="match-thumb" src="${SERVER_URL}${esc(m.image_url)}" alt="">
      <div class="match-title">${esc(m.title)}</div>
      <div class="match-score${m.is_match ? ' ok' : ''}">${(m.nampm_prob * 100).toFixed(1)}%</div>
    </div>`
    )
    .join('');
}

async function init() {
  $('open-workbench-btn').addEventListener('click', async () => {
    await chrome.tabs.create({ url: state.lastWorkbenchUrl || SERVER_URL });
  });
  $('open-detail-btn').addEventListener('click', async () => {
    await chrome.tabs.create({ url: state.lastWorkbenchUrl || SERVER_URL });
  });
  $('btn-open-cluster')?.addEventListener('click', async () => {
    await chrome.tabs.create({ url: `${SERVER_URL}/?view=cluster&src=clips` });
  });
  $('btn-scan-page').addEventListener('click', scanLiveSearchPage);
  $('btn-batch-ingest').addEventListener('click', sendBatchToWorkbench);
  $('btn-search').addEventListener('click', () => sendToWorkbench('search'));
  $('btn-slot-a').addEventListener('click', () => sendToWorkbench('A'));
  $('btn-slot-b').addEventListener('click', () => sendToWorkbench('B'));

  await Promise.all([checkServer(), extractFromCurrentTab()]);
}

init();
