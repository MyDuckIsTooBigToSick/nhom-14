'use strict';

const DEFAULT_SERVER_URL = 'http://127.0.0.1:8000';

const state = {
  serverUrl: DEFAULT_SERVER_URL,
  bundledDefaultUrl: DEFAULT_SERVER_URL,
  tabId: null,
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
  screenTab: 'matches', // 'matches' | 'groups' | 'blocked' | 'all'
  sortBy: 'price',      // 'price' | 'score'
  scanData: null,
  clusterData: null,
  singleScanData: null,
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

function safeHttpUrl(raw, fallback = '#') {
  const s = String(raw || '').trim();
  return /^https?:\/\//i.test(s) ? s : fallback;
}

function parsePriceNum(raw) {
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) return Math.round(raw);
  const s = String(raw || '').trim();
  if (!s) return null;
  const part = s.split(/\s*[-–~]\s*/)[0];
  const digits = part.replace(/[^\d]/g, '');
  if (!digits) return null;
  const val = parseInt(digits, 10);
  return Number.isFinite(val) && val > 0 ? val : null;
}

function formatVnd(num, fallback = '') {
  if (typeof num === 'number' && Number.isFinite(num) && num > 0) {
    return `${num.toLocaleString('vi-VN')}₫`;
  }
  return fallback || 'Chưa rõ giá';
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

function buildCleanSearchKeyword(rawTitle) {
  let s = (rawTitle || '')
    .replace(/\[[^\]]*\]/g, ' ')
    .replace(/\([^)]*\)/g, ' ')
    .replace(/[-–—|/•·.,;:+]+/g, ' ')
    .replace(
      /\b(chính hãng|freeship|hàng chính hãng|giá rẻ|siêu rẻ|giá sốc|hot|deal|voucher|tặng kèm|tặng|fs|auth|mall|nhập mã|giảm|bảo hành|cao cấp|siêu|chăm sóc|phục hồi|giúp|căng mọng|mượt|bảo vệ|chống va đập|chống trầy xước|đựng vừa|các dòng|máy tính|dành cho|dùng cho|tiện lợi|thông minh|chất lượng|loại 1|mới nhất|fullbox|full box)\b/gi,
      ' '
    )
    .replace(/\s+/g, ' ')
    .trim();
  const stopWords = new Set(['có', 'và', 'với', 'cho', 'của', 'từ', 'tại', 'đến', 'làm', 'nhẹ', 'dịu', 'sâu', 'mọi', 'toàn', 'thân']);
  const words = s.split(' ').filter((w) => w.length >= 2 && !stopWords.has(w.toLowerCase()));
  return words.slice(0, 5).join(' ');
}

function normalizeServerUrl(raw) {
  let s = String(raw || '').trim();
  if (!s) return DEFAULT_SERVER_URL;
  if (!/^https?:\/\//i.test(s)) {
    const isLocalLike = /^(127\.|localhost|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(s);
    s = `${isLocalLike ? 'http' : 'https'}://${s}`;
  }
  return s.replace(/\/+$/, '');
}

function isLocalServerUrl(url) {
  return /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(String(url || '').trim());
}

function resolveWorkbenchUrl(rawUrl) {
  const s = String(rawUrl || '').trim();
  if (!s) return state.serverUrl;
  if (s.startsWith('/')) return `${state.serverUrl}${s}`;
  if (/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?/i.test(s)) {
    return s.replace(/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?/i, state.serverUrl);
  }
  return s;
}

function setServerPanelMsg(msg, kind = '') {
  const el = $('server-panel-msg');
  if (!el) return;
  if (!msg) {
    el.classList.add('hidden');
    return;
  }
  el.textContent = msg;
  el.className = `server-panel-msg${kind ? ` ${kind}` : ''}`;
}

function isCloudSpaceUrl(url) {
  return /\.hf\.space$/i.test(String(url || '').replace(/^https?:\/\//i, '').split('/')[0]);
}

function syncServerUiBadges() {
  const isLocal = isLocalServerUrl(state.serverUrl);
  const isCloud = isCloudSpaceUrl(state.serverUrl);
  const badge = $('server-mode-badge');
  const inp = $('server-url-input');
  if (inp) inp.value = state.serverUrl;
  if (badge) {
    badge.textContent = isCloud ? 'Đám mây 24/7' : (isLocal ? 'Máy cá nhân' : 'Máy chủ nhóm');
    badge.className = `tag${isLocal ? '' : ' tag-ok'}`;
  }
}

async function loadBundledServerConfig() {
  try {
    const res = await fetch(chrome.runtime.getURL('server_config.json'));
    if (res.ok) {
      const cfg = await res.json();
      const cloudUrl = cfg.cloudServerUrl ? normalizeServerUrl(cfg.cloudServerUrl) : '';
      const defUrl = normalizeServerUrl(cfg.defaultServerUrl || DEFAULT_SERVER_URL);
      return { defaultServerUrl: cloudUrl || defUrl, cloudServerUrl: cloudUrl };
    }
  } catch {
    // ignore missing config
  }
  return { defaultServerUrl: DEFAULT_SERVER_URL, cloudServerUrl: '' };
}

async function loadStoredServerUrl() {
  const cfg = await loadBundledServerConfig();
  state.bundledDefaultUrl = cfg.defaultServerUrl;
  const { serverUrl = '', userCustomServer = false } = await chrome.storage.local.get({
    serverUrl: '',
    userCustomServer: false,
  });
  if (userCustomServer && serverUrl) {
    state.serverUrl = normalizeServerUrl(serverUrl);
  } else if (cfg.cloudServerUrl) {
    state.serverUrl = cfg.cloudServerUrl;
    await chrome.storage.local.set({ serverUrl: cfg.cloudServerUrl, userCustomServer: false });
  } else {
    state.serverUrl = normalizeServerUrl(serverUrl || cfg.defaultServerUrl);
  }
  syncServerUiBadges();
  return state.serverUrl;
}

async function checkServer(allowAutoDiscover = true) {
  const el = $('server-status');
  const srvBtn = $('toggle-server-btn');
  const isLocal = isLocalServerUrl(state.serverUrl);
  const isCloud = isCloudSpaceUrl(state.serverUrl);
  el.textContent = isCloud
    ? 'Đang kết nối đám mây 24/7...'
    : (isLocal ? 'Đang kết nối AI cục bộ...' : 'Đang kết nối máy chủ nhóm...');
  el.className = 'brand-sub';

  try {
    const [hRes, tRes] = await Promise.all([
      fetch(`${state.serverUrl}/api/health`),
      fetch(`${state.serverUrl}/api/target`),
    ]);
    if (hRes.status === 503 && isCloud) {
      throw new Error('WAKING_UP');
    }
    if (!hRes.ok) throw new Error('offline');
    const data = await hRes.json();
    state.serverReady = true;
    const prefix = isCloud ? 'Đám mây 24/7' : (isLocal ? 'Sẵn sàng' : 'Máy chủ nhóm');
    const lakeItems = Number(data.lake_stats?.lake_items || 0);
    const lakePairs = Number(data.lake_stats?.total_new_pairs || 0);
    el.textContent = `${prefix} · NAM-PM ${data.use_v2 ? 'v2' : 'v1'} (${data.device.toUpperCase()})`;
    el.className = 'brand-sub ok';
    if (srvBtn) srvBtn.classList.remove('needs-attn');
    setStatus('');

    const badge = $('auto-learn-count');
    const enabled = await getAutoLearnEnabled();
    if (badge && enabled && (lakeItems > 0 || lakePairs > 0)) {
      badge.textContent = `${lakeItems} SP · ${lakePairs} cặp`;
      badge.className = 'tag mono tag-ok';
    }

    if (tRes.ok) {
      const tData = await tRes.json();
      state.activeTarget = tData.target || null;
    }
    return true;
  } catch (err) {
    // Zero-paste auto-discovery: silently locate the active team server URL from GitHub!
    if (allowAutoDiscover && err?.message !== 'WAKING_UP') {
      const { userCustomServer = false } = await chrome.storage.local.get({ userCustomServer: false });
      if (!userCustomServer) {
        el.textContent = 'Đang tự động tìm máy chủ nhóm...';
        try {
          const dResp = await chrome.runtime.sendMessage({ type: 'DISCOVER_SERVER', force: true });
          if (dResp?.ok && dResp.serverUrl && dResp.serverUrl !== state.serverUrl) {
            state.serverUrl = normalizeServerUrl(dResp.serverUrl);
            syncServerUiBadges();
            return checkServer(false);
          }
        } catch {
          // fall through to offline UI
        }
      }
    }

    state.serverReady = false;
    if (err?.message === 'WAKING_UP') {
      el.textContent = 'Đám mây đang khởi động (~20s)...';
      el.className = 'brand-sub';
      setStatus('Máy chủ đám mây 24/7 vừa thức dậy sau thời gian nghỉ. Đợi khoảng 20 giây rồi bấm lại icon NAM-PM nhé!', '');
      return false;
    }
    el.textContent = isCloud
      ? 'Đám mây đang khởi động / ngoại tuyến'
      : (isLocal ? 'Chưa có máy chủ nhóm đang bật' : 'Mất kết nối máy chủ nhóm');
    el.className = 'brand-sub err';
    if (srvBtn) srvBtn.classList.add('needs-attn');
    if (isCloud) {
      setStatus(`Máy chủ đám mây ${state.serverUrl} đang khởi động hoặc đang build. Chờ 20–30 giây rồi thử lại.`, 'err');
    } else {
      setStatus('Chưa thấy máy chủ chung nào đang mở. Một thành viên chỉ cần bấm đúp Bat_May_Chu_Chung_Cho_Nhom.bat — tiện ích của cả 4 người sẽ tự kết nối mà không cần dán link!', 'err');
    }
    return false;
  }
}

/**
 * Injected into active browser tab to read BOTH:
 * - Visible product cards on screen (search/category/shop/similar-products grids)
 * - Active single product detail metadata (title, price, image, variants)
 */
async function scrapeActivePage() {
  const cleanText = (s) => (s || '').replace(/\s+/g, ' ').trim();
  const host = window.location.hostname.toLowerCase();
  const path = window.location.pathname.toLowerCase();
  const href = window.location.href;
  const curNoQuery = href.split('?')[0];

  let source = host.replace(/^www\./, '');
  if (host.includes('shopee')) source = 'Shopee';
  else if (host.includes('lazada')) source = 'Lazada';
  else if (host.includes('tiki')) source = 'Tiki';

  const isProductUrl =
    /-i\.\d+\.\d+/i.test(href) ||
    /\/products\/[^/]+-i\d+/i.test(href) ||
    /-p\d+\.html/i.test(path);

  const isSearchUrl =
    path.includes('/search') ||
    path.includes('/catalog') ||
    href.includes('keyword=') ||
    href.includes('?q=') ||
    href.includes('&q=') ||
    path.includes('/mall') ||
    path.includes('/flash_sale') ||
    (!isProductUrl && (host.includes('shopee') || host.includes('lazada') || host.includes('tiki')));

  const BAD_TITLE_RE = /^(Đã bán|Yêu thích|Mall|Giảm|Rẻ vô địch|Flash Sale|Shop Yêu Thích|Tài trợ|Đang bán chạy|Mua kèm|Freeship|Miễn phí|Trả góp|TP\.\s*Hồ Chí Minh|Hà Nội|Đà Nẵng|Nước ngoài|Quốc tế|\d+[,.]?\d*\s*[kKmM]?\+?\s*đã bán)/i;

  function collectCards() {
    const out = [];
    const seenKeys = new Set();
    const linkSet = new Set();
    const nodes = document.querySelectorAll(
      'li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"], a[href*="-i."], a[href*="/product/"], a[href*="/products/"], a[href*=".html"]'
    );
    for (const node of nodes) {
      if (node.closest('#nampm-shopper-overlay-host')) continue;
      const a = node.tagName === 'A' ? node : node.querySelector('a[href]');
      if (a && a.href) linkSet.add(a);
    }

    for (const a of linkSet) {
      const link = a.href || '';
      if (!link.startsWith('http')) continue;
      if (link.split('?')[0] === curNoQuery) continue;

      const looksLikeProductLink =
        /-i\.\d+\.\d+/i.test(link) ||
        link.includes('-i.') ||
        link.includes('/products/') ||
        link.includes('/product/') ||
        /-p\d+\.html/i.test(link) ||
        a.getAttribute('data-sqe') === 'link' ||
        Boolean(a.closest('li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"]'));
      if (!looksLikeProductLink) continue;

      // CRITICAL FIX: Shopee search links use `class="contents"` (display: contents -> 0x0 rect!)
      const aRect = a.getBoundingClientRect();
      const cardEl =
        a.closest('li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"], [role="listitem"], article') ||
        (aRect.width >= 100 && aRect.height >= 120 ? a : a.firstElementChild || a.parentElement);
      if (!cardEl) continue;

      const cStyle = window.getComputedStyle(cardEl);
      if (cStyle.display === 'none' || cStyle.visibility === 'hidden') continue;
      const cRect = cardEl.getBoundingClientRect();
      if (cRect.width > 0 && cRect.width < 90) continue;

      let bestImg = null;
      let bestScore = -1;
      for (const im of cardEl.querySelectorAll('img')) {
        const src = im.currentSrc || im.getAttribute('src') || im.getAttribute('data-src') || im.getAttribute('data-lazy-src') || '';
        if (!src || src.startsWith('data:image/svg')) continue;
        const lower = src.toLowerCase();
        if (/voucher|sticker|overlay|badge|frame|promo|banner|flag|star|rating|icon|mall|xtra|freeship/.test(lower)) continue;
        const r = im.getBoundingClientRect();
        const nw = im.naturalWidth || 0;
        const nh = im.naturalHeight || 0;
        if (nw > 0 && (nw < 64 || nh < 64)) continue;
        if (r.width > 0 && r.height > 0 && (r.width < 60 || r.height < 60)) continue;
        const isPhoto = /susercontent|slatic|tikicdn|\.(jpe?g|webp)(\?|$)/i.test(lower);
        const area = Math.max(r.width * r.height, nw * nh, 10000);
        const sc = area * (isPhoto ? 2.0 : 1.0) + (im.alt && im.alt.length >= 15 ? 50000 : 0);
        if (sc > bestScore) {
          bestScore = sc;
          bestImg = im;
        }
      }
      let imgUrl = bestImg
        ? (bestImg.currentSrc || bestImg.getAttribute('src') || bestImg.getAttribute('data-src') || bestImg.getAttribute('data-lazy-src') || '')
        : '';
      if (imgUrl.startsWith('//')) imgUrl = `https:${imgUrl}`;

      const cleanCardTitle = (raw) => {
        let s = cleanText(raw);
        if (!s) return '';
        s = s.replace(/\s*(?:Rẻ Vô Địch|Đang bán chạy|Mua kèm deal sốc|Flash Sale|Freeship\s*Xtra|Shop Yêu Thích|Yêu thích\+|Giảm\s*\d+%|Đã bán\s*[\d.,]+).*$/i, '');
        s = s.replace(/\s*[₫đ]\s*[\d.,]{4,}.*$/i, '');
        s = s.replace(/\s*[\d.,]{4,}\s*[₫đ].*$/i, '');
        s = s.replace(/\s*[\d.,]+\s*[kKmM]?\+?\s*đã bán.*$/i, '');
        return cleanText(s);
      };

      let title = '';
      if (bestImg && bestImg.alt) {
        const altClean = cleanCardTitle(bestImg.alt);
        if (altClean.length >= 12 && !BAD_TITLE_RE.test(altClean)) title = altClean;
      }
      if (!title || title.length < 18) {
        for (const el of cardEl.querySelectorAll('[data-sqe="name"], [class*="line-clamp"], h2, h3, div, span, p')) {
          if (el.children.length > 1) continue;
          const rawT = el.getAttribute('title') || el.textContent || '';
          if (/[₫đ]\s*[\d.,]{4,}|[\d.,]{4,}\s*[₫đ]/i.test(rawT) && !el.matches('[class*="line-clamp"], [data-sqe="name"]')) {
            continue;
          }
          const t = cleanCardTitle(rawT);
          if (
            t.length >= 12 &&
            t.length <= 210 &&
            !/^[\d.,₫đ\s%kK+\-()]+$/.test(t) &&
            !BAD_TITLE_RE.test(t) &&
            !/^(TP\.|Tỉnh |Quận |Huyện |Phường )/i.test(t)
          ) {
            if (t.length > title.length) title = t;
          }
        }
      }
      if (!title) continue;

      const cardTxt = cleanText(cardEl.textContent || '');
      let price = '';
      const pm = cardTxt.match(/[₫đ]\s*[\d.,]{4,}|[\d.,]{4,}\s*[₫đ]/i);
      if (pm) price = pm[0].replace(/\s+/g, '');

      let sold = '';
      const sm = cardTxt.match(/Đã bán\s*[\d.,]+[kKmM+]*|\b[\d.,]+[kKmM+]?\s*đã bán/i);
      if (sm) sold = sm[0];

      const key = `${title.toLowerCase().slice(0, 44)}|${link.split('?')[0]}`;
      if (!seenKeys.has(key)) {
        seenKeys.add(key);
        out.push({
          title: title.slice(0, 180),
          image_url: imgUrl,
          price,
          sold,
          source,
          page_url: link,
        });
      }
      if (out.length >= 60) break;
    }
    return out;
  }

  // ---- A. Structural Product Card Extractor (with gentle lazy-load hydration on search pages) ----
  let batchItems = collectCards();
  if (isSearchUrl && batchItems.length >= 2 && batchItems.length < 30) {
    const origY = window.scrollY;
    const vh = Math.max(600, window.innerHeight || 800);
    for (const mult of [1.1, 2.2]) {
      window.scrollTo({ top: Math.round(vh * mult), behavior: 'instant' });
      await new Promise((r) => setTimeout(r, 360));
      batchItems = collectCards();
      if (batchItems.length >= 40) break;
    }
    window.scrollTo({ top: origY, behavior: 'instant' });
  }

  // ---- B. Single Product Detail Extraction ----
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
    // ignore malformed JSON-LD
  }

  const ogTitle = document.querySelector('meta[property="og:title"]')?.getAttribute('content') || '';
  const h1 = document.querySelector('h1')?.textContent || '';
  let title = cleanText(h1) || ldTitle || cleanText(ogTitle) || cleanText(document.title);
  title = title.replace(/\s*\|\s*(Shopee Việt Nam|Lazada\.vn|Tiki\.vn).*$/i, '').trim();

  // Scrape available & active variant options
  const availableVariants = [];
  let selectedVariant = '';
  const seenVar = new Set();
  const varLabels = Array.from(document.querySelectorAll('h2, h3, label, div, span')).filter((el) => {
    if (el.children.length > 0) return false;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.top < 120 || r.top > 950) return false;
    return /^(Loại|Phân loại|Phân loại hàng|Màu sắc|Màu|Dung tích|Mẫu|Size|Kích cỡ|Phiên bản)$/i.test(cleanText(el.textContent || ''));
  });
  for (const lbl of varLabels) {
    const container = lbl.parentElement?.parentElement || lbl.parentElement;
    if (!container) continue;
    for (const b of container.querySelectorAll('button, [role="radio"], [role="option"], .sku-variable-name')) {
      const r = b.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) continue;
      const vt = cleanText(b.getAttribute('aria-label') || b.getAttribute('title') || b.textContent || '');
      if (!vt || vt.length < 2 || vt.length > 60) continue;
      if (/^(Thêm vào giỏ|Mua ngay|Mua với|Số lượng|Chat|Xem shop|Decrease|Increase|\+|\-|\d+)$/i.test(vt)) continue;
      if (!seenVar.has(vt.toLowerCase())) {
        seenVar.add(vt.toLowerCase());
        availableVariants.push(vt);
      }
      const cls = String(b.className || '').toLowerCase();
      if (
        !selectedVariant &&
        (b.getAttribute('aria-checked') === 'true' || b.getAttribute('aria-pressed') === 'true' || cls.includes('selected') || cls.includes('active'))
      ) {
        selectedVariant = vt;
      }
    }
  }

  // Hero product image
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
    if (/voucher|sticker|overlay|badge|frame|tag|promo|banner|logo/.test(lowerSrc) || /overlay|sticker|badge|frame/.test(cls) || style.pointerEvents === 'none') {
      continue;
    }
    const isPhoto = /\.(jpe?g|webp)(\?|$)/i.test(lowerSrc) || !lowerSrc.includes('.png');
    const score = rect.width * rect.height * (isPhoto ? 1.5 : 0.4);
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

  // Hero price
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

function sortList(items) {
  const arr = [...items];
  if (state.sortBy === 'price') {
    arr.sort((a, b) => {
      const pa = a.price_num || parsePriceNum(a.price) || 1e12;
      const pb = b.price_num || parsePriceNum(b.price) || 1e12;
      if (pa !== pb) return pa - pb;
      return (b.nampm_prob || 0) - (a.nampm_prob || 0);
    });
  } else {
    arr.sort((a, b) => (b.nampm_prob || 0) - (a.nampm_prob || 0));
  }
  return arr;
}

function renderShopRowHtml(item, idx, targetPriceNum, isConflict = false) {
  const pNum = item.price_num || parsePriceNum(item.price);
  const pTxt = formatVnd(pNum, item.price);
  let imgSrc = item.raw_image_url || item.image_url || '';
  if (imgSrc.startsWith('/')) imgSrc = `${state.serverUrl}${imgSrc}`;

  const isBest = !isConflict && idx === 0 && state.sortBy === 'price' && Boolean(pNum);
  let saveTag = '';
  if (!isConflict && targetPriceNum && pNum && pNum < targetPriceNum) {
    saveTag = `<span class="tag tag-ok">Rẻ hơn ${formatVnd(targetPriceNum - pNum)}</span>`;
  } else if (isBest) {
    saveTag = '<span class="tag tag-ok">Rẻ nhất</span>';
  }
  const tierTag = !isConflict && item.match_tier === 'similar'
    ? '<span class="tag tag-warn">Tương tự</span>'
    : '';
  const scoreTag = typeof item.nampm_prob === 'number'
    ? `<span class="tag mono">${Math.round(item.nampm_prob * 100)}% khớp</span>`
    : '';
  const reasonHtml = isConflict && item.sku_audit?.conflicts?.length
    ? `<div class="shop-reason">${esc(item.sku_audit.conflicts.map((c) => `${c.title}: ${c.detail}`).join(' · '))}</div>`
    : '';
  const href = safeHttpUrl(item.page_url, `${state.serverUrl}/`);

  return `
    <a class="shop-row${isBest ? ' is-best' : ''}" href="${esc(href)}" target="_blank" rel="noopener noreferrer">
      <span class="shop-rank mono">#${idx + 1}</span>
      <img class="shop-thumb" src="${esc(imgSrc)}" alt="" loading="lazy">
      <div class="shop-info">
        <div class="shop-title">${esc(item.title)}</div>
        ${reasonHtml}
        <div class="shop-bottom">
          <span class="shop-price mono">${esc(pTxt)}</span>
          <span class="shop-tags">
            ${saveTag}
            ${tierTag}
            ${scoreTag}
            ${item.sold ? `<span class="tag">${esc(item.sold)}</span>` : `<span class="tag">${esc(item.source || 'Shopee')}</span>`}
          </span>
        </div>
      </div>
    </a>`;
}

function renderScreenResults() {
  const container = $('screen-results');
  const tabsEl = $('screen-tabs');
  const sortRow = $('screen-sort-row');

  const allScored = state.scanData?.results || [];
  const matched = allScored.filter((r) => r.is_match);
  const conflicts = allScored.filter((r) => !r.is_match && r.sku_audit?.has_conflict);
  const groups = state.clusterData?.clusters || [];
  const blockedPairs = state.clusterData?.blocked_conflicts || [];
  const rawItems = state.extracted.batch_items || [];

  const tabs = [];
  if (state.scanData) {
    tabs.push({ id: 'matches', label: `Đúng sản phẩm (${matched.length})` });
    tabs.push({ id: 'groups', label: `Gom theo nhóm${state.clusterData ? ` (${groups.length})` : ''}` });
    tabs.push({ id: 'blocked', label: `Khác loại (${conflicts.length})` });
    tabs.push({ id: 'all', label: `Tất cả (${allScored.length})` });
  } else {
    tabs.push({ id: 'groups', label: `Nhóm giống nhau (${groups.length})` });
    tabs.push({ id: 'all', label: `Tất cả shop (${rawItems.length})` });
    tabs.push({ id: 'blocked', label: `Khác loại (${blockedPairs.length})` });
  }

  if (!tabs.some((t) => t.id === state.screenTab)) {
    state.screenTab = tabs[0].id;
  }

  tabsEl.innerHTML = tabs
    .map((t) => `<button type="button" class="pill${state.screenTab === t.id ? ' active' : ''}" data-stab="${t.id}">${esc(t.label)}</button>`)
    .join('');

  const showSort = state.screenTab === 'matches' || state.screenTab === 'all';
  sortRow.classList.toggle('hidden', !showSort);
  document.querySelectorAll('#screen-sort-row .sort-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.sort === state.sortBy);
  });

  const targetPriceNum = state.scanData?.target?.price_num || parsePriceNum(state.activeTarget?.price);

  if (state.screenTab === 'matches') {
    const list = sortList(matched);
    const li = state.scanData?.lake_ingested;
    const learnNote = li && li.enabled
      ? (li.auto_retrain_triggered
        ? ` · Đã nạp ${li.lake_total} SP & đang tự học nâng cấp AI!`
        : (li.items_added > 0 || li.pairs_added > 0
          ? ` · Đã tự nạp +${li.items_added} SP, +${li.pairs_added} cặp học`
          : ` · Kho học: ${li.lake_total} SP (${li.pairs_total} cặp)`))
      : '';
    $('screen-sub').textContent = `Tìm thấy ${matched.length} / ${allScored.length} shop bán cùng món${learnNote}`;
    if (!list.length) {
      container.innerHTML = `
        <div class="state-card">
          <div style="color:var(--text-primary); font-weight:500;">Chưa thấy shop nào khớp chặt trên đoạn màn hình này</div>
          <div>Bấm <strong>Gom theo nhóm</strong> hoặc <strong>Tất cả (${allScored.length})</strong>, hoặc cuộn trang Shopee xuống rồi bấm <strong>Quét lại</strong>.</div>
        </div>`;
    } else {
      container.innerHTML = list.map((it, i) => renderShopRowHtml(it, i, targetPriceNum, false)).join('');
    }
  } else if (state.screenTab === 'groups') {
    if (!state.clusterData) {
      container.innerHTML = '<div class="state-card"><span class="spinner"></span><div>Đang gom các shop giống nhau trên màn hình...</div></div>';
      return;
    }
    $('screen-sub').textContent = `Gom ${rawItems.length} tin trên màn hình → ${groups.length} nhóm trùng giá rẻ nhất`;
    if (!groups.length) {
      container.innerHTML = `
        <div class="state-card">
          <div style="color:var(--text-primary); font-weight:500;">Các sản phẩm đang hiện trên màn hình đều khác nhau</div>
          <div>Xem tab <strong>Tất cả shop (${rawItems.length})</strong> hoặc cuộn trang tải thêm rồi bấm <strong>Quét lại</strong>.</div>
        </div>`;
    } else {
      container.innerHTML = groups
        .map((g, gIdx) => {
          const pricePill = g.min_price && g.price_spread
            ? `<span class="tag tag-ok">Từ ${esc(g.min_price)} · Tiết kiệm ${esc(g.price_spread)}</span>`
            : (g.min_price ? `<span class="tag">${esc(g.min_price)}</span>` : '');
          const members = (g.items || [])
            .map((m) => `
              <a class="group-member" href="${esc(safeHttpUrl(m.page_url))}" target="_blank" rel="noopener noreferrer">
                <img class="group-thumb" src="${esc(m.image_url)}" alt="" loading="lazy">
                <div style="min-width:0;">
                  <div class="shop-title">${esc(m.title)}</div>
                  <div class="field-label">${esc(m.source || 'Shopee')}</div>
                </div>
                <div style="text-align:right;">
                  <div class="mono" style="font-size:12px; font-weight:600; color:${m.is_cheapest ? 'var(--ok)' : 'var(--text-primary)'};">${esc(m.price || '--')}</div>
                  ${m.is_cheapest ? '<span class="tag tag-ok">Rẻ nhất</span>' : ''}
                </div>
              </a>`)
            .join('');
          return `
            <div class="group-card">
              <div class="group-head">
                <div class="group-head-top">
                  <span class="tag mono">Nhóm ${gIdx + 1} · ${g.size} shop</span>
                  ${pricePill}
                </div>
                <div class="group-name" title="${esc(g.canonical_title)}">${esc(g.canonical_title)}</div>
              </div>
              <div>${members}</div>
            </div>`;
        })
        .join('');
    }
  } else if (state.screenTab === 'blocked') {
    if (state.scanData) {
      container.innerHTML = conflicts.length
        ? conflicts.map((it, i) => renderShopRowHtml(it, i, targetPriceNum, true)).join('')
        : '<div class="state-card">Không có sản phẩm cùng hãng khác loại nào bị lọc trên màn hình này.</div>';
    } else {
      container.innerHTML = blockedPairs.length
        ? blockedPairs.map((b) => `
            <div class="group-card" style="padding:8px 9px;">
              <div style="font-size:11.5px; color:var(--text-primary);">${esc(b.title_a)} <span class="tag tag-err">KHÁC LOẠI</span> ${esc(b.title_b)}</div>
              <div class="field-label" style="margin-top:3px;">${esc((b.reasons || []).join(' · '))}</div>
            </div>`).join('')
        : '<div class="state-card">Không có cặp xung đột cùng hãng nào trên màn hình này.</div>';
    }
  } else {
    const list = sortList(allScored.length ? allScored : rawItems);
    $('screen-sub').textContent = `Toàn bộ ${list.length} shop đang hiển thị trên màn hình`;
    container.innerHTML = list.map((it, i) => renderShopRowHtml(it, i, targetPriceNum, false)).join('');
  }
}

async function getAutoLearnEnabled() {
  const { autoLearnEnabled = true } = await chrome.storage.local.get({ autoLearnEnabled: true });
  return Boolean(autoLearnEnabled);
}

async function recordAutoLearnStats(lakeIngested) {
  if (!lakeIngested || !lakeIngested.enabled) return;
  const badge = $('auto-learn-count');
  if (badge) {
    badge.textContent = lakeIngested.auto_retrain_triggered
      ? 'Đang tự học!'
      : `${lakeIngested.lake_total} SP · ${lakeIngested.pairs_total} cặp`;
    badge.className = 'tag mono tag-ok';
  }
  await chrome.storage.local.set({ autoLearnedCount: Number(lakeIngested.lake_total || 0) });
}

async function runAutoScreenAnalysis(forceClusterOnly = false) {
  const items = state.extracted.batch_items || [];
  if (!state.serverReady || items.length < 2) return;

  $('screen-results').innerHTML = '<div class="state-card"><span class="spinner"></span><div>Đang quét tất cả shop trên màn hình bằng NAM-PM v2...</div></div>';
  $('screen-title').textContent = `${items.length} shop trên màn hình ${state.extracted.source}`;
  const saveToLake = await getAutoLearnEnabled();

  try {
    if (!forceClusterOnly && state.activeTarget?.id) {
      $('active-target-box').classList.remove('hidden');
      $('active-target-title').textContent = state.activeTarget.title;
      const res = await fetch(`${state.serverUrl}/api/scan-page`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_id: state.activeTarget.id,
          items,
          save_to_catalog: false,
          save_to_lake: saveToLake,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Quét màn hình thất bại');
      state.scanData = data;
      state.clusterData = null;
      state.screenTab = data.matched_count > 0 ? 'matches' : 'all';
      await recordAutoLearnStats(data.lake_ingested);
    } else {
      $('active-target-box').classList.add('hidden');
      const res = await fetch(`${state.serverUrl}/api/cluster/live-items`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items, save_to_lake: saveToLake }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Gom nhóm thất bại');
      state.scanData = null;
      state.clusterData = data;
      state.screenTab = (data.clusters && data.clusters.length > 0) ? 'groups' : 'all';
      await recordAutoLearnStats(data.lake_ingested);
    }
    renderScreenResults();
  } catch (err) {
    $('screen-results').innerHTML = `<div class="state-card" style="color:#f28b8f;">${esc(err.message)}</div>`;
  }
}

async function ensureScreenGroupsLoaded() {
  if (state.clusterData) {
    renderScreenResults();
    return;
  }
  state.screenTab = 'groups';
  renderScreenResults();
  try {
    const res = await fetch(`${state.serverUrl}/api/cluster/live-items`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ items: state.extracted.batch_items || [] }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Không thể gom nhóm');
    state.clusterData = data;
    renderScreenResults();
  } catch (err) {
    $('screen-results').innerHTML = `<div class="state-card" style="color:#f28b8f;">${esc(err.message)}</div>`;
  }
}

async function saveCurrentProduct(slot = 'target') {
  let title = $('prod-title').value.trim();
  const variant = $('prod-variant').value.trim();
  if (variant && !title.toLowerCase().includes(variant.toLowerCase())) {
    title = `${title} [Phân loại: ${variant}]`.trim();
  }
  const res = await fetch(`${state.serverUrl}/api/clips`, {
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
  if (!res.ok) throw new Error(data.detail || 'Không lưu được sản phẩm');
  await chrome.runtime.sendMessage({ type: 'CLIP_SENT' });
  return data;
}

async function runInstantMatchesForSingleProduct() {
  if (!state.serverReady) return;
  const title = $('prod-title').value.trim();
  if (!title) return;

  const sec = $('instant-matches-sec');
  const listEl = $('instant-matches-list');
  sec.classList.remove('hidden');
  listEl.innerHTML = '<div class="state-card"><span class="spinner"></span><div>Đang tìm shop tương tự trên trang & kho cục bộ...</div></div>';

  try {
    const saved = await saveCurrentProduct('search');
    const targetObj = saved.clip;
    const targetPriceNum = parsePriceNum(state.extracted.price);

    // 1. If the product page already shows "Sản phẩm tương tự" cards below, score them strictly (same brand + same SKU!)
    const pageCards = state.extracted.batch_items || [];
    let combined = [];
    let filteredOtherBrands = 0;

    if (pageCards.length >= 2 && targetObj?.id) {
      const saveToLake = await getAutoLearnEnabled();
      const sRes = await fetch(`${state.serverUrl}/api/scan-page`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_id: targetObj.id,
          items: pageCards,
          save_to_catalog: false,
          save_to_lake: saveToLake,
        }),
      });
      if (sRes.ok) {
        const sData = await sRes.json();
        state.singleScanData = sData;
        await recordAutoLearnStats(sData.lake_ingested);
        const allPage = sData.results || [];
        const exactPage = allPage.filter((r) => r.is_exact_match === true || r.is_match === true);
        filteredOtherBrands = allPage.length - exactPage.length;
        combined.push(...exactPage);
      }
    }

    // 2. Also include exact matching shops from local live catalog (if any)
    for (const qm of saved.quick_matches || []) {
      if (qm.is_match && !qm.sku_audit?.has_conflict) {
        combined.push(qm);
      }
    }

    // Deduplicate by title+url and sort cheapest first
    const seen = new Set();
    combined = combined.filter((it) => {
      const k = `${(it.title || '').toLowerCase().slice(0, 40)}|${it.page_url || ''}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
    combined = sortList(combined);

    if (combined.length > 0) {
      $('instant-matches-title').textContent = `Tìm thấy ngay ${combined.length} shop bán cùng sản phẩm (giá rẻ nhất)`;
      listEl.innerHTML = combined.map((it, i) => renderShopRowHtml(it, i, targetPriceNum, false)).join('');
    } else {
      $('instant-matches-title').textContent = filteredOtherBrands > 0
        ? `Đã lọc bỏ ${filteredOtherBrands} sản phẩm khác hãng / khác loại trên trang này`
        : 'Chưa thấy shop cùng sản phẩm trên trang này';
      listEl.innerHTML = `
        <div class="state-card">
          <div>Mục gợi ý dưới trang sản phẩm chủ yếu là <strong>hãng khác</strong> (đã được NAM-PM lọc bỏ để tránh nhầm).</div>
          <div>Hãy bấm nút <strong>Tìm tất cả shop Shopee</strong> ở trên để mở danh sách toàn bộ shop bán đúng món này!</div>
        </div>`;
    }
  } catch (err) {
    listEl.innerHTML = `<div class="state-card" style="color:#f28b8f;">${esc(err.message)}</div>`;
  }
}

async function launchOneClickShopList(platform) {
  if (!state.serverReady) {
    await checkServer();
    if (!state.serverReady) return;
  }
  const rawTitle = $('prod-title').value.trim();
  if (!rawTitle) {
    setStatus('Chưa đọc được tên sản phẩm.', 'err');
    return;
  }
  $('btn-find-shopee').disabled = true;
  $('btn-find-lazada').disabled = true;
  setStatus(`Đang lưu mẫu chuẩn và mở danh sách shop trên ${platform}...`);

  try {
    const saved = await saveCurrentProduct('target');
    const kw = buildCleanSearchKeyword(rawTitle);
    const searchUrl =
      platform === 'Shopee'
        ? `https://shopee.vn/search?keyword=${encodeURIComponent(kw)}`
        : `https://www.lazada.vn/catalog/?q=${encodeURIComponent(kw)}`;

    await chrome.runtime.sendMessage({
      type: 'START_CROSS_SEARCH',
      platform,
      keyword: kw,
      searchUrl,
      target: {
        id: saved.clip.id,
        title: saved.clip.title,
        price: saved.clip.price,
        price_num: parsePriceNum(saved.clip.price),
        image_url: saved.clip.image_url,
        image_data: state.extracted.image_data || '',
      },
    });
    window.close();
  } catch (err) {
    setStatus(err.message || 'Không thể mở trang tìm kiếm.', 'err');
    $('btn-find-shopee').disabled = false;
    $('btn-find-lazada').disabled = false;
  }
}

async function pinDrawerToShopee(useSingleData = false) {
  if (!state.tabId) return;
  const payload = useSingleData
    ? {
        type: 'OPEN_OVERLAY_WITH_DATA',
        target: state.singleScanData?.target || null,
        scanData: state.singleScanData,
        clusterData: null,
        rawItems: state.extracted.batch_items || [],
        mode: 'matches',
      }
    : {
        type: 'OPEN_OVERLAY_WITH_DATA',
        target: state.scanData?.target || state.activeTarget,
        scanData: state.scanData,
        clusterData: state.clusterData,
        rawItems: state.extracted.batch_items || [],
        mode: state.screenTab,
      };
  try {
    await chrome.tabs.sendMessage(state.tabId, payload);
    window.close();
  } catch {
    try {
      await chrome.scripting.executeScript({
        target: { tabId: state.tabId },
        files: ['content_overlay.js'],
      });
      await chrome.tabs.sendMessage(state.tabId, payload);
      window.close();
    } catch {
      setStatus('Không thể ghim bảng nổi lên tab này. Hãy thử trên trang Shopee, Lazada hoặc Tiki.', 'err');
    }
  }
}

async function extractAndBoot() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    state.tabId = tab?.id || null;
    if (!tab?.id || !tab.url || !tab.url.startsWith('http')) {
      setStatus('Hãy mở một trang Shopee, Lazada hoặc Tiki rồi bấm lại icon NAM-PM.', 'err');
      return;
    }

    const results = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: scrapeActivePage,
    });
    const data = results?.[0]?.result;
    if (!data) {
      setStatus('Không đọc được nội dung trang hiện tại.', 'err');
      return;
    }
    state.extracted = data;

    if (data.is_search_page && data.batch_items.length >= 3) {
      $('screen-mode').classList.remove('hidden');
      $('single-mode').classList.add('hidden');
      await runAutoScreenAnalysis(false);
    } else {
      $('screen-mode').classList.add('hidden');
      $('single-mode').classList.remove('hidden');

      $('prod-source').textContent = data.source || 'Trình duyệt';
      $('prod-price').textContent = data.price || '';
      $('prod-title').value = data.title || '';
      // Leave variant blank by default so we find ALL shops selling this product across all colors/variants!
      $('prod-variant').value = '';

      const vNote = $('variants-found-note');
      if (data.available_variants?.length >= 2) {
        const cleanVars = data.available_variants.filter((v) => !/^(Decrease|Increase)$/i.test(v));
        if (cleanVars.length >= 2) {
          vNote.classList.remove('hidden');
          vNote.textContent = `Đang tìm mọi phân loại (${cleanVars.length} loại: ${cleanVars.slice(0, 4).join(', ')}${cleanVars.length > 4 ? '...' : ''})`;
        } else {
          vNote.classList.add('hidden');
        }
      } else {
        vNote.classList.add('hidden');
      }

      const imgSrc = data.image_data || data.image_url;
      if (imgSrc) $('prod-img').src = imgSrc;

      await runInstantMatchesForSingleProduct();
    }
  } catch {
    setStatus('Không thể đọc tab này. Hãy mở trang Shopee / Lazada / Tiki rồi thử lại.', 'err');
  }
}

async function saveAndConnectServer(rawUrl, isReset = false) {
  const normalized = normalizeServerUrl(rawUrl);
  try {
    const parsed = new URL(normalized);
    if (!['http:', 'https:'].includes(parsed.protocol)) {
      throw new Error('Chỉ hỗ trợ địa chỉ http:// hoặc https://');
    }
    if (chrome.permissions?.request) {
      try {
        await chrome.permissions.request({ origins: [`${parsed.origin}/*`] });
      } catch {
        // Already granted in host_permissions or browser skipped prompt
      }
    }
  } catch (err) {
    setServerPanelMsg(`Địa chỉ không hợp lệ: ${err.message}`, 'err');
    return;
  }

  state.serverUrl = normalized;
  await chrome.storage.local.set({ serverUrl: normalized, userCustomServer: !isReset });
  syncServerUiBadges();
  setServerPanelMsg('Đang kiểm tra kết nối tới máy chủ...', '');
  const ok = await checkServer();
  if (ok) {
    setServerPanelMsg(`Đã kết nối tới ${normalized}. Mọi lượt lướt Shopee/Lazada sẽ tự gửi về đây!`, 'ok');
    await extractAndBoot();
  } else {
    setServerPanelMsg(`Đã lưu ${normalized} nhưng chưa kết nối được — kiểm tra máy chủ đang mở.`, 'err');
  }
}

async function init() {
  await loadStoredServerUrl();

  $('toggle-server-btn').addEventListener('click', () => {
    const panel = $('server-panel');
    const isHidden = panel.classList.toggle('hidden');
    $('toggle-server-btn').classList.toggle('active', !isHidden);
    if (!isHidden) {
      $('server-url-input').focus();
      $('server-url-input').select();
    }
  });
  $('btn-save-server').addEventListener('click', () => {
    saveAndConnectServer($('server-url-input').value);
  });
  $('server-url-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      saveAndConnectServer($('server-url-input').value);
    }
  });
  $('btn-reset-server').addEventListener('click', async () => {
    await chrome.storage.local.set({ userCustomServer: false });
    setServerPanelMsg('Đang tự động tìm máy chủ nhóm...', '');
    const dResp = await chrome.runtime.sendMessage({ type: 'DISCOVER_SERVER', force: true });
    const nextUrl = (dResp?.ok && dResp.serverUrl) ? dResp.serverUrl : (state.bundledDefaultUrl || DEFAULT_SERVER_URL);
    await saveAndConnectServer(nextUrl, true);
  });

  $('open-workbench-btn').addEventListener('click', async () => {
    await chrome.tabs.create({ url: state.serverUrl });
  });
  $('btn-find-shopee').addEventListener('click', () => launchOneClickShopList('Shopee'));
  $('btn-find-lazada').addEventListener('click', () => launchOneClickShopList('Lazada'));
  $('btn-pin-overlay').addEventListener('click', () => pinDrawerToShopee(false));
  $('btn-pin-single-overlay').addEventListener('click', () => pinDrawerToShopee(true));
  $('btn-rescan-screen').addEventListener('click', async () => {
    await extractAndBoot();
  });
  $('btn-clear-target').addEventListener('click', async () => {
    state.activeTarget = null;
    await runAutoScreenAnalysis(true);
  });

  $('screen-tabs').addEventListener('click', async (e) => {
    const btn = e.target.closest('button[data-stab]');
    if (!btn) return;
    state.screenTab = btn.dataset.stab;
    if (state.screenTab === 'groups' && !state.clusterData) {
      await ensureScreenGroupsLoaded();
    } else {
      renderScreenResults();
    }
  });

  $('screen-sort-row').addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-sort]');
    if (!btn) return;
    state.sortBy = btn.dataset.sort;
    renderScreenResults();
  });

  $('btn-slot-a').addEventListener('click', async () => {
    if (!state.serverReady) return;
    try {
      const data = await saveCurrentProduct('A');
      await chrome.tabs.create({ url: resolveWorkbenchUrl(data.workbench_url) });
    } catch (err) {
      setStatus(err.message, 'err');
    }
  });

  $('btn-slot-b').addEventListener('click', async () => {
    if (!state.serverReady) return;
    try {
      const data = await saveCurrentProduct('B');
      await chrome.tabs.create({ url: resolveWorkbenchUrl(data.workbench_url) });
    } catch (err) {
      setStatus(err.message, 'err');
    }
  });

  $('btn-open-cluster').addEventListener('click', async () => {
    if (state.serverReady && state.extracted.batch_items?.length >= 2) {
      try {
        await fetch(`${state.serverUrl}/api/clips/batch`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ items: state.extracted.batch_items }),
        });
      } catch {
        // continue opening Workbench
      }
    }
    await chrome.tabs.create({ url: `${state.serverUrl}/?view=cluster&src=clips` });
  });

  // Safe Opt-In Passive Auto-Learning toggle (stored in chrome.storage.local)
  const autoCb = $('toggle-auto-learn');
  const autoBadge = $('auto-learn-count');
  const syncAutoLearnUi = async () => {
    const { autoLearnEnabled = true, autoLearnedCount = 0 } = await chrome.storage.local.get({
      autoLearnEnabled: true,
      autoLearnedCount: 0,
    });
    if (autoCb) autoCb.checked = Boolean(autoLearnEnabled);
    if (autoBadge) {
      autoBadge.textContent = autoLearnEnabled
        ? (autoLearnedCount > 0 ? `+${autoLearnedCount} SP` : 'Đang bật')
        : 'Đang tắt';
      autoBadge.className = `tag mono${autoLearnEnabled ? ' tag-ok' : ''}`;
    }
  };
  if (autoCb) {
    autoCb.addEventListener('change', async () => {
      await chrome.storage.local.set({ autoLearnEnabled: autoCb.checked });
      await syncAutoLearnUi();
    });
  }
  await syncAutoLearnUi();

  await checkServer();
  await extractAndBoot();
}

init();
