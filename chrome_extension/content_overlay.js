(() => {
  'use strict';

  // Prevent double injection
  if (window.__NAMPM_OVERLAY_LOADED__) return;
  window.__NAMPM_OVERLAY_LOADED__ = true;

  const DEFAULT_SERVER_URL = 'http://127.0.0.1:8000';
  let activeServerUrl = DEFAULT_SERVER_URL;
  const HOST_ID = 'nampm-shopper-overlay-host';

  function normalizeServerUrl(raw) {
    let s = String(raw || '').trim();
    if (!s) return DEFAULT_SERVER_URL;
    if (!/^https?:\/\//i.test(s)) {
      const isLocalLike = /^(127\.|localhost|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(s);
      s = `${isLocalLike ? 'http' : 'https'}://${s}`;
    }
    return s.replace(/\/+$/, '');
  }

  async function refreshServerUrl() {
    try {
      const resp = await chrome.runtime.sendMessage({ type: 'GET_SERVER_URL' });
      if (resp?.ok && resp.serverUrl) {
        activeServerUrl = normalizeServerUrl(resp.serverUrl);
      } else {
        const { serverUrl = DEFAULT_SERVER_URL } = await chrome.storage.local.get({ serverUrl: DEFAULT_SERVER_URL });
        activeServerUrl = normalizeServerUrl(serverUrl);
      }
    } catch {
      activeServerUrl = DEFAULT_SERVER_URL;
    }
    if (shadowRoot) {
      const link = shadowRoot.getElementById('ov-workbench-link');
      if (link) link.href = `${activeServerUrl}/?view=cluster&src=clips`;
    }
    return activeServerUrl;
  }

  if (chrome.storage?.onChanged) {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area === 'local' && changes.serverUrl) {
        activeServerUrl = normalizeServerUrl(changes.serverUrl.newValue);
        if (shadowRoot) {
          const link = shadowRoot.getElementById('ov-workbench-link');
          if (link) link.href = `${activeServerUrl}/?view=cluster&src=clips`;
        }
      }
    });
  }

  const overlayState = {
    open: false,
    minimized: false,
    loading: false,
    error: '',
    mode: 'matches', // 'matches' | 'groups' | 'blocked' | 'all'
    sortBy: 'price', // 'price' | 'score'
    target: null,
    scanData: null,
    clusterData: null,
    rawItems: [],
  };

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

  function cleanText(s) {
    return (s || '').replace(/\s+/g, ' ').trim();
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

  function cleanShopeeTitle(raw) {
    let s = cleanText(raw);
    if (!s) return '';
    // Strip Shopee card UI badges/prices/sold strings glued onto container text
    s = s.replace(/\s*(?:Rẻ Vô Địch|Đang bán chạy|Mua kèm deal sốc|Flash Sale|Freeship\s*Xtra|Shop Yêu Thích|Yêu thích\+|Giảm\s*\d+%|Đã bán\s*[\d.,]+).*$/i, '');
    s = s.replace(/\s*[₫đ]\s*[\d.,]{4,}.*$/i, '');
    s = s.replace(/\s*[\d.,]{4,}\s*[₫đ].*$/i, '');
    s = s.replace(/\s*[\d.,]+\s*[kKmM]?\+?\s*đã bán.*$/i, '');
    return cleanText(s);
  }

  function scrapeVisibleProducts() {
    const host = window.location.hostname.toLowerCase();
    let source = host.replace(/^www\./, '');
    if (host.includes('shopee')) source = 'Shopee';
    else if (host.includes('lazada')) source = 'Lazada';
    else if (host.includes('tiki')) source = 'Tiki';

    const items = [];
    const seen = new Set();
    const curUrlNoQuery = window.location.href.split('?')[0];

    const BAD_TITLE_RE = /^(Đã bán|Yêu thích|Mall|Giảm|Rẻ vô địch|Flash Sale|Shop Yêu Thích|Tài trợ|Đang bán chạy|Mua kèm|Freeship|Miễn phí|Trả góp|TP\.\s*Hồ Chí Minh|Hà Nội|Đà Nẵng|Nước ngoài|Quốc tế|\d+[,.]?\d*\s*[kKmM]?\+?\s*đã bán)/i;

    // Collect candidate links from known marketplace item containers + general product links
    const linkSet = new Set();
    const containerNodes = document.querySelectorAll(
      'li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"], a[href*="-i."], a[href*="/product/"], a[href*="/products/"], a[href*=".html"]'
    );
    for (const node of containerNodes) {
      if (node.closest(`#${HOST_ID}`)) continue;
      const a = node.tagName === 'A' ? node : node.querySelector('a[href]');
      if (a && a.href) linkSet.add(a);
    }

    for (const a of linkSet) {
      const link = a.href || '';
      if (!link.startsWith('http')) continue;
      if (link.split('?')[0] === curUrlNoQuery) continue;

      const looksLikeProductLink =
        /-i\.\d+\.\d+/i.test(link) ||
        link.includes('-i.') ||
        link.includes('/products/') ||
        link.includes('/product/') ||
        /-p\d+\.html/i.test(link) ||
        a.getAttribute('data-sqe') === 'link' ||
        Boolean(a.closest('li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"]'));
      if (!looksLikeProductLink) continue;

      // CRITICAL FIX: Shopee search links use `class="contents"` (display: contents -> rect is 0x0!).
      // Always resolve the real surrounding card element for size/text/image inspection.
      const aRect = a.getBoundingClientRect();
      const cardEl =
        a.closest('li.shopee-search-item-result__item, [data-sqe="item"], [data-qa-locator="product-item"], [role="listitem"], article') ||
        (aRect.width >= 100 && aRect.height >= 120 ? a : a.firstElementChild || a.parentElement);
      if (!cardEl) continue;

      const cardStyle = window.getComputedStyle(cardEl);
      if (cardStyle.display === 'none' || cardStyle.visibility === 'hidden') continue;
      const cardRect = cardEl.getBoundingClientRect();
      if (cardRect.width > 0 && cardRect.width < 90) continue;

      // Find best product image (NEVER drop lazy-loaded cards below the fold!)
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
        // Only skip explicitly tiny decoded icons; allow naturalWidth===0 (lazy below fold)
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

      // Extract clean product title (prefer img.alt or leaf/line-clamp title, never price+sold wrapper!)
      let title = '';
      if (bestImg && bestImg.alt) {
        const altClean = cleanShopeeTitle(bestImg.alt);
        if (altClean.length >= 12 && !BAD_TITLE_RE.test(altClean)) {
          title = altClean;
        }
      }
      if (!title || title.length < 18) {
        const titleNodes = cardEl.querySelectorAll('[data-sqe="name"], [class*="line-clamp"], h2, h3, div, span, p');
        for (const el of titleNodes) {
          if (el.children.length > 1) continue;
          const rawT = el.getAttribute('title') || el.textContent || '';
          if (/[₫đ]\s*[\d.,]{4,}|[\d.,]{4,}\s*[₫đ]/i.test(rawT) && !el.matches('[class*="line-clamp"], [data-sqe="name"]')) {
            continue;
          }
          const t = cleanShopeeTitle(rawT);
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
      if (!seen.has(key)) {
        seen.add(key);
        items.push({
          title: title.slice(0, 180),
          image_url: imgUrl,
          price,
          price_num: parsePriceNum(price),
          sold,
          source,
          page_url: link,
        });
      }
      if (items.length >= 60) break;
    }

    return { source, items };
  }

  async function apiCall(method, path, body) {
    const resp = await chrome.runtime.sendMessage({
      type: 'API_REQUEST',
      method,
      path,
      body,
    });
    if (!resp || !resp.ok) {
      throw new Error(resp?.error || 'Không kết nối được tới máy chủ NAM-PM đã cấu hình.');
    }
    return resp.data;
  }

  /* ==================== SHADOW DOM DRAWER ==================== */
  let shadowRoot = null;

  function ensureOverlayRoot() {
    let host = document.getElementById(HOST_ID);
    if (host && shadowRoot) return shadowRoot;

    host = document.createElement('div');
    host.id = HOST_ID;
    host.style.cssText = 'position:fixed; top:0; right:0; z-index:2147483646; pointer-events:none; font-family:Segoe UI,system-ui,-apple-system,sans-serif;';
    shadowRoot = host.attachShadow({ mode: 'open' });

    shadowRoot.innerHTML = `
      <style>
        *, *::before, *::after { box-sizing: border-box; }
        :host { all: initial; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
        .mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-variant-numeric: tabular-nums; }
        .hidden { display: none !important; }

        .mini-pill {
          pointer-events: auto;
          position: fixed;
          right: 16px;
          bottom: 22px;
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 10px 14px;
          border-radius: 999px;
          background: #141415;
          color: #ededed;
          border: 1px solid rgba(226, 88, 34, 0.55);
          box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
          font-size: 13px;
          font-weight: 500;
          cursor: pointer;
        }
        .mini-pill:hover { background: #1e1e21; }
        .mini-dot { width: 8px; height: 8px; border-radius: 50%; background: #e25822; }

        .drawer {
          pointer-events: auto;
          position: fixed;
          top: 12px;
          right: 12px;
          bottom: 12px;
          width: min(412px, calc(100vw - 24px));
          display: flex;
          flex-direction: column;
          border-radius: 14px;
          background: #141415;
          color: #ededed;
          border: 1px solid rgba(237, 237, 237, 0.14);
          box-shadow: 0 24px 64px rgba(0, 0, 0, 0.62);
          overflow: hidden;
          font-size: 13px;
          line-height: 1.42;
        }

        .head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          padding: 12px 14px;
          background: #0f0f10;
          border-bottom: 1px solid rgba(237, 237, 237, 0.1);
        }
        .brand { display: flex; align-items: center; gap: 9px; min-width: 0; }
        .brand-mark {
          width: 26px; height: 26px; border-radius: 7px;
          background: #232325; border: 1px solid rgba(237, 237, 237, 0.12);
          display: grid; place-items: center; flex-shrink: 0;
        }
        .brand-title { font-size: 13px; font-weight: 600; color: #ededed; }
        .brand-sub { font-size: 11px; color: #a4a4ab; }
        .head-btns { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }

        .btn {
          display: inline-flex; align-items: center; justify-content: center; gap: 5px;
          height: 28px; padding: 0 10px; border-radius: 7px;
          font: inherit; font-size: 12px; font-weight: 500;
          cursor: pointer; border: 1px solid rgba(237, 237, 237, 0.12);
          background: #232325; color: #ededed;
        }
        .btn:hover { background: #2c2c30; }
        .btn-primary { background: #ededed; color: #141415; border-color: transparent; }
        .btn-primary:hover { background: #dcdce0; }
        .btn-ghost { background: transparent; color: #a4a4ab; }
        .btn-ghost:hover { background: #232325; color: #ededed; }

        .target-bar {
          display: flex; align-items: center; gap: 10px;
          padding: 9px 14px;
          background: #19191b;
          border-bottom: 1px solid rgba(237, 237, 237, 0.08);
        }
        .target-thumb {
          width: 38px; height: 38px; border-radius: 6px; object-fit: cover;
          background: #0f0f10; border: 1px solid rgba(237, 237, 237, 0.1); flex-shrink: 0;
        }
        .target-info { min-width: 0; flex: 1; }
        .target-k { font-size: 10.5px; color: #8e8e96; }
        .target-t {
          font-size: 12px; font-weight: 500; color: #ededed;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }

        .controls {
          display: flex; flex-direction: column; gap: 8px;
          padding: 10px 14px;
          border-bottom: 1px solid rgba(237, 237, 237, 0.08);
          background: #161618;
        }
        .tab-row { display: flex; flex-wrap: wrap; gap: 6px; }
        .pill {
          padding: 5px 9px; border-radius: 6px;
          background: #232325; border: 1px solid rgba(237, 237, 237, 0.1);
          color: #a4a4ab; font: inherit; font-size: 11.5px; font-weight: 500;
          cursor: pointer;
        }
        .pill:hover { color: #ededed; border-color: rgba(237, 237, 237, 0.22); }
        .pill.active {
          background: rgba(226, 88, 34, 0.14);
          border-color: rgba(226, 88, 34, 0.55);
          color: #ededed;
        }
        .sort-row {
          display: flex; align-items: center; justify-content: space-between;
          gap: 8px; font-size: 11.5px; color: #a4a4ab;
        }
        .sort-btns { display: inline-flex; gap: 4px; }
        .sort-btn {
          padding: 3px 8px; border-radius: 5px;
          background: transparent; border: 1px solid rgba(237, 237, 237, 0.1);
          color: #a4a4ab; font: inherit; font-size: 11px; cursor: pointer;
        }
        .sort-btn.active { background: #2c2c30; color: #ededed; border-color: rgba(237, 237, 237, 0.24); }

        .content {
          flex: 1;
          overflow-y: auto;
          padding: 10px 14px;
          display: flex;
          flex-direction: column;
          gap: 8px;
        }

        .shop-card {
          display: grid;
          grid-template-columns: 22px 52px minmax(0, 1fr);
          gap: 10px;
          align-items: center;
          padding: 9px 10px;
          border-radius: 10px;
          background: #19191b;
          border: 1px solid rgba(237, 237, 237, 0.09);
          text-decoration: none;
          color: inherit;
          transition: border-color 140ms ease, background-color 140ms ease;
        }
        .shop-card:hover {
          border-color: rgba(237, 237, 237, 0.28);
          background: #212124;
        }
        .shop-card.is-best {
          border-color: rgba(76, 195, 138, 0.42);
          background: rgba(76, 195, 138, 0.05);
        }
        .rank { font-size: 11.5px; color: #8e8e96; font-weight: 500; text-align: center; }
        .shop-card.is-best .rank { color: #4cc38a; }
        .thumb {
          width: 52px; height: 52px; border-radius: 7px; object-fit: cover;
          background: #0f0f10; border: 1px solid rgba(237, 237, 237, 0.08);
        }
        .info { min-width: 0; display: flex; flex-direction: column; gap: 4px; }
        .title {
          font-size: 12.5px; font-weight: 500; color: #ededed; line-height: 1.34;
          display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
        }
        .bottom-line {
          display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px;
        }
        .price { font-size: 13.5px; font-weight: 600; color: #ededed; }
        .shop-card.is-best .price { color: #4cc38a; }
        .badges { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 5px; }
        .tag {
          display: inline-flex; align-items: center;
          padding: 2px 6px; border-radius: 4px;
          font-size: 10.5px; font-weight: 500;
          background: #232325; border: 1px solid rgba(237, 237, 237, 0.1);
          color: #a4a4ab;
        }
        .tag-ok { background: rgba(76, 195, 138, 0.14); border-color: rgba(76, 195, 138, 0.35); color: #4cc38a; }
        .tag-err { background: rgba(229, 72, 77, 0.14); border-color: rgba(229, 72, 77, 0.35); color: #f28b8f; }
        .tag-warn { background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.35); color: #f5b942; }

        .group-box {
          border-radius: 10px;
          background: #19191b;
          border: 1px solid rgba(237, 237, 237, 0.1);
          overflow: hidden;
        }
        .group-head {
          padding: 8px 10px;
          background: #111113;
          border-bottom: 1px solid rgba(237, 237, 237, 0.08);
          display: flex; flex-direction: column; gap: 4px;
        }
        .group-head-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
        .group-name {
          font-size: 12px; font-weight: 500; color: #ededed;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        }
        .group-members { display: flex; flex-direction: column; }
        .group-member {
          display: grid; grid-template-columns: 40px minmax(0, 1fr) auto;
          gap: 8px; align-items: center;
          padding: 7px 10px; text-decoration: none; color: inherit;
          border-bottom: 1px solid rgba(237, 237, 237, 0.06);
        }
        .group-member:last-child { border-bottom: 0; }
        .group-member:hover { background: #232325; }
        .group-thumb { width: 40px; height: 40px; border-radius: 5px; object-fit: cover; background: #0f0f10; }

        .state-box {
          padding: 22px 14px; text-align: center;
          border-radius: 10px; background: #19191b; border: 1px solid rgba(237, 237, 237, 0.08);
          color: #a4a4ab; display: flex; flex-direction: column; align-items: center; gap: 8px;
        }
        .spinner {
          width: 22px; height: 22px; border-radius: 50%;
          border: 2px solid rgba(237, 237, 237, 0.18); border-top-color: #e25822;
          animation: spin 0.8s linear infinite;
        }
        @keyframes spin { to { transform: rotate(360deg); } }

        .foot {
          display: flex; align-items: center; justify-content: space-between; gap: 8px;
          padding: 10px 14px;
          background: #0f0f10;
          border-top: 1px solid rgba(237, 237, 237, 0.1);
          font-size: 11.5px; color: #a4a4ab;
        }
        .foot a { color: #ededed; text-decoration: underline; }
      </style>

      <button type="button" class="mini-pill hidden" id="ov-mini-pill">
        <span class="mini-dot"></span>
        <span id="ov-mini-text">NAM-PM · Danh sách shop</span>
      </button>

      <aside class="drawer hidden" id="ov-drawer" aria-label="Danh sách shop tương tự NAM-PM">
        <div class="head">
          <div class="brand">
            <div class="brand-mark" aria-hidden="true">
              <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
                <rect x="2" y="2" width="5" height="5" rx="1.2" stroke="#ededed" stroke-width="1.4"/>
                <rect x="9" y="9" width="5" height="5" rx="1.2" stroke="#e25822" stroke-width="1.4"/>
                <path d="M7 4.5H10.5C11.05 4.5 11.5 4.95 11.5 5.5V9" stroke="#a4a4ab" stroke-width="1.3" stroke-linecap="round"/>
              </svg>
            </div>
            <div style="min-width:0;">
              <div class="brand-title">Danh sách shop tương tự</div>
              <div class="brand-sub" id="ov-sub">NAM-PM v2 · Xếp theo giá rẻ nhất</div>
            </div>
          </div>
          <div class="head-btns">
            <button type="button" class="btn btn-ghost" id="ov-rescan-btn" title="Quét lại sau khi cuộn trang tải thêm shop">Quét thêm</button>
            <button type="button" class="btn btn-ghost" id="ov-min-btn" title="Thu gọn">—</button>
            <button type="button" class="btn btn-ghost" id="ov-close-btn" title="Đóng">×</button>
          </div>
        </div>

        <div class="target-bar hidden" id="ov-target-bar">
          <img class="target-thumb" id="ov-target-img" alt="">
          <div class="target-info">
            <div class="target-k" id="ov-target-k">Đang tìm shop bán cùng sản phẩm:</div>
            <div class="target-t" id="ov-target-t"></div>
          </div>
          <span class="tag mono" id="ov-target-price"></span>
        </div>

        <div class="controls" id="ov-controls">
          <div class="tab-row" id="ov-tabs"></div>
          <div class="sort-row" id="ov-sort-row">
            <span id="ov-caption">Chọn 1 shop bên dưới để mở thẳng trang mua</span>
            <div class="sort-btns">
              <button type="button" class="sort-btn active" data-sort="price">Giá rẻ nhất</button>
              <button type="button" class="sort-btn" data-sort="score">Giống nhất</button>
            </div>
          </div>
        </div>

        <div class="content" id="ov-content"></div>

        <div class="foot">
          <span id="ov-foot-stat">AI NAM-PM v2</span>
          <a id="ov-workbench-link" href="${esc(activeServerUrl)}/?view=cluster&src=clips" target="_blank" rel="noopener noreferrer">Mở Workbench phân tích sâu</a>
        </div>
      </aside>
    `;

    document.documentElement.appendChild(host);

    shadowRoot.getElementById('ov-close-btn').addEventListener('click', () => {
      overlayState.open = false;
      overlayState.minimized = false;
      renderOverlay();
    });
    shadowRoot.getElementById('ov-min-btn').addEventListener('click', () => {
      overlayState.minimized = true;
      renderOverlay();
    });
    shadowRoot.getElementById('ov-mini-pill').addEventListener('click', () => {
      overlayState.minimized = false;
      overlayState.open = true;
      renderOverlay();
    });
    shadowRoot.getElementById('ov-rescan-btn').addEventListener('click', () => {
      runScreenScanInOverlay(overlayState.target);
    });
    shadowRoot.getElementById('ov-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-mode]');
      if (!btn) return;
      overlayState.mode = btn.dataset.mode;
      if (overlayState.mode === 'groups' && !overlayState.clusterData && overlayState.rawItems.length >= 2) {
        loadGroupsForCurrentScreen();
      } else {
        renderOverlay();
      }
    });
    shadowRoot.getElementById('ov-sort-row').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-sort]');
      if (!btn) return;
      overlayState.sortBy = btn.dataset.sort;
      renderOverlay();
    });

    return shadowRoot;
  }

  function sortItemsList(list) {
    const arr = [...list];
    if (overlayState.sortBy === 'price') {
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

  function renderShopCardHtml(item, idx, targetPriceNum, isConflict = false) {
    const pNum = item.price_num || parsePriceNum(item.price);
    const pTxt = formatVnd(pNum, item.price);
    const imgSrc = item.raw_image_url || item.image_url || '';
    const isBest = !isConflict && idx === 0 && overlayState.sortBy === 'price' && pNum;
    let savingsTag = '';
    if (!isConflict && targetPriceNum && pNum && pNum < targetPriceNum) {
      savingsTag = `<span class="tag tag-ok">Rẻ hơn ${formatVnd(targetPriceNum - pNum)}</span>`;
    } else if (isBest) {
      savingsTag = '<span class="tag tag-ok">Rẻ nhất</span>';
    }
    const tierTag = !isConflict && item.match_tier === 'similar'
      ? '<span class="tag tag-warn">Tương tự</span>'
      : '';
    const scoreTag = typeof item.nampm_prob === 'number'
      ? `<span class="tag mono">${Math.round(item.nampm_prob * 100)}% khớp</span>`
      : '';
    const conflictReason = isConflict && item.sku_audit?.conflicts?.length
      ? `<div style="font-size:11px; color:#f28b8f;">${esc(item.sku_audit.conflicts.map((c) => `${c.title}: ${c.detail}`).join(' · '))}</div>`
      : '';

    return `
      <a class="shop-card${isBest ? ' is-best' : ''}" href="${esc(safeHttpUrl(item.page_url))}" target="_blank" rel="noopener noreferrer">
        <span class="rank mono">#${idx + 1}</span>
        <img class="thumb" src="${esc(imgSrc)}" alt="" loading="lazy">
        <div class="info">
          <div class="title">${esc(item.title)}</div>
          ${conflictReason}
          <div class="bottom-line">
            <span class="price mono">${esc(pTxt)}</span>
            <span class="badges">
              ${savingsTag}
              ${tierTag}
              ${scoreTag}
              ${item.sold ? `<span class="tag">${esc(item.sold)}</span>` : ''}
            </span>
          </div>
        </div>
      </a>`;
  }

  function renderOverlay() {
    requestAnimationFrame(() => {
      const root = ensureOverlayRoot();
      const drawer = root.getElementById('ov-drawer');
      const pill = root.getElementById('ov-mini-pill');

      if (!overlayState.open) {
        drawer.classList.add('hidden');
        pill.classList.add('hidden');
        return;
      }
      if (overlayState.minimized) {
        drawer.classList.add('hidden');
        pill.classList.remove('hidden');
        const mCount = overlayState.scanData?.matched_count ?? overlayState.clusterData?.summary?.duplicate_clusters ?? overlayState.rawItems.length;
        root.getElementById('ov-mini-text').textContent = overlayState.scanData
          ? `NAM-PM · ${mCount} shop khớp`
          : `NAM-PM · ${overlayState.rawItems.length} shop trên màn hình`;
        return;
      }

      pill.classList.add('hidden');
      drawer.classList.remove('hidden');

      // Target bar
      const tBar = root.getElementById('ov-target-bar');
      const target = overlayState.scanData?.target || overlayState.target;
      if (target && target.title) {
        tBar.classList.remove('hidden');
        const imgUrl = target.image_url?.startsWith('/clipped-img')
          ? `${activeServerUrl}${target.image_url}`
          : (target.image_data || target.image_url || '');
        root.getElementById('ov-target-img').src = imgUrl;
        root.getElementById('ov-target-t').textContent = target.title;
        root.getElementById('ov-target-price').textContent = target.price || '';
      } else {
        tBar.classList.add('hidden');
      }

      const content = root.getElementById('ov-content');
      const tabsEl = root.getElementById('ov-tabs');
      const sortRow = root.getElementById('ov-sort-row');

      if (overlayState.loading) {
        tabsEl.innerHTML = '';
        sortRow.classList.add('hidden');
        content.innerHTML = `
          <div class="state-box">
            <span class="spinner"></span>
            <div style="color:#ededed; font-weight:500;">Đang đọc các shop trên màn hình và chấm NAM-PM v2...</div>
            <div style="font-size:11.5px;">Nếu Shopee yêu cầu đăng nhập hoặc xác minh, bạn cứ thao tác trên trang rồi bấm <strong>Quét thêm</strong> ở góc trên.</div>
          </div>`;
        return;
      }

      if (overlayState.error) {
        tabsEl.innerHTML = '';
        sortRow.classList.add('hidden');
        content.innerHTML = `
          <div class="state-box">
            <div style="color:#f28b8f; font-weight:500;">${esc(overlayState.error)}</div>
            <div style="font-size:11.5px;">Kiểm tra máy chủ NAM-PM đang chạy (hoặc bấm nút <strong>Máy chủ</strong> trên tiện ích để cập nhật link nhóm), rồi bấm <strong>Quét thêm</strong>.</div>
          </div>`;
        return;
      }

      const allScored = overlayState.scanData?.results || [];
      const matched = allScored.filter((r) => r.is_match);
      const conflicts = allScored.filter((r) => !r.is_match && r.sku_audit?.has_conflict);
      const groups = overlayState.clusterData?.clusters || [];
      const blockedPairs = overlayState.clusterData?.blocked_conflicts || [];

      const tabs = [];
      if (overlayState.scanData) {
        tabs.push({ id: 'matches', label: `Đúng sản phẩm (${matched.length})` });
        tabs.push({ id: 'groups', label: `Gom theo nhóm${overlayState.clusterData ? ` (${groups.length})` : ''}` });
        tabs.push({ id: 'blocked', label: `Khác loại đã lọc (${conflicts.length})` });
        tabs.push({ id: 'all', label: `Tất cả (${allScored.length})` });
      } else {
        tabs.push({ id: 'groups', label: `Nhóm giống nhau (${groups.length})` });
        tabs.push({ id: 'all', label: `Tất cả trên trang (${overlayState.rawItems.length})` });
        tabs.push({ id: 'blocked', label: `Khác loại đã tách (${blockedPairs.length})` });
      }

      if (!tabs.some((t) => t.id === overlayState.mode)) {
        overlayState.mode = tabs[0].id;
      }

      tabsEl.innerHTML = tabs
        .map((t) => `<button type="button" class="pill${overlayState.mode === t.id ? ' active' : ''}" data-mode="${t.id}">${esc(t.label)}</button>`)
        .join('');

      const showSort = overlayState.mode === 'matches' || overlayState.mode === 'all';
      sortRow.classList.toggle('hidden', !showSort);
      root.querySelectorAll('.sort-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.sort === overlayState.sortBy);
      });

      const targetPriceNum = target?.price_num || parsePriceNum(target?.price);

      if (overlayState.mode === 'matches') {
        const list = sortItemsList(matched);
        root.getElementById('ov-sub').textContent = `Tìm thấy ${matched.length} / ${allScored.length} shop bán cùng sản phẩm`;
        const li = overlayState.scanData?.lake_ingested;
        const learnTxt = li && li.enabled
          ? (li.auto_retrain_triggered
            ? ` · Đang tự học nâng cấp AI (${li.lake_total} SP)`
            : ` · Kho học: ${li.lake_total} SP (+${li.pairs_added} cặp)`)
          : '';
        root.getElementById('ov-foot-stat').textContent = `Quét ${allScored.length} shop (${overlayState.scanData?.elapsed_ms || '--'} ms)${learnTxt}`;
        if (!list.length) {
          content.innerHTML = `
            <div class="state-box">
              <div style="color:#ededed; font-weight:500;">Chưa thấy shop nào khớp chặt trên đoạn màn hình này</div>
              <div style="font-size:11.5px;">Hãy cuộn trang Shopee xuống một chút rồi bấm <strong>Quét thêm</strong>, hoặc chuyển sang tab <strong>Tất cả (${allScored.length})</strong> / <strong>Gom theo nhóm</strong> để xem toàn bộ.</div>
            </div>`;
        } else {
          content.innerHTML = list.map((it, i) => renderShopCardHtml(it, i, targetPriceNum, false)).join('');
        }
      } else if (overlayState.mode === 'groups') {
        root.getElementById('ov-sub').textContent = `Gom ${overlayState.rawItems.length} sản phẩm trên màn hình thành từng nhóm`;
        if (!overlayState.clusterData) {
          content.innerHTML = `<div class="state-box"><span class="spinner"></span><div>Đang gom nhóm tất cả shop trên màn hình...</div></div>`;
        } else if (!groups.length) {
          content.innerHTML = `
            <div class="state-box">
              <div style="color:#ededed; font-weight:500;">Chưa thấy nhóm nào có từ 2 shop trùng nhau trên đoạn này</div>
              <div style="font-size:11.5px;">Cuộn trang để tải thêm shop rồi bấm <strong>Quét thêm</strong>, hoặc xem tab <strong>Tất cả</strong>.</div>
            </div>`;
        } else {
          root.getElementById('ov-foot-stat').textContent = `${groups.length} nhóm trùng · ${overlayState.clusterData.summary?.total_ms || '--'} ms`;
          content.innerHTML = groups
            .map((g, gIdx) => {
              const spreadBadge = g.min_price && g.price_spread
                ? `<span class="tag tag-ok">Từ ${esc(g.min_price)} · Tiết kiệm ${esc(g.price_spread)}</span>`
                : (g.min_price ? `<span class="tag">${esc(g.min_price)}</span>` : '');
              const membersHtml = (g.items || [])
                .map((m) => `
                  <a class="group-member" href="${esc(safeHttpUrl(m.page_url))}" target="_blank" rel="noopener noreferrer">
                    <img class="group-thumb" src="${esc(m.image_url)}" alt="" loading="lazy">
                    <div style="min-width:0;">
                      <div class="title">${esc(m.title)}</div>
                      <div style="font-size:11px; color:#8e8e96;">${esc(m.source || 'Shopee')}</div>
                    </div>
                    <div style="text-align:right;">
                      <div class="mono" style="font-size:12.5px; color:${m.is_cheapest ? '#4cc38a' : '#ededed'}; font-weight:600;">${esc(m.price || '--')}</div>
                      ${m.is_cheapest ? '<span class="tag tag-ok">Rẻ nhất</span>' : ''}
                    </div>
                  </a>`)
                .join('');
              return `
                <div class="group-box">
                  <div class="group-head">
                    <div class="group-head-top">
                      <span class="tag mono">Nhóm ${gIdx + 1} · ${g.size} shop</span>
                      ${spreadBadge}
                    </div>
                    <div class="group-name" title="${esc(g.canonical_title)}">${esc(g.canonical_title)}</div>
                  </div>
                  <div class="group-members">${membersHtml}</div>
                </div>`;
            })
            .join('');
        }
      } else if (overlayState.mode === 'blocked') {
        if (overlayState.scanData) {
          if (!conflicts.length) {
            content.innerHTML = '<div class="state-box"><div>Không có sản phẩm cùng hãng khác loại nào bị lọc trên màn hình này.</div></div>';
          } else {
            content.innerHTML = conflicts.map((it, i) => renderShopCardHtml(it, i, targetPriceNum, true)).join('');
          }
        } else if (!blockedPairs.length) {
          content.innerHTML = '<div class="state-box"><div>Không có cặp xung đột SKU nào bị tách riêng.</div></div>';
        } else {
          content.innerHTML = blockedPairs
            .map((b) => `
              <div class="group-box" style="padding:9px 10px;">
                <div style="font-size:12px; color:#ededed;">${esc(b.title_a)} <span class="tag tag-err">KHÁC LOẠI</span> ${esc(b.title_b)}</div>
                <div style="font-size:11px; color:#a4a4ab; margin-top:4px;">${esc((b.reasons || []).join(' · '))}</div>
              </div>`)
            .join('');
        }
      } else {
        const list = sortItemsList(allScored.length ? allScored : overlayState.rawItems);
        content.innerHTML = list.map((it, i) => renderShopCardHtml(it, i, targetPriceNum, false)).join('');
      }
    });
  }

  async function loadGroupsForCurrentScreen() {
    overlayState.loading = true;
    overlayState.error = '';
    renderOverlay();
    try {
      const data = await apiCall('POST', '/api/cluster/live-items', { items: overlayState.rawItems });
      overlayState.clusterData = data;
      overlayState.mode = 'groups';
    } catch (err) {
      overlayState.error = err.message;
    } finally {
      overlayState.loading = false;
      renderOverlay();
    }
  }

  async function waitForShopCards(maxWaitMs = 10000, gentleScroll = false) {
    const start = Date.now();
    let items = [];
    while (Date.now() - start < maxWaitMs) {
      items = scrapeVisibleProducts().items;
      if (items.length >= 10) break;
      await new Promise((r) => setTimeout(r, 500));
    }
    // Gently scroll down 2 steps to hydrate Shopee lazy-loaded cards below the fold, then return to top
    if (gentleScroll && items.length >= 3 && items.length < 36) {
      const origY = window.scrollY;
      const vh = Math.max(600, window.innerHeight || 800);
      for (const mult of [1.1, 2.2, 3.2]) {
        window.scrollTo({ top: Math.round(vh * mult), behavior: 'instant' });
        await new Promise((r) => setTimeout(r, 420));
        items = scrapeVisibleProducts().items;
        if (items.length >= 42) break;
      }
      window.scrollTo({ top: origY, behavior: 'instant' });
      await new Promise((r) => setTimeout(r, 150));
      items = scrapeVisibleProducts().items;
    }
    return items;
  }

  async function runScreenScanInOverlay(target) {
    overlayState.open = true;
    overlayState.minimized = false;
    overlayState.loading = true;
    overlayState.error = '';
    overlayState.target = target || null;
    overlayState.clusterData = null;
    renderOverlay();

    try {
      const items = await waitForShopCards(target ? 10000 : 2500, true);
      overlayState.rawItems = items;
      if (items.length < 2) {
        overlayState.error = 'Chưa thấy danh sách shop trên màn hình. Hãy cuộn trang xuống hoặc chờ Shopee tải xong rồi bấm Quét thêm.';
        overlayState.loading = false;
        renderOverlay();
        return;
      }

      const { autoLearnEnabled = true } = await chrome.storage.local.get({ autoLearnEnabled: true });
      if (target && target.id) {
        const data = await apiCall('POST', '/api/scan-page', {
          target_id: target.id,
          items,
          save_to_catalog: false,
          save_to_lake: Boolean(autoLearnEnabled),
        });
        overlayState.scanData = data;
        overlayState.mode = data.matched_count > 0 ? 'matches' : 'all';
      } else {
        const cData = await apiCall('POST', '/api/cluster/live-items', {
          items,
          save_to_lake: Boolean(autoLearnEnabled),
        });
        overlayState.clusterData = cData;
        overlayState.scanData = null;
        overlayState.mode = (cData.clusters && cData.clusters.length > 0) ? 'groups' : 'all';
      }
    } catch (err) {
      overlayState.error = err.message || 'Không kết nối được tới máy chủ NAM-PM đã cấu hình.';
    } finally {
      overlayState.loading = false;
      renderOverlay();
    }
  }

  // Listen for direct commands from Popup ("Ghim bảng lên màn hình Shopee")
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !msg.type) return false;

    if (msg.type === 'OPEN_OVERLAY_WITH_DATA') {
      overlayState.open = true;
      overlayState.minimized = false;
      overlayState.loading = false;
      overlayState.error = '';
      overlayState.target = msg.target || null;
      overlayState.scanData = msg.scanData || null;
      overlayState.clusterData = msg.clusterData || null;
      overlayState.rawItems = msg.rawItems || [];
      overlayState.mode = msg.mode || (msg.scanData ? 'matches' : 'groups');
      renderOverlay();
      sendResponse({ ok: true });
      return true;
    }

    if (msg.type === 'SCRAPE_SCREEN_NOW') {
      sendResponse({ ok: true, ...scrapeVisibleProducts() });
      return true;
    }

    return false;
  });

  // Auto-run ONLY when user clicked "Tìm tất cả shop bán món này trên Shopee/Lazada"
  // AND safe passive auto-learning from pages YOU actively browse (zero automated crawling / zero extra requests to Shopee!)
  const harvestedUrls = new Set();

  async function passiveHarvestIfEnabled() {
    try {
      const { autoLearnEnabled = true, autoLearnedCount = 0 } = await chrome.storage.local.get({
        autoLearnEnabled: true,
        autoLearnedCount: 0,
      });
      if (!autoLearnEnabled) return;

      const urlKey = window.location.href.split('#')[0];
      if (harvestedUrls.has(urlKey)) return;

      const { items } = scrapeVisibleProducts();
      if (!items || items.length < 3) return;
      harvestedUrls.add(urlKey);

      const resp = await apiCall('POST', '/api/clips/batch', {
        items: items.slice(0, 30),
        passive_lake_only: true,
      });
      const added = Number(resp?.added || 0);
      const lakeTotal = Number(resp?.lake_stats?.lake_items || 0);
      if (lakeTotal > 0) {
        await chrome.storage.local.set({ autoLearnedCount: lakeTotal });
      } else if (added > 0) {
        await chrome.storage.local.set({ autoLearnedCount: Number(autoLearnedCount || 0) + added });
      }
    } catch {
      // silent: local server may be off while browsing normally
    }
  }

  let lastSeenHref = window.location.href;
  setInterval(() => {
    if (window.location.href !== lastSeenHref) {
      lastSeenHref = window.location.href;
      setTimeout(passiveHarvestIfEnabled, 3500);
    }
  }, 2500);

  (async () => {
    await refreshServerUrl();
    try {
      const resp = await chrome.runtime.sendMessage({ type: 'CONSUME_PENDING_SCAN' });
      const pending = resp?.ok ? resp.pending : null;
      if (pending && pending.target) {
        await runScreenScanInOverlay(pending.target);
      }
    } catch {
      // ignore if extension context reloaded
    }
    setTimeout(passiveHarvestIfEnabled, 3500);
  })();
})();
