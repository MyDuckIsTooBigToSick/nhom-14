(() => {
  'use strict';

  const VIEW_META = {
    search: {
      title: 'Quét kho 1 sản phẩm',
      subtitle: 'Đưa vào 1 sản phẩm để truy xuất tầng 1 bằng CLIP và xếp hạng tầng 2 qua cổng QCA-Gate',
    },
    cluster: {
      title: 'Gom cụm & so giá sản phẩm',
      subtitle: 'Tự động gom các shop bán cùng 1 sản phẩm, xếp giá rẻ nhất lên đầu và chặn ghép nhầm hàng khác loại',
    },
    compare: {
      title: 'So sánh cặp 1-vs-1',
      subtitle: 'Đo trực tiếp phản ứng của cổng QCA-Gate so với Naive Fusion và 12 chỉ số chất lượng',
    },
    catalog: {
      title: 'Kho Lazada VN',
      subtitle: 'Hơn 1.489 sản phẩm thực tế thuộc 5 ngành hàng đã lập chỉ mục vector 512 chiều cùng sản phẩm nạp từ trình duyệt',
    },
    clips: {
      title: 'Tiện ích trình duyệt',
      subtitle: 'Hộp thư nhận trực tiếp sản phẩm từ Shopee, Lazada và Tiki qua tiện ích Chrome/Edge',
    },
    learning: {
      title: 'Học liên tục & Active Learning (NAM-PM v2)',
      subtitle: 'Thu thập dữ liệu mới ngoài T0, duyệt ca bất định và cập nhật mô hình tăng dần có kiểm định chống quên',
    },
  };

  const state = {
    view: 'search',
    health: null,
    catalog: [],
    catalogCounts: {},
    categories: {},
    catalogFilter: 'all',
    catalogQuery: '',
    clips: [],
    activePair: { A: null, B: null },
    search: {
      sampleId: '',
      clipId: '',
      file: null,
      previewUrl: '',
      lastResponse: null,
      busy: false,
    },
    compare: {
      a: { sampleId: '', clipId: '', file: null, previewUrl: '', label: 'Chưa chọn' },
      b: { sampleId: '', clipId: '', file: null, previewUrl: '', label: 'Chưa chọn' },
      lastFocusSide: 'a',
      lastPairToken: '',
      busy: false,
    },
    cluster: {
      mode: 'clips',
      csvFile: null,
      selectedClipIds: new Set(),
      knownClipIds: new Set(),
      hasResult: false,
      lastData: null,
      resultFilter: 'all',
      resultQuery: '',
      busy: false,
      reqSeq: 0,
    },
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

  function safeHttpUrl(raw) {
    const s = String(raw || '').trim();
    return /^https?:\/\//i.test(s) ? s : '';
  }

  function apiHeaders(extra = {}) {
    const h = { ...extra };
    try {
      const k = (localStorage.getItem('nampm_api_key') || '').trim();
      if (k) h['X-API-Key'] = k;
    } catch {
      // ignore storage errors
    }
    return h;
  }

  function pct(v) {
    return `${(Number(v || 0) * 100).toFixed(1)}%`;
  }

  async function parseJsonSafe(res) {
    const text = await res.text();
    try {
      const data = JSON.parse(text);
      if (!res.ok) throw new Error(data.detail || `Máy chủ báo lỗi (${res.status})`);
      return data;
    } catch (err) {
      if (err instanceof SyntaxError) {
        throw new Error(`Máy chủ xử lý lỗi (${res.status}). Hãy kiểm tra cửa sổ dòng lệnh.`);
      }
      throw err;
    }
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $('toast');
    const sr = $('sr-status');
    el.textContent = msg;
    sr.textContent = msg;
    el.classList.add('visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('visible'), 2600);
  }

  function diagnoseGate(gImg, gTxt, gCross, imgNoise, txtNoise, isMatch, naiveMatch) {
    const parts = [];
    if (gTxt - gImg >= 0.14) {
      parts.push(`Cổng QCA-Gate giảm trọng số ảnh (${pct(gImg)}) và ưu tiên văn bản (${pct(gTxt)}) do phát hiện suy giảm chất lượng hình ảnh.`);
    } else if (gImg - gTxt >= 0.14) {
      parts.push(`Cổng QCA-Gate dồn trọng số về hình ảnh (${pct(gImg)}) khi văn bản kém tin cậy (${pct(gTxt)}).`);
    } else {
      parts.push(`Cả hai kênh ảnh (${pct(gImg)}) và văn bản (${pct(gTxt)}) ổn định, cổng kết hợp hài hòa cùng cầu nối chéo (${pct(gCross)}).`);
    }
    if (isMatch !== naiveMatch) {
      if (isMatch && !naiveMatch) {
        parts.push('Mô hình đối chứng Naive Fusion đã bỏ sót cặp khớp này do nhiễu, trong khi NAM-PM vẫn giữ đúng kết quả.');
      } else {
        parts.push('Mô hình Naive Fusion bị nhiễu dẫn tới kết luận lệch so với NAM-PM.');
      }
    } else if (imgNoise !== 'clean' || txtNoise !== 'clean') {
      parts.push('Cả hai mô hình giữ cùng kết luận nhưng NAM-PM phản ánh rõ sự dịch chuyển trọng số kênh.');
    }
    return parts.join(' ');
  }

  /* ======================== NAVIGATION ======================== */
  function switchView(name, opts = {}) {
    if (!VIEW_META[name]) return;
    state.view = name;
    document.querySelectorAll('.nav-item[data-view]').forEach((btn) => {
      if (btn.dataset.view === name) {
        btn.setAttribute('aria-current', 'page');
      } else {
        btn.removeAttribute('aria-current');
      }
    });
    document.querySelectorAll('.view-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === `view-${name}`);
    });
    $('page-title').textContent = VIEW_META[name].title;
    $('page-subtitle').textContent = VIEW_META[name].subtitle;

    if (name === 'clips') {
      fetchClips();
    } else if (name === 'learning') {
      fetchLearningDashboard();
    } else if (name === 'cluster') {
      renderClusterClipsPicker();
      if (opts.autoRun !== false && !state.cluster.hasResult && !state.cluster.busy) {
        if (state.clips.length >= 2) {
          switchClusterMode('clips');
          runClusterClips();
        } else {
          switchClusterMode('benchmark');
          runClusterBenchmark();
        }
      }
    }
  }

  /* ======================== HEALTH & DATA LOAD ======================== */
  async function fetchHealth() {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) throw new Error('API chưa sẵn sàng');
      const data = await res.json();
      state.health = data;
      $('engine-dot').className = 'status-dot ready';
      $('engine-status-text').textContent = 'Sẵn sàng';
      $('engine-device').textContent = data.device.toUpperCase();
      $('engine-encoder').textContent = data.use_v2
        ? `v2 · CE${data.ocr_active ? '+OCR' : ''}`
        : (data.multilingual ? 'mCLIP · Đa ngữ' : 'CLIP ViT-B/32');
      $('engine-threshold').textContent = `τ = ${data.nampm_threshold}`;
      $('nav-catalog-count').textContent = String(data.catalog_size);
      $('nav-clips-count').textContent = String(data.clips_count);
      const lBadge = $('nav-learning-count');
      if (lBadge && data.lake_stats) {
        lBadge.textContent = String(data.lake_stats.pending_uncertain_queue || 0);
      }
      $('tel-cat-size').textContent = String(data.catalog_size);
      $('tel-th').textContent = `τ = ${data.nampm_threshold}`;
      if (data.extension_dir) {
        const extEl = $('ext-folder-path');
        if (extEl) extEl.textContent = data.extension_dir;
        const modalPath = document.querySelector('#ext-dialog .path-box span');
        if (modalPath) modalPath.textContent = data.extension_dir;
      }
    } catch {
      $('engine-dot').className = 'status-dot err';
      $('engine-status-text').textContent = 'Mất kết nối';
    }
  }

  async function fetchCatalog() {
    const res = await fetch('/api/catalog?limit=1800');
    const data = await res.json();
    state.catalog = data.items || [];
    state.catalogCounts = data.counts || {};
    state.categories = data.categories || {};
    $('nav-catalog-count').textContent = String(state.catalog.length);
    renderSearchPresets();
    renderCatalogFilters();
    renderCatalogGrid();
  }

  async function fetchClips() {
    try {
      const res = await fetch('/api/clips');
      const data = await res.json();
      state.clips = data.clips || [];
      state.activePair = data.active_pair || { A: null, B: null };
      $('nav-clips-count').textContent = String(state.clips.length);
      const badge = $('cmode-clips-badge');
      if (badge) badge.textContent = `${state.clips.length} tin`;

      // Auto-select newly captured clips while keeping existing user toggles intact
      const validIds = new Set(state.clips.map((c) => c.id));
      for (const oldId of Array.from(state.cluster.selectedClipIds)) {
        if (!validIds.has(oldId)) state.cluster.selectedClipIds.delete(oldId);
      }
      for (const c of state.clips) {
        if (!state.cluster.knownClipIds.has(c.id)) {
          state.cluster.knownClipIds.add(c.id);
          state.cluster.selectedClipIds.add(c.id);
        }
      }

      renderClipsList();
      renderClusterClipsPicker();
    } catch {
      // ignore transient error
    }
  }

  /* ======================== VIEW 1: TWO-STAGE SEARCH ======================== */
  function pickShowcasePresets() {
    const preferred = [
      { cat: 'home_lifestyle', kw: 'shd6011' },
      { cat: 'health_beauty', kw: 'dầu gội' },
      { cat: 'electronic', kw: 'camera' },
      { cat: 'fashion', kw: 'mũ nồi' },
    ];
    const picked = [];
    for (const spec of preferred) {
      const byKw = state.catalog.find(
        (it) => it.category === spec.cat && it.title.toLowerCase().includes(spec.kw)
      );
      const fallback = state.catalog.find((it) => it.category === spec.cat);
      const found = byKw || fallback;
      if (found) picked.push(found);
    }
    return picked.length ? picked : state.catalog.slice(0, 4);
  }

  function shortPresetLabel(title) {
    const words = title.trim().split(/\s+/).slice(0, 4).join(' ');
    return words.length > 26 ? `${words.slice(0, 25)}…` : words;
  }

  function renderSearchPresets() {
    const box = $('search-preset-pills');
    const presets = pickShowcasePresets();
    box.innerHTML = presets
      .map(
        (it) => `
      <button type="button" class="pill${state.search.sampleId === it.id ? ' active' : ''}" data-sample-id="${esc(it.id)}">
        <img class="pill-thumb" src="${esc(it.alt_image_url)}" alt="" loading="lazy">
        <span>${esc(shortPresetLabel(it.alt_title || it.title))}</span>
      </button>`
      )
      .join('');
  }

  function setSearchPreview(src, sourceText) {
    const dz = $('search-dropzone');
    const img = $('search-preview-img');
    const empty = $('search-dropzone-empty');
    const bar = $('search-dropzone-bar');

    state.search.previewUrl = src || '';
    $('search-source-badge').textContent = sourceText || 'Tự chọn hoặc dán ảnh';

    if (src) {
      img.src = src;
      img.classList.remove('hidden');
      empty.classList.add('hidden');
      bar.classList.remove('hidden');
      dz.classList.add('has-image');
    } else {
      img.removeAttribute('src');
      img.classList.add('hidden');
      empty.classList.remove('hidden');
      bar.classList.add('hidden');
      dz.classList.remove('has-image');
    }
  }

  function loadCatalogSampleIntoSearch(sampleId, autoRun = true) {
    const item = state.catalog.find((it) => it.id === sampleId);
    if (!item) return;
    state.search.sampleId = item.id;
    state.search.clipId = '';
    state.search.file = null;
    $('search-title-input').value = item.alt_title || item.title;
    setSearchPreview(item.alt_image_url, `Góc chụp phụ · ${item.category_label}`);
    renderSearchPresets();
    if (autoRun) runSearch();
  }

  function loadClipIntoSearch(clipId, autoRun = true) {
    const clip = state.clips.find((c) => c.id === clipId);
    if (!clip) return;
    state.search.clipId = clip.id;
    state.search.sampleId = '';
    state.search.file = null;
    $('search-title-input').value = clip.title;
    setSearchPreview(clip.image_url, `Từ tiện ích · ${clip.source}`);
    renderSearchPresets();
    switchView('search');
    if (autoRun) runSearch();
  }

  function setSearchFile(file, label = 'Ảnh tải lên / dán') {
    state.search.file = file;
    state.search.sampleId = '';
    state.search.clipId = '';
    const url = URL.createObjectURL(file);
    setSearchPreview(url, label);
    renderSearchPresets();
  }

  async function runSearch() {
    if (state.search.busy) return;
    const title = $('search-title-input').value.trim();
    if (!state.search.file && !state.search.sampleId && !state.search.clipId && !title) {
      showToast('Hãy chọn ảnh, dán ảnh hoặc nhập tiêu đề trước khi quét kho');
      return;
    }

    state.search.busy = true;
    const btn = $('run-search-btn');
    btn.disabled = true;
    btn.querySelector('span').textContent = 'Đang quét 2 tầng...';

    try {
      const fd = new FormData();
      fd.append('title', title);
      fd.append('img_noise', $('search-img-noise').value);
      fd.append('txt_noise', $('search-txt-noise').value);
      fd.append('top_k', '10');
      if (state.search.file) {
        fd.append('file', state.search.file, state.search.file.name || 'query.png');
      } else if (state.search.clipId) {
        fd.append('clip_id', state.search.clipId);
      } else if (state.search.sampleId) {
        fd.append('sample_id', state.search.sampleId);
      }

      const res = await fetch('/api/search', { method: 'POST', body: fd });
      const data = await parseJsonSafe(res);
      state.search.lastResponse = data;
      renderSearchResults(data);
    } catch (err) {
      showToast(err.message || 'Lỗi kết nối máy chủ');
    } finally {
      state.search.busy = false;
      btn.disabled = false;
      btn.querySelector('span').textContent = 'Quét kho 2 tầng';
    }
  }

  function renderSearchResults(data) {
    const { query, telemetry, results } = data;

    // Telemetry strip
    $('tel-cat-size').textContent = String(telemetry.catalog_size);
    $('tel-s1').textContent = `${telemetry.stage1_candidates} ứng viên · ${telemetry.stage1_ms} ms`;
    $('tel-s2').textContent = `${telemetry.stage2_ms} ms (mã hóa ${telemetry.encode_ms} ms)`;
    $('tel-th').textContent = `τ = ${telemetry.nampm_threshold}`;

    // Processed query & 6 key cues
    $('search-processed-box').classList.remove('hidden');
    $('search-proc-img').src = query.processed_image;
    $('search-proc-title').textContent = query.processed_title;

    const qi = query.cues.image;
    const qt = query.cues.text;
    const cueCards = [
      { k: 'Độ nét ảnh', v: qi.missing ? 'Thiếu ảnh' : qi.sharpness.toFixed(2), flag: qi.missing || qi.sharpness < 0.2 },
      { k: 'Bão hòa viền', v: qi.border_saturation.toFixed(2), flag: qi.border_saturation > 0.45 },
      { k: 'Tỷ lệ spam chữ', v: qt.spam_ratio.toFixed(2), flag: qt.spam_ratio > 0.15 },
      { k: 'Số từ tiêu đề', v: qt.missing ? 'Trống' : qt.word_norm.toFixed(2), flag: qt.missing || qt.word_norm < 0.12 },
    ];
    $('search-cue-grid').innerHTML = cueCards
      .map(
        (c) => `
      <div class="cue-cell">
        <span class="cue-k">${esc(c.k)}</span>
        <span class="cue-v${c.flag ? ' flag' : ''}">${esc(c.v)}</span>
      </div>`
      )
      .join('');

    if (!results || results.length === 0) {
      $('search-gate-card').classList.add('hidden');
      $('search-ledger').classList.add('hidden');
      $('search-empty').classList.remove('hidden');
      return;
    }

    $('search-empty').classList.add('hidden');
    $('search-gate-card').classList.remove('hidden');
    $('search-ledger').classList.remove('hidden');

    // Top-1 QCA-Gate Calibration Bench
    const top1 = results[0];
    const naiveMatch = top1.naive_prob >= telemetry.naive_threshold;
    $('top1-nampm-score').textContent = pct(top1.nampm_prob);
    $('top1-naive-score').textContent = `${pct(top1.naive_prob)} (${naiveMatch ? 'Khớp' : 'Khác'})`;

    const tag = $('top1-verdict-tag');
    tag.textContent = top1.is_match ? 'Cùng sản phẩm' : 'Không có trong kho';
    tag.className = `tag ${top1.is_match ? 'tag-ok' : 'tag-warn'}`;

    $('gate-seg-img').style.width = `${(top1.g_img * 100).toFixed(1)}%`;
    $('gate-seg-txt').style.width = `${(top1.g_txt * 100).toFixed(1)}%`;
    $('gate-val-img').textContent = pct(top1.g_img);
    $('gate-val-txt').textContent = pct(top1.g_txt);
    $('gate-val-cross').textContent = pct(top1.g_cross);

    if (!top1.is_match) {
      if (top1.sku_audit?.has_conflict && top1.sku_audit.conflicts?.length) {
        const reason = top1.sku_audit.conflicts.map((c) => `${c.title} (${c.detail})`).join(' · ');
        $('gate-diagnosis').textContent =
          `Phát hiện sản phẩm gần giống (cùng hãng/bao bì) nhưng xung đột thuộc tính SKU: ${reason}. Hệ thống xếp loại Khác sản phẩm để tránh đối khớp nhầm phiên bản.`;
      } else {
        $('gate-diagnosis').textContent =
          `Không tìm thấy sản phẩm trùng khớp trong kho hiện tại (${telemetry.catalog_size} sản phẩm — ứng viên gần nhất chỉ đạt ${pct(top1.nampm_prob)} < ngưỡng ${pct(telemetry.nampm_threshold)}). ` +
          'Để kiểm tra đối khớp 2 sàn cho mặt hàng mới chưa có trong kho, hãy mở sản phẩm tương tự trên sàn thứ hai rồi gửi vào ô A và ô B để so sánh trực tiếp.';
      }
    } else {
      $('gate-diagnosis').textContent = diagnoseGate(
        top1.g_img,
        top1.g_txt,
        top1.g_cross,
        query.img_noise,
        query.txt_noise,
        top1.is_match,
        naiveMatch
      );
    }

    // Ranked Candidate Ledger
    const tbody = $('search-results-body');
    tbody.innerHTML = results
      .map((item, i) => {
        const isGroundTruth = state.search.sampleId && item.id === state.search.sampleId;
        const gImgW = (item.g_img * 100).toFixed(1);
        const gTxtW = (item.g_txt * 100).toFixed(1);
        const gCrossW = (item.g_cross * 100).toFixed(1);
        return `
        <div class="ledger-row${i === 0 ? ' is-top' : ''}">
          <span class="rank-num">#${i + 1}</span>
          <img class="row-thumb" src="${esc(item.image_url)}" alt="${esc(item.title)}" loading="lazy">
          <div class="row-info">
            <div class="row-title">${esc(item.title)}</div>
            <div class="row-meta">
              <span>${esc(item.category_label)}</span>
              <span>·</span>
              <span>${esc(item.source)}</span>
              ${item.price ? `<span>·</span><span class="mono" style="color:var(--text-primary)">${esc(item.price)}</span>` : ''}
              ${safeHttpUrl(item.page_url) ? `<span>·</span><a href="${esc(safeHttpUrl(item.page_url))}" target="_blank" rel="noopener noreferrer" style="text-decoration:underline; color:var(--text-secondary)">Mở shop</a>` : ''}
              ${isGroundTruth ? '<span class="tag tag-accent">Khớp mẫu gốc</span>' : ''}
              ${item.domain_mastered ? '<span class="tag tag-ok">Đã thuần thục miền mới</span>' : (item.is_ood ? `<span class="tag tag-warn">Ngoài T0 (OOD ${pct(item.ood_score)})</span>` : '')}
              ${item.precedent_recall?.matched ? `<span class="tag tag-ok" title="${esc(item.precedent_recall.reason)}">Trí nhớ 1-shot</span>` : ''}
              ${item.ce_prob != null ? `<span class="tag mono">CE ${pct(item.ce_prob)}</span>` : ''}
              ${item.sku_audit?.matched_variant ? `<span class="tag tag-ok">Khớp Loại: ${esc(item.sku_audit.matched_variant.variant)}</span>` : ''}
              ${item.sku_audit?.has_conflict ? `<span class="tag tag-err" title="${esc(item.sku_audit.conflicts.map(c => c.detail).join(' · '))}">Xung đột SKU</span>` : ''}
            </div>
          </div>
          <div class="mini-gate" title="Phân bổ cổng QCA-Gate: Ảnh / Văn bản và cầu nối chéo">
            <div class="mini-gate-bar">
              <div class="gate-seg img" style="width:${gImgW}%"></div>
              <div class="gate-seg txt" style="width:${gTxtW}%"></div>
            </div>
            <div class="mini-gate-nums">
              <span>A ${Math.round(item.g_img * 100)}%</span>
              <span>C ${Math.round(item.g_txt * 100)}%</span>
              <span>X ${Math.round(item.g_cross * 100)}%</span>
            </div>
          </div>
          <div class="score-col">
            <span class="score-main${item.is_match ? ' ok' : ''}">${pct(item.nampm_prob)}</span>
            <span class="score-sub">Naive ${pct(item.naive_prob)}</span>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-inspect-idx="${i}">Chi tiết</button>
            ${item.pair_token ? `<button type="button" class="btn btn-ghost btn-sm" data-fb-token="${esc(item.pair_token)}" data-fb-label="1" title="Xác nhận cùng sản phẩm">Đúng</button><button type="button" class="btn btn-ghost btn-sm" data-fb-token="${esc(item.pair_token)}" data-fb-label="0" title="Báo sai (khác sản phẩm)">Sai</button>` : ''}
          </div>
        </div>`;
      })
      .join('');
  }

  function openCandidateInspector(index) {
    const res = state.search.lastResponse;
    if (!res || !res.results[index]) return;
    const item = res.results[index];
    const th = res.telemetry.nampm_threshold;
    const body = $('detail-dialog-body');
    body.innerHTML = `
      <div style="display:grid; grid-template-columns:84px minmax(0,1fr); gap:16px; align-items:start;">
        <img src="${esc(item.image_url)}" alt="${esc(item.title)}" style="width:84px; height:84px; border-radius:8px; object-fit:cover; border:1px solid var(--border-subtle);">
        <div>
          <div style="font-size:14px; font-weight:500; line-height:1.45;">${esc(item.title)}</div>
          <div class="row-meta mt-3">
            <span class="tag ${item.is_match ? 'tag-ok' : 'tag-err'}">${item.is_match ? 'Cùng sản phẩm' : 'Khác sản phẩm'}</span>
            <span>${esc(item.category_label)}</span>
            <span>·</span>
            <span>${esc(item.source)}</span>
          </div>
        </div>
      </div>
      <div class="metric-strip">
        <div class="metric-tile"><span class="metric-k">NAM-PM (τ=${th})</span><span class="metric-v">${pct(item.nampm_prob)}</span></div>
        <div class="metric-tile"><span class="metric-k">Naive Fusion</span><span class="metric-v">${pct(item.naive_prob)}</span></div>
        <div class="metric-tile"><span class="metric-k">Cosine ảnh</span><span class="metric-v">${item.cos_img.toFixed(3)}</span></div>
        <div class="metric-tile"><span class="metric-k">Cosine chữ</span><span class="metric-v">${item.cos_txt.toFixed(3)}</span></div>
      </div>
      <div>
        <div class="panel-meta">Trọng số cổng QCA-Gate</div>
        <div class="gate-bar-track mt-3">
          <div class="gate-seg img" style="width:${(item.g_img * 100).toFixed(1)}%"></div>
          <div class="gate-seg txt" style="width:${(item.g_txt * 100).toFixed(1)}%"></div>
        </div>
        <div class="gate-legend mt-3">
          <span class="legend-item"><span class="legend-swatch img"></span>Ảnh <span class="legend-val">${pct(item.g_img)}</span></span>
          <span class="legend-item"><span class="legend-swatch txt"></span>Văn bản <span class="legend-val">${pct(item.g_txt)}</span></span>
          <span class="legend-item"><span class="legend-swatch cross"></span>Cầu nối chéo <span class="legend-val">${pct(item.g_cross)}</span></span>
        </div>
      </div>
      <div style="display:flex; justify-content:flex-end; gap:8px; margin-top:4px;">
        <button type="button" class="btn btn-primary btn-sm" id="dialog-send-compare-btn" data-cand-id="${esc(item.id)}">Đưa vào phòng thí nghiệm 1-vs-1</button>
      </div>`;

    $('dialog-send-compare-btn').addEventListener('click', () => {
      $('detail-dialog').close();
      transferSearchToCompare(item);
    });
    $('detail-dialog').showModal();
  }

  function transferSearchToCompare(candidate) {
    // Side A = catalog candidate (clean reference), Side B = current search query + noise
    const catItem = state.catalog.find((it) => it.id === candidate.id);
    if (catItem) {
      setCompareSide('a', {
        sampleId: catItem.id,
        clipId: '',
        file: null,
        previewUrl: catItem.image_url,
        title: catItem.title,
        label: catItem.source || 'Lazada VN',
      });
    } else {
      setCompareSide('a', {
        sampleId: '',
        clipId: candidate.id.startsWith('clip_') ? candidate.id : '',
        file: null,
        previewUrl: candidate.image_url,
        title: candidate.title,
        label: candidate.source || 'Ứng viên',
      });
    }

    setCompareSide('b', {
      sampleId: state.search.sampleId,
      clipId: state.search.clipId,
      file: state.search.file,
      previewUrl: state.search.previewUrl,
      title: $('search-title-input').value.trim(),
      label: $('search-source-badge').textContent,
    });
    $('cmp-b-img-noise').value = $('search-img-noise').value;
    $('cmp-b-txt-noise').value = $('search-txt-noise').value;

    switchView('compare');
    runCompare();
  }

  /* ======================== VIEW 2: 1-VS-1 LAB ======================== */
  function setCompareSide(side, cfg) {
    const slot = state.compare[side];
    slot.sampleId = cfg.sampleId || '';
    slot.clipId = cfg.clipId || '';
    slot.file = cfg.file || null;
    slot.previewUrl = cfg.previewUrl || '';
    slot.label = cfg.label || 'Chưa chọn';

    $(`cmp-${side}-badge`).textContent = slot.label;
    if (typeof cfg.title === 'string') {
      $(`cmp-${side}-title`).value = cfg.title;
    }
    if (Array.isArray(cfg.variants)) {
      $(`cmp-${side}-variants`).value = cfg.variants.join(', ');
    } else if (typeof cfg.variants === 'string') {
      $(`cmp-${side}-variants`).value = cfg.variants;
    } else if (cfg.resetVariants) {
      $(`cmp-${side}-variants`).value = '';
    }

    const img = $(`cmp-${side}-img`);
    const empty = $(`cmp-${side}-empty`);
    const dz = $(`cmp-${side}-dropzone`);
    if (slot.previewUrl) {
      img.src = slot.previewUrl;
      img.classList.remove('hidden');
      empty.classList.add('hidden');
      dz.classList.add('has-image');
    } else {
      img.removeAttribute('src');
      img.classList.add('hidden');
      empty.classList.remove('hidden');
      dz.classList.remove('has-image');
    }
  }

  function applyComparePreset(preset) {
    if (!state.catalog.length) return;
    const presets = pickShowcasePresets();
    const itemA = presets[0] || state.catalog[0];
    const itemDiff = state.catalog.find((it) => it.category === itemA.category && it.id !== itemA.id) || state.catalog[1];

    if (preset === 'diff_item') {
      setCompareSide('a', {
        sampleId: itemA.id,
        previewUrl: itemA.image_url,
        title: itemA.title,
        label: itemA.category_label,
      });
      setCompareSide('b', {
        sampleId: itemDiff.id,
        previewUrl: itemDiff.image_url,
        title: itemDiff.title,
        label: itemDiff.category_label,
      });
      $('cmp-b-img-noise').value = 'clean';
      $('cmp-b-txt-noise').value = 'clean';
    } else {
      setCompareSide('a', {
        sampleId: itemA.id,
        previewUrl: itemA.image_url,
        title: itemA.title,
        label: `Góc 1 · ${itemA.category_label}`,
      });
      setCompareSide('b', {
        sampleId: itemA.id,
        previewUrl: itemA.alt_image_url,
        title: itemA.alt_title || itemA.title,
        label: `Góc 2 · ${itemA.category_label}`,
      });
      $('cmp-b-img-noise').value = preset === 'banner' ? 'banner' : preset === 'missing_img' ? 'missing' : 'clean';
      $('cmp-b-txt-noise').value = preset === 'spam_txt' ? 'spam' : 'clean';
    }
    runCompare();
  }

  async function runCompare() {
    if (state.compare.busy) return;
    const a = state.compare.a;
    const b = state.compare.b;
    const titleA = $('cmp-a-title').value.trim();
    const titleB = $('cmp-b-title').value.trim();

    if ((!a.file && !a.sampleId && !a.clipId && !titleA) || (!b.file && !b.sampleId && !b.clipId && !titleB)) {
      showToast('Cần chọn sản phẩm hoặc tải ảnh cho cả hai phía A và B');
      return;
    }

    state.compare.busy = true;
    const btn = $('run-compare-btn');
    btn.disabled = true;
    btn.querySelector('span').textContent = 'Đang phân tích...';

    try {
      const fd = new FormData();
      fd.append('title_a', titleA);
      fd.append('title_b', titleB);
      fd.append('variants_a', $('cmp-a-variants').value.trim());
      fd.append('variants_b', $('cmp-b-variants').value.trim());
      fd.append('img_b_noise', $('cmp-b-img-noise').value);
      fd.append('txt_b_noise', $('cmp-b-txt-noise').value);

      if (a.file) fd.append('file_a', a.file, a.file.name || 'a.png');
      else if (a.clipId) fd.append('clip_id_a', a.clipId);
      else if (a.sampleId) fd.append('sample_id_a', a.sampleId);

      if (b.file) fd.append('file_b', b.file, b.file.name || 'b.png');
      else if (b.clipId) fd.append('clip_id_b', b.clipId);
      else if (b.sampleId) fd.append('sample_id_b', b.sampleId);

      const res = await fetch('/api/compare', { method: 'POST', body: fd });
      const data = await parseJsonSafe(res);
      renderCompareResult(data);
    } catch (err) {
      showToast(err.message || 'Lỗi khi gọi API so sánh');
    } finally {
      state.compare.busy = false;
      btn.disabled = false;
      btn.querySelector('span').textContent = 'Đối khớp sản phẩm A và B';
    }
  }

  function renderCompareResult(data) {
    $('cmp-results').classList.remove('hidden');
    state.compare.lastPairToken = data.pair_token || '';
    const { nampm, naive, similarities, processed_a, processed_b, cues_a, cues_b, latency_ms, cross_encoder } = data;

    const ceTxt = cross_encoder ? ` · Cross-Encoder: ${pct(cross_encoder.ce_prob)}` : '';
    const uncTxt = nampm.uncertainty != null ? ` · Bất định: ${pct(nampm.uncertainty)}` : '';
    const oodTxt = nampm.domain_mastered
      ? ` · Đã thuần thục miền mới (OOD ${pct(nampm.ood_score)})`
      : (nampm.is_ood ? ` · Ngoài T0 (OOD ${pct(nampm.ood_score)})` : '');
    const precTxt = data.precedent_recall?.matched ? ' · Trí nhớ 1-shot' : '';
    $('cmp-latency-label').textContent = `Suy luận v2.5: ${latency_ms.infer} ms${ceTxt}${uncTxt}${oodTxt}${precTxt}`;

    $('cmp-nam-prob').textContent = pct(nampm.prob);
    $('cmp-nam-th').textContent = String(nampm.threshold);
    const namTag = $('cmp-nam-tag');
    namTag.textContent = nampm.is_match ? 'Cùng sản phẩm' : 'Khác sản phẩm';
    namTag.className = `tag ${nampm.is_match ? 'tag-ok' : 'tag-err'}`;

    $('cmp-g-img').style.width = `${(nampm.g_img * 100).toFixed(1)}%`;
    $('cmp-g-txt').style.width = `${(nampm.g_txt * 100).toFixed(1)}%`;
    $('cmp-g-img-v').textContent = pct(nampm.g_img);
    $('cmp-g-txt-v').textContent = pct(nampm.g_txt);
    $('cmp-g-cross-v').textContent = pct(nampm.g_cross);
    $('cmp-diagnosis').textContent = diagnoseGate(
      nampm.g_img,
      nampm.g_txt,
      nampm.g_cross,
      $('cmp-b-img-noise').value,
      $('cmp-b-txt-noise').value,
      nampm.is_match,
      naive.is_match
    );

    const auditBox = $('cmp-sku-audit');
    const aud = data.sku_audit;
    if (aud && aud.has_conflict && Array.isArray(aud.conflicts) && aud.conflicts.length) {
      auditBox.className = 'audit-box';
      const itemsHtml = aud.conflicts
        .map(
          (c) => `<div class="audit-item"><span style="font-weight:500">${esc(c.title)}:</span> ${esc(c.detail)}</div>`
        )
        .join('');
      const matchNote = aud.matches?.length
        ? `<div class="audit-sub">Thuộc tính trùng (nhưng chưa đủ để kết luận cùng SKU): ${esc(aud.matches.join(' · '))}</div>`
        : '';
      auditBox.innerHTML = `
        <div class="audit-head">
          <span>Kiểm định thuộc tính SKU (Tầng 3) · Phát hiện khác dòng / phiên bản</span>
          <span class="mono">Nơ-ron ${pct(nampm.neural_prob)} → Sau kiểm định ${pct(nampm.prob)}</span>
        </div>
        ${itemsHtml}
        ${matchNote}`;
    } else if (aud && aud.matched_variant) {
      auditBox.className = 'audit-box is-variant-match';
      auditBox.innerHTML = `
        <div class="audit-head">
          <span>Khớp phân loại con (Trang nhiều lựa chọn ↔ Sản phẩm lẻ)</span>
          <span class="mono">Phía ${esc(aud.matched_variant.side)} · ${esc(aud.matched_variant.variant)}</span>
        </div>
        <div class="audit-item">${esc(aud.matched_variant.reason)}</div>`;
    } else if (data.precedent_recall && data.precedent_recall.matched) {
      auditBox.className = 'audit-box is-variant-match';
      auditBox.innerHTML = `
        <div class="audit-head">
          <span>Trí nhớ tức thì 1-Shot (Episodic Memory)</span>
          <span class="mono">Độ khớp ${pct(data.precedent_recall.similarity)}</span>
        </div>
        <div class="audit-item">${esc(data.precedent_recall.reason)}</div>`;
    } else {
      auditBox.className = 'audit-box hidden';
      auditBox.innerHTML = '';
    }

    $('cmp-naive-prob').textContent = pct(naive.prob);
    $('cmp-naive-th').textContent = String(naive.threshold);
    const naiveTag = $('cmp-naive-tag');
    naiveTag.textContent = naive.is_match ? 'Cùng sản phẩm' : 'Khác sản phẩm';
    naiveTag.className = `tag ${naive.is_match ? 'tag-ok' : 'tag-err'}`;

    $('cmp-proc-b-img').src = processed_b.image;
    const ocrNoteB = processed_b.ocr_text ? ` [OCR: ${processed_b.ocr_text}]` : '';
    $('cmp-proc-b-title').textContent = `${processed_b.title}${ocrNoteB}`;

    $('cmp-cos-img').textContent = similarities.cos_img.toFixed(3);
    $('cmp-cos-txt').textContent = similarities.cos_txt.toFixed(3);
    $('cmp-aux-img').textContent = pct(nampm.branch_img_prob);
    $('cmp-aux-txt').textContent = pct(nampm.branch_txt_prob);

    const rows = [
      ['Thiếu dữ liệu ảnh', 'Ảnh', cues_a.image.missing ? 'Có' : 'Không', cues_b.image.missing ? 'Có' : 'Không'],
      ['Độ nét Laplacian', 'Ảnh', cues_a.image.sharpness.toFixed(3), cues_b.image.sharpness.toFixed(3)],
      ['Độ tương phản', 'Ảnh', cues_a.image.contrast.toFixed(3), cues_b.image.contrast.toFixed(3)],
      ['Bão hòa vùng viền', 'Ảnh', cues_a.image.border_saturation.toFixed(3), cues_b.image.border_saturation.toFixed(3)],
      ['Tỷ lệ pixel cực trị', 'Ảnh', cues_a.image.extreme_pixels.toFixed(3), cues_b.image.extreme_pixels.toFixed(3)],
      ['Entropy thông tin ảnh', 'Ảnh', cues_a.image.entropy.toFixed(3), cues_b.image.entropy.toFixed(3)],
      ['Thiếu tiêu đề', 'Văn bản', cues_a.text.missing ? 'Có' : 'Không', cues_b.text.missing ? 'Có' : 'Không'],
      ['Độ dài số từ chuẩn hóa', 'Văn bản', cues_a.text.word_norm.toFixed(3), cues_b.text.word_norm.toFixed(3)],
      ['Độ dài ký tự chuẩn hóa', 'Văn bản', cues_a.text.char_norm.toFixed(3), cues_b.text.char_norm.toFixed(3)],
      ['Tỷ lệ từ khóa spam', 'Văn bản', cues_a.text.spam_ratio.toFixed(3), cues_b.text.spam_ratio.toFixed(3)],
      ['Tỷ lệ chữ số (mã/dung tích)', 'Văn bản', cues_a.text.digit_ratio.toFixed(3), cues_b.text.digit_ratio.toFixed(3)],
      ['Độ đa dạng từ vựng', 'Văn bản', cues_a.text.vocab_diversity.toFixed(3), cues_b.text.vocab_diversity.toFixed(3)],
    ];

    $('cmp-cues-tbody').innerHTML = rows
      .map(
        ([name, ch, va, vb]) => `
      <tr>
        <td>${esc(name)}</td>
        <td style="color:var(--text-muted)">${esc(ch)}</td>
        <td class="mono">${esc(va)}</td>
        <td class="mono">${esc(vb)}</td>
      </tr>`
      )
      .join('');
  }

  /* ======================== VIEW 3: CATALOG ======================== */
  function renderCatalogFilters() {
    const box = $('catalog-cat-pills');
    const keys = ['all', 'home_lifestyle', 'health_beauty', 'electronic', 'fashion', 'babies_toys', 'extension_clip'];
    const labels = { all: 'Tất cả', ...state.categories };
    box.innerHTML = keys
      .filter((k) => k === 'all' || (state.catalogCounts[k] || 0) > 0)
      .map(
        (k) => `
      <button type="button" class="pill${state.catalogFilter === k ? ' active' : ''}" data-cat="${esc(k)}">
        <span>${esc(labels[k] || k)}</span>
        <span class="mono" style="color:var(--text-muted)">${state.catalogCounts[k] || 0}</span>
      </button>`
      )
      .join('');
  }

  function renderCatalogGrid() {
    const grid = $('catalog-grid');
    const q = state.catalogQuery.trim().toLowerCase();
    const filtered = state.catalog.filter((it) => {
      if (state.catalogFilter !== 'all' && it.category !== state.catalogFilter) return false;
      if (q && !it.title.toLowerCase().includes(q) && !it.category_label.toLowerCase().includes(q)) return false;
      return true;
    });

    if (!filtered.length) {
      grid.innerHTML = '<div class="empty-box" style="grid-column:1/-1"><p class="empty-title">Không tìm thấy sản phẩm phù hợp</p><p class="empty-desc">Thử từ khóa khác hoặc chuyển về bộ lọc Tất cả.</p></div>';
      return;
    }

    grid.innerHTML = filtered
      .slice(0, 60)
      .map(
        (it) => `
      <article class="product-card">
        <div class="product-media">
          <img src="${esc(it.image_url)}" alt="${esc(it.title)}" loading="lazy">
          <span class="product-cat-badge">${esc(it.category_label)}</span>
        </div>
        <div class="product-body">
          <div class="product-title">${esc(it.title)}</div>
          <div class="product-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-cat-action="search" data-id="${esc(it.id)}">Quét chéo</button>
            <button type="button" class="btn btn-ghost btn-sm" data-cat-action="a" data-id="${esc(it.id)}">Vào A</button>
            <button type="button" class="btn btn-ghost btn-sm" data-cat-action="b" data-id="${esc(it.id)}">Vào B</button>
          </div>
        </div>
      </article>`
      )
      .join('');
  }

  /* ======================== VIEW 4: EXTENSION CLIPS ======================== */
  function renderClipsList() {
    const list = $('clips-list');
    const empty = $('clips-empty');
    if (!state.clips.length) {
      list.innerHTML = '';
      empty.classList.remove('hidden');
      return;
    }
    empty.classList.add('hidden');
    list.innerHTML = state.clips
      .map(
        (c) => `
      <div class="clip-row">
        <img class="clip-thumb" src="${esc(c.image_url)}" alt="${esc(c.title)}">
        <div class="row-info">
          <div class="row-title">${esc(c.title)}</div>
          <div class="row-meta">
            <span class="tag">${esc(c.source)}</span>
            ${c.price ? `<span class="mono" style="color:var(--text-primary)">${esc(c.price)}</span>` : ''}
            <span class="mono">${esc(c.timestamp)}</span>
            ${safeHttpUrl(c.page_url) ? `<a href="${esc(safeHttpUrl(c.page_url))}" target="_blank" rel="noopener noreferrer" style="text-decoration:underline; color:var(--text-secondary)">Mở trang gốc</a>` : ''}
          </div>
        </div>
        <div class="clip-actions">
          <button type="button" class="btn btn-primary btn-sm" data-clip-action="search" data-id="${esc(c.id)}">Quét kho</button>
          <button type="button" class="btn btn-secondary btn-sm" data-clip-action="a" data-id="${esc(c.id)}">Đặt A</button>
          <button type="button" class="btn btn-secondary btn-sm" data-clip-action="b" data-id="${esc(c.id)}">Đặt B</button>
          <button type="button" class="btn btn-ghost btn-sm" data-clip-action="delete" data-id="${esc(c.id)}">Xóa</button>
        </div>
      </div>`
      )
      .join('');
  }

  async function deleteClip(clipId) {
    const res = await fetch(`/api/clips/${encodeURIComponent(clipId)}`, { method: 'DELETE', headers: apiHeaders() });
    if (res.ok) {
      showToast('Đã xóa sản phẩm khỏi hộp thư tiện ích');
      await fetchClips();
      await fetchHealth();
    }
  }

  /* ======================== DROPZONE & PASTE HELPERS ======================== */
  function bindDropzone(dropzoneEl, fileInputEl, onFile) {
    dropzoneEl.addEventListener('click', (e) => {
      if (e.target.closest('button')) return;
      fileInputEl.click();
    });
    dropzoneEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInputEl.click();
      }
    });
    fileInputEl.addEventListener('change', () => {
      if (fileInputEl.files && fileInputEl.files[0]) {
        onFile(fileInputEl.files[0]);
        fileInputEl.value = '';
      }
    });
    dropzoneEl.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzoneEl.classList.add('drag-over');
    });
    dropzoneEl.addEventListener('dragleave', () => dropzoneEl.classList.remove('drag-over'));
    dropzoneEl.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzoneEl.classList.remove('drag-over');
      const file = e.dataTransfer?.files?.[0];
      if (file && file.type.startsWith('image/')) {
        onFile(file);
      }
    });
  }

  function handleGlobalPaste(e) {
    const items = e.clipboardData?.items;
    if (!items) return;
    let imageFile = null;
    for (const it of items) {
      if (it.type.startsWith('image/')) {
        imageFile = it.getAsFile();
        break;
      }
    }
    if (!imageFile) return;

    if (state.view === 'compare') {
      const side = state.compare.lastFocusSide || 'a';
      setCompareSide(side, {
        file: imageFile,
        previewUrl: URL.createObjectURL(imageFile),
        label: 'Dán từ bảng nhớ tạm',
      });
      showToast(`Đã dán ảnh vào sản phẩm ${side.toUpperCase()}`);
    } else {
      switchView('search');
      setSearchFile(imageFile, 'Dán từ bảng nhớ tạm (Ctrl+V)');
      showToast('Đã dán ảnh vào ô tìm kiếm');
      runSearch();
    }
  }

  async function copyExtPath() {
    const text = $('ext-folder-path').textContent.trim();
    try {
      await navigator.clipboard.writeText(text);
      showToast('Đã sao chép đường dẫn thư mục chrome_extension');
    } catch {
      showToast(text);
    }
  }

  /* ======================== VIEW: BATCH CLUSTERING & CSV ======================== */
  const QUICK_SAMPLE_LINES = [
    'Son dưỡng môi Mediheal Pantenolips Healbalm 10ml | 75.000đ | Shopee',
    '[FREESHIP] Son Dưỡng Môi MEDIHEAL Pantenolips Healbalm Chính Hãng 10ml | 68.000đ | Lazada',
    'Mediheal Son dưỡng môi Pantenolips giảm thâm 10ml | 72.000đ | Shopee',
    'Tẩy Tế Bào Chết Môi Mediheal Pantenolips Scrub 10ml | 79.000đ | Shopee',
    'Túi Chống Sốc Bảo Vệ Laptop Lót Đệm 13 14 15.6 inch | 58.000đ | Shopee',
    '[Giá sốc] Túi chống sốc laptop có lớp lót đệm chống va đập 13-14-15.6 inch | 52.000đ | Lazada',
    'Bếp hồng ngoại cơ Sunhouse SHD6011 2000W kèm vỉ nướng | 645.000đ | Lazada',
    '[Chính hãng] Bếp hồng ngoại Sunhouse SHD6011 công suất 2000W không kén nồi | 599.000đ | Shopee',
  ].join('\n');

  function switchClusterMode(mode) {
    const normalized = mode === 'upload' ? 'quick' : mode;
    state.cluster.mode = normalized;
    document.querySelectorAll('#cluster-mode-pills [data-cmode]').forEach((b) => {
      const active = b.dataset.cmode === normalized;
      b.setAttribute('aria-selected', String(active));
    });
    $('cluster-ctrl-clips').classList.toggle('hidden', normalized !== 'clips');
    $('cluster-ctrl-quick').classList.toggle('hidden', normalized !== 'quick');
    $('cluster-ctrl-benchmark').classList.toggle('hidden', normalized !== 'benchmark');

    if (normalized === 'clips') {
      renderClusterClipsPicker();
    }
  }

  function setClusterLoading(isLoading, title = '', sub = '') {
    const box = $('cluster-loading');
    const results = $('cluster-results');
    const empty = $('cluster-empty');
    if (isLoading) {
      if (title) $('cluster-loading-title').textContent = title;
      if (sub) $('cluster-loading-sub').textContent = sub;
      box.classList.remove('hidden');
      empty.classList.add('hidden');
      results.style.opacity = '0.45';
      results.style.pointerEvents = 'none';
    } else {
      box.classList.add('hidden');
      results.style.opacity = '';
      results.style.pointerEvents = '';
    }
  }

  function renderClusterClipsPicker() {
    const grid = $('cl-clips-picker-grid');
    const emptyEl = $('cl-clips-picker-empty');
    const summaryEl = $('cl-clips-selection-summary');
    const runBtn = $('run-cluster-clips-btn');
    const badge = $('cmode-clips-badge');
    if (!grid) return;

    const total = state.clips.length;
    const selectedCount = state.clips.filter((c) => state.cluster.selectedClipIds.has(c.id)).length;
    if (badge) badge.textContent = `${total} tin`;
    if (summaryEl) {
      summaryEl.textContent = total
        ? `Đang chọn ${selectedCount} / ${total} sản phẩm đã bắt từ trình duyệt`
        : 'Chưa có sản phẩm nào trong hộp thư tiện ích';
    }
    if (runBtn) {
      runBtn.disabled = state.cluster.busy || selectedCount < 2;
      runBtn.textContent = selectedCount >= 2
        ? `Gom cụm ngay (${selectedCount} tin)`
        : 'Cần chọn ít nhất 2 tin';
    }

    if (!total) {
      grid.classList.add('hidden');
      emptyEl.classList.remove('hidden');
      return;
    }

    grid.classList.remove('hidden');
    emptyEl.classList.add('hidden');
    grid.innerHTML = state.clips
      .map((c) => {
        const checked = state.cluster.selectedClipIds.has(c.id);
        return `
        <label class="clip-pick-card${checked ? ' is-selected' : ''}">
          <input type="checkbox" data-pick-clip="${esc(c.id)}"${checked ? ' checked' : ''}>
          <img class="clip-pick-thumb" src="${esc(c.image_url)}" alt="" loading="lazy">
          <div style="min-width:0;">
            <div class="clip-pick-title">${esc(c.title)}</div>
            <div class="clip-pick-meta">
              <span>${esc(c.source || 'Trình duyệt')}</span>
              ${c.price ? `<span>·</span><span class="mono" style="color:var(--text-primary)">${esc(c.price)}</span>` : ''}
            </div>
          </div>
        </label>`;
      })
      .join('');
  }

  function parseQuickTextItems() {
    const raw = ($('cluster-quick-input')?.value || '').trim();
    if (!raw) return [];
    const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const items = [];
    for (const line of lines) {
      const parts = line.split(/\s*\|\s*|\t+/).map((p) => p.trim()).filter(Boolean);
      const title = parts[0] || '';
      if (!title) continue;
      let price = '';
      let source = 'Nhập tay';
      if (parts.length === 2) {
        if (/\d{3,}|[₫đk]/i.test(parts[1])) {
          price = parts[1];
        } else {
          source = parts[1];
        }
      } else if (parts.length >= 3) {
        price = parts[1];
        source = parts[2];
      }
      items.push({ title, price, source });
    }
    return items;
  }

  function updateQuickTextCounter() {
    const items = parseQuickTextItems();
    const el = $('cluster-quick-count');
    const btn = $('run-cluster-quick-btn');
    if (el) el.textContent = `${items.length} dòng hợp lệ${items.length === 1 ? ' (cần tối thiểu 2 dòng)' : ''}`;
    if (btn) btn.disabled = state.cluster.busy || items.length < 2;
  }

  async function runClusterBenchmark() {
    const mySeq = ++state.cluster.reqSeq;
    state.cluster.busy = true;
    const btn = $('run-cluster-bench-btn');
    btn.disabled = true;
    btn.textContent = 'Đang gom cụm...';
    const nProds = $('cluster-num-prods').value;
    setClusterLoading(
      true,
      `Đang gom cụm bộ mẫu đa sàn (${nProds} sản phẩm gốc)...`,
      'AI đang mã hóa ảnh, chấm chéo tiêu đề bằng Cross-Encoder và đo đối chứng NAM-PM vs Naive Fusion trên GPU.'
    );
    try {
      const fd = new FormData();
      fd.append('num_products', nProds);
      fd.append('noisy_mode', $('cluster-noise-mode').value);
      fd.append('seed', '42');
      const res = await fetch('/api/cluster/benchmark', { method: 'POST', body: fd });
      const data = await parseJsonSafe(res);
      if (mySeq !== state.cluster.reqSeq) return;
      renderClusterResult(data, 'bộ mẫu đa sàn');
    } catch (err) {
      if (mySeq === state.cluster.reqSeq) {
        showToast(err.message || 'Lỗi khi chạy gom cụm mẫu');
      }
    } finally {
      if (mySeq === state.cluster.reqSeq) {
        state.cluster.busy = false;
        setClusterLoading(false);
        btn.disabled = false;
        btn.textContent = 'Chạy thử gom cụm ngay';
        renderClusterClipsPicker();
        updateQuickTextCounter();
      }
    }
  }

  async function runClusterClips() {
    const selectedIds = state.clips
      .filter((c) => state.cluster.selectedClipIds.has(c.id))
      .map((c) => c.id);
    if (selectedIds.length < 2) {
      showToast('Hãy chọn ít nhất 2 sản phẩm để hệ thống so sánh và gom cụm.');
      return;
    }

    const mySeq = ++state.cluster.reqSeq;
    state.cluster.busy = true;
    const btn = $('run-cluster-clips-btn');
    btn.disabled = true;
    btn.textContent = 'Đang gom cụm...';
    setClusterLoading(
      true,
      `Đang gom cụm ${selectedIds.length} tin bạn đã bắt từ Shopee / Lazada...`,
      'AI đang so khớp ảnh + tiêu đề, xếp shop rẻ nhất lên đầu và kiểm tra chặn ghép nhầm khác loại.'
    );
    try {
      const fd = new FormData();
      fd.append('clip_ids', selectedIds.join(','));
      const res = await fetch('/api/cluster/clips', { method: 'POST', body: fd });
      const data = await parseJsonSafe(res);
      if (mySeq !== state.cluster.reqSeq) return;
      renderClusterResult(data, `${selectedIds.length} tin đã bắt từ trình duyệt`);
    } catch (err) {
      if (mySeq === state.cluster.reqSeq) {
        showToast(err.message || 'Hộp thư tiện ích chưa đủ sản phẩm');
      }
    } finally {
      if (mySeq === state.cluster.reqSeq) {
        state.cluster.busy = false;
        setClusterLoading(false);
        renderClusterClipsPicker();
        updateQuickTextCounter();
      }
    }
  }

  async function runClusterQuick() {
    const items = parseQuickTextItems();
    if (items.length < 2) {
      showToast('Cần nhập ít nhất 2 dòng sản phẩm để gom cụm.');
      return;
    }

    const mySeq = ++state.cluster.reqSeq;
    state.cluster.busy = true;
    const btn = $('run-cluster-quick-btn');
    btn.disabled = true;
    btn.textContent = 'Đang gom cụm...';
    setClusterLoading(
      true,
      `Đang phân tích và gom cụm ${items.length} sản phẩm bạn vừa dán...`,
      'Không có ảnh nên cổng QCA-Gate tự dồn trọng số sang văn bản + Cross-Encoder và kiểm định thuộc tính SKU.'
    );
    try {
      const res = await fetch('/api/cluster/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ items }),
      });
      const data = await parseJsonSafe(res);
      if (mySeq !== state.cluster.reqSeq) return;
      renderClusterResult(data, `${items.length} tin bạn vừa dán`);
    } catch (err) {
      if (mySeq === state.cluster.reqSeq) {
        showToast(err.message || 'Không thể gom cụm danh sách vừa nhập');
      }
    } finally {
      if (mySeq === state.cluster.reqSeq) {
        state.cluster.busy = false;
        setClusterLoading(false);
        btn.textContent = 'Gom cụm danh sách này';
        updateQuickTextCounter();
        renderClusterClipsPicker();
      }
    }
  }

  async function runClusterUpload() {
    if (!state.cluster.csvFile) return;
    const mySeq = ++state.cluster.reqSeq;
    state.cluster.busy = true;
    const btn = $('run-cluster-upload-btn');
    btn.disabled = true;
    btn.textContent = 'Đang xử lý file...';
    setClusterLoading(
      true,
      `Đang đọc và gom cụm file ${state.cluster.csvFile.name}...`,
      'AI đang tải ảnh (nếu có), chấm độ giống bằng NAM-PM v2 và xếp hạng giá rẻ nhất trong từng nhóm.'
    );
    try {
      const fd = new FormData();
      fd.append('file', state.cluster.csvFile, state.cluster.csvFile.name);
      const res = await fetch('/api/cluster/upload', { method: 'POST', body: fd });
      const data = await parseJsonSafe(res);
      if (mySeq !== state.cluster.reqSeq) return;
      renderClusterResult(data, `file ${state.cluster.csvFile.name}`);
      showToast(`Đã gom cụm ${data.summary.total_items} dòng từ ${state.cluster.csvFile.name}`);
    } catch (err) {
      if (mySeq === state.cluster.reqSeq) {
        showToast(err.message || 'Không thể đọc file tải lên');
      }
    } finally {
      if (mySeq === state.cluster.reqSeq) {
        state.cluster.busy = false;
        setClusterLoading(false);
        btn.disabled = !state.cluster.csvFile;
        btn.textContent = 'Gom cụm file đã chọn';
        renderClusterClipsPicker();
        updateQuickTextCounter();
      }
    }
  }

  function renderClusterResult(data, sourceLabel = '') {
    state.cluster.hasResult = true;
    state.cluster.lastData = data;
    state.cluster.resultFilter = 'all';
    state.cluster.resultQuery = '';
    if ($('cl-result-search')) $('cl-result-search').value = '';
    document.querySelectorAll('#cl-result-tabs [data-rfilter]').forEach((b) => {
      const active = b.dataset.rfilter === 'all';
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });

    $('cluster-empty').classList.add('hidden');
    $('cluster-results').classList.remove('hidden');
    $('export-cluster-csv').disabled = false;

    const s = data.summary;
    const clusters = data.clusters || [];
    const blocked = data.blocked_conflicts || [];
    const singles = data.singletons || [];

    $('cl-kpi-items').textContent = `${s.total_items} tin`;
    $('cl-kpi-dups').textContent = `${s.duplicate_clusters} nhóm (${s.duplicate_items} tin)`;
    $('cl-kpi-singles').textContent = `${s.singleton_count} tin`;
    $('cl-kpi-blocked').textContent = `${s.blocked_conflicts_count} cặp`;
    $('cl-kpi-time').textContent = `Xử lý ${s.total_ms} ms`;

    // Plain-language verdict banner
    const verdictEl = $('cl-verdict-text');
    const blockedTotal = Number(s.blocked_conflicts_count || blocked.length || 0);
    const srcText = sourceLabel
      ? (sourceLabel.includes('tin') ? `Từ ${esc(sourceLabel)}` : `Từ ${esc(sourceLabel)} (${s.total_items} tin)`)
      : `Từ ${s.total_items} tin đăng`;
    if (clusters.length > 0) {
      const topCluster = clusters[0];
      const priceHint = topCluster.min_price
        ? (topCluster.price_spread
          ? ` — nhóm lớn nhất có giá từ <strong>${esc(topCluster.min_price)}</strong> (tiết kiệm ${esc(topCluster.price_spread)})`
          : ` — giá tốt nhất từ <strong>${esc(topCluster.min_price)}</strong>`)
        : '';
      const blockHint = blockedTotal > 0
        ? ` và <strong>chặn ${blockedTotal} cặp dễ nhầm cùng hãng</strong>`
        : '';
      verdictEl.innerHTML = `${srcText}, AI gom được <strong>${clusters.length} nhóm bán cùng sản phẩm</strong> (${s.duplicate_items} tin trùng)${priceHint}, giữ riêng <strong>${singles.length} sản phẩm độc lập</strong>${blockHint}.`;
    } else {
      const blockHint = blockedTotal > 0
        ? ` (đã chủ động <strong>tách ${blockedTotal} cặp cùng hãng nhưng khác loại</strong> để không ghép nhầm)`
        : '';
      verdictEl.innerHTML = `${srcText}, cả <strong>${singles.length} tin đều là các sản phẩm khác nhau</strong> nên chưa có nhóm nào trùng${blockHint}. Để thấy AI gom nhiều shop cùng bán 1 món, hãy thử bấm <strong>Điền & chạy thử 8 tin mẫu</strong> hoặc quét 1 trang tìm kiếm Shopee/Lazada.`;
    }

    // Update filter tab badges
    $('cl-rf-all').textContent = `Tất cả (${s.total_items})`;
    $('cl-rf-dups').textContent = `Nhóm cùng SP (${clusters.length})`;
    $('cl-rf-blocked').textContent = `Chặn ghép nhầm (${blockedTotal})`;
    $('cl-rf-singles').textContent = `SP riêng lẻ (${singles.length})`;

    // Collapsible Ground-Truth Scientific Evaluation (NAM-PM vs Naive Fusion)
    const mBox = $('cluster-metrics-box');
    if (data.metrics) {
      mBox.classList.remove('hidden');
      mBox.open = false;
      const m = data.metrics;
      $('cl-metrics-summary-text').textContent =
        `Xem đối chứng khoa học · NAM-PM đạt F1 ${pct(m.nampm.pairwise_f1)} vs Naive Fusion ${pct(m.naive.pairwise_f1)} (ARI ${m.nampm.ari.toFixed(3)})`;
      $('cl-nam-count-tag').textContent = `${m.nampm_clusters} cụm / gốc ${m.gt_clusters}`;
      $('cl-nam-f1').textContent = pct(m.nampm.pairwise_f1);
      $('cl-nam-ari').textContent = m.nampm.ari.toFixed(3);
      $('cl-nam-p').textContent = pct(m.nampm.pairwise_precision);
      $('cl-nam-r').textContent = pct(m.nampm.pairwise_recall);

      $('cl-naive-count-tag').textContent = `${m.naive_clusters} cụm / gốc ${m.gt_clusters}`;
      $('cl-naive-f1').textContent = pct(m.naive.pairwise_f1);
      $('cl-naive-ari').textContent = m.naive.ari.toFixed(3);
      $('cl-naive-p').textContent = pct(m.naive.pairwise_precision);
      $('cl-naive-r').textContent = pct(m.naive.pairwise_recall);
    } else {
      mBox.classList.add('hidden');
    }

    renderFilteredClusterSections();
  }

  function renderFilteredClusterSections() {
    const data = state.cluster.lastData;
    if (!data) return;

    const f = state.cluster.resultFilter;
    const q = (state.cluster.resultQuery || '').trim().toLowerCase();

    const matchesText = (txt) => !q || String(txt || '').toLowerCase().includes(q);

    // 1. Duplicate clusters
    const rawClusters = data.clusters || [];
    const clusters = q
      ? rawClusters.filter((c) => matchesText(c.canonical_title) || (c.items || []).some((m) => matchesText(m.title) || matchesText(m.source)))
      : rawClusters;
    const dupSec = $('cl-dup-section');
    const dupList = $('cl-dup-list');
    const showDups = f === 'all' || f === 'dups';
    dupSec.classList.toggle('hidden', !showDups);
    $('cl-dup-caption').textContent = `${clusters.length} nhóm có từ 2 tin đăng trở lên`;

    if (showDups) {
      if (!clusters.length) {
        dupList.innerHTML = q
          ? '<div class="empty-box"><p class="empty-title">Không có nhóm trùng nào khớp từ khóa lọc</p><p class="empty-desc">Hãy thử xóa ô tìm kiếm hoặc chuyển sang tab Tất cả.</p></div>'
          : '<div class="empty-box"><p class="empty-title">Chưa có nhóm sản phẩm trùng nhau trong đợt này</p><p class="empty-desc">Các tin bạn chọn hiện đều là sản phẩm độc lập. Hãy thử quét một trang tìm kiếm Shopee/Lazada hoặc chuyển sang mục "Dán nhanh" và bấm "Điền & chạy thử 8 tin mẫu".</p></div>';
      } else {
        dupList.innerHTML = clusters
          .map((c, idx) => {
            const priceSpan = c.min_price && c.max_price && c.min_price !== c.max_price
              ? `<span class="tag tag-ok">Từ ${esc(c.min_price)}${c.price_spread ? ` · Tiết kiệm ${esc(c.price_spread)}` : ` → ${esc(c.max_price)}`}</span>`
              : c.min_price
                ? `<span class="tag">${esc(c.min_price)}</span>`
                : '';
            const varTag = c.matched_variants?.length
              ? `<span class="tag tag-accent">Khớp phân loại: ${esc(c.matched_variants.join(', '))}</span>`
              : '';
            const membersHtml = (c.items || [])
              .map(
                (m, mIdx) => `
              <div class="cluster-member${m.is_cheapest ? ' is-cheapest-row' : ''}">
                <span class="member-rank">#${mIdx + 1}</span>
                <img class="member-thumb" src="${esc(m.image_url)}" alt="${esc(m.title)}" loading="lazy">
                <div class="row-info">
                  <div class="row-title">${esc(m.title)}</div>
                  <div class="row-meta">
                    <span>${esc(m.source)}</span>
                    ${m.noise_tag && m.noise_tag !== 'Sạch' ? `<span>·</span><span class="tag tag-warn">${esc(m.noise_tag)}</span>` : ''}
                    ${safeHttpUrl(m.page_url) ? `<span>·</span><a href="${esc(safeHttpUrl(m.page_url))}" target="_blank" rel="noopener noreferrer" style="text-decoration:underline; color:var(--text-primary)">Mở shop</a>` : ''}
                  </div>
                </div>
                <div class="member-price-col">
                  ${m.price ? `<span class="mono" style="font-size:13.5px; color:var(--text-primary)">${esc(m.price)}</span>` : '<span class="panel-meta">Chưa có giá</span>'}
                  ${m.is_cheapest ? '<span class="tag tag-ok">Rẻ nhất</span>' : ''}
                </div>
              </div>`
              )
              .join('');
            return `
            <article class="cluster-card">
              <div class="cluster-card-head">
                <div class="cluster-head-left">
                  <span class="cluster-id">Nhóm ${idx + 1}</span>
                  <span class="cluster-title" title="${esc(c.canonical_title)}">${esc(c.canonical_title)}</span>
                </div>
                <div class="cluster-head-right">
                  <span class="tag">${c.size} shop</span>
                  ${priceSpan}
                  ${varTag}
                  <span class="tag mono" title="Điểm tương đồng trung bình NAM-PM và phân bổ cổng ảnh/chữ">Độ khớp ${pct(c.avg_match_prob)}</span>
                </div>
              </div>
              <div>${membersHtml}</div>
            </article>`;
          })
          .join('');
      }
    }

    // 2. Blocked sibling-SKU conflicts
    const rawBlocked = data.blocked_conflicts || [];
    const blocked = q
      ? rawBlocked.filter((b) => matchesText(b.title_a) || matchesText(b.title_b) || matchesText((b.reasons || []).join(' ')))
      : rawBlocked;
    const bPanel = $('cl-blocked-panel');
    const showBlocked = (f === 'all' && blocked.length > 0) || f === 'blocked';
    bPanel.classList.toggle('hidden', !showBlocked);
    if (showBlocked) {
      if (!blocked.length) {
        $('cl-blocked-list').innerHTML = '<p class="panel-meta" style="padding:12px 0;">Không có cặp xung đột cùng hãng nào trong danh sách này.</p>';
      } else {
        $('cl-blocked-list').innerHTML = blocked
          .map(
            (b) => `
          <div class="conflict-row">
            <div class="row-info">
              <div class="conflict-pair">
                <span>${esc(b.title_a)}</span>
                <span class="conflict-sep">KHÁC LOẠI</span>
                <span>${esc(b.title_b)}</span>
              </div>
              <div class="row-meta">${esc((b.reasons || []).join(' · '))}</div>
            </div>
            <span class="tag tag-err" title="Điểm trước và sau kiểm định thuộc tính SKU">Đã tách riêng</span>
          </div>`
          )
          .join('');
      }
    }

    // 3. Singletons
    const rawSingles = data.singletons || [];
    const singles = q
      ? rawSingles.filter((m) => matchesText(m.title) || matchesText(m.source))
      : rawSingles;
    const sSec = $('cl-single-section');
    const showSingles = (f === 'all' && singles.length > 0) || f === 'singles';
    sSec.classList.toggle('hidden', !showSingles);
    if (showSingles) {
      $('cl-single-caption').textContent = `${singles.length} sản phẩm chỉ xuất hiện ở 1 tin đăng`;
      if (!singles.length) {
        $('cl-single-grid').innerHTML = '<div class="empty-box" style="grid-column:1/-1;"><p class="empty-title">Không có sản phẩm đứng riêng lẻ nào</p></div>';
      } else {
        $('cl-single-grid').innerHTML = singles
          .map(
            (m) => `
          <div class="singleton-item">
            <img class="member-thumb" src="${esc(m.image_url)}" alt="${esc(m.title)}" loading="lazy">
            <div class="row-info">
              <div class="row-title">${esc(m.title)}</div>
              <div class="row-meta">
                <span>${esc(m.source)}</span>
                ${m.price ? `<span>·</span><span class="mono" style="color:var(--text-primary)">${esc(m.price)}</span>` : ''}
                ${safeHttpUrl(m.page_url) ? `<span>·</span><a href="${esc(safeHttpUrl(m.page_url))}" target="_blank" rel="noopener noreferrer" style="text-decoration:underline; color:var(--text-secondary)">Mở shop</a>` : ''}
              </div>
            </div>
          </div>`
          )
          .join('');
      }
    }
  }

  /* ======================== VIEW 5: CONTINUAL & ACTIVE LEARNING ======================== */
  async function submitFeedbackAction(payload) {
    try {
      const res = await fetch('/api/feedback', {
        method: 'POST',
        headers: apiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
      });
      const data = await parseJsonSafe(res);
      showToast(payload.label === 1 ? 'Đã lưu phản hồi: Cùng sản phẩm' : 'Đã lưu phản hồi: Khác sản phẩm');
      await fetchHealth();
      if (state.view === 'learning') await fetchLearningDashboard();
      return data;
    } catch (err) {
      showToast(err.message || 'Không thể lưu phản hồi');
    }
  }

  function fmtIsoVn(isoStr) {
    if (!isoStr) return '--';
    const m = String(isoStr).match(/^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}:\d{2}:\d{2})/);
    if (m) return `${m[3]}/${m[2]}/${m[1]} ${m[4]}`;
    return String(isoStr);
  }

  async function fetchLearningDashboard() {
    try {
      const [sRes, qRes, pRes] = await Promise.all([
        fetch('/api/learning/status'),
        fetch('/api/learning/queue?limit=25'),
        fetch('/api/learning/pairs?limit=40'),
      ]);
      const st = await parseJsonSafe(sRes);
      const qd = await parseJsonSafe(qRes);
      const pd = await parseJsonSafe(pRes);

      const s = st.stats || {};
      $('lrn-kpi-items').textContent = String(s.lake_items || 0);
      $('lrn-kpi-total-pairs').textContent = `${s.total_new_pairs || 0} (${s.positive_pairs || 0}+ / ${s.negative_pairs || 0}-)`;
      $('lrn-kpi-src-split').textContent = `${s.teacher_pseudo_pairs || 0} / ${s.human_feedback_pairs || 0}`;
      $('lrn-kpi-queue').textContent = String(s.pending_uncertain_queue || 0);
      $('lrn-kpi-ver').textContent = `${st.model_version} (T=${st.temperature})`;

      const chkAuto = $('chk-auto-train');
      if (chkAuto) chkAuto.checked = Boolean(st.auto_train_enabled);
      const deltaEl = $('lrn-delta-target');
      if (deltaEl) deltaEl.textContent = String(st.auto_train_delta_pairs || 8);
      const autoSt = $('lrn-auto-status');
      const intelSuffix = (st.learned_brands_count || st.learned_prototypes_count)
        ? ` · ${st.learned_brands_count || 0} hãng tự học · ${st.learned_prototypes_count || 0} prototype`
        : '';
      if (autoSt) {
        if (st.auto_train_in_progress) {
          autoSt.textContent = 'Đang tự huấn luyện ngầm trên GPU...';
          autoSt.className = 'tag tag-warn mono';
        } else if (st.auto_train_enabled) {
          autoSt.textContent = `Tự học: Bật · Tích ${st.pairs_since_last_auto_train || 0}/${st.auto_train_delta_pairs || 8} cặp${intelSuffix}`;
          autoSt.className = 'tag tag-ok mono';
        } else {
          autoSt.textContent = `Tự học ngầm: Đang tắt${intelSuffix}`;
          autoSt.className = 'tag mono';
        }
      }

      const lBadge = $('nav-learning-count');
      if (lBadge) lBadge.textContent = String(s.pending_uncertain_queue || 0);

      // 1. Model Version Evolution History (with exact timestamps!)
      const vBox = $('lrn-versions-box');
      const vers = st.versions || [];
      if (!vers.length) {
        vBox.innerHTML = '<p class="panel-meta">Chưa có vòng lặp nâng cấp nào (đang chạy bản gốc M8_NAM_PM_v2). Hãy bấm <strong>Chạy 1 vòng tự học ngay</strong> ở trên hoặc lướt Shopee để hệ thống tự tích đủ 8 cặp mới.</p>';
      } else {
        vBox.innerHTML = `
          <table class="cue-table">
            <thead>
              <tr>
                <th>Ngày giờ cập nhật</th>
                <th>Phiên bản</th>
                <th>Dữ liệu (Người / Tự học)</th>
                <th class="num-col">T0 AUC (Trước → Sau)</th>
                <th class="num-col">T_new F1 (Trước → Sau)</th>
                <th>Trạng thái</th>
              </tr>
            </thead>
            <tbody>
              ${vers
                .map(
                  (v) => `
                <tr>
                  <td class="mono">${esc(fmtIsoVn(v.created_at))}</td>
                  <td class="mono">${esc(v.version_id)}</td>
                  <td class="mono">${v.n_human_pairs} / ${v.n_pseudo_pairs} (+${v.n_replay_pairs} replay)</td>
                  <td class="mono">${Number(v.t0_auc_before).toFixed(3)} → ${Number(v.t0_auc_after).toFixed(3)}</td>
                  <td class="mono">${Number(v.tnew_f1_before).toFixed(3)} → ${Number(v.tnew_f1_after).toFixed(3)}</td>
                  <td><span class="tag ${v.promoted ? 'tag-ok' : 'tag-err'}">${v.promoted ? 'Đã phê duyệt' : 'Từ chối (An toàn)'}</span></td>
                </tr>`
                )
                .join('')}
            </tbody>
          </table>`;
      }

      // 2. Timestamped Accumulated Training Pairs Log
      const pBox = $('lrn-pairs-box');
      const pairs = pd.pairs || [];
      if (!pairs.length) {
        pBox.innerHTML = '<p class="panel-meta">Chưa có cặp huấn luyện nào trong Live Data Lake. Khi bạn lướt Shopee/Lazada hoặc bấm Tự thu thập cặp, dữ liệu sẽ tự hiện tại đây kèm ngày giờ.</p>';
      } else {
        pBox.innerHTML = `
          <div class="pairs-table-wrap">
            <table class="cue-table">
              <thead>
                <tr>
                  <th style="width:142px;">Ngày giờ thêm</th>
                  <th>Cặp sản phẩm huấn luyện (A ↔ B)</th>
                  <th style="width:124px;">Nhãn</th>
                  <th style="width:118px;">Nguồn</th>
                  <th class="num-col" style="width:76px;">Tin cậy</th>
                </tr>
              </thead>
              <tbody>
                ${pairs
                  .map(
                    (p) => `
                  <tr>
                    <td class="mono" style="white-space:nowrap; font-size:11.5px;">${esc(p.created_at_vn || fmtIsoVn(p.created_at))}</td>
                    <td style="font-size:12px;">
                      <div>${esc(p.title_a)}</div>
                      <div style="color:var(--text-secondary); margin-top:2px;"><span style="color:var(--accent)">↔</span> ${esc(p.title_b)}</div>
                    </td>
                    <td><span class="tag ${Number(p.label) === 1 ? 'tag-ok' : 'tag-err'}" style="white-space:nowrap;">${Number(p.label) === 1 ? 'Cùng SP (1)' : 'Khác SP (0)'}</span></td>
                    <td><span class="tag" style="white-space:nowrap;">${p.source === 'human_feedback' ? 'Người dạy' : 'Tự học'}</span></td>
                    <td class="mono">${pct(p.confidence)}</td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>`;
      }

      // 3. Active Learning Queue
      const qList = $('lrn-queue-list');
      const qEmpty = $('lrn-queue-empty');
      const items = qd.queue || [];
      if (!items.length) {
        qList.innerHTML = '';
        qEmpty.classList.remove('hidden');
      } else {
        qEmpty.classList.add('hidden');
        qList.innerHTML = items
          .map(
            (q) => `
          <div class="learning-queue-row">
            <div class="row-info">
              <div class="row-title">${esc(q.title_a)} <span style="color:var(--accent)">↔</span> ${esc(q.title_b)}</div>
              <div class="row-meta">
                <span class="mono" style="font-size:11px;">${esc(fmtIsoVn(q.created_at))}</span>
                <span>·</span>
                <span class="tag mono">Dự đoán ${pct(q.pred_prob)}</span>
                <span class="tag tag-warn mono">Bất định ${pct(q.uncertainty)}</span>
                <span class="tag mono">OOD ${pct(q.ood_score)}</span>
                ${q.why_uncertain ? `<span class="tag">${esc(q.why_uncertain)}</span>` : ''}
              </div>
            </div>
            <div class="clip-actions">
              <button type="button" class="btn btn-primary btn-sm" data-q-action="pos" data-qid="${esc(q.queue_id)}">Cùng SP (1)</button>
              <button type="button" class="btn btn-secondary btn-sm" data-q-action="neg" data-qid="${esc(q.queue_id)}">Khác SP (0)</button>
              <button type="button" class="btn btn-ghost btn-sm" data-q-action="dismiss" data-qid="${esc(q.queue_id)}">Bỏ qua</button>
            </div>
          </div>`
          )
          .join('');
      }
    } catch (err) {
      showToast(err.message || 'Lỗi tải trạng thái Học liên tục');
    }
  }

  async function runImportLearningBundle(file) {
    if (!file) return;
    const lbl = $('lrn-import-label');
    const btnLbl = $('lrn-import-btn-label');
    if (lbl) lbl.textContent = `Đang gộp ${file.name} và tự học...`;
    if (btnLbl) btnLbl.textContent = 'Đang xử lý...';
    try {
      const fd = new FormData();
      fd.append('file', file, file.name);
      fd.append('auto_train', 'true');
      const res = await fetch('/api/learning/import-bundle', { method: 'POST', headers: apiHeaders(), body: fd });
      const data = await parseJsonSafe(res);
      const m = data.merge || {};
      const tr = data.train;
      const box = $('lrn-update-report');
      box.className = `audit-box mt-4 is-variant-match`;
      const mergeLine = `Đã gộp từ ${esc(data.filename)}: +${m.items_added || 0} SP mới (bỏ qua ${m.items_skipped || 0} trùng), +${m.pairs_added || 0} cặp học mới${m.pairs_updated ? ` (nâng cấp ${m.pairs_updated} cặp)` : ''}.`;
      const trainLine = tr && tr.updated
        ? ` Đã tự học nâng cấp lên ${esc(tr.version_id)} (T0 AUC ${tr.t0_before.auc} → ${tr.t0_after.auc}, T_new F1 ${tr.tnew_before.f1} → ${tr.tnew_after.f1}).`
        : (tr ? ` ${esc(tr.notes || tr.reason || '')}` : '');
      box.innerHTML = `
        <div class="audit-head">
          <span>Gộp dữ liệu nhóm thành công · Tổng kho sống: ${data.stats.lake_items} SP · ${data.stats.total_new_pairs} cặp học</span>
          <span class="mono">${esc(data.model_version)}</span>
        </div>
        <div class="audit-item">${mergeLine}${trainLine}</div>`;
      showToast(`Đã gộp +${m.items_added || 0} SP, +${m.pairs_added || 0} cặp học từ ${file.name}!`);
      await fetchLearningDashboard();
      await fetchHealth();
    } catch (err) {
      showToast(err.message || 'Không thể nhập gói dữ liệu tự học');
    } finally {
      if (lbl) lbl.innerHTML = 'Chọn hoặc kéo thả file <strong>.zip</strong> / <strong>.csv</strong> / <strong>.db</strong>';
      if (btnLbl) btnLbl.textContent = 'Nhập & gộp ngay';
    }
  }

  async function runAutoLearningCycle() {
    const btn = $('btn-learning-auto-cycle');
    btn.disabled = true;
    btn.textContent = 'Đang tự thu thập & huấn luyện...';
    try {
      const res = await fetch('/api/learning/auto-cycle', { method: 'POST', headers: apiHeaders() });
      const data = await parseJsonSafe(res);
      const box = $('lrn-update-report');
      box.className = `audit-box mt-4${data.updated ? ' is-variant-match' : ''}`;
      const h = data.harvest || {};
      const harvTxt = `Tự thu thập mới: +${h.harvested_total || 0} cặp (${h.harvested_pos || 0} dương, ${h.harvested_neg || 0} âm khó)`;
      if (data.updated) {
        box.innerHTML = `
          <div class="audit-head">
            <span>Hoàn tất vòng tự học · Nâng cấp lên ${esc(data.version_id)} (${data.elapsed_sec}s)</span>
            <span class="mono">Temp=${data.temperature}</span>
          </div>
          <div class="audit-item">${harvTxt} · T0 AUC: ${data.t0_before.auc} → ${data.t0_after.auc} (không quên T0) · Dữ liệu mới F1: ${data.tnew_before.f1} → ${data.tnew_after.f1}</div>`;
        showToast(`Đã hoàn tất vòng tự học & nâng cấp lên ${data.version_id}!`);
      } else {
        box.innerHTML = `<div class="audit-item">${harvTxt} · ${esc(data.reason || data.notes || 'Chưa cần nâng cấp thêm')}</div>`;
        showToast(data.reason || data.notes || 'Đã thu thập cặp mới');
      }
      await fetchLearningDashboard();
      await fetchHealth();
    } catch (err) {
      showToast(err.message || 'Lỗi khi chạy vòng tự học');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Chạy 1 vòng tự học ngay';
    }
  }

  async function runAutoHarvest() {
    const btn = $('btn-learning-harvest');
    btn.disabled = true;
    btn.textContent = 'Đang tự thu thập...';
    try {
      const res = await fetch('/api/learning/harvest', {
        method: 'POST',
        headers: apiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ domain: 'live_lake', max_pairs: 60 }),
      });
      const data = await parseJsonSafe(res);
      showToast(`Đã tự thu thập ${data.harvested_total} cặp (${data.harvested_pos} dương, ${data.harvested_neg} âm khó)`);
      await fetchLearningDashboard();
      await fetchHealth();
    } catch (err) {
      showToast(err.message || 'Tự thu thập thất bại');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Tự thu thập cặp từ dữ liệu mới';
    }
  }

  async function runContinualUpdate() {
    const btn = $('btn-learning-update');
    btn.disabled = true;
    btn.textContent = 'Đang huấn luyện thích nghi...';
    try {
      const res = await fetch('/api/learning/update', {
        method: 'POST',
        headers: apiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ epochs: 12, lr: 0.0005, min_new_pairs: 4 }),
      });
      const data = await parseJsonSafe(res);
      const box = $('lrn-update-report');
      box.className = `audit-box mt-4${data.updated ? ' is-variant-match' : ''}`;
      if (data.updated) {
        box.innerHTML = `
          <div class="audit-head">
            <span>Cập nhật thành công phiên bản ${esc(data.version_id)} (${data.elapsed_sec}s)</span>
            <span class="mono">Temp=${data.temperature}</span>
          </div>
          <div class="audit-item">T0 Holdout AUC: ${data.t0_before.auc} → ${data.t0_after.auc} (không quên T0) · Dữ liệu mới F1: ${data.tnew_before.f1} → ${data.tnew_after.f1}</div>`;
        showToast('Đã nâng cấp mô hình NAM-PM v2 thành công!');
      } else {
        box.innerHTML = `<div class="audit-item">${esc(data.reason || data.notes || 'Chưa đủ điều kiện cập nhật')}</div>`;
        showToast(data.reason || 'Chưa đủ dữ liệu mới để cập nhật');
      }
      await fetchLearningDashboard();
      await fetchHealth();
    } catch (err) {
      showToast(err.message || 'Lỗi khi cập nhật mô hình');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Cập nhật mô hình (Continual Update)';
    }
  }

  /* ======================== EVENT WIRING ======================== */
  function wireEvents() {
    // Sidebar nav
    document.querySelectorAll('.nav-item[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => switchView(btn.dataset.view));
    });

    $('topbar-clips-btn').addEventListener('click', () => switchView('clips'));
    $('open-ext-guide-btn').addEventListener('click', () => $('ext-dialog').showModal());
    $('clips-install-btn').addEventListener('click', () => $('ext-dialog').showModal());
    $('clips-empty-guide-btn').addEventListener('click', () => $('ext-dialog').showModal());
    $('ext-dialog-close').addEventListener('click', () => $('ext-dialog').close());
    $('detail-dialog-close').addEventListener('click', () => $('detail-dialog').close());
    $('copy-ext-path-btn').addEventListener('click', copyExtPath);
    $('modal-copy-path-btn').addEventListener('click', copyExtPath);

    // Search View
    bindDropzone($('search-dropzone'), $('search-file-input'), (file) => {
      setSearchFile(file, file.name || 'Ảnh tải lên');
      runSearch();
    });

    $('search-clear-img').addEventListener('click', (e) => {
      e.stopPropagation();
      state.search.file = null;
      state.search.sampleId = '';
      state.search.clipId = '';
      setSearchPreview('', 'Tự chọn hoặc dán ảnh');
      renderSearchPresets();
    });

    $('search-preset-pills').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-sample-id]');
      if (btn) loadCatalogSampleIntoSearch(btn.dataset.sampleId, true);
    });

    $('run-search-btn').addEventListener('click', runSearch);
    $('search-img-noise').addEventListener('change', () => {
      if (state.search.lastResponse || state.search.sampleId || state.search.file || state.search.clipId) runSearch();
    });
    $('search-txt-noise').addEventListener('change', () => {
      if (state.search.lastResponse || state.search.sampleId || state.search.file || state.search.clipId) runSearch();
    });

    $('top1-compare-btn').addEventListener('click', () => {
      const top1 = state.search.lastResponse?.results?.[0];
      if (top1) transferSearchToCompare(top1);
    });

    $('search-results-body').addEventListener('click', (e) => {
      const fbBtn = e.target.closest('button[data-fb-token]');
      if (fbBtn) {
        submitFeedbackAction({ pair_token: fbBtn.dataset.fbToken, label: Number(fbBtn.dataset.fbLabel) });
        fbBtn.disabled = true;
        return;
      }
      const btn = e.target.closest('button[data-inspect-idx]');
      if (btn) openCandidateInspector(Number(btn.dataset.inspectIdx));
    });

    $('cmp-fb-pos')?.addEventListener('click', () => {
      if (state.compare.lastPairToken) {
        submitFeedbackAction({ pair_token: state.compare.lastPairToken, label: 1 });
      }
    });
    $('cmp-fb-neg')?.addEventListener('click', () => {
      if (state.compare.lastPairToken) {
        submitFeedbackAction({ pair_token: state.compare.lastPairToken, label: 0 });
      }
    });

    $('btn-learning-refresh')?.addEventListener('click', fetchLearningDashboard);
    $('btn-learning-auto-cycle')?.addEventListener('click', runAutoLearningCycle);

    const impDrop = $('lrn-import-drop');
    const impInput = $('lrn-import-file');
    if (impDrop && impInput) {
      impDrop.addEventListener('click', () => impInput.click());
      impDrop.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          impInput.click();
        }
      });
      impInput.addEventListener('change', () => {
        if (impInput.files && impInput.files[0]) {
          runImportLearningBundle(impInput.files[0]);
          impInput.value = '';
        }
      });
      impDrop.addEventListener('dragover', (e) => {
        e.preventDefault();
        impDrop.classList.add('drag-over');
      });
      impDrop.addEventListener('dragleave', () => impDrop.classList.remove('drag-over'));
      impDrop.addEventListener('drop', (e) => {
        e.preventDefault();
        impDrop.classList.remove('drag-over');
        if (e.dataTransfer?.files?.[0]) runImportLearningBundle(e.dataTransfer.files[0]);
      });
    }
    $('btn-learning-harvest')?.addEventListener('click', runAutoHarvest);
    $('btn-learning-update')?.addEventListener('click', runContinualUpdate);
    $('chk-auto-train')?.addEventListener('change', async (e) => {
      try {
        const res = await fetch('/api/learning/auto-config', {
          method: 'POST',
          headers: apiHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ enabled: e.target.checked, delta_pairs: 8 }),
        });
        await parseJsonSafe(res);
        showToast(e.target.checked ? 'Đã bật tự động huấn luyện ngầm mỗi +8 cặp mới' : 'Đã tắt tự động huấn luyện ngầm');
        await fetchLearningDashboard();
      } catch (err) {
        showToast(err.message || 'Không thể lưu cài đặt tự học');
      }
    });
    $('btn-learning-rollback-base')?.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/learning/rollback', {
          method: 'POST',
          headers: apiHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify({ version_id: 'base' }),
        });
        await parseJsonSafe(res);
        showToast('Đã khôi phục về mô hình gốc M8_NAM_PM_v2');
        await fetchLearningDashboard();
        await fetchHealth();
      } catch (err) {
        showToast(err.message || 'Không thể khôi phục');
      }
    });
    $('lrn-queue-list')?.addEventListener('click', async (e) => {
      const btn = e.target.closest('button[data-q-action]');
      if (!btn) return;
      const act = btn.dataset.qAction;
      const qid = btn.dataset.qid;
      if (act === 'pos' || act === 'neg') {
        await submitFeedbackAction({ queue_id: qid, label: act === 'pos' ? 1 : 0 });
      } else if (act === 'dismiss') {
        await fetch(`/api/learning/queue/${encodeURIComponent(qid)}/dismiss`, { method: 'POST', headers: apiHeaders() });
        await fetchLearningDashboard();
        await fetchHealth();
      }
    });

    // Compare View
    bindDropzone($('cmp-a-dropzone'), $('cmp-a-file'), (file) => {
      state.compare.lastFocusSide = 'a';
      setCompareSide('a', { file, previewUrl: URL.createObjectURL(file), label: file.name || 'Ảnh tải lên' });
    });
    bindDropzone($('cmp-b-dropzone'), $('cmp-b-file'), (file) => {
      state.compare.lastFocusSide = 'b';
      setCompareSide('b', { file, previewUrl: URL.createObjectURL(file), label: file.name || 'Ảnh tải lên' });
    });
    $('cmp-a-dropzone').addEventListener('focus', () => { state.compare.lastFocusSide = 'a'; });
    $('cmp-b-dropzone').addEventListener('focus', () => { state.compare.lastFocusSide = 'b'; });

    $('compare-presets').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-preset]');
      if (btn) applyComparePreset(btn.dataset.preset);
    });

    $('run-compare-btn').addEventListener('click', runCompare);
    $('cmp-b-img-noise').addEventListener('change', () => {
      if (!$('cmp-results').classList.contains('hidden')) runCompare();
    });
    $('cmp-b-txt-noise').addEventListener('change', () => {
      if (!$('cmp-results').classList.contains('hidden')) runCompare();
    });

    $('swap-compare-btn').addEventListener('click', () => {
      const prevA = { ...state.compare.a, title: $('cmp-a-title').value };
      const prevB = { ...state.compare.b, title: $('cmp-b-title').value };
      setCompareSide('a', prevB);
      setCompareSide('b', prevA);
      if (!$('cmp-results').classList.contains('hidden')) runCompare();
    });

    // Catalog View
    $('catalog-cat-pills').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-cat]');
      if (!btn) return;
      state.catalogFilter = btn.dataset.cat;
      renderCatalogFilters();
      renderCatalogGrid();
    });

    $('catalog-search-input').addEventListener('input', (e) => {
      state.catalogQuery = e.target.value;
      renderCatalogGrid();
    });

    $('catalog-grid').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-cat-action]');
      if (!btn) return;
      const item = state.catalog.find((it) => it.id === btn.dataset.id);
      if (!item) return;
      const act = btn.dataset.catAction;
      if (act === 'search') {
        switchView('search');
        loadCatalogSampleIntoSearch(item.id, true);
      } else if (act === 'a' || act === 'b') {
        setCompareSide(act, {
          sampleId: item.id,
          previewUrl: item.image_url,
          title: item.title,
          label: item.category_label,
        });
        showToast(`Đã đưa sản phẩm vào ô ${act.toUpperCase()}`);
        switchView('compare');
      }
    });

    // Clips View
    $('refresh-clips-btn').addEventListener('click', async () => {
      await fetchClips();
      await fetchHealth();
      showToast('Đã cập nhật hộp thư tiện ích');
    });

    $('clips-list').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-clip-action]');
      if (!btn) return;
      const clip = state.clips.find((c) => c.id === btn.dataset.id);
      if (!clip) return;
      const act = btn.dataset.clipAction;
      if (act === 'search') {
        loadClipIntoSearch(clip.id, true);
      } else if (act === 'a' || act === 'b') {
        setCompareSide(act, {
          clipId: clip.id,
          previewUrl: clip.image_url,
          title: clip.title,
          variants: clip.variants || [],
          label: `Tiện ích · ${clip.source}`,
        });
        showToast(`Đã đưa sản phẩm vào ô ${act.toUpperCase()}`);
        switchView('compare');
      } else if (act === 'delete') {
        deleteClip(clip.id);
      }
    });

    // Batch Clustering & CSV View
    $('cluster-mode-pills').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-cmode]');
      if (btn) switchClusterMode(btn.dataset.cmode);
    });
    $('cl-clips-picker-grid').addEventListener('change', (e) => {
      const cb = e.target.closest('input[data-pick-clip]');
      if (!cb) return;
      const cid = cb.dataset.pickClip;
      if (cb.checked) state.cluster.selectedClipIds.add(cid);
      else state.cluster.selectedClipIds.delete(cid);
      renderClusterClipsPicker();
    });
    $('cl-select-all-clips').addEventListener('click', () => {
      state.clips.forEach((c) => state.cluster.selectedClipIds.add(c.id));
      renderClusterClipsPicker();
    });
    $('cl-clear-all-clips').addEventListener('click', () => {
      state.cluster.selectedClipIds.clear();
      renderClusterClipsPicker();
    });
    $('cluster-quick-input').addEventListener('input', updateQuickTextCounter);
    $('fill-quick-sample-btn').addEventListener('click', () => {
      $('cluster-quick-input').value = QUICK_SAMPLE_LINES;
      updateQuickTextCounter();
      runClusterQuick();
    });
    $('run-cluster-quick-btn').addEventListener('click', runClusterQuick);
    $('run-cluster-bench-btn').addEventListener('click', runClusterBenchmark);
    $('run-cluster-clips-btn').addEventListener('click', runClusterClips);
    $('run-cluster-upload-btn').addEventListener('click', runClusterUpload);
    $('export-cluster-csv').addEventListener('click', () => {
      window.location.href = '/api/cluster/export-csv';
    });
    $('cl-result-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-rfilter]');
      if (!btn) return;
      state.cluster.resultFilter = btn.dataset.rfilter;
      document.querySelectorAll('#cl-result-tabs [data-rfilter]').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', String(active));
      });
      renderFilteredClusterSections();
    });
    $('cl-result-search').addEventListener('input', (e) => {
      state.cluster.resultQuery = e.target.value || '';
      renderFilteredClusterSections();
    });

    const csvDz = $('csv-dropzone');
    const csvInput = $('csv-file-input');
    const onCsvPicked = (file) => {
      state.cluster.csvFile = file;
      $('csv-file-label').textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      $('run-cluster-upload-btn').disabled = false;
    };
    csvDz.addEventListener('click', () => csvInput.click());
    csvDz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        csvInput.click();
      }
    });
    csvInput.addEventListener('change', () => {
      if (csvInput.files && csvInput.files[0]) onCsvPicked(csvInput.files[0]);
    });
    csvDz.addEventListener('dragover', (e) => { e.preventDefault(); });
    csvDz.addEventListener('drop', (e) => {
      e.preventDefault();
      if (e.dataTransfer?.files?.[0]) onCsvPicked(e.dataTransfer.files[0]);
    });

    // Global Clipboard Paste
    document.addEventListener('paste', handleGlobalPaste);
  }

  async function renderLiveScanResults() {
    try {
      const res = await fetch('/api/scan-page/latest');
      const data = await res.json();
      const scan = data.scan;
      if (!scan || !scan.target) return false;

      switchView('search');
      state.search.clipId = scan.target.id || '';
      state.search.sampleId = '';
      state.search.file = null;
      $('search-title-input').value = scan.target.title || '';
      setSearchPreview(scan.target.image_url, `Quét trực tiếp · ${scan.total_scanned} shop trên sàn`);

      const adapted = {
        query: {
          processed_title: scan.target.title,
          processed_image: scan.target.image_url,
          img_noise: 'clean',
          txt_noise: 'clean',
          cues: {
            image: { missing: false, sharpness: 1, border_saturation: 0 },
            text: { missing: false, spam_ratio: 0, word_norm: 0.5 },
          },
        },
        telemetry: {
          catalog_size: scan.total_scanned,
          stage1_candidates: scan.total_scanned,
          encode_ms: scan.elapsed_ms,
          stage1_ms: 0.1,
          stage2_ms: scan.elapsed_ms,
          nampm_threshold: scan.threshold,
          naive_threshold: scan.naive_threshold,
        },
        results: scan.results || [],
      };
      state.search.lastResponse = adapted;
      renderSearchResults(adapted);
      showToast(`Đã đối chiếu ${scan.total_scanned} shop trực tiếp — ${scan.matched_count} shop khớp`);
      return true;
    } catch {
      return false;
    }
  }

  /* ======================== DEEP LINK & BOOT ======================== */
  async function handleUrlParams() {
    const params = new URLSearchParams(window.location.search);
    if (params.get('view') === 'cluster') {
      switchView('cluster', { autoRun: false });
      const src = params.get('src') || params.get('mode') || '';
      if (src === 'clips') {
        state.clips.forEach((c) => state.cluster.selectedClipIds.add(c.id));
        switchClusterMode('clips');
        if (state.clips.length >= 2) {
          await runClusterClips();
        }
      } else if (src === 'quick' || src === 'upload') {
        switchClusterMode('quick');
      } else {
        switchClusterMode('benchmark');
        await runClusterBenchmark();
      }
      return true;
    }
    if (params.get('mode') === 'live_scan') {
      return await renderLiveScanResults();
    }
    const clipId = params.get('clip');
    const slot = params.get('slot');

    if (clipId) {
      await fetchClips();
      const clip = state.clips.find((c) => c.id === clipId);
      if (clip) {
        if (slot === 'A' || slot === 'B') {
          const s = slot.toLowerCase();
          setCompareSide(s, {
            clipId: clip.id,
            previewUrl: clip.image_url,
            title: clip.title,
            variants: clip.variants || [],
            label: `Tiện ích · ${clip.source}`,
          });
          // Also restore the other active slot if present
          const otherKey = slot === 'A' ? 'B' : 'A';
          const otherId = state.activePair?.[otherKey];
          if (otherId) {
            const otherClip = state.clips.find((c) => c.id === otherId);
            if (otherClip) {
              setCompareSide(otherKey.toLowerCase(), {
                clipId: otherClip.id,
                previewUrl: otherClip.image_url,
                title: otherClip.title,
                variants: otherClip.variants || [],
                label: `Tiện ích · ${otherClip.source}`,
              });
            }
          }
          switchView('compare');
          if (state.compare.a.previewUrl && state.compare.b.previewUrl) {
            runCompare();
          }
          return true;
        }
        loadClipIntoSearch(clip.id, true);
        return true;
      }
    }
    return false;
  }

  async function boot() {
    wireEvents();
    await Promise.all([fetchHealth(), fetchCatalog(), fetchClips()]);

    const handledDeepLink = await handleUrlParams();
    if (!handledDeepLink && state.catalog.length > 0) {
      // Pre-populate View 1 with the first real Lazada VN sample (second angle -> search catalog)
      const presets = pickShowcasePresets();
      if (presets[0]) {
        loadCatalogSampleIntoSearch(presets[0].id, true);
      }
      // Pre-populate View 2 cleanly so Compare tab is ready immediately too
      const a0 = state.catalog[0];
      setCompareSide('a', {
        sampleId: a0.id,
        previewUrl: a0.image_url,
        title: a0.title,
        label: `Góc 1 · ${a0.category_label}`,
      });
      setCompareSide('b', {
        sampleId: a0.id,
        previewUrl: a0.alt_image_url,
        title: a0.alt_title || a0.title,
        label: `Góc 2 · ${a0.category_label}`,
      });
    }
  }

  boot();
})();
