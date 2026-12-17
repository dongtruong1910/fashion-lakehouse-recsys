/* ==========================================================================
   ATELIER — Storefront SPA Controller
   Connects cleanly to FastAPI `/api/v1/*` endpoints.
   Zero technical/debug noise; silent behavioral tracking powers real-time feed.
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_USER_KEY = "atelier_user_v1";
  const PRICE_VND_SCALE = 15_000_000;

  const CATEGORY_LABELS = {
    top: "Áo",
    outerwear: "Áo khoác",
    pants: "Quần dài",
    shorts: "Quần short",
    skirt: "Chân váy",
    dress: "Đầm",
    shoe: "Giày dép",
    bag: "Túi xách",
    hat: "Mũ nón",
    eyewear: "Kính mát",
    scarf_tie: "Khăn & Cà vạt",
    belt: "Thắt lưng",
    other: "Khác",
  };

  const DEPT_LABELS = {
    Ladieswear: "Nữ",
    Menswear: "Nam",
    Divided: "Divided",
    Sport: "Thể thao",
    "Baby/Children": "Trẻ em",
  };

  const ORDER_STATUS_LABELS = {
    PAID: "Đã thanh toán",
    PENDING: "Đang xử lý",
    CANCELLED: "Đã hủy",
  };

  const FALLBACK_IMG_SVG =
    "data:image/svg+xml;charset=UTF-8," +
    encodeURIComponent(
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">` +
        `<rect width="400" height="400" fill="#f2efe9"/>` +
        `<text x="50%" y="50%" dominant-baseline="middle" text-anchor="middle" ` +
        `fill="#9a958c" font-family="sans-serif" font-size="14">Không có ảnh</text></svg>`
    );

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------
  const state = {
    user: null,
    currentView: "home",
    previousRoute: "#/home",
    forYou: {
      items: [],
      loaded: false,
      dirty: true,
      shownCount: 24,
      fetchLimit: 72,
    },
    catalog: {
      page: 1,
      pageSize: 24,
      total: 0,
      dept: "",
      category: "",
      sort: "popular",
      search: "",
      categoriesInitialized: false,
    },
    visual: {
      file: null,
      previewUrl: null,
      detections: [],
      selectedBoxId: null,
      results: [],
      shownCount: 24,
      samplesLoaded: false,
      searching: false,
    },
    pdp: {
      articleId: null,
      openedAt: null,
      qty: 1,
      product: null,
    },
    cart: {
      items: [],
      total_items: 0,
      total_amount: 0,
    },
    orders: [],
    lastCreatedOrderId: null,
  };

  // --------------------------------------------------------------------------
  // DOM Helpers & Formatters
  // --------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function toVndAmount(rawPrice) {
    const num = Number(rawPrice);
    if (!Number.isFinite(num) || num <= 0) return 0;
    return Math.max(1000, Math.round((num * PRICE_VND_SCALE) / 1000) * 1000);
  }

  function formatVnd(vndNumber) {
    return new Intl.NumberFormat("vi-VN").format(Math.round(vndNumber)) + " ₫";
  }

  function formatPrice(rawPrice) {
    const vnd = toVndAmount(rawPrice);
    return vnd > 0 ? formatVnd(vnd) : "Liên hệ";
  }

  function formatDateTime(isoStr) {
    if (!isoStr) return "—";
    try {
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return isoStr;
      return new Intl.DateTimeFormat("vi-VN", {
        day: "2-digit",
        month: "2-digit",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      }).format(d);
    } catch {
      return isoStr;
    }
  }

  function categoryLabel(code) {
    return CATEGORY_LABELS[code] || code || "";
  }

  function deptLabel(name) {
    return DEPT_LABELS[name] || name || "";
  }

  function productImageUrl(item) {
    const rel = String(item?.image_rel_path || "").trim();
    if (rel) return `/api/v1/images/${encodeURI(rel)}`;
    const aid = String(item?.article_id || "").trim();
    if (aid.length >= 3) {
      return `/api/v1/images/${aid.slice(0, 3)}/${aid}.jpg`;
    }
    return FALLBACK_IMG_SVG;
  }

  function generateUUID() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (c) => {
      const r = (Math.random() * 16) | 0;
      const v = c === "x" ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
  }

  function showToast(message, actionLabel, actionHref) {
    const root = $("toast-root");
    if (!root) return;
    const el = document.createElement("div");
    el.className = "toast";
    el.innerHTML = `<span>${escapeHtml(message)}</span>`;
    if (actionLabel && actionHref) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toast-action";
      btn.textContent = actionLabel;
      btn.addEventListener("click", () => {
        el.remove();
        window.location.hash = actionHref;
      });
      el.appendChild(btn);
    }
    root.appendChild(el);
    window.setTimeout(() => {
      el.remove();
    }, 3200);
  }

  // --------------------------------------------------------------------------
  // API Client
  // --------------------------------------------------------------------------
  async function apiRequest(path, options = {}) {
    const res = await fetch(path, options);
    let data = null;
    const contentType = res.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      data = await res.json().catch(() => null);
    }
    if (!res.ok) {
      const detail = (data && (data.detail || data.message)) || `Lỗi kết nối (${res.status})`;
      const err = new Error(String(detail));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function translateAuthError(message, status) {
    const msg = String(message || "").toLowerCase();
    if (status === 401 || msg.includes("invalid username or password")) {
      return "Tên đăng nhập hoặc mật khẩu không đúng.";
    }
    if (status === 409 || msg.includes("already exists")) {
      return "Tên đăng nhập này đã được sử dụng. Vui lòng chọn tên khác.";
    }
    if (status === 503 || msg.includes("postgresql")) {
      return "Không thể kết nối tới cơ sở dữ liệu. Vui lòng kiểm tra hệ thống.";
    }
    return message || "Không thể xử lý yêu cầu. Vui lòng thử lại.";
  }

  function emitBehaviorEvent(articleId, eventType, { dwellTimeMs = null, price = 0, keepalive = false } = {}) {
    if (!state.user || !state.user.customer_id || !articleId) return;
    const nowIso = new Date().toISOString();
    const payload = {
      event_id: generateUUID(),
      event_time: nowIso,
      ingest_time: nowIso,
      customer_id: state.user.customer_id,
      article_id: String(articleId),
      event_type: eventType,
      source: "ui",
      price: Number.isFinite(Number(price)) ? Math.max(0, Number(price)) : 0,
      sales_channel_id: 2,
      original_t_dat: null,
      dwell_time_ms: dwellTimeMs !== null ? Math.max(0, Math.round(dwellTimeMs)) : null,
    };
    fetch("/api/v1/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      keepalive,
    }).catch(() => {});
  }

  function flushProductDwell(keepalive = false) {
    if (!state.pdp.articleId || !state.pdp.openedAt) return;
    const dwellMs = Math.max(0, Date.now() - state.pdp.openedAt);
    const aid = state.pdp.articleId;
    const price = state.pdp.product?.price || 0;
    state.pdp.articleId = null;
    state.pdp.openedAt = null;
    state.forYou.dirty = true;
    emitBehaviorEvent(aid, "view", { dwellTimeMs: dwellMs, price, keepalive });
  }

  // --------------------------------------------------------------------------
  // Reusable Product Card Rendering (Minimal: Image + Name + Price only)
  // --------------------------------------------------------------------------
  function renderSkeletonCards(container, count = 8) {
    let html = "";
    for (let i = 0; i < count; i++) {
      html += `
        <div class="skeleton-card" aria-hidden="true">
          <div class="skeleton-img"></div>
          <div class="skeleton-line"></div>
          <div class="skeleton-line skeleton-line--short"></div>
        </div>
      `;
    }
    container.innerHTML = html;
  }

  function renderProductGrid(container, items) {
    if (!items || items.length === 0) {
      container.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>Không tìm thấy sản phẩm phù hợp.</p>
        </div>
      `;
      return;
    }

    const fragment = document.createDocumentFragment();
    for (const item of items) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "product-card";
      card.dataset.articleId = item.article_id;
      const name = item.prod_name || item.article_id;
      const priceText = formatPrice(item.price ?? item.item_price ?? 0);
      const imgUrl = productImageUrl(item);

      card.innerHTML = `
        <div class="product-card-media">
          <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(name)}" loading="lazy" />
        </div>
        <h3 class="product-card-name">${escapeHtml(name)}</h3>
        <p class="product-card-price">${escapeHtml(priceText)}</p>
      `;

      const img = card.querySelector("img");
      img.addEventListener("error", () => {
        if (img.src !== FALLBACK_IMG_SVG) img.src = FALLBACK_IMG_SVG;
      });

      card.addEventListener("click", () => {
        if (state.currentView !== "product") {
          state.previousRoute = window.location.hash || "#/home";
        }
        window.location.hash = `#/product/${encodeURIComponent(item.article_id)}`;
      });

      fragment.appendChild(card);
    }

    container.innerHTML = "";
    container.appendChild(fragment);
  }

  // --------------------------------------------------------------------------
  // Authentication Screen
  // --------------------------------------------------------------------------
  function loadSavedUser() {
    try {
      const raw = localStorage.getItem(STORAGE_USER_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (parsed && parsed.user_id && parsed.customer_id && parsed.username) {
        return parsed;
      }
      return null;
    } catch {
      return null;
    }
  }

  function saveUser(user) {
    state.user = user;
    try {
      localStorage.setItem(STORAGE_USER_KEY, JSON.stringify(user));
    } catch {
      // Ignore storage quota errors
    }
  }

  function clearUser() {
    flushProductDwell(true);
    state.user = null;
    state.forYou.items = [];
    state.forYou.loaded = false;
    state.forYou.dirty = true;
    state.forYou.shownCount = 24;
    state.cart = { items: [], total_items: 0, total_amount: 0 };
    state.orders = [];
    try {
      localStorage.removeItem(STORAGE_USER_KEY);
    } catch {
      // Ignore
    }
  }

  function showAuthError(msg) {
    const box = $("auth-error");
    if (!msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function switchAuthTab(tabName) {
    showAuthError("");
    const isLogin = tabName === "login";
    $("tab-btn-login").classList.toggle("is-active", isLogin);
    $("tab-btn-login").setAttribute("aria-selected", String(isLogin));
    $("tab-btn-register").classList.toggle("is-active", !isLogin);
    $("tab-btn-register").setAttribute("aria-selected", String(!isLogin));
    $("login-form").classList.toggle("hidden", !isLogin);
    $("register-form").classList.toggle("hidden", isLogin);
  }

  function enterStorefront() {
    $("auth-screen").classList.add("hidden");
    $("app-shell").classList.remove("hidden");
    $("header-username").textContent = state.user.username;
    refreshCartBadge();
    if (!window.location.hash || window.location.hash === "#/" || window.location.hash === "#") {
      window.location.hash = "#/home";
    } else {
      handleRoute();
    }
  }

  function showAuthScreen(errorMessage = "") {
    $("app-shell").classList.add("hidden");
    $("auth-screen").classList.remove("hidden");
    switchAuthTab("login");
    if (errorMessage) showAuthError(errorMessage);
  }

  function bindAuthEvents() {
    $("tab-btn-login").addEventListener("click", () => switchAuthTab("login"));
    $("tab-btn-register").addEventListener("click", () => switchAuthTab("register"));

    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showAuthError("");
      const username = $("login-username").value.trim();
      const password = $("login-password").value;
      if (!username || !password) {
        showAuthError("Vui lòng nhập đầy đủ tên đăng nhập và mật khẩu.");
        return;
      }
      const btn = $("login-submit");
      btn.disabled = true;
      btn.textContent = "Đang đăng nhập...";
      try {
        const user = await apiRequest("/api/v1/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password }),
        });
        saveUser(user);
        $("login-form").reset();
        enterStorefront();
      } catch (err) {
        showAuthError(translateAuthError(err.message, err.status));
      } finally {
        btn.disabled = false;
        btn.textContent = "Đăng nhập";
      }
    });

    $("register-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      showAuthError("");
      const username = $("register-username").value.trim();
      const password = $("register-password").value;
      const ageVal = parseInt($("register-age").value, 10);

      if (username.length < 2) {
        showAuthError("Tên đăng nhập cần tối thiểu 2 ký tự.");
        return;
      }
      if (password.length < 4) {
        showAuthError("Mật khẩu cần tối thiểu 4 ký tự.");
        return;
      }
      const age = Number.isFinite(ageVal) && ageVal >= 1 && ageVal <= 120 ? ageVal : 25;

      const btn = $("register-submit");
      btn.disabled = true;
      btn.textContent = "Đang tạo tài khoản...";
      try {
        const user = await apiRequest("/api/v1/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ username, password, age }),
        });
        saveUser(user);
        $("register-form").reset();
        $("register-age").value = "24";
        enterStorefront();
      } catch (err) {
        showAuthError(translateAuthError(err.message, err.status));
      } finally {
        btn.disabled = false;
        btn.textContent = "Tạo tài khoản";
      }
    });

    $("logout-btn").addEventListener("click", () => {
      clearUser();
      window.location.hash = "";
      showAuthScreen();
    });
  }

  // --------------------------------------------------------------------------
  // Personalized Feed (Shared between Home preview & Dedicated For You page)
  // --------------------------------------------------------------------------
  async function fetchForYouPool({ force = false } = {}) {
    if (!state.user) return [];
    if (!force && state.forYou.loaded && !state.forYou.dirty) {
      return state.forYou.items;
    }
    const params = new URLSearchParams({
      top_k: String(state.forYou.fetchLimit),
      demote_purchased: "true",
    });
    if (state.user.age_bucket) params.set("age_bucket", state.user.age_bucket);
    if (state.user.user_id) params.set("user_id", state.user.user_id);

    const data = await apiRequest(
      `/api/v1/recommend/${encodeURIComponent(state.user.customer_id)}?${params.toString()}`
    );
    state.forYou.items = data?.recommendations || [];
    state.forYou.loaded = true;
    state.forYou.dirty = false;
    return state.forYou.items;
  }

  async function loadHomeForYou({ force = false } = {}) {
    if (!state.user) return;
    const grid = $("for-you-grid");
    if (!force && state.forYou.loaded && !state.forYou.dirty) {
      renderProductGrid(grid, state.forYou.items.slice(0, 8));
      return;
    }
    renderSkeletonCards(grid, 8);
    try {
      const items = await fetchForYouPool({ force });
      renderProductGrid(grid, items.slice(0, 8));
    } catch {
      grid.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>Không thể tải danh sách gợi ý lúc này.</p>
        </div>
      `;
    }
  }

  function renderForYouPageGrid() {
    const grid = $("for-you-page-grid");
    const wrap = $("for-you-load-more-wrap");
    const countEl = $("for-you-page-count");
    const all = state.forYou.items || [];
    const shown = all.slice(0, state.forYou.shownCount);

    renderProductGrid(grid, shown);
    if (all.length > 0) {
      countEl.textContent = `Hiển thị ${shown.length} / ${all.length} sản phẩm`;
    } else {
      countEl.textContent = "";
    }
    wrap.classList.toggle("hidden", shown.length >= all.length);
  }

  async function loadForYouPage({ force = false, resetCount = false } = {}) {
    if (!state.user) return;
    if (resetCount) state.forYou.shownCount = 24;
    const grid = $("for-you-page-grid");
    const wrap = $("for-you-load-more-wrap");
    if (!force && state.forYou.loaded && !state.forYou.dirty) {
      renderForYouPageGrid();
      return;
    }
    wrap.classList.add("hidden");
    renderSkeletonCards(grid, 12);
    try {
      await fetchForYouPool({ force: true });
      renderForYouPageGrid();
    } catch {
      grid.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>Không thể tải danh sách gợi ý lúc này.</p>
        </div>
      `;
    }
  }

  async function loadCatalog() {
    const grid = $("catalog-grid");
    const pagination = $("catalog-pagination");
    renderSkeletonCards(grid, 12);

    const c = state.catalog;
    const params = new URLSearchParams({
      page: String(c.page),
      page_size: String(c.pageSize),
      sort_by: c.sort,
    });
    if (c.dept) params.set("index_group_name", c.dept);
    if (c.category) params.set("detector_class", c.category);
    if (c.search) params.set("search", c.search);

    // Update active search banner
    const searchBar = $("active-search-bar");
    if (c.search) {
      $("active-search-label").textContent = `Kết quả tìm kiếm cho "${c.search}"`;
      searchBar.classList.remove("hidden");
    } else {
      searchBar.classList.add("hidden");
    }

    try {
      const data = await apiRequest(`/api/v1/products?${params.toString()}`);
      c.total = Number(data?.total || 0);

      if (!c.categoriesInitialized && data?.filters?.detector_classes) {
        const select = $("filter-category");
        const options = data.filters.detector_classes;
        select.innerHTML = `<option value="">Tất cả danh mục</option>`;
        for (const cls of options) {
          const opt = document.createElement("option");
          opt.value = cls;
          opt.textContent = categoryLabel(cls);
          select.appendChild(opt);
        }
        c.categoriesInitialized = true;
      }

      $("catalog-count").textContent =
        c.total > 0 ? `${new Intl.NumberFormat("vi-VN").format(c.total)} sản phẩm` : "";

      renderProductGrid(grid, data?.items || []);

      const totalPages = Math.max(1, Math.ceil(c.total / c.pageSize));
      if (c.total > c.pageSize) {
        $("page-indicator").textContent = `Trang ${c.page} / ${new Intl.NumberFormat("vi-VN").format(totalPages)}`;
        $("page-prev-btn").disabled = c.page <= 1;
        $("page-next-btn").disabled = c.page >= totalPages;
        pagination.classList.remove("hidden");
      } else {
        pagination.classList.add("hidden");
      }
    } catch {
      grid.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>Không thể tải danh sách sản phẩm lúc này.</p>
        </div>
      `;
      pagination.classList.add("hidden");
    }
  }

  function bindHomeEvents() {
    $("for-you-refresh-btn").addEventListener("click", () => {
      loadForYouPage({ force: true, resetCount: true });
    });

    $("for-you-load-more-btn").addEventListener("click", () => {
      state.forYou.shownCount += 24;
      renderForYouPageGrid();
    });

    $("dept-tabs").addEventListener("click", (e) => {
      const btn = e.target.closest(".dept-tab");
      if (!btn) return;
      const dept = btn.dataset.dept || "";
      state.catalog.dept = dept;
      state.catalog.page = 1;
      for (const tab of $("dept-tabs").querySelectorAll(".dept-tab")) {
        tab.classList.toggle("is-active", tab === btn);
      }
      loadCatalog();
    });

    $("filter-category").addEventListener("change", (e) => {
      state.catalog.category = e.target.value;
      state.catalog.page = 1;
      loadCatalog();
    });

    $("filter-sort").addEventListener("change", (e) => {
      state.catalog.sort = e.target.value;
      state.catalog.page = 1;
      loadCatalog();
    });

    $("page-prev-btn").addEventListener("click", () => {
      if (state.catalog.page > 1) {
        state.catalog.page -= 1;
        loadCatalog();
        $("catalog-section").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });

    $("page-next-btn").addEventListener("click", () => {
      const totalPages = Math.max(1, Math.ceil(state.catalog.total / state.catalog.pageSize));
      if (state.catalog.page < totalPages) {
        state.catalog.page += 1;
        loadCatalog();
        $("catalog-section").scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });

    $("clear-search-btn").addEventListener("click", () => {
      state.catalog.search = "";
      state.catalog.page = 1;
      $("header-search-input").value = "";
      loadCatalog();
    });

    $("header-search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = $("header-search-input").value.trim();
      state.catalog.search = q;
      state.catalog.page = 1;
      if (state.currentView !== "home") {
        window.location.hash = "#/home";
      }
      loadCatalog();
      setTimeout(() => {
        $("catalog-section").scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    });

    $("header-visual-btn").addEventListener("click", () => {
      window.location.hash = "#/visual-search";
    });
  }

  // --------------------------------------------------------------------------
  // View 2: Visual Search (Interactive SVG Bounding Boxes)
  // --------------------------------------------------------------------------
  async function loadSamplePhotos() {
    if (state.visual.samplesLoaded) return;
    state.visual.samplesLoaded = true;
    try {
      const data = await apiRequest("/api/v1/sample-photos?limit=8");
      const items = data?.items || [];
      if (items.length === 0) return;

      const grid = $("sample-photos-grid");
      grid.innerHTML = "";
      for (const sample of items) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-thumb";
        btn.title = "Dùng ảnh mẫu này";
        btn.innerHTML = `<img src="${escapeHtml(sample.url)}" alt="Ảnh mẫu" loading="lazy" />`;
        btn.addEventListener("click", async () => {
          try {
            const resp = await fetch(sample.url);
            const blob = await resp.blob();
            const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
            setVisualFile(file, { autoSearch: true });
          } catch {
            showToast("Không thể tải ảnh mẫu.");
          }
        });
        grid.appendChild(btn);
      }
      $("sample-photos-wrap").classList.remove("hidden");
    } catch {
      // Sample photos are optional
    }
  }

  function setVisualFile(file, { autoSearch = false } = {}) {
    if (state.visual.previewUrl) {
      URL.revokeObjectURL(state.visual.previewUrl);
    }
    state.visual.file = file;
    state.visual.previewUrl = URL.createObjectURL(file);
    state.visual.detections = [];
    state.visual.selectedBoxId = null;

    const img = $("visual-preview-img");
    const svg = $("visual-bbox-svg");
    svg.innerHTML = "";

    img.onload = () => {
      renderDetectionOverlays();
    };
    img.src = state.visual.previewUrl;

    $("drop-zone").classList.add("has-image");
    $("drop-zone-empty").classList.add("hidden");
    $("visual-preview-wrap").classList.remove("hidden");
    $("visual-preview-actions").classList.remove("hidden");
    $("detected-chips-wrap").classList.add("hidden");

    if (autoSearch) {
      runVisualSearch({ boxId: null });
    }
  }

  function clearVisualFile() {
    if (state.visual.previewUrl) {
      URL.revokeObjectURL(state.visual.previewUrl);
    }
    state.visual.file = null;
    state.visual.previewUrl = null;
    state.visual.detections = [];
    state.visual.selectedBoxId = null;
    state.visual.results = [];
    state.visual.shownCount = 24;

    $("visual-file-input").value = "";
    $("visual-preview-img").removeAttribute("src");
    $("visual-bbox-svg").innerHTML = "";
    $("drop-zone").classList.remove("has-image");
    $("drop-zone-empty").classList.remove("hidden");
    $("visual-preview-wrap").classList.add("hidden");
    $("visual-preview-actions").classList.add("hidden");
    $("detected-chips-wrap").classList.add("hidden");
    $("visual-results-title").textContent = "Kết quả tìm kiếm";
    $("visual-results-count").textContent = "";
    $("visual-results-grid").innerHTML = "";
    $("visual-results-empty").classList.remove("hidden");
    $("visual-load-more-wrap").classList.add("hidden");
  }

  function renderDetectionOverlays() {
    const svg = $("visual-bbox-svg");
    const img = $("visual-preview-img");
    const chipsWrap = $("detected-chips-wrap");
    const chipsContainer = $("detected-chips");

    const detections = state.visual.detections || [];
    if (!detections.length || !img.naturalWidth || !img.naturalHeight) {
      svg.innerHTML = "";
      chipsWrap.classList.add("hidden");
      return;
    }

    const natW = img.naturalWidth;
    const natH = img.naturalHeight;
    svg.setAttribute("viewBox", `0 0 ${natW} ${natH}`);
    svg.setAttribute("preserveAspectRatio", "none");

    const ns = "http://www.w3.org/2000/svg";
    svg.innerHTML = "";
    const fontSize = Math.max(12, Math.round(Math.min(natW, natH) * 0.03));
    const padX = Math.round(fontSize * 0.55);
    const labelH = Math.round(fontSize * 1.55);

    // Draw unselected first so the selected bounding box always sits on top
    const ordered = [...detections].sort((a, b) => {
      const aSel = Number(a.box_id) === Number(state.visual.selectedBoxId) ? 1 : 0;
      const bSel = Number(b.box_id) === Number(state.visual.selectedBoxId) ? 1 : 0;
      return aSel - bSel;
    });

    for (const det of ordered) {
      const [x1, y1, x2, y2] = det.bbox_xyxy || [0, 0, 0, 0];
      const w = Math.max(1, x2 - x1);
      const h = Math.max(1, y2 - y1);
      const isSelected = Number(det.box_id) === Number(state.visual.selectedBoxId);
      const label = categoryLabel(det.detector_class);

      const g = document.createElementNS(ns, "g");
      g.setAttribute("class", `bbox-group${isSelected ? " is-selected" : ""}`);
      g.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.visual.searching) return;
        if (Number(det.box_id) !== Number(state.visual.selectedBoxId)) {
          runVisualSearch({ boxId: det.box_id });
        }
      });

      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", "bbox-rect");
      rect.setAttribute("x", String(x1));
      rect.setAttribute("y", String(y1));
      rect.setAttribute("width", String(w));
      rect.setAttribute("height", String(h));
      g.appendChild(rect);

      // Compact tag only for selected box or on hover via simple pill
      if (isSelected) {
        const estTextW = Math.max(label.length * fontSize * 0.62, fontSize * 2.4);
        const pillW = estTextW + padX * 2;
        const pillX = Math.min(Math.max(0, x1), Math.max(0, natW - pillW));
        const pillY = y1 >= labelH + 4 ? y1 - labelH : Math.min(y1, Math.max(0, natH - labelH));

        const bg = document.createElementNS(ns, "rect");
        bg.setAttribute("class", "bbox-label-bg");
        bg.setAttribute("x", String(pillX));
        bg.setAttribute("y", String(pillY));
        bg.setAttribute("width", String(pillW));
        bg.setAttribute("height", String(labelH));
        g.appendChild(bg);

        const text = document.createElementNS(ns, "text");
        text.setAttribute("class", "bbox-label-text");
        text.setAttribute("x", String(pillX + padX));
        text.setAttribute("y", String(pillY + labelH * 0.68));
        text.setAttribute("font-size", String(fontSize));
        text.textContent = label;
        g.appendChild(text);
      }

      svg.appendChild(g);
    }

    // Sync clickable garment chips underneath the image
    chipsContainer.innerHTML = "";
    const seenLabels = {};
    for (const det of detections) {
      const base = categoryLabel(det.detector_class);
      seenLabels[base] = (seenLabels[base] || 0) + 1;
      const chipText = seenLabels[base] > 1 ? `${base} ${seenLabels[base]}` : base;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `garment-chip${Number(det.box_id) === Number(state.visual.selectedBoxId) ? " is-active" : ""}`;
      btn.textContent = chipText;
      btn.addEventListener("click", () => {
        if (state.visual.searching) return;
        runVisualSearch({ boxId: det.box_id });
      });
      chipsContainer.appendChild(btn);
    }
    chipsWrap.classList.remove("hidden");
  }

  async function runVisualSearch({ boxId = null } = {}) {
    if (!state.visual.file) {
      showToast("Vui lòng chọn một bức ảnh trang phục để tìm kiếm.");
      return;
    }

    state.visual.searching = true;
    const submitBtn = $("visual-submit-btn");
    submitBtn.disabled = true;
    submitBtn.textContent = "Đang tìm kiếm...";
    $("visual-results-empty").classList.add("hidden");
    renderSkeletonCards($("visual-results-grid"), 9);

    const form = new FormData();
    form.append("image", state.visual.file, state.visual.file.name || "query.jpg");
    if (state.user && state.user.customer_id) {
      form.append("customer_id", state.user.customer_id);
    }
    if (boxId !== null && boxId !== undefined) {
      form.append("box_id", String(boxId));
    }
    form.append("top_k", "48");

    try {
      const data = await apiRequest("/api/v1/visual-search", {
        method: "POST",
        body: form,
      });

      state.visual.detections = data?.detections || [];
      state.visual.selectedBoxId = data?.selected_box_id ?? null;
      state.visual.results = data?.results || [];
      state.visual.shownCount = 24;

      renderDetectionOverlays();
      renderVisualResults();
    } catch (err) {
      $("visual-load-more-wrap").classList.add("hidden");
      $("visual-results-grid").innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>${escapeHtml(err.message || "Không thể tìm kiếm lúc này. Vui lòng thử lại.")}</p>
        </div>
      `;
    } finally {
      state.visual.searching = false;
      submitBtn.disabled = false;
      submitBtn.textContent = "Tìm sản phẩm tương tự";
    }
  }

  function renderVisualResults() {
    const selectedDet = state.visual.detections.find(
      (d) => Number(d.box_id) === Number(state.visual.selectedBoxId)
    );
    const all = state.visual.results || [];
    const shown = all.slice(0, state.visual.shownCount);

    $("visual-results-title").textContent = selectedDet
      ? `Sản phẩm tương tự · ${categoryLabel(selectedDet.detector_class)}`
      : "Sản phẩm tương tự";
    $("visual-results-count").textContent =
      all.length > 0 ? `Hiển thị ${shown.length} / ${all.length} sản phẩm` : "0 sản phẩm";

    renderProductGrid($("visual-results-grid"), shown);
    $("visual-load-more-wrap").classList.toggle("hidden", shown.length >= all.length);
  }

  function bindVisualSearchEvents() {
    const dropZone = $("drop-zone");
    const fileInput = $("visual-file-input");

    dropZone.addEventListener("click", () => {
      if (!state.visual.file) fileInput.click();
    });
    dropZone.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && !state.visual.file) {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", () => {
      dropZone.classList.remove("is-dragover");
    });
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file && file.type.startsWith("image/")) {
        setVisualFile(file, { autoSearch: true });
      }
    });

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (file) {
        setVisualFile(file, { autoSearch: true });
      }
    });

    $("change-photo-btn").addEventListener("click", () => fileInput.click());
    $("clear-photo-btn").addEventListener("click", clearVisualFile);

    $("visual-search-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runVisualSearch({ boxId: state.visual.selectedBoxId });
    });

    $("visual-load-more-btn").addEventListener("click", () => {
      state.visual.shownCount += 24;
      renderVisualResults();
    });
  }

  // --------------------------------------------------------------------------
  // View 3: Product Detail Page + Complete the Look (Outfit)
  // --------------------------------------------------------------------------
  async function openProductDetail(articleId) {
    flushProductDwell();

    const container = $("pdp-content");
    const outfitSection = $("pdp-outfit-section");
    outfitSection.classList.add("hidden");
    container.innerHTML = `
      <div class="skeleton-card"><div class="skeleton-img"></div></div>
      <div class="pdp-info">
        <div class="skeleton-card">
          <div class="skeleton-line"></div>
          <div class="skeleton-line skeleton-line--short"></div>
        </div>
      </div>
    `;

    try {
      const product = await apiRequest(`/api/v1/products/${encodeURIComponent(articleId)}`);
      state.pdp.articleId = product.article_id;
      state.pdp.openedAt = Date.now();
      state.pdp.qty = 1;
      state.pdp.product = product;
      state.forYou.dirty = true;

      // Silent click signal for Real-time Personalized Feed
      emitBehaviorEvent(product.article_id, "click", { price: product.price || 0 });

      const eyebrowParts = [
        deptLabel(product.index_group_name),
        categoryLabel(product.detector_class),
      ].filter(Boolean);

      const imgUrl = productImageUrl(product);
      const desc = product.detail_desc || "Thiết kế tối giản, dễ dàng phối hợp cho nhiều dịp khác nhau.";

      container.innerHTML = `
        <div class="pdp-gallery">
          <img id="pdp-img" src="${escapeHtml(imgUrl)}" alt="${escapeHtml(product.prod_name)}" />
        </div>
        <div class="pdp-info">
          <p class="eyebrow">${escapeHtml(eyebrowParts.join(" · "))}</p>
          <h1 class="pdp-title">${escapeHtml(product.prod_name || product.article_id)}</h1>
          <p class="pdp-price">${escapeHtml(formatPrice(product.price))}</p>

          <div class="pdp-actions">
            <div class="qty-stepper" aria-label="Chọn số lượng">
              <button type="button" id="pdp-qty-dec" aria-label="Giảm số lượng">−</button>
              <span id="pdp-qty-val">1</span>
              <button type="button" id="pdp-qty-inc" aria-label="Tăng số lượng">+</button>
            </div>
            <button type="button" id="pdp-add-cart-btn" class="btn btn--primary" style="flex: 1;">
              Thêm vào giỏ hàng
            </button>
          </div>

          <p class="pdp-desc">${escapeHtml(desc)}</p>

          <dl class="pdp-specs">
            <div class="pdp-spec-row">
              <dt>Loại sản phẩm</dt>
              <dd>${escapeHtml(product.product_type_name || "—")}</dd>
            </div>
            <div class="pdp-spec-row">
              <dt>Màu sắc</dt>
              <dd>${escapeHtml(product.colour_group_name || "—")}</dd>
            </div>
            <div class="pdp-spec-row">
              <dt>Họa tiết</dt>
              <dd>${escapeHtml(product.graphical_appearance_name || "—")}</dd>
            </div>
            <div class="pdp-spec-row">
              <dt>Phân khúc</dt>
              <dd>${escapeHtml(deptLabel(product.index_group_name) || "—")}</dd>
            </div>
            <div class="pdp-spec-row">
              <dt>Mã sản phẩm</dt>
              <dd>${escapeHtml(product.article_id)}</dd>
            </div>
          </dl>
        </div>
      `;

      const pdpImg = $("pdp-img");
      pdpImg.addEventListener("error", () => {
        if (pdpImg.src !== FALLBACK_IMG_SVG) pdpImg.src = FALLBACK_IMG_SVG;
      });

      $("pdp-qty-dec").addEventListener("click", () => {
        if (state.pdp.qty > 1) {
          state.pdp.qty -= 1;
          $("pdp-qty-val").textContent = String(state.pdp.qty);
        }
      });

      $("pdp-qty-inc").addEventListener("click", () => {
        if (state.pdp.qty < 99) {
          state.pdp.qty += 1;
          $("pdp-qty-val").textContent = String(state.pdp.qty);
        }
      });

      $("pdp-add-cart-btn").addEventListener("click", async () => {
        const btn = $("pdp-add-cart-btn");
        btn.disabled = true;
        btn.textContent = "Đang thêm...";
        try {
          const updatedCart = await apiRequest("/api/v1/cart/items", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              user_id: state.user.user_id,
              article_id: product.article_id,
              quantity: state.pdp.qty,
            }),
          });
          state.cart = updatedCart;
          state.forYou.dirty = true;
          updateCartBadge();
          showToast("Đã thêm vào giỏ hàng", "Xem giỏ hàng", "#/cart");
        } catch (err) {
          if (err.status === 404 && String(err.message).toLowerCase().includes("user")) {
            clearUser();
            showAuthScreen("Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.");
            return;
          }
          showToast(err.message || "Không thể thêm vào giỏ hàng.");
        } finally {
          btn.disabled = false;
          btn.textContent = "Thêm vào giỏ hàng";
        }
      });

      // Load Complete-the-Look Outfit suggestions quietly underneath
      loadOutfitRecommendations(product.article_id);
    } catch {
      container.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <p>Không tìm thấy thông tin sản phẩm này.</p>
          <button type="button" class="btn btn--ghost" onclick="window.location.hash='#/home'">Quay về trang chủ</button>
        </div>
      `;
    }
  }

  async function loadOutfitRecommendations(articleId) {
    const section = $("pdp-outfit-section");
    const grid = $("pdp-outfit-grid");
    try {
      const items = await apiRequest(`/api/v1/outfit/${encodeURIComponent(articleId)}?top_k=8`);
      if (Array.isArray(items) && items.length > 0) {
        renderProductGrid(grid, items.slice(0, 8));
        section.classList.remove("hidden");
      } else {
        section.classList.add("hidden");
      }
    } catch {
      section.classList.add("hidden");
    }
  }

  // --------------------------------------------------------------------------
  // View 4: Cart & ACID Checkout
  // --------------------------------------------------------------------------
  function updateCartBadge() {
    const badge = $("cart-badge");
    const count = Number(state.cart?.total_items || 0);
    badge.textContent = String(count);
    badge.classList.toggle("hidden", count <= 0);
  }

  async function refreshCartBadge() {
    if (!state.user) return;
    try {
      const data = await apiRequest(`/api/v1/cart?user_id=${encodeURIComponent(state.user.user_id)}`);
      state.cart = data || { items: [], total_items: 0, total_amount: 0 };
      updateCartBadge();
    } catch {
      // Keep quiet on initial badge fetch
    }
  }

  async function loadCartView() {
    const container = $("cart-content");
    container.innerHTML = `<div class="empty-state"><p>Đang tải giỏ hàng...</p></div>`;
    try {
      const data = await apiRequest(`/api/v1/cart?user_id=${encodeURIComponent(state.user.user_id)}`);
      state.cart = data || { items: [], total_items: 0, total_amount: 0 };
      updateCartBadge();
      renderCartView();
    } catch (err) {
      container.innerHTML = `
        <div class="empty-state">
          <p>${escapeHtml(err.message || "Không thể tải giỏ hàng lúc này.")}</p>
        </div>
      `;
    }
  }

  function renderCartView() {
    const container = $("cart-content");
    const items = state.cart?.items || [];

    if (items.length === 0) {
      container.innerHTML = `
        <div class="empty-state">
          <p>Giỏ hàng của bạn đang trống.</p>
          <a href="#/home" class="btn btn--primary">Tiếp tục mua sắm</a>
        </div>
      `;
      return;
    }

    let totalVnd = 0;
    const rowsHtml = items
      .map((item) => {
        const unitVnd = toVndAmount(item.unit_price);
        const lineVnd = unitVnd * item.quantity;
        totalVnd += lineVnd;
        const imgUrl = productImageUrl(item);
        const metaParts = [item.colour_group_name, categoryLabel(item.detector_class)].filter(Boolean);
        return `
          <article class="cart-item" data-aid="${escapeHtml(item.article_id)}">
            <div class="cart-item-img" data-open-pdp="${escapeHtml(item.article_id)}">
              <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.prod_name || item.article_id)}" />
            </div>
            <div>
              <h3 class="cart-item-title" data-open-pdp="${escapeHtml(item.article_id)}">
                ${escapeHtml(item.prod_name || item.article_id)}
              </h3>
              <p class="cart-item-meta">${escapeHtml(metaParts.join(" · "))}</p>
              <div class="cart-item-controls">
                <div class="qty-stepper qty-stepper--sm">
                  <button type="button" data-cart-dec="${escapeHtml(item.article_id)}" aria-label="Giảm số lượng">−</button>
                  <span>${item.quantity}</span>
                  <button type="button" data-cart-inc="${escapeHtml(item.article_id)}" aria-label="Tăng số lượng">+</button>
                </div>
                <button type="button" class="text-btn" data-cart-remove="${escapeHtml(item.article_id)}">Xóa</button>
              </div>
            </div>
            <div class="cart-item-price">${escapeHtml(formatVnd(lineVnd))}</div>
          </article>
        `;
      })
      .join("");

    container.innerHTML = `
      <div class="cart-layout">
        <div class="cart-list">${rowsHtml}</div>
        <aside class="cart-summary">
          <h2 class="cart-summary-title">Tóm tắt đơn hàng</h2>
          <div class="summary-row">
            <span>Số lượng</span>
            <span>${state.cart.total_items} sản phẩm</span>
          </div>
          <div class="summary-row">
            <span>Tạm tính</span>
            <span>${escapeHtml(formatVnd(totalVnd))}</span>
          </div>
          <div class="summary-row">
            <span>Vận chuyển</span>
            <span>Miễn phí</span>
          </div>
          <div class="summary-row summary-row--total">
            <span>Tổng cộng</span>
            <span>${escapeHtml(formatVnd(totalVnd))}</span>
          </div>
          <button type="button" id="checkout-btn" class="btn btn--primary btn--full">
            Đặt mua
          </button>
        </aside>
      </div>
    `;

    // Bind image fallbacks & click-to-PDP
    for (const img of container.querySelectorAll(".cart-item-img img")) {
      img.addEventListener("error", () => {
        if (img.src !== FALLBACK_IMG_SVG) img.src = FALLBACK_IMG_SVG;
      });
    }
    for (const el of container.querySelectorAll("[data-open-pdp]")) {
      el.addEventListener("click", () => {
        state.previousRoute = "#/cart";
        window.location.hash = `#/product/${encodeURIComponent(el.dataset.openPdp)}`;
      });
    }

    // Quantity steppers & remove
    for (const btn of container.querySelectorAll("[data-cart-dec]")) {
      btn.addEventListener("click", () => {
        const aid = btn.dataset.cartDec;
        const item = items.find((it) => it.article_id === aid);
        if (!item) return;
        updateCartQuantity(aid, item.quantity - 1);
      });
    }
    for (const btn of container.querySelectorAll("[data-cart-inc]")) {
      btn.addEventListener("click", () => {
        const aid = btn.dataset.cartInc;
        const item = items.find((it) => it.article_id === aid);
        if (!item) return;
        updateCartQuantity(aid, Math.min(99, item.quantity + 1));
      });
    }
    for (const btn of container.querySelectorAll("[data-cart-remove]")) {
      btn.addEventListener("click", () => removeCartItem(btn.dataset.cartRemove));
    }

    $("checkout-btn").addEventListener("click", submitOrder);
  }

  async function updateCartQuantity(articleId, nextQty) {
    if (nextQty <= 0) {
      return removeCartItem(articleId);
    }
    try {
      const updated = await apiRequest(`/api/v1/cart/items/${encodeURIComponent(articleId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: state.user.user_id,
          quantity: nextQty,
        }),
      });
      state.cart = updated;
      updateCartBadge();
      renderCartView();
    } catch (err) {
      showToast(err.message || "Không thể cập nhật số lượng.");
    }
  }

  async function removeCartItem(articleId) {
    try {
      const updated = await apiRequest(
        `/api/v1/cart/items/${encodeURIComponent(articleId)}?user_id=${encodeURIComponent(state.user.user_id)}`,
        { method: "DELETE" }
      );
      state.cart = updated;
      updateCartBadge();
      renderCartView();
    } catch (err) {
      showToast(err.message || "Không thể xóa sản phẩm khỏi giỏ.");
    }
  }

  async function submitOrder() {
    const btn = $("checkout-btn");
    btn.disabled = true;
    btn.textContent = "Đang xử lý đơn hàng...";
    try {
      const order = await apiRequest("/api/v1/orders", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          user_id: state.user.user_id,
          sales_channel_id: 2,
        }),
      });
      state.cart = { items: [], total_items: 0, total_amount: 0 };
      state.forYou.dirty = true;
      state.lastCreatedOrderId = order?.order_id || null;
      updateCartBadge();
      window.location.hash = "#/orders";
    } catch (err) {
      showToast(err.message || "Đặt hàng không thành công. Vui lòng thử lại.");
      btn.disabled = false;
      btn.textContent = "Đặt mua";
    }
  }

  // --------------------------------------------------------------------------
  // View 5: Orders History
  // --------------------------------------------------------------------------
  async function loadOrdersView() {
    const container = $("orders-content");
    const banner = $("orders-banner");

    if (state.lastCreatedOrderId) {
      const shortCode = state.lastCreatedOrderId.slice(0, 8).toUpperCase();
      banner.textContent = `Đặt hàng thành công. Mã đơn hàng #${shortCode} đã được ghi nhận.`;
      banner.classList.remove("hidden");
      state.lastCreatedOrderId = null;
    } else {
      banner.classList.add("hidden");
    }

    container.innerHTML = `<div class="empty-state"><p>Đang tải danh sách đơn hàng...</p></div>`;
    try {
      const data = await apiRequest(`/api/v1/orders?user_id=${encodeURIComponent(state.user.user_id)}`);
      state.orders = data?.orders || [];
      renderOrdersView();
    } catch (err) {
      container.innerHTML = `
        <div class="empty-state">
          <p>${escapeHtml(err.message || "Không thể tải danh sách đơn hàng.")}</p>
        </div>
      `;
    }
  }

  function renderOrdersView() {
    const container = $("orders-content");
    if (!state.orders || state.orders.length === 0) {
      container.innerHTML = `
        <div class="empty-state">
          <p>Bạn chưa có đơn hàng nào.</p>
          <a href="#/home" class="btn btn--primary">Khám phá cửa hàng</a>
        </div>
      `;
      return;
    }

    const html = state.orders
      .map((order) => {
        const shortId = String(order.order_id || "").slice(0, 8).toUpperCase();
        const statusText = ORDER_STATUS_LABELS[order.status] || order.status || "Đã thanh toán";
        const items = order.items || [];
        let orderTotalVnd = 0;

        const linesHtml = items
          .map((item) => {
            const unitVnd = toVndAmount(item.unit_price);
            const lineVnd = unitVnd * item.quantity;
            orderTotalVnd += lineVnd;
            const imgUrl = productImageUrl(item);
            return `
              <div class="order-line">
                <div class="order-line-img" data-open-pdp="${escapeHtml(item.article_id)}">
                  <img src="${escapeHtml(imgUrl)}" alt="${escapeHtml(item.prod_name || item.article_id)}" />
                </div>
                <div>
                  <p class="order-line-name" data-open-pdp="${escapeHtml(item.article_id)}">
                    ${escapeHtml(item.prod_name || item.article_id)}
                  </p>
                  <p class="order-line-sub">
                    ${escapeHtml(formatVnd(unitVnd))} × ${item.quantity}
                  </p>
                </div>
                <div class="order-line-total">${escapeHtml(formatVnd(lineVnd))}</div>
              </div>
            `;
          })
          .join("");

        return `
          <article class="order-card">
            <div class="order-card-head">
              <div class="order-meta-group">
                <div class="order-meta-item">
                  <span>Mã đơn hàng</span>
                  <span>#${escapeHtml(shortId)}</span>
                </div>
                <div class="order-meta-item">
                  <span>Ngày đặt</span>
                  <span>${escapeHtml(formatDateTime(order.created_at))}</span>
                </div>
                <div class="order-meta-item">
                  <span>Tổng thanh toán</span>
                  <span>${escapeHtml(formatVnd(orderTotalVnd))}</span>
                </div>
              </div>
              <span class="status-pill">${escapeHtml(statusText)}</span>
            </div>
            <div class="order-items">${linesHtml}</div>
          </article>
        `;
      })
      .join("");

    container.innerHTML = `<div class="orders-list">${html}</div>`;

    for (const img of container.querySelectorAll(".order-line-img img")) {
      img.addEventListener("error", () => {
        if (img.src !== FALLBACK_IMG_SVG) img.src = FALLBACK_IMG_SVG;
      });
    }
    for (const el of container.querySelectorAll("[data-open-pdp]")) {
      el.addEventListener("click", () => {
        state.previousRoute = "#/orders";
        window.location.hash = `#/product/${encodeURIComponent(el.dataset.openPdp)}`;
      });
    }
  }

  // --------------------------------------------------------------------------
  // Router
  // --------------------------------------------------------------------------
  function setActiveView(viewName) {
    state.currentView = viewName;
    const views = ["home", "for-you", "visual-search", "product", "cart", "orders"];
    for (const v of views) {
      const el = $(`view-${v}`);
      if (el) el.classList.toggle("hidden", v !== viewName);
    }
    for (const link of document.querySelectorAll("[data-nav]")) {
      link.classList.toggle("is-active", link.dataset.nav === viewName);
    }
  }

  function handleRoute() {
    if (!state.user) {
      showAuthScreen();
      return;
    }

    const rawHash = window.location.hash || "#/home";
    const route = rawHash.replace(/^#\/?/, "");

    if (!route.startsWith("product/")) {
      flushProductDwell();
    }

    if (route.startsWith("product/")) {
      const articleId = decodeURIComponent(route.slice("product/".length));
      setActiveView("product");
      window.scrollTo({ top: 0, behavior: "instant" });
      openProductDetail(articleId);
      return;
    }

    if (route === "for-you") {
      setActiveView("for-you");
      window.scrollTo({ top: 0, behavior: "instant" });
      loadForYouPage();
      return;
    }

    if (route === "visual-search") {
      setActiveView("visual-search");
      window.scrollTo({ top: 0, behavior: "instant" });
      loadSamplePhotos();
      return;
    }

    if (route === "cart") {
      setActiveView("cart");
      window.scrollTo({ top: 0, behavior: "instant" });
      loadCartView();
      return;
    }

    if (route === "orders") {
      setActiveView("orders");
      window.scrollTo({ top: 0, behavior: "instant" });
      loadOrdersView();
      return;
    }

    // Default: Home
    setActiveView("home");
    loadHomeForYou();
    if (!state.catalog.categoriesInitialized) {
      loadCatalog();
    }
  }

  // --------------------------------------------------------------------------
  // Bootstrap
  // --------------------------------------------------------------------------
  function init() {
    bindAuthEvents();
    bindHomeEvents();
    bindVisualSearchEvents();

    $("pdp-back-btn").addEventListener("click", () => {
      window.location.hash = state.previousRoute || "#/home";
    });

    window.addEventListener("hashchange", handleRoute);
    window.addEventListener("pagehide", () => flushProductDwell(true));
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        flushProductDwell(true);
      }
    });

    const saved = loadSavedUser();
    if (saved) {
      state.user = saved;
      enterStorefront();
    } else {
      showAuthScreen();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
