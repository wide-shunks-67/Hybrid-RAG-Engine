/* ==========================================================================
   Hybrid RAG · Document Intelligence — Frontend Logic (editorial / Perplexity UI)
   ========================================================================== */

(function () {
  "use strict";

  // Swap to your Render URL (e.g., "https://hybrid-rag-api.onrender.com") before deploying to Netlify
  const API_BASE = "https://hybrid-rag-engine-rb0q.onrender.com";
  const SESSION_KEY = "rag_session_id";
  const THEME_KEY = "rag_theme";
  const HEALTH_POLL_MS = 15000;

  // ------------------------------------------------------------------------
  // Session management
  // ------------------------------------------------------------------------

  function getOrCreateSessionId() {
    let id = localStorage.getItem(SESSION_KEY);
    if (!id) {
      id = "sess_" + crypto.randomUUID();
      localStorage.setItem(SESSION_KEY, id);
    }
    return id;
  }

  let sessionId = getOrCreateSessionId();

  // ------------------------------------------------------------------------
  // DOM refs
  // ------------------------------------------------------------------------

  const el = (id) => document.getElementById(id);

  const appShell = document.querySelector(".app-shell");

  const offlineBanner = el("offline-banner");
  const offlineApiBase = el("offline-api-base");
  const retryHealthBtn = el("retry-health-btn");

  const healthDot = el("health-dot");
  const healthLabel = el("health-label");
  const statusDotMobile = el("status-dot-mobile");

  const uploadBtnTrigger = el("upload-btn-trigger");
  const fileInput = el("file-input");
  const uploadProgress = el("upload-progress");
  const uploadProgressName = el("upload-progress-name");
  const sidebarDropOverlay = el("sidebar-drop-overlay");

  const docList = el("doc-list");
  const docListEmpty = el("doc-list-empty");
  const scopeAllBtn = el("scope-all-btn");

  const newWorkspaceBtn = el("new-workspace-btn");
  const themeToggle = el("theme-toggle");
  const themeIcon = el("theme-icon");
  const themeLabel = el("theme-label");

  const sidebar = el("sidebar");
  const sidebarScrim = el("sidebar-scrim");
  const openSidebarBtn = el("open-sidebar-btn");
  const closeSidebarBtn = el("close-sidebar-btn");
  const collapseSidebarBtn = el("collapse-sidebar-btn");
  const expandSidebarBtn = el("expand-sidebar-btn");

  const topbarScopeText = el("topbar-scope-text");
  const inlineScopeTextHero = el("inline-scope-text-hero");
  const inlineScopeTextFollowup = el("inline-scope-text-followup");

  const topkSelectHero = el("topk-select-hero");
  const topkSelect = el("topk-select");

  const canvasScroll = el("canvas-scroll");
  const emptyState = el("empty-state");
  const starterChips = el("starter-chips");
  const starterChipsHint = el("starter-chips-hint");
  const thread = el("thread");
  const steppedLoader = el("stepped-loader");
  const steppedLoaderText = el("stepped-loader-text");

  const questionInputHero = el("question-input-hero");
  const sendBtnHero = el("send-btn-hero");
  const followupBar = el("followup-bar");
  const questionInput = el("question-input");
  const sendBtn = el("send-btn");

  const openDrawerBtn = el("open-drawer-btn");
  const closeDrawerBtn = el("close-drawer-btn");
  const drawerScrim = el("drawer-scrim");
  const sourceDrawer = el("source-drawer");
  const drawerEmpty = el("drawer-empty");
  const sourceCardList = el("source-card-list");

  const toastContainer = el("toast-container");

  const confirmModal = el("confirm-modal");
  const confirmModalIcon = el("confirm-modal-icon");
  const confirmModalTitle = el("confirm-modal-title");
  const confirmModalDesc = el("confirm-modal-desc");
  const confirmCancelBtn = el("confirm-cancel-btn");
  const confirmOkBtn = el("confirm-ok-btn");

  // ------------------------------------------------------------------------
  // App state — each scope (null = "All Documents", or a document id) keeps
  // its own independent chat thread, like separate conversations.
  // ------------------------------------------------------------------------

  const state = {
    documents: [], // [{id, filename, chunk_count}]
    activeScopeDocId: null,
    activeScopeFilename: null,
    conversations: {}, // scopeKey -> { messages: [...], lastSources: [...] }
    isQuerying: false,
    backendOnline: null,
  };

  function scopeKey(docId) {
    return docId === null || docId === undefined ? "all" : String(docId);
  }
  function getConversation(key) {
    if (!state.conversations[key]) state.conversations[key] = { messages: [], lastSources: null };
    return state.conversations[key];
  }
  function getActiveConversation() {
    return getConversation(scopeKey(state.activeScopeDocId));
  }

  function escapeHtml(str) {
    const d = document.createElement("div");
    d.textContent = str;
    return d.innerHTML;
  }

  function truncateMiddle(str, max = 26) {
    if (str.length <= max) return str;
    const keep = Math.floor((max - 3) / 2);
    return str.slice(0, keep) + "..." + str.slice(str.length - keep);
  }

  function renderIcons() {
    if (window.lucide) window.lucide.createIcons();
  }

  // ------------------------------------------------------------------------
  // Theme
  // ------------------------------------------------------------------------

  function applyTheme(theme) {
    document.body.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    themeIcon.setAttribute("data-lucide", theme === "dark" ? "moon" : "sun");
    themeLabel.textContent = theme === "dark" ? "Dark" : "Light";
    renderIcons();
  }
  function initTheme() {
    applyTheme(localStorage.getItem(THEME_KEY) || "dark");
  }
  themeToggle.addEventListener("click", () => {
    applyTheme(document.body.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });

  // ------------------------------------------------------------------------
  // Toasts
  // ------------------------------------------------------------------------

  const TOAST_ICONS = { success: "check-circle-2", error: "alert-circle", info: "info" };

  function showToast(message, type = "info", duration = 4000) {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.innerHTML = `
      <i data-lucide="${TOAST_ICONS[type] || "info"}" class="toast-icon"></i>
      <span class="toast-msg"></span>
      <button class="toast-close" aria-label="Dismiss"><i data-lucide="x"></i></button>
    `;
    toast.querySelector(".toast-msg").textContent = message;
    toastContainer.appendChild(toast);
    renderIcons();
    const remove = () => { toast.classList.add("toast-out"); setTimeout(() => toast.remove(), 220); };
    toast.querySelector(".toast-close").addEventListener("click", remove);
    setTimeout(remove, duration);
  }

  // ------------------------------------------------------------------------
  // API helpers
  // ------------------------------------------------------------------------

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({ "X-Session-ID": sessionId }, options.headers || {});
    const res = await fetch(API_BASE + path, { ...options, headers });
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const detail = (data && data.detail) || `Request failed (${res.status})`;
      throw new Error(detail);
    }
    return data;
  }

  // ------------------------------------------------------------------------
  // Health check — status pill only shows Online/Offline, never chunk counts
  // ------------------------------------------------------------------------

  async function checkHealth() {
    try {
      await apiFetch("/health");
      setHealthOnline(true);
      return true;
    } catch (e) {
      setHealthOnline(false);
      return false;
    }
  }

  function setHealthOnline(online) {
    const wasOnline = state.backendOnline;
    state.backendOnline = online;

    healthDot.className = "status-dot " + (online ? "online" : "offline");
    if (statusDotMobile) statusDotMobile.className = "status-dot " + (online ? "online" : "offline");
    healthLabel.textContent = online ? "Online" : "Offline";

    offlineBanner.classList.toggle("hidden", online);
    if (!online) offlineApiBase.textContent = API_BASE;

    updateComposerAvailability();

    if (wasOnline === false && online === true) {
      showToast("Reconnected to backend.", "success");
      refreshDocuments();
    }
  }

  retryHealthBtn.addEventListener("click", async () => {
    retryHealthBtn.disabled = true;
    retryHealthBtn.textContent = "Retrying…";
    const ok = await checkHealth();
    retryHealthBtn.disabled = false;
    retryHealthBtn.textContent = "Retry";
    if (!ok) showToast("Still can't reach the backend.", "error");
  });

  function startHealthPolling() {
    checkHealth();
    setInterval(checkHealth, HEALTH_POLL_MS);
  }

  // ------------------------------------------------------------------------
  // Documents — no chunk counts rendered anywhere
  // ------------------------------------------------------------------------

  async function refreshDocuments() {
    try {
      const docs = await apiFetch("/documents");
      state.documents = docs || [];
      renderDocList();
      updateComposerAvailability();
    } catch (e) {
      // offline banner already communicates backend issues
    }
  }

  function renderDocList() {
    docList.querySelectorAll(".doc-item:not(.doc-item--all)").forEach((n) => n.remove());
    docListEmpty.classList.toggle("hidden", state.documents.length > 0);

    state.documents.forEach((doc) => {
      const btn = document.createElement("button");
      btn.className = "doc-item";
      btn.dataset.docId = String(doc.id);
      if (state.activeScopeDocId === doc.id) btn.classList.add("active");
      btn.innerHTML = `
        <span class="doc-item-icon"><i data-lucide="file-text"></i></span>
        <span class="doc-item-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
        <button class="doc-item-delete" aria-label="Delete ${escapeHtml(doc.filename)}"><i data-lucide="x"></i></button>
      `;
      btn.addEventListener("click", (evt) => {
        if (evt.target.closest(".doc-item-delete")) return;
        setActiveScope(doc.id, doc.filename);
      });
      btn.querySelector(".doc-item-delete").addEventListener("click", (evt) => {
        evt.stopPropagation();
        if (state.isQuerying && state.activeScopeDocId === doc.id) {
          showToast("Please wait for the current response to finish first.", "info", 3000);
          return;
        }
        openConfirmModal({
          title: `Delete "${truncateMiddle(doc.filename, 40)}"?`,
          desc: "This permanently removes the document and all its indexed chunks from the backend. Once deleted, the assistant will no longer remember or be able to answer questions from this file's content, and its chat thread here will be cleared.",
          okLabel: "Delete Document",
          iconName: "trash-2",
          onConfirm: () => deleteDocument(doc.id, doc.filename),
        });
      });
      docList.appendChild(btn);
    });
    renderIcons();
  }

  function setScopeLabel(text) {
    topbarScopeText.textContent = text;
    inlineScopeTextHero.textContent = text;
    inlineScopeTextFollowup.textContent = text;
  }

  function setActiveScope(docId, filename) {
    if (state.isQuerying) {
      showToast("Please wait for the current response before switching documents.", "info", 3000);
      return;
    }
    if (docId === state.activeScopeDocId) {
      closeMobileSidebar();
      return;
    }

    state.activeScopeDocId = docId;
    state.activeScopeFilename = filename || null;
    docList.querySelectorAll(".doc-item").forEach((n) => n.classList.remove("active"));

    if (docId === null) {
      scopeAllBtn.classList.add("active");
      setScopeLabel("All Documents");
    } else {
      const activeBtn = docList.querySelector(`.doc-item[data-doc-id="${docId}"]`);
      if (activeBtn) activeBtn.classList.add("active");
      setScopeLabel(truncateMiddle(filename, 30));
    }

    renderActiveConversation();
    closeMobileSidebar();
  }

  scopeAllBtn.addEventListener("click", () => setActiveScope(null));

  function renderActiveConversation() {
    const convo = getActiveConversation();
    thread.innerHTML = "";

    if (convo.messages.length === 0) {
      emptyState.classList.remove("hidden");
      followupBar.classList.add("hidden");
    } else {
      emptyState.classList.add("hidden");
      followupBar.classList.remove("hidden");
      autoResize(questionInput);
      for (let i = 0; i < convo.messages.length; i += 2) {
        const userMsg = convo.messages[i];
        const assistantMsg = convo.messages[i + 1];
        renderQaBlock(userMsg ? userMsg.content : "", assistantMsg);
      }
    }

    if (convo.lastSources && convo.lastSources.length > 0) {
      loadSourcesIntoDrawer(convo.lastSources, null);
    } else {
      clearDrawer();
    }

    updateComposerAvailability();
    scrollCanvasToBottom(false);
  }

  function updateComposerAvailability() {
    const hasDocs = state.documents.length > 0;
    const enabled = hasDocs && state.backendOnline;

    questionInputHero.disabled = !enabled;
    starterChips.querySelectorAll(".starter-chip").forEach((chip) => { chip.disabled = !hasDocs; });
    starterChipsHint.classList.toggle("hidden", hasDocs);

    updateSendBtnState();

    if (
      state.activeScopeDocId !== null &&
      !state.documents.some((d) => d.id === state.activeScopeDocId)
    ) {
      setActiveScope(null);
    }
  }

  async function deleteDocument(docId, filename) {
    try {
      await apiFetch(`/documents/${docId}`, { method: "DELETE" });
      delete state.conversations[scopeKey(docId)];
      showToast(`Deleted "${filename}" and forgot its indexed content.`, "success");
      await refreshDocuments();
      await checkHealth();
    } catch (e) {
      showToast(`Couldn't delete "${filename}": ${e.message}`, "error");
    }
  }

  // ------------------------------------------------------------------------
  // Upload — button trigger + sidebar-wide drag & drop
  // ------------------------------------------------------------------------

  function setUploading(isUploading, filename) {
    uploadBtnTrigger.classList.toggle("hidden", isUploading);
    uploadProgress.classList.toggle("hidden", !isUploading);
    if (isUploading) uploadProgressName.textContent = `Indexing "${filename}"…`;
  }

  async function uploadFile(file) {
    if (!file) return;
    if (!/\.pdf$/i.test(file.name)) {
      showToast("Only PDF files are supported.", "error");
      return;
    }

    setUploading(true, file.name);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(API_BASE + "/upload", {
        method: "POST",
        headers: { "X-Session-ID": sessionId },
        body: formData,
      });
      let data = null;
      try { data = await res.json(); } catch (e) {}
      if (!res.ok) throw new Error((data && data.detail) || `Upload failed (${res.status})`);

      showToast(`"${data.filename}" indexed successfully.`, "success");
      await refreshDocuments();
      await checkHealth();
    } catch (e) {
      showToast(`Upload failed: ${e.message}`, "error");
    } finally {
      setUploading(false);
    }
  }

  uploadBtnTrigger.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadFile(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  let dragCounter = 0;
  ["dragenter", "dragover"].forEach((evtName) => {
    sidebar.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (evtName === "dragenter") dragCounter++;
      sidebarDropOverlay.classList.remove("hidden");
    });
  });
  sidebar.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dragCounter--;
    if (dragCounter <= 0) {
      dragCounter = 0;
      sidebarDropOverlay.classList.add("hidden");
    }
  });
  sidebar.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dragCounter = 0;
    sidebarDropOverlay.classList.add("hidden");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  // ------------------------------------------------------------------------
  // Generic confirm modal
  // ------------------------------------------------------------------------

  let pendingConfirmAction = null;

  function openConfirmModal({ title, desc, okLabel, iconName = "triangle-alert", onConfirm }) {
    confirmModalTitle.textContent = title;
    confirmModalDesc.textContent = desc;
    confirmOkBtn.textContent = okLabel;
    confirmModalIcon.innerHTML = `<i data-lucide="${iconName}"></i>`;
    pendingConfirmAction = onConfirm;
    confirmModal.classList.remove("hidden");
    renderIcons();
  }
  function closeConfirmModal() {
    confirmModal.classList.add("hidden");
    pendingConfirmAction = null;
  }
  confirmCancelBtn.addEventListener("click", closeConfirmModal);
  confirmModal.addEventListener("click", (e) => { if (e.target === confirmModal) closeConfirmModal(); });
  confirmOkBtn.addEventListener("click", () => {
    const action = pendingConfirmAction;
    closeConfirmModal();
    if (action) action();
  });

  // ------------------------------------------------------------------------
  // New Workspace — deletes all current documents from the backend first
  // ------------------------------------------------------------------------

  newWorkspaceBtn.addEventListener("click", () => {
    if (state.isQuerying) {
      showToast("Please wait for the current response to finish first.", "info", 3000);
      return;
    }
    const docCount = state.documents.length;
    const docsNote =
      docCount > 0
        ? `This permanently deletes ${docCount} document${docCount === 1 ? "" : "s"} and all their indexed chunks from the backend, `
        : "This ";
    openConfirmModal({
      title: "Start a new workspace?",
      desc: `${docsNote}clears every chat thread here, and starts a fresh isolated session. The assistant will no longer remember any of this workspace's document content. This can't be undone.`,
      okLabel: "Delete & Start New",
      iconName: "refresh-ccw",
      onConfirm: createNewWorkspace,
    });
  });

  async function createNewWorkspace() {
    const docsToDelete = state.documents.slice();
    let deletedCount = 0;

    for (const doc of docsToDelete) {
      try {
        await apiFetch(`/documents/${doc.id}`, { method: "DELETE" });
        deletedCount += 1;
      } catch (e) {
        // best-effort — keep clearing the rest and still start fresh
      }
    }

    sessionId = "sess_" + crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, sessionId);

    state.documents = [];
    state.activeScopeDocId = null;
    state.activeScopeFilename = null;
    state.conversations = {};
    renderDocList();
    docList.querySelectorAll(".doc-item").forEach((n) => n.classList.remove("active"));
    scopeAllBtn.classList.add("active");
    setScopeLabel("All Documents");
    renderActiveConversation();

    if (docsToDelete.length > 0 && deletedCount < docsToDelete.length) {
      showToast(`New workspace created. ${deletedCount}/${docsToDelete.length} old documents were deleted from the backend.`, "info");
    } else {
      showToast("New workspace created.", "success");
    }

    refreshDocuments();
    checkHealth();
  }

  // ------------------------------------------------------------------------
  // Sidebar collapse (desktop) + mobile drawer
  // ------------------------------------------------------------------------

  function openMobileSidebar() {
    sidebar.classList.add("open");
    sidebarScrim.classList.add("visible");
  }
  function closeMobileSidebar() {
    sidebar.classList.remove("open");
    sidebarScrim.classList.remove("visible");
  }
  openSidebarBtn.addEventListener("click", openMobileSidebar);
  closeSidebarBtn.addEventListener("click", closeMobileSidebar);
  sidebarScrim.addEventListener("click", closeMobileSidebar);

  collapseSidebarBtn.addEventListener("click", () => appShell.classList.add("sidebar-collapsed"));
  expandSidebarBtn.addEventListener("click", () => appShell.classList.remove("sidebar-collapsed"));

  // ------------------------------------------------------------------------
  // Source drawer (slide-over)
  // ------------------------------------------------------------------------

  function openDrawer() {
    sourceDrawer.classList.add("open");
    drawerScrim.classList.add("visible");
  }
  function closeDrawer() {
    sourceDrawer.classList.remove("open");
    drawerScrim.classList.remove("visible");
  }
  openDrawerBtn.addEventListener("click", openDrawer);
  closeDrawerBtn.addEventListener("click", closeDrawer);
  drawerScrim.addEventListener("click", closeDrawer);

  function clearDrawer() {
    sourceCardList.innerHTML = "";
    drawerEmpty.classList.remove("hidden");
  }

  // Cohere rerank-v3.5 outputs normalized relevance scores in [0.0, 1.0]
  function scoreClass(score) {
    if (score >= 0.5) return "score-strong";
    if (score >= 0.15) return "score-medium";
    return "score-weak";
  }

  function loadSourcesIntoDrawer(sources, highlightId) {
    sourceCardList.innerHTML = "";
    if (!sources || sources.length === 0) {
      drawerEmpty.classList.remove("hidden");
      return;
    }
    drawerEmpty.classList.add("hidden");

    sources.forEach((s) => {
      const card = document.createElement("div");
      card.className = "source-card";
      card.dataset.sourceId = String(s.id);
      card.innerHTML = `
        <div class="source-card-header">
          <span class="source-card-badge">${s.id}</span>
          <span class="source-card-filename" title="${escapeHtml(s.source)}">${escapeHtml(s.source)}</span>
          <span class="source-card-page">Page ${s.page}</span>
          <span class="score-pill ${scoreClass(s.score)}">${s.score.toFixed(2)}</span>
        </div>
        <div class="source-card-text"></div>
      `;
      card.querySelector(".source-card-text").textContent = s.text;
      sourceCardList.appendChild(card);
    });

    if (highlightId != null) {
      const target = sourceCardList.querySelector(`.source-card[data-source-id="${highlightId}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("highlight");
        setTimeout(() => target.classList.remove("highlight"), 1500);
      }
    } else {
      el("source-drawer-body").scrollTop = 0;
    }
  }

  function focusSource(citeId, sources) {
    loadSourcesIntoDrawer(sources, citeId);
    openDrawer();
  }

  // ------------------------------------------------------------------------
  // Composer — hero textarea + floating follow-up textarea stay in sync
  // ------------------------------------------------------------------------

  function autoResize(textarea) {
    if (textarea.offsetParent === null) return;
    textarea.style.height = "auto";
    textarea.style.height = Math.min(textarea.scrollHeight, 160) + "px";
  }

  function updateSendBtnState() {
    const heroHasText = questionInputHero.value.trim().length > 0;
    const followupHasText = questionInput.value.trim().length > 0;
    sendBtnHero.disabled = !heroHasText || state.isQuerying || questionInputHero.disabled;
    sendBtn.disabled = !followupHasText || state.isQuerying;
  }

  questionInputHero.addEventListener("input", () => { autoResize(questionInputHero); updateSendBtnState(); });
  questionInputHero.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); trySendFromHero(); }
  });
  sendBtnHero.addEventListener("click", trySendFromHero);

  questionInput.addEventListener("input", () => { autoResize(questionInput); updateSendBtnState(); });
  questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); trySendFromFollowup(); }
  });
  sendBtn.addEventListener("click", trySendFromFollowup);

  topkSelectHero.addEventListener("change", () => { topkSelect.value = topkSelectHero.value; });
  topkSelect.addEventListener("change", () => { topkSelectHero.value = topkSelect.value; });

  function trySendFromHero() {
    const text = questionInputHero.value.trim();
    if (!text || state.isQuerying || questionInputHero.disabled) return;
    questionInputHero.value = "";
    autoResize(questionInputHero);
    sendQuestion(text);
  }
  function trySendFromFollowup() {
    const text = questionInput.value.trim();
    if (!text || state.isQuerying) return;
    questionInput.value = "";
    autoResize(questionInput);
    sendQuestion(text);
  }

  starterChips.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (chip.disabled) return;
      sendQuestion(chip.dataset.prompt);
    });
  });

  // ------------------------------------------------------------------------
  // Stepped loader
  // ------------------------------------------------------------------------

  const LOADER_STEPS = [
    "Searching documents…",
    "Reranking passages…",
    "Synthesizing answer…",
  ];
  let loaderStepTimer = null;

  function startSteppedLoader() {
    steppedLoader.classList.remove("hidden");
    let i = 0;
    steppedLoaderText.textContent = LOADER_STEPS[0];
    loaderStepTimer = setInterval(() => {
      i = Math.min(i + 1, LOADER_STEPS.length - 1);
      steppedLoaderText.textContent = LOADER_STEPS[i];
    }, 950);
    scrollCanvasToBottom(true);
  }
  function stopSteppedLoader() {
    clearInterval(loaderStepTimer);
    steppedLoader.classList.add("hidden");
  }

  function scrollCanvasToBottom(smooth) {
    requestAnimationFrame(() => {
      canvasScroll.scrollTo({ top: canvasScroll.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    });
  }

  // ------------------------------------------------------------------------
  // Sending a question
  // ------------------------------------------------------------------------

  async function sendQuestion(question) {
    const key = scopeKey(state.activeScopeDocId);
    const convo = getConversation(key);

    emptyState.classList.add("hidden");
    followupBar.classList.remove("hidden");
    autoResize(questionInput);

    const userMsg = { role: "user", content: question };
    convo.messages.push(userMsg);

    const block = createQaBlockSkeleton(question);
    thread.appendChild(block);
    renderIcons();
    scrollCanvasToBottom(true);

    state.isQuerying = true;
    updateSendBtnState();
    startSteppedLoader();

    const topK = parseInt(topkSelect.value, 10) || 5;
    const queryDocId = state.activeScopeDocId;

    try {
      const result = await apiFetch("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: topK, doc_id: queryDocId }),
      });

      stopSteppedLoader();

      const assistantMsg = {
        role: "assistant",
        content: result.answer,
        sources: result.sources || [],
        isAnswerable: result.is_answerable,
      };
      convo.messages.push(assistantMsg);
      if (assistantMsg.sources.length > 0) convo.lastSources = assistantMsg.sources;

      if (scopeKey(state.activeScopeDocId) === key) {
        fillQaBlock(block, assistantMsg);
        if (assistantMsg.isAnswerable && assistantMsg.sources.length > 0) {
          loadSourcesIntoDrawer(assistantMsg.sources, null);
        }
      }
    } catch (e) {
      stopSteppedLoader();
      const errMsg = {
        role: "assistant",
        content: `**Request failed.** ${escapeHtml(e.message)}`,
        sources: [],
        isAnswerable: false,
        isError: true,
      };
      convo.messages.push(errMsg);
      if (scopeKey(state.activeScopeDocId) === key) fillQaBlock(block, errMsg);
      showToast(`Query failed: ${e.message}`, "error");
    } finally {
      state.isQuerying = false;
      updateSendBtnState();
      await checkHealth();
    }
  }

  // ------------------------------------------------------------------------
  // Rendering: editorial Q&A blocks
  // ------------------------------------------------------------------------

  function createQaBlockSkeleton(question) {
    const block = document.createElement("div");
    block.className = "qa-block";
    const heading = document.createElement("div");
    heading.className = "qa-question";
    heading.textContent = question;
    block.appendChild(heading);
    block.dataset.pending = "true";
    return block;
  }

  function renderMarkdownAnswer(markdownText, sources) {
    const rawHtml = window.marked ? window.marked.parse(markdownText) : markdownText;
    const clean = window.DOMPurify ? window.DOMPurify.sanitize(rawHtml) : rawHtml;

    const container = document.createElement("div");
    container.innerHTML = clean;

    const validIds = new Set((sources || []).map((s) => s.id));

    function walk(node) {
      if (node.nodeType === Node.TEXT_NODE) {
        const text = node.nodeValue;
        if (!/\[\d+\]/.test(text)) return;
        const frag = document.createDocumentFragment();
        let lastIndex = 0;
        const re = /\[(\d+)\]/g;
        let match;
        while ((match = re.exec(text)) !== null) {
          const num = parseInt(match[1], 10);
          if (match.index > lastIndex) frag.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
          if (validIds.has(num)) {
            const badge = document.createElement("span");
            badge.className = "cite-badge";
            badge.dataset.citeId = String(num);
            badge.textContent = String(num);
            frag.appendChild(badge);
          } else {
            frag.appendChild(document.createTextNode(match[0]));
          }
          lastIndex = match.index + match[0].length;
        }
        if (lastIndex < text.length) frag.appendChild(document.createTextNode(text.slice(lastIndex)));
        node.parentNode.replaceChild(frag, node);
      } else if (node.nodeType === Node.ELEMENT_NODE && node.tagName !== "PRE" && node.tagName !== "CODE") {
        Array.from(node.childNodes).forEach(walk);
      }
    }
    Array.from(container.childNodes).forEach(walk);
    return container;
  }

  function fillQaBlock(block, msg) {
    block.dataset.pending = "false";

    if (msg.sources && msg.sources.length > 0) {
      const strip = document.createElement("div");
      strip.className = "sources-strip";
      msg.sources.forEach((s) => {
        const card = document.createElement("button");
        card.className = "source-strip-card";
        card.innerHTML = `<span class="source-strip-badge">${s.id}</span><span class="source-strip-name" title="${escapeHtml(s.source)}">${escapeHtml(s.source)} · p.${s.page}</span>`;
        card.addEventListener("click", () => focusSource(s.id, msg.sources));
        strip.appendChild(card);
      });
      block.appendChild(strip);
    }

    const answer = document.createElement("div");
    answer.className = "qa-answer";
    answer.appendChild(renderMarkdownAnswer(msg.content, msg.sources));
    block.appendChild(answer);

    answer.querySelectorAll(".cite-badge").forEach((badge) => {
      badge.addEventListener("click", () => focusSource(parseInt(badge.dataset.citeId, 10), msg.sources));
    });

    if (msg.isAnswerable === false && !msg.isError) {
      const callout = document.createElement("div");
      callout.className = "guardrail-callout";
      callout.innerHTML = `
        <i data-lucide="shield-alert"></i>
        <div>
          <strong>Blocked by hallucination guardrail (0.04 relevance threshold)</strong>
          No retrieved passage cleared the reranker's confidence floor, so no answer was generated from unverified context.
        </div>
      `;
      block.appendChild(callout);
    }

    const actions = document.createElement("div");
    actions.className = "qa-actions";

    const copyBtn = document.createElement("button");
    copyBtn.className = "qa-action-btn";
    copyBtn.innerHTML = `<i data-lucide="copy"></i><span>Copy</span>`;
    copyBtn.addEventListener("click", () => {
      navigator.clipboard.writeText(msg.content).then(() => {
        copyBtn.classList.add("copied");
        copyBtn.innerHTML = `<i data-lucide="check"></i><span>Copied</span>`;
        renderIcons();
        showToast("Answer copied to clipboard.", "success", 2200);
        setTimeout(() => {
          copyBtn.classList.remove("copied");
          copyBtn.innerHTML = `<i data-lucide="copy"></i><span>Copy</span>`;
          renderIcons();
        }, 1800);
      }).catch(() => showToast("Couldn't access the clipboard.", "error"));
    });
    actions.appendChild(copyBtn);

    if (msg.sources && msg.sources.length > 0) {
      const viewBtn = document.createElement("button");
      viewBtn.className = "qa-action-btn";
      viewBtn.innerHTML = `<i data-lucide="panel-right"></i><span>View sources</span>`;
      viewBtn.addEventListener("click", () => focusSource(null, msg.sources));
      actions.appendChild(viewBtn);
    }
    block.appendChild(actions);

    renderIcons();
    scrollCanvasToBottom(true);
  }

  function renderQaBlock(question, assistantMsg) {
    const block = createQaBlockSkeleton(question);
    thread.appendChild(block);
    if (assistantMsg) fillQaBlock(block, assistantMsg);
  }

  // ------------------------------------------------------------------------
  // Init
  // ------------------------------------------------------------------------

  function init() {
    initTheme();
    renderIcons();
    autoResize(questionInputHero);
    autoResize(questionInput);
    startHealthPolling();
    refreshDocuments();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();