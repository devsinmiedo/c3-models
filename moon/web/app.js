(() => {
  const $ = (id) => document.getElementById(id);
  const state = {
    live: false,
    port: null,
    reader: null,
    writer: null,
    buf: "",
    busy: false,
    reply: "",
    replyEl: null,
    sawPrompt: false,
  };

  function setStatus(text) { $("status").textContent = text; }

  function setLiveUi(live) {
    $("chat").classList.toggle("live", live);
    $("badge-link").textContent = live ? "Board connected" : "No board";
    $("badge-link").className = live ? "chip live" : "chip";
    $("btn-board").textContent = live ? "Disconnect" : "Connect board";
    setBusy(state.busy);
  }

  function addBubble(kind, text) {
    const empty = $("log").querySelector(".empty");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "bubble " + kind;
    el.textContent = text;
    $("log").appendChild(el);
    $("log").scrollTop = $("log").scrollHeight;
    return el;
  }

  function setBusy(busy) {
    state.busy = busy;
    $("btn-send").disabled = !state.live || busy;
    $("text").disabled = !state.live || busy;
  }

  async function sendLine(line) {
    if (!state.writer) return;
    await state.writer.write(new TextEncoder().encode(line + "\n"));
  }

  function finishReply() {
    state.busy = false;
    setBusy(false);
    if (state.replyEl && !state.replyEl.textContent.trim()) state.replyEl.textContent = "The board returned an empty reply.";
    setStatus("Ready.");
  }

  function handleChunk(text) {
    state.buf += text.replace(/\r/g, "");
    if (!state.busy) {
      if (state.buf.endsWith("> ")) {
        state.buf = "";
        state.sawPrompt = true;
      }
      return;
    }
    let clean = state.buf;
    clean = clean.replace(/\[\d+ tok, [0-9.]+ tok\/s\]\n?/, "");
    const done = clean.endsWith("> ");
    clean = clean.replace(/\n> $/, "").replace(/^> /, "");
    state.reply = clean;
    if (state.replyEl) {
      state.replyEl.textContent = state.reply;
      $("log").scrollTop = $("log").scrollHeight;
    }
    if (done) {
      state.buf = "";
      finishReply();
    }
  }

  async function readLoop() {
    const dec = new TextDecoder();
    while (state.live && state.reader) {
      const { value, done } = await state.reader.read();
      if (done) break;
      handleChunk(dec.decode(value, { stream: true }));
    }
  }

  async function waitPrompt(ms) {
    const start = Date.now();
    while (Date.now() - start < ms) {
      if (state.sawPrompt) {
        state.sawPrompt = false;
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
  }

  async function ask(prompt) {
    if (!state.live || state.busy || !prompt) return;
    addBubble("user", prompt);
    state.reply = "";
    state.buf = "";
    state.replyEl = addBubble("bot", "");
    setBusy(true);
    setStatus("The board is writing. This can take a few seconds.");
    await sendLine(prompt);
  }

  async function connect() {
    if (!navigator.serial) {
      setStatus("Web Serial needs Chrome or Edge.");
      return;
    }
    try {
      state.port = await navigator.serial.requestPort();
      await state.port.open({ baudRate: 115200 });
      state.writer = state.port.writable.getWriter();
      state.reader = state.port.readable.getReader();
      state.live = true;
      state.sawPrompt = false;
      setLiveUi(true);
      readLoop();
      await waitPrompt(2500);
      await sendLine("/t 0");
      await waitPrompt(2500);
      setBusy(false);
      setStatus("Board connected. Ask in Turkish.");
      $("text").focus();
    } catch (err) {
      setStatus("Connection failed: " + err.message);
    }
  }

  async function disconnect() {
    state.live = false;
    state.busy = false;
    try { if (state.reader) await state.reader.cancel(); } catch (_) {}
    try { if (state.writer) state.writer.releaseLock(); } catch (_) {}
    try { if (state.port) await state.port.close(); } catch (_) {}
    state.reader = state.writer = state.port = null;
    setLiveUi(false);
    setStatus("Board disconnected. No reply.");
  }

  $("btn-board").onclick = () => { if (state.live) disconnect(); else connect(); };
  $("ask").onsubmit = (ev) => {
    ev.preventDefault();
    const text = $("text").value.trim();
    $("text").value = "";
    ask(text);
  };
  setLiveUi(false);
})();
