(() => {
  const $ = (id) => document.getElementById(id);
  const boardEl = $("board");
  const game = C3Dama.create();
  C3Dama.reset(game);

  const state = {
    live: false,
    port: null,
    reader: null,
    writer: null,
    buf: "",
    selected: null,
    thinking: false,
    history: [],
    last: null,
  };

  function setStatus(text) { $("status").textContent = text; }

  function setLiveUi(live) {
    $("play").classList.toggle("live", live);
    $("board-stage").classList.toggle("locked", !live);
    $("badge-link").textContent = live ? "Board connected" : "No board";
    $("badge-link").className = live ? "chip live" : "chip";
    $("btn-board").textContent = live ? "Disconnect" : "Connect board";
    $("btn-new").hidden = !live;
  }

  function render() {
    const legal = C3Dama.legalHops(game);
    const dests = new Set();
    if (state.selected != null) {
      for (const hop of legal) {
        if (C3Dama.parseSq(hop) === state.selected) dests.add(C3Dama.parseSq(hop.slice(3)));
      }
    }
    boardEl.innerHTML = "";
    for (let rank = 7; rank >= 0; rank--) {
      for (let file = 0; file < 8; file++) {
        const sq = rank * 8 + file;
        const btn = document.createElement("button");
        btn.className = "sq " + ((file + rank) % 2 === 0 ? "dark" : "light");
        btn.dataset.sq = String(sq);
        if (state.selected === sq) btn.classList.add("sel");
        if (dests.has(sq)) btn.classList.add("dest");
        if (state.last && (state.last.from === sq || state.last.to === sq)) btn.classList.add("last");
        const piece = game.sq[sq];
        if (piece) {
          const disc = document.createElement("span");
          disc.className = "disc " + (C3Dama.colorOf(piece) === 0 ? "white" : "black") + (C3Dama.isKing(piece) ? " king" : "");
          btn.appendChild(disc);
        }
        btn.addEventListener("click", () => onSquare(sq));
        boardEl.appendChild(btn);
      }
    }
  }

  function humanTurn() {
    return state.live && !state.thinking && C3Dama.winner(game) < 0 && (game.side === 0 || game.chain.length > 0);
  }

  function onSquare(sq) {
    if (!humanTurn()) return;
    const legal = C3Dama.legalHops(game);
    if (state.selected == null) {
      if (legal.some((hop) => C3Dama.parseSq(hop) === sq)) {
        state.selected = sq;
        render();
      }
      return;
    }
    const hop = legal.find((item) => C3Dama.parseSq(item) === state.selected && C3Dama.parseSq(item.slice(3)) === sq);
    if (!hop) {
      state.selected = legal.some((item) => C3Dama.parseSq(item) === sq) ? sq : null;
      render();
      return;
    }
    state.selected = null;
    playHop(hop);
  }

  async function sendLine(line) {
    if (!state.writer) return;
    await state.writer.write(new TextEncoder().encode(line + "\n"));
  }

  async function playHop(hop) {
    if (!C3Dama.applyHop(game, hop)) return;
    state.history.push(hop);
    state.last = { from: C3Dama.parseSq(hop), to: C3Dama.parseSq(hop.slice(3)) };
    render();
    if (game.chain.length) setStatus("Capture continues. Keep moving the same piece.");
    else if (C3Dama.winner(game) >= 0) setStatus(C3Dama.winner(game) === 0 ? "White wins." : "Black wins.");
    else {
      state.thinking = true;
      setStatus("ESP32-C3 is thinking…");
    }
    await sendLine("MOVE " + hop);
  }

  function noteHop(hop) {
    if (!C3Dama.applyHop(game, hop)) {
      setStatus("Board move did not match the board: " + hop);
      return;
    }
    state.history.push(hop);
    state.last = { from: C3Dama.parseSq(hop), to: C3Dama.parseSq(hop.slice(3)) };
    render();
  }

  function handleLine(line) {
    if (line.startsWith("model c3-dama-lm")) {
      setStatus("Board ready. Your move.");
      return;
    }
    if (line.startsWith("yasadisi ")) {
      state.thinking = false;
      setStatus("Board rejected this move: " + line.slice(9));
      return;
    }
    if (line.startsWith("sen ")) {
      const hop = line.slice(4).trim();
      if (state.history[state.history.length - 1] !== hop) noteHop(hop);
      return;
    }
    if (line.startsWith("model ") && !line.startsWith("model c3-")) {
      noteHop(line.slice(6).trim());
      return;
    }
    if (line === "alma devam") {
      state.thinking = false;
      setStatus("Capture continues.");
      return;
    }
    if (line.startsWith("sira ")) {
      if (!game.chain.length) state.thinking = false;
      const win = C3Dama.winner(game);
      if (win >= 0) setStatus(win === 0 ? "White wins." : "Black wins.");
      else if (game.side === 0) setStatus("Your move.");
      render();
      return;
    }
    if (line.startsWith("kazanan ")) {
      state.thinking = false;
      setStatus(line.indexOf("beyaz") >= 0 ? "White wins." : "Black wins.");
    }
  }

  async function readLoop() {
    const dec = new TextDecoder();
    while (state.live && state.reader) {
      const { value, done } = await state.reader.read();
      if (done) break;
      state.buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = state.buf.indexOf("\n")) >= 0) {
        const line = state.buf.slice(0, idx).replace(/\r$/, "");
        state.buf = state.buf.slice(idx + 1);
        if (line) handleLine(line);
      }
    }
  }

  async function newGame() {
    if (!state.live) return;
    C3Dama.reset(game);
    state.selected = null;
    state.history = [];
    state.last = null;
    state.thinking = false;
    render();
    await sendLine("NEW");
    setStatus("Your move.");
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
      setLiveUi(true);
      readLoop();
      await sendLine("INFO");
      await newGame();
    } catch (err) {
      setStatus("Connection failed: " + err.message);
    }
  }

  async function disconnect() {
    state.live = false;
    state.thinking = false;
    try { if (state.reader) await state.reader.cancel(); } catch (_) {}
    try { if (state.writer) state.writer.releaseLock(); } catch (_) {}
    try { if (state.port) await state.port.close(); } catch (_) {}
    state.reader = state.writer = state.port = null;
    C3Dama.reset(game);
    state.selected = null;
    state.history = [];
    state.last = null;
    setLiveUi(false);
    render();
    setStatus("Board disconnected. The board is locked.");
  }

  $("btn-board").onclick = () => { if (state.live) disconnect(); else connect(); };
  $("btn-new").onclick = () => newGame();
  setLiveUi(false);
  render();
})();
