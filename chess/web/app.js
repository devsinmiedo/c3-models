(() => {
  const $ = (id) => document.getElementById(id);
  const boardEl = $("board");
  const chess = new C3Chess();

  const state = {
    selected: null,
    live: false,
    port: null,
    reader: null,
    writer: null,
    buf: "",
    thinking: false,
    last: null,
    pendingPromo: null,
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

  function setThinkingUi() {
    $("think").classList.toggle("on", state.thinking);
    $("board-stage").classList.toggle("thinking", state.thinking);
  }

  function ensureBoard() {
    if (boardEl.childElementCount === 64) return;
    boardEl.innerHTML = "";
    for (let vis = 0; vis < 64; vis++) {
      const file = vis % 8;
      const rank = 7 - Math.floor(vis / 8);
      const sq = rank * 8 + file;
      const cell = document.createElement("div");
      cell.className = "sq " + ((file + rank) % 2 === 1 ? "light" : "dark");
      cell.dataset.sq = String(sq);
      if (rank === 0) {
        const coord = document.createElement("span");
        coord.className = "coord file";
        coord.textContent = "abcdefgh"[file];
        cell.appendChild(coord);
      }
      if (file === 0) {
        const coord = document.createElement("span");
        coord.className = "coord rank";
        coord.textContent = String(rank + 1);
        cell.appendChild(coord);
      }
      cell.addEventListener("click", onSquare);
      boardEl.appendChild(cell);
    }
  }

  function renderBoard() {
    ensureBoard();
    const legal = chess.legalMoves();
    const targets = new Set();
    if (state.selected != null) {
      for (const move of legal) if (move.from === state.selected) targets.add(move.to);
    }
    const checkSq = chess.inCheck() ? chess.kingSq(chess.turn) : -1;
    for (const cell of boardEl.children) {
      const sq = Number(cell.dataset.sq);
      cell.classList.toggle("last", !!(state.last && (state.last.from === sq || state.last.to === sq)));
      cell.classList.toggle("sel", state.selected === sq);
      cell.classList.toggle("check", sq === checkSq);
      cell.querySelectorAll(".piece, .dot-move, .capture-ring").forEach((node) => node.remove());
      const piece = chess.get(sq);
      if (piece) cell.insertAdjacentHTML("afterbegin", C3PieceSVG[piece]);
      if (targets.has(sq)) {
        const mark = document.createElement("div");
        mark.className = piece ? "capture-ring" : "dot-move";
        cell.appendChild(mark);
      }
    }
    setThinkingUi();
  }

  function uciSquares(uci) {
    return {
      from: (uci.charCodeAt(1) - 49) * 8 + (uci.charCodeAt(0) - 97),
      to: (uci.charCodeAt(3) - 49) * 8 + (uci.charCodeAt(2) - 97),
    };
  }

  function applyUci(uci) {
    if (!chess.moveUci(uci)) return false;
    state.last = uciSquares(uci);
    renderBoard();
    if (chess.gameOver()) setStatus(chess.resultText());
    return true;
  }

  function onSquare(ev) {
    if (!state.live || state.thinking || chess.gameOver() || chess.turn !== "w") return;
    const sq = Number(ev.currentTarget.dataset.sq);
    const piece = chess.get(sq);
    const mine = piece && piece === piece.toUpperCase();
    if (state.selected == null) {
      if (mine) {
        state.selected = sq;
        renderBoard();
      }
      return;
    }
    if (sq === state.selected) {
      state.selected = null;
      renderBoard();
      return;
    }
    const moves = chess.legalMoves().filter((move) => move.from === state.selected && move.to === sq);
    if (!moves.length) {
      state.selected = mine ? sq : null;
      renderBoard();
      return;
    }
    if (moves.length > 1 && moves[0].promo) {
      state.pendingPromo = moves;
      showPromo();
      return;
    }
    state.selected = null;
    playUserMove(chess.uciOf(moves[0]));
  }

  function showPromo() {
    const modal = $("promo-modal");
    const box = $("promo-choices");
    box.innerHTML = "";
    for (const promo of ["q", "r", "b", "n"]) {
      const button = document.createElement("button");
      button.innerHTML = C3PieceSVG[promo.toUpperCase()];
      button.onclick = () => {
        modal.classList.remove("show");
        const move = state.pendingPromo.find((item) => item.promo === promo);
        state.pendingPromo = null;
        state.selected = null;
        if (move) playUserMove(chess.uciOf(move));
      };
      box.appendChild(button);
    }
    modal.classList.add("show");
  }

  async function sendLine(line) {
    if (!state.live || !state.writer) return;
    await state.writer.write(new TextEncoder().encode(line + "\n"));
  }

  function handleDevice(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === "pong" || msg.type === "info" || msg.type === "boot" || msg.type === "ready") {
      if (!state.thinking) setStatus("Board ready. Your move.");
    }
    if (msg.type === "error") {
      state.thinking = false;
      renderBoard();
      setStatus("Board error: " + (msg.msg || "unknown"));
    }
    if (msg.type === "gameover") {
      state.thinking = false;
      renderBoard();
      setStatus(chess.resultText() || "Game over.");
    }
    if (msg.type === "move") {
      state.thinking = false;
      if (msg.ai_move) applyUci(msg.ai_move);
      else renderBoard();
      if (!chess.gameOver()) {
        const last = chess.history.length ? chess.history[chess.history.length - 1].san : msg.ai_move;
        setStatus("ESP32 played: " + last + (msg.ms != null ? " · " + msg.ms + " ms" : ""));
      }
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
        if (!line.startsWith("{")) continue;
        try { handleDevice(JSON.parse(line)); } catch (_) {}
      }
    }
  }

  async function playUserMove(uci) {
    if (!applyUci(uci) || chess.gameOver()) return;
    state.thinking = true;
    setThinkingUi();
    setStatus("ESP32-C3 is thinking…");
    await sendLine("MOVE " + uci);
  }

  async function newGame() {
    if (!state.live) return;
    state.selected = null;
    state.last = null;
    state.thinking = false;
    chess.reset();
    renderBoard();
    await sendLine("NEW");
    await sendLine("SET temp 0.15");
    await sendLine("SET mode masked");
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
      await sendLine("PING");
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
    chess.reset();
    state.selected = null;
    state.last = null;
    setLiveUi(false);
    renderBoard();
    setStatus("Board disconnected. The board is locked.");
  }

  $("btn-board").onclick = () => { if (state.live) disconnect(); else connect(); };
  $("btn-new").onclick = () => newGame();
  setLiveUi(false);
  renderBoard();
})();
