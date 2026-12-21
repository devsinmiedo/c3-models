(() => {
  const EMPTY = 0, WM = 1, WK = 2, BM = 3, BK = 4;
  const ORTHO = [[1, 0], [-1, 0], [0, 1], [0, -1]];

  function colorOf(piece) {
    if (piece === WM || piece === WK) return 0;
    if (piece === BM || piece === BK) return 1;
    return -1;
  }
  function isKing(piece) { return piece === WK || piece === BK; }
  function isMan(piece) { return piece === WM || piece === BM; }
  function onBoard(file, rank) { return file >= 0 && file < 8 && rank >= 0 && rank < 8; }
  function sqName(sq) { return "abcdefgh"[sq & 7] + String((sq >> 3) + 1); }
  function parseSq(name) { return (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97); }
  function encodeHop(src, dst, capture) { return sqName(src) + (capture ? "x" : "-") + sqName(dst); }
  function manDirs(side) {
    const forward = side === 0 ? 1 : -1;
    return [[0, forward], [1, 0], [-1, 0]];
  }

  function create() {
    return {
      sq: new Uint8Array(64),
      side: 0,
      chain: [],
      pending: [],
      pendingCapture: false,
    };
  }

  function reset(board) {
    board.sq.fill(0);
    for (let file = 0; file < 8; file++) {
      board.sq[8 + file] = WM;
      board.sq[16 + file] = WM;
      board.sq[40 + file] = BM;
      board.sq[48 + file] = BM;
    }
    board.side = 0;
    board.chain = [];
    board.pending = [];
    board.pendingCapture = false;
  }

  function addPath(board, path) {
    if (board.pending.length >= 96 || path.length > 16) return;
    board.pending.push(path.slice());
  }

  function walkCapture(board, cells, path, lastDf, lastDr, hasLast, king, piece) {
    const sq = path[path.length - 1];
    const file = sq & 7, rank = sq >> 3;
    let extended = false;
    const dirs = king ? ORTHO : manDirs(colorOf(piece));
    for (const [df, dr] of dirs) {
      if (hasLast && df === -lastDf && dr === -lastDr) continue;
      if (king) {
        let ff = file + df, rr = rank + dr, seen = -1;
        while (onBoard(ff, rr)) {
          const target = rr * 8 + ff;
          const occ = cells[target];
          if (occ === EMPTY) {
            if (seen >= 0) {
              const next = cells.slice();
              next[seen] = EMPTY;
              next[sq] = EMPTY;
              next[target] = piece;
              walkCapture(board, next, path.concat([target]), df, dr, true, true, piece);
              extended = true;
            }
            ff += df;
            rr += dr;
            continue;
          }
          if (colorOf(occ) === board.side || seen >= 0) break;
          seen = target;
          ff += df;
          rr += dr;
        }
      } else {
        const midF = file + df, midR = rank + dr;
        const landF = file + 2 * df, landR = rank + 2 * dr;
        if (!onBoard(landF, landR)) continue;
        const mid = midR * 8 + midF;
        const land = landR * 8 + landF;
        if (cells[land] !== EMPTY) continue;
        const victim = cells[mid];
        if (victim === EMPTY || colorOf(victim) === board.side) continue;
        const next = cells.slice();
        next[mid] = EMPTY;
        next[sq] = EMPTY;
        next[land] = piece;
        walkCapture(board, next, path.concat([land]), df, dr, true, false, piece);
        extended = true;
      }
    }
    if (!extended && path.length > 1) addPath(board, path);
  }

  function quietFrom(board, sq) {
    const piece = board.sq[sq];
    if (piece === EMPTY || colorOf(piece) !== board.side) return;
    const file = sq & 7, rank = sq >> 3;
    if (isMan(piece)) {
      for (const [df, dr] of manDirs(board.side)) {
        const ff = file + df, rr = rank + dr;
        if (onBoard(ff, rr) && board.sq[rr * 8 + ff] === EMPTY) addPath(board, [sq, rr * 8 + ff]);
      }
      return;
    }
    for (const [df, dr] of ORTHO) {
      let ff = file + df, rr = rank + dr;
      while (onBoard(ff, rr) && board.sq[rr * 8 + ff] === EMPTY) {
        addPath(board, [sq, rr * 8 + ff]);
        ff += df;
        rr += dr;
      }
    }
  }

  function rebuildPending(board) {
    if (board.chain.length) return;
    board.pending = [];
    let captures = false;
    for (let sq = 0; sq < 64; sq++) {
      const piece = board.sq[sq];
      if (piece === EMPTY || colorOf(piece) !== board.side) continue;
      const before = board.pending.length;
      walkCapture(board, board.sq.slice(), [sq], 0, 0, false, isKing(piece), piece);
      if (board.pending.length > before) captures = true;
    }
    if (captures) {
      let best = 0;
      for (const path of board.pending) if (path.length > best) best = path.length;
      board.pending = board.pending.filter((path) => path.length === best);
      board.pendingCapture = true;
      return;
    }
    board.pending = [];
    for (let sq = 0; sq < 64; sq++) quietFrom(board, sq);
    board.pendingCapture = false;
  }

  function legalHops(board) {
    rebuildPending(board);
    const hops = [];
    for (const path of board.pending) {
      let hop;
      if (board.chain.length) {
        if (path.length <= board.chain.length) continue;
        let same = true;
        for (let k = 0; k < board.chain.length; k++) if (path[k] !== board.chain[k]) same = false;
        if (!same) continue;
        hop = encodeHop(path[board.chain.length - 1], path[board.chain.length], true);
      } else {
        hop = encodeHop(path[0], path[1], board.pendingCapture);
      }
      if (!hops.includes(hop)) hops.push(hop);
    }
    return hops;
  }

  function applyHop(board, hop) {
    if (!legalHops(board).includes(hop)) return false;
    const capture = hop.includes("x");
    const src = parseSq(hop);
    const dst = parseSq(hop.slice(3));
    if (!board.chain.length) board.chain = [src];
    let piece = board.sq[src];
    board.sq[src] = EMPTY;
    if (capture) {
      const af = src & 7, ar = src >> 3, bf = dst & 7, br = dst >> 3;
      const df = bf === af ? 0 : (bf > af ? 1 : -1);
      const dr = br === ar ? 0 : (br > ar ? 1 : -1);
      let ff = af + df, rr = ar + dr;
      while (ff !== bf || rr !== br) {
        const victim = rr * 8 + ff;
        if (board.sq[victim] !== EMPTY && colorOf(board.sq[victim]) !== board.side) board.sq[victim] = EMPTY;
        ff += df;
        rr += dr;
      }
    }
    board.sq[dst] = piece;
    board.chain.push(dst);
    board.pending = board.pending.filter((path) => {
      if (path.length < board.chain.length) return false;
      return board.chain.every((sq, k) => path[k] === sq);
    });
    const continues = board.pending.some((path) => path.length > board.chain.length);
    if (continues) return true;
    const rank = dst >> 3;
    if (piece === WM && rank === 7) piece = WK;
    else if (piece === BM && rank === 0) piece = BK;
    board.sq[dst] = piece;
    board.chain = [];
    board.pending = [];
    board.pendingCapture = false;
    board.side ^= 1;
    return true;
  }

  function winner(board) {
    if (board.chain.length || legalHops(board).length) return -1;
    return board.side ^ 1;
  }

  window.C3Dama = { create, reset, legalHops, applyHop, winner, sqName, parseSq, colorOf, isKing };
})();
