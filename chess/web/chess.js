/* Compact offline chess rules for the live board UI. No network, no engine search. */
(function (global) {
  const START = "rnbqkbnrpppppppp................................PPPPPPPPRNBQKBNR";
  // board index 0 = a8 ... 63 = h1, like a FEN scan. We'll use 0=a1 internally instead.

  function sq(f, r) { return r * 8 + f; }
  function fileOf(s) { return s & 7; }
  function rankOf(s) { return s >> 3; }
  function inBoard(f, r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }

  const PIECE = {
    P: "P", N: "N", B: "B", R: "R", Q: "Q", K: "K",
    p: "p", n: "n", b: "b", r: "r", q: "q", k: "k"
  };

  function isWhite(p) { return p && p === p.toUpperCase(); }
  function isBlack(p) { return p && p === p.toLowerCase(); }
  function colorOf(p) { return !p ? null : (isWhite(p) ? "w" : "b"); }

  class Chess {
    constructor() { this.reset(); }

    reset() {
      this.board = Array(64).fill(null);
      const back = ["R", "N", "B", "Q", "K", "B", "N", "R"];
      for (let f = 0; f < 8; f++) {
        this.board[sq(f, 0)] = back[f];
        this.board[sq(f, 1)] = "P";
        this.board[sq(f, 6)] = "p";
        this.board[sq(f, 7)] = back[f].toLowerCase();
      }
      this.turn = "w";
      this.castle = { K: true, Q: true, k: true, q: true };
      this.ep = null;
      this.half = 0;
      this.full = 1;
      this.history = [];
    }

    clone() {
      const c = new Chess();
      c.board = this.board.slice();
      c.turn = this.turn;
      c.castle = { ...this.castle };
      c.ep = this.ep;
      c.half = this.half;
      c.full = this.full;
      c.history = this.history.slice();
      return c;
    }

    get(s) { return this.board[s]; }

    kingSq(color) {
      const k = color === "w" ? "K" : "k";
      return this.board.findIndex((p) => p === k);
    }

    attacked(s, by) {
      const f = fileOf(s), r = rankOf(s);
      const pawnDir = by === "w" ? -1 : 1;
      for (const df of [-1, 1]) {
        const ff = f + df, rr = r + pawnDir;
        if (inBoard(ff, rr) && this.board[sq(ff, rr)] === (by === "w" ? "P" : "p")) return true;
      }
      const kn = by === "w" ? "N" : "n";
      for (const [df, dr] of [[1,2],[1,-2],[-1,2],[-1,-2],[2,1],[2,-1],[-2,1],[-2,-1]]) {
        const ff = f + df, rr = r + dr;
        if (inBoard(ff, rr) && this.board[sq(ff, rr)] === kn) return true;
      }
      const kg = by === "w" ? "K" : "k";
      for (let df = -1; df <= 1; df++) for (let dr = -1; dr <= 1; dr++) {
        if (!df && !dr) continue;
        const ff = f + df, rr = r + dr;
        if (inBoard(ff, rr) && this.board[sq(ff, rr)] === kg) return true;
      }
      const slide = (dirs, types) => {
        for (const [df, dr] of dirs) {
          let ff = f + df, rr = r + dr;
          while (inBoard(ff, rr)) {
            const p = this.board[sq(ff, rr)];
            if (p) {
              if (colorOf(p) === by && types.includes(p.toUpperCase())) return true;
              break;
            }
            ff += df; rr += dr;
          }
        }
        return false;
      };
      if (slide([[1,1],[1,-1],[-1,1],[-1,-1]], ["B", "Q"])) return true;
      if (slide([[1,0],[-1,0],[0,1],[0,-1]], ["R", "Q"])) return true;
      return false;
    }

    inCheck(color = this.turn) {
      const k = this.kingSq(color);
      return k >= 0 && this.attacked(k, color === "w" ? "b" : "w");
    }

    _pseudo() {
      const moves = [];
      const us = this.turn;
      const add = (from, to, promo) => moves.push({ from, to, promo: promo || null });
      for (let from = 0; from < 64; from++) {
        const p = this.board[from];
        if (!p || colorOf(p) !== us) continue;
        const f = fileOf(from), r = rankOf(from);
        const t = p.toUpperCase();
        if (t === "P") {
          const dir = us === "w" ? 1 : -1;
          const start = us === "w" ? 1 : 6;
          const last = us === "w" ? 7 : 0;
          const one = r + dir;
          if (inBoard(f, one) && !this.board[sq(f, one)]) {
            if (one === last) for (const pr of ["q", "r", "b", "n"]) add(from, sq(f, one), pr);
            else {
              add(from, sq(f, one));
              if (r === start && !this.board[sq(f, r + 2 * dir)]) add(from, sq(f, r + 2 * dir));
            }
          }
          for (const df of [-1, 1]) {
            const ff = f + df, rr = r + dir;
            if (!inBoard(ff, rr)) continue;
            const to = sq(ff, rr);
            const cap = this.board[to];
            if ((cap && colorOf(cap) !== us) || this.ep === to) {
              if (rr === last) for (const pr of ["q", "r", "b", "n"]) add(from, to, pr);
              else add(from, to);
            }
          }
          continue;
        }
        const walk = (dirs, dist) => {
          for (const [df, dr] of dirs) {
            for (let i = 1; i <= dist; i++) {
              const ff = f + df * i, rr = r + dr * i;
              if (!inBoard(ff, rr)) break;
              const to = sq(ff, rr);
              const cap = this.board[to];
              if (!cap) add(from, to);
              else { if (colorOf(cap) !== us) add(from, to); break; }
            }
          }
        };
        if (t === "N") walk([[1,2],[1,-2],[-1,2],[-1,-2],[2,1],[2,-1],[-2,1],[-2,-1]], 1);
        else if (t === "K") {
          walk([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]], 1);
          if (!this.inCheck(us)) {
            if (us === "w" && from === 4) {
              if (this.castle.K && !this.board[5] && !this.board[6] && !this.attacked(5, "b") && !this.attacked(6, "b")) add(4, 6);
              if (this.castle.Q && !this.board[3] && !this.board[2] && !this.board[1] && !this.attacked(3, "b") && !this.attacked(2, "b")) add(4, 2);
            }
            if (us === "b" && from === 60) {
              if (this.castle.k && !this.board[61] && !this.board[62] && !this.attacked(61, "w") && !this.attacked(62, "w")) add(60, 62);
              if (this.castle.q && !this.board[59] && !this.board[58] && !this.board[57] && !this.attacked(59, "w") && !this.attacked(58, "w")) add(60, 58);
            }
          }
        } else if (t === "B") walk([[1,1],[1,-1],[-1,1],[-1,-1]], 8);
        else if (t === "R") walk([[1,0],[-1,0],[0,1],[0,-1]], 8);
        else if (t === "Q") walk([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]], 8);
      }
      return moves;
    }

    legalMoves() {
      const out = [];
      for (const m of this._pseudo()) {
        const c = this.clone();
        c._apply(m);
        if (!c.inCheck(this.turn)) out.push(m);
      }
      return out;
    }

    _apply(m) {
      const p = this.board[m.from];
      const cap = this.board[m.to];
      this.epNext = null;
      this.half++;
      if (p.toUpperCase() === "P" || cap) this.half = 0;
      if (p.toUpperCase() === "P" && !cap && fileOf(m.from) !== fileOf(m.to)) {
        const capSq = this.turn === "w" ? m.to - 8 : m.to + 8;
        this.board[capSq] = null;
      }
      this.board[m.to] = p;
      this.board[m.from] = null;
      if (p.toUpperCase() === "P" && Math.abs(m.to - m.from) === 16) this.epNext = (m.to + m.from) / 2;
      if (m.promo) this.board[m.to] = this.turn === "w" ? m.promo.toUpperCase() : m.promo.toLowerCase();
      if (p === "K") {
        if (m.from === 4 && m.to === 6) { this.board[5] = "R"; this.board[7] = null; }
        if (m.from === 4 && m.to === 2) { this.board[3] = "R"; this.board[0] = null; }
        this.castle.K = this.castle.Q = false;
      }
      if (p === "k") {
        if (m.from === 60 && m.to === 62) { this.board[61] = "r"; this.board[63] = null; }
        if (m.from === 60 && m.to === 58) { this.board[59] = "r"; this.board[56] = null; }
        this.castle.k = this.castle.q = false;
      }
      if (m.from === 0 || m.to === 0) this.castle.Q = false;
      if (m.from === 7 || m.to === 7) this.castle.K = false;
      if (m.from === 56 || m.to === 56) this.castle.q = false;
      if (m.from === 63 || m.to === 63) this.castle.k = false;
      this.ep = this.epNext;
      if (this.turn === "b") this.full++;
      this.turn = this.turn === "w" ? "b" : "w";
    }

    uciOf(m) {
      const f = (s) => "abcdefgh"[fileOf(s)] + (rankOf(s) + 1);
      return f(m.from) + f(m.to) + (m.promo || "");
    }

    parseUci(uci) {
      if (!uci || uci.length < 4) return null;
      const from = sq(uci.charCodeAt(0) - 97, uci.charCodeAt(1) - 49);
      const to = sq(uci.charCodeAt(2) - 97, uci.charCodeAt(3) - 49);
      const promo = uci[4] || null;
      return this.legalMoves().find((m) => m.from === from && m.to === to && (m.promo || null) === promo) || null;
    }

    sanOf(m) {
      const p = this.board[m.from];
      const t = p.toUpperCase();
      const dest = "abcdefgh"[fileOf(m.to)] + (rankOf(m.to) + 1);
      const capture = !!this.board[m.to] || (t === "P" && fileOf(m.from) !== fileOf(m.to));
      let san;
      if (t === "K" && Math.abs(m.to - m.from) === 2) san = m.to > m.from ? "O-O" : "O-O-O";
      else if (t === "P") {
        san = (capture ? "abcdefgh"[fileOf(m.from)] + "x" : "") + dest;
        if (m.promo) san += "=" + m.promo.toUpperCase();
      } else {
        san = t + (capture ? "x" : "") + dest;
      }
      const c = this.clone();
      c._apply(m);
      if (c.inCheck(c.turn)) san += c.legalMoves().length ? "+" : "#";
      return san;
    }

    moveUci(uci) {
      const m = this.parseUci(uci);
      if (!m) return null;
      const san = this.sanOf(m);
      this._apply(m);
      this.history.push({ uci, san, m });
      return { uci, san };
    }

    gameOver() {
      return this.legalMoves().length === 0;
    }

    resultText() {
      if (!this.gameOver()) return "";
      if (this.inCheck()) return this.turn === "w" ? "Black wins by checkmate" : "White wins by checkmate";
      return "Stalemate";
    }
  }

  const PIECE_SVG = {
    K: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" stroke-linejoin="miter"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5" fill="#fff"/><path d="M12.5 37c5.5 3.5 14.5 3.5 20 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z" fill="#fff"/><path d="M12.5 30c5.5-3 14.5-3 20 0M12.5 33.5c5.5-3 14.5-3 20 0M12.5 37c5.5-3 14.5-3 20 0"/></g></svg>',
    Q: '<svg class="piece" viewBox="0 0 45 45"><g fill="#fff" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M8 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0zM24.5 7.5a2 2 0 1 1-4 0 2 2 0 1 1 4 0zM41 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0zM16 8.5a2 2 0 1 1-4 0 2 2 0 1 1 4 0zM33 9a2 2 0 1 1-4 0 2 2 0 1 1 4 0z"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-14V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none"/></g></svg>',
    R: '<svg class="piece" viewBox="0 0 45 45"><g fill="#fff" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5" stroke-linecap="butt"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17" stroke-linecap="butt" stroke-linejoin="miter"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M11 14h23" fill="none" stroke-linejoin="miter"/></g></svg>',
    B: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><g fill="#fff" stroke-linecap="butt"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.35.49-2.32.47-3-.5 1.35-1.46 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><path d="M25 8a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0z"/></g><path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" stroke-linejoin="miter"/></g></svg>',
    N: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#fff"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3" fill="#fff"/><path d="M9.5 25.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0z" fill="#000"/><path d="M14.933 15.75a.5 1.5 30 1 1-.866-.5.5 1.5 30 1 1 .866.5z" fill="#000"/></g></svg>',
    P: '<svg class="piece" viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fff" stroke="#000" stroke-width="1.5" stroke-linecap="round"/></svg>',
    k: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6" stroke-linejoin="miter"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5" fill="#000"/><path d="M12.5 37c5.5 3.5 14.5 3.5 20 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z" fill="#000"/><path d="M20 8h5" stroke-linejoin="miter"/><path d="M12.5 30c5.5-3 14.5-3 20 0M12.5 33.5c5.5-3 14.5-3 20 0M12.5 37c5.5-3 14.5-3 20 0" stroke="#fff"/></g></svg>',
    q: '<svg class="piece" viewBox="0 0 45 45"><g fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><g fill="#000"><circle cx="6" cy="12" r="2.75"/><circle cx="14" cy="9" r="2.75"/><circle cx="22.5" cy="8" r="2.75"/><circle cx="31" cy="9" r="2.75"/><circle cx="39" cy="12" r="2.75"/></g><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z" stroke-linecap="butt" fill="#000"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z" fill="#000"/><path d="M11 38.5a35 35 1 0 0 23 0" fill="none" stroke-linecap="butt"/><path d="M11 29a35 35 1 0 1 23 0M12.5 31.5h20M11.5 34.5a35 35 1 0 0 22 0M10.5 37.5a35 35 1 0 0 24 0" fill="none" stroke="#fff"/></g></svg>',
    r: '<svg class="piece" viewBox="0 0 45 45"><g fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z" stroke-linecap="butt" fill="#000"/><path d="M14 29.5v-13h17v13H14z" stroke-linecap="butt" stroke-linejoin="miter" fill="#000"/><path d="M14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z" stroke-linecap="butt" fill="#000"/><path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" fill="none" stroke="#fff" stroke-width="1" stroke-linejoin="miter"/></g></svg>',
    b: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><g fill="#000" stroke-linecap="butt"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.35.49-2.32.47-3-.5 1.35-1.46 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><path d="M25 8a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0z"/></g><path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" stroke="#fff" stroke-linejoin="miter"/></g></svg>',
    n: '<svg class="piece" viewBox="0 0 45 45"><g fill="none" fill-rule="evenodd" stroke="#000" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="#000"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3" fill="#000"/><path d="M9.5 25.5a.5.5 0 1 1-1 0 .5.5 0 1 1 1 0z" fill="#fff" stroke="#fff"/><path d="M14.933 15.75a.5 1.5 30 1 1-.866-.5.5 1.5 30 1 1 .866.5z" fill="#fff" stroke="#fff"/><path d="M24.55 10.4l-.45 1.45.5.15c3.15 1 5.65 2.49 7.9 6.75S35.75 29.06 35.25 39l-.05.5h2.25l.05-.5c.5-10.06-.88-16.85-3.25-21.34-2.37-4.49-5.79-6.64-9.19-7.16l-.51-.1z" fill="#fff" stroke="none"/></g></svg>',
    p: '<svg class="piece" viewBox="0 0 45 45"><path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#000" stroke="#000" stroke-width="1.5" stroke-linecap="round"/></svg>'
  };

  global.C3Chess = Chess;
  global.C3PieceSVG = PIECE_SVG;
  global.C3Sq = { sq, fileOf, rankOf };
})(window);
