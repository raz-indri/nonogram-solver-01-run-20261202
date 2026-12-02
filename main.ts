// Nonogram solver: DP line solving + trail-based propagation, hybrid
// probing (one full sweep + focused re-queue of affected lines),
// max-cascade branching, DFS.
// Deterministic: no clock, no env, no randomness; work is capped by a
// counted budget (line-solve calls), never by wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let work = 0; // counted line-solve calls, deterministic budget only (global)
let workLimit = 0; // per-puzzle cap: work at puzzle start + PER_PUZZLE
let aborted = false;
const PER_PUZZLE = 250000;
const GLOBAL_LIMIT = 700000;

// True when either the per-puzzle or the global counted budget is spent.
function over() { return work > workLimit || work > GLOBAL_LIMIT; }

// Scratch buffers (n<=70, m<=70); none of these functions re-enter.
const PREF = new Uint8Array(71 * 71);
const SUFF = new Uint8Array(71 * 71);
const FILLBAD = new Int32Array(71);
const EMPOK = new Uint8Array(70);
const DIFF = new Int32Array(71);
const FORCED = new Int8Array(70);
const KNOWN = new Int8Array(70);

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    s = (s ?? '').trim();
    if (s === '' || s === '0') return [];
    return s.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r]));
  const cols = [];
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

// Solve one line in O(n*m): blocks = clue, n = length, known[i] in {-1,0,1}.
// Writes forced cells into FORCED, returns false if impossible.
function solveLine(blocks, n, known) {
  work++;
  const m = blocks.length;
  const W1 = m + 1;
  FILLBAD[0] = 0;
  for (let i = 0; i < n; i++) FILLBAD[i + 1] = FILLBAD[i] + (known[i] === 0 ? 1 : 0);
  PREF[0] = 1;
  for (let j = 1; j <= m; j++) PREF[j] = 0;
  for (let i = 1; i <= n; i++) {
    const base = i * W1, prev = (i - 1) * W1;
    const ePrev = known[i - 1] !== 1;
    PREF[base] = (ePrev && PREF[prev]) ? 1 : 0;
    for (let j = 1; j <= m; j++) {
      let v = (ePrev && PREF[prev + j]) ? 1 : 0;
      const L = blocks[j - 1];
      if (!v && i >= L && FILLBAD[i] - FILLBAD[i - L] === 0) {
        if (i - L === 0) { if (j === 1) v = 1; }
        else if (known[i - L - 1] !== 1 && PREF[(i - L - 1) * W1 + j - 1]) v = 1;
      }
      PREF[base + j] = v;
    }
  }
  if (!PREF[n * W1 + m]) return false;
  SUFF[n * W1 + m] = 1;
  for (let j = 0; j < m; j++) SUFF[n * W1 + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W1, next = (i + 1) * W1;
    const eCur = known[i] !== 1;
    SUFF[base + m] = (eCur && SUFF[next + m]) ? 1 : 0;
    for (let j = m - 1; j >= 0; j--) {
      let v = (eCur && SUFF[next + j]) ? 1 : 0;
      const L = blocks[j];
      if (!v && i + L <= n && FILLBAD[i + L] - FILLBAD[i] === 0) {
        if (i + L === n) { if (j + 1 === m) v = 1; }
        else if (known[i + L] !== 1 && SUFF[(i + L + 1) * W1 + j + 1]) v = 1;
      }
      SUFF[base + j] = v;
    }
  }
  for (let i = 0; i < n; i++) EMPOK[i] = 0;
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) continue;
    for (let j = 0; j <= m; j++) {
      if (PREF[i * W1 + j] && SUFF[(i + 1) * W1 + j]) { EMPOK[i] = 1; break; }
    }
  }
  for (let i = 0; i <= n; i++) DIFF[i] = 0;
  for (let j = 0; j < m; j++) {
    const L = blocks[j];
    for (let s = 0; s + L <= n; s++) {
      if (FILLBAD[s + L] - FILLBAD[s] !== 0) continue;
      const before = s === 0 ? (j === 0) : (known[s - 1] !== 1 && PREF[(s - 1) * W1 + j]);
      if (!before) continue;
      const after = s + L === n ? (j + 1 === m)
        : (known[s + L] !== 1 && SUFF[(s + L + 1) * W1 + j + 1]);
      if (!after) continue;
      DIFF[s]++; DIFF[s + L]--;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += DIFF[i];
    const f = run > 0, e = EMPOK[i] === 1;
    if (e && !f) FORCED[i] = 0;
    else if (f && !e) FORCED[i] = 1;
    else if (!e && !f) return false;
    else FORCED[i] = -1;
  }
  return true;
}

// ---- Solver state (per puzzle) ----
let W, H, ROWS, COLS;
let grid; // Int8Array, -1 unknown, 0 empty, 1 filled
let trail; // cell indices changed, in order
const Q = [];
const INQ = new Uint8Array(140);

function undoTo(mark) {
  while (trail.length > mark) grid[trail.pop()] = -1;
}

// Propagate from init line ids. Records changed cells in trail.
// Returns false on contradiction.
function propagate(init) {
  Q.length = 0;
  INQ.fill(0);
  for (const id of init) { Q.push(id); INQ[id] = 1; }
  let head = 0;
  while (head < Q.length) {
    const id = Q[head++];
    INQ[id] = 0;
    let isRow;
    if (id < H) {
      isRow = true;
      for (let i = 0; i < W; i++) KNOWN[i] = grid[id * W + i];
      if (!solveLine(ROWS[id], W, KNOWN)) return false;
    } else {
      isRow = false;
      const c = id - H;
      for (let i = 0; i < H; i++) KNOWN[i] = grid[i * W + c];
      if (!solveLine(COLS[c], H, KNOWN)) return false;
    }
    const n = isRow ? W : H;
    for (let i = 0; i < n; i++) {
      if (FORCED[i] === -1) continue;
      const r = isRow ? id : i;
      const c = isRow ? i : id - H;
      const idx = r * W + c;
      if (grid[idx] === -1) {
        grid[idx] = FORCED[i];
        trail.push(idx);
        const other = isRow ? H + c : r;
        if (!INQ[other]) { Q.push(other); INQ[other] = 1; }
      } else if (grid[idx] !== FORCED[i]) return false;
    }
  }
  return true;
}

function complete() {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

function allLines() {
  const a = [];
  for (let i = 0; i < H + W; i++) a.push(i);
  return a;
}

// Trial: set cell idx to v, propagate from its row+column.
// Returns null on contradiction (changes undone), else the list of newly
// determined cells as [idx, value] pairs (including idx itself).
// Changes stay in grid/trail; caller undoes with undoTo(mark) unless kept.
function trial(idx, v) {
  const mark = trail.length;
  grid[idx] = v;
  trail.push(idx);
  const r = (idx / W) | 0, c = idx % W;
  if (!propagate([r, H + c])) { undoTo(mark); return null; }
  const snap = [];
  for (let i = mark; i < trail.length; i++) snap.push([trail[i], grid[trail[i]]]);
  return snap;
}

let bestCell = -1, bestScore = -1;
const MARK = new Int32Array(5000);
const MARKVAL = new Int8Array(5000);
let markStamp = 0;
const PQUEUE = [];
const PINQ = new Int32Array(5000);
let pinqStamp = 0;

function enqueueUnknownOfCell(idx) {
  const r = (idx / W) | 0, c = idx % W;
  for (let cc = 0; cc < W; cc++) {
    const j = r * W + cc;
    if (grid[j] === -1 && PINQ[j] !== pinqStamp) { PINQ[j] = pinqStamp; PQUEUE.push(j); }
  }
  for (let rr = 0; rr < H; rr++) {
    const j = rr * W + c;
    if (grid[j] === -1 && PINQ[j] !== pinqStamp) { PINQ[j] = pinqStamp; PQUEUE.push(j); }
  }
}

// Hybrid probing sweep: every unknown cell is probed at least once; when a
// probe determines cells, the unknown cells of their rows/columns are
// re-queued. Returns 'solved' | 'stuck' | 'contradiction'.
function probeSweep() {
  PQUEUE.length = 0;
  pinqStamp++;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === -1) { PINQ[i] = pinqStamp; PQUEUE.push(i); }
  }
  const maxTrials = 3 * PQUEUE.length + 2000;
  let trials = 0;
  let head = 0;
  while (head < PQUEUE.length) {
    const idx = PQUEUE[head++];
    if (grid[idx] !== -1) continue;
    if (trials++ > maxTrials || over()) { aborted = over(); return 'stuck'; }
    const mark = trail.length;
    const a = trial(idx, 1);
    if (a) {
      if (complete()) return 'solved';
      undoTo(mark);
      const b = trial(idx, 0);
      if (b) {
        if (complete()) return 'solved';
        undoTo(mark);
        const score = Math.min(a.length, b.length);
        if (score > bestScore) { bestScore = score; bestCell = idx; }
        markStamp++;
        for (const [ci, cv] of a) { MARK[ci] = markStamp; MARKVAL[ci] = cv; }
        let any = false;
        const fresh = [];
        for (const [ci, cv] of b) {
          if (MARK[ci] === markStamp && MARKVAL[ci] === cv && grid[ci] === -1) {
            grid[ci] = cv; trail.push(ci); fresh.push(ci); any = true;
          }
        }
        if (any) {
          const seed = [];
          for (const ci of fresh) {
            const r = (ci / W) | 0, c = ci % W;
            seed.push(r, H + c);
          }
          if (!propagate(seed)) return 'contradiction';
          if (complete()) return 'solved';
          for (const ci of fresh) enqueueUnknownOfCell(ci);
        }
      } else {
        // b contradicts: adopt a.
        for (const [ci, cv] of a) { grid[ci] = cv; trail.push(ci); }
        const seed = [];
        for (const [ci] of a) {
          const r = (ci / W) | 0, c = ci % W;
          seed.push(r, H + c);
        }
        if (!propagate(seed)) return 'contradiction';
        if (complete()) return 'solved';
        for (const [ci] of a) enqueueUnknownOfCell(ci);
      }
    } else {
      // a contradicts: run b and adopt it.
      const b = trial(idx, 0);
      if (!b) return 'contradiction';
      if (complete()) return 'solved';
      for (const [ci] of b) enqueueUnknownOfCell(ci);
    }
  }
  return 'stuck';
}

// First unknown cell of the line with the fewest unknown cells.
function branchCell() {
  let best = -1, bestCount = 1e9;
  for (let r = 0; r < H; r++) {
    let n = 0, first = -1;
    for (let c = 0; c < W; c++) if (grid[r * W + c] === -1) { n++; if (first < 0) first = r * W + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let c = 0; c < W; c++) {
    let n = 0, first = -1;
    for (let r = 0; r < H; r++) if (grid[r * W + c] === -1) { n++; if (first < 0) first = r * W + c; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function dfs(init) {
  if (aborted) return false;
  if (!propagate(init)) return false;
  if (complete()) return true;
  bestCell = -1; bestScore = -1;
  const st = probeSweep();
  if (st === 'contradiction' || aborted) return false;
  if (st === 'solved' || complete()) return true;
  const cell = bestCell >= 0 && grid[bestCell] === -1 ? bestCell : branchCell();
  if (cell < 0) return true;
  const r = (cell / W) | 0, c = cell % W;
  for (const v of [1, 0]) {
    const mark = trail.length;
    grid[cell] = v;
    trail.push(cell);
    if (dfs([r, H + c])) return true;
    undoTo(mark);
    if (aborted) return false;
  }
  return false;
}

function solvePuzzle(p) {
  W = p.W; H = p.H; ROWS = p.rows; COLS = p.cols;
  // Deterministic counted budgets: per-puzzle cap + one global cap for the
  // whole set, so the run always finishes well inside the 60 s wall.
  workLimit = work + PER_PUZZLE;
  aborted = false;
  grid = new Int8Array(W * H).fill(-1);
  trail = [];
  const ok = dfs(allLines());
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === 1 ? '#' : '.';
    lines.push(s);
  }
  return { text: lines.join('\n') + '\n', ok, work };
}

for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(OUT, id), { recursive: true });
  const res = solvePuzzle(p);
  writeFileSync(join(OUT, id, 'solution.txt'), res.text);
}
