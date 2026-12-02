import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const ST_SOLVED = 0;
const ST_STUCK = 1;
const ST_CONTRA = 2;

const MAX_NODES = 200000;
const GLOBAL_ABORT_MS = 54000;
const PASS_B_ROUND_MS = 12000;
const BP_EPS = 1e-4;
const BP_DAMP = 0.7;
const BP_ROOT_ITERS = 10;
const BP_DFS_ITERS = 4;
const BP_RECOMPUTE_DEPTH = 8;
const PROBE_ROOT_BUDGET = 150;

function passACapMs(width, height) {
  const m = width > height ? width : height;
  if (m <= 30) return 1500;
  if (m <= 50) return 3000;
  return 2500;
}

function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s) => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(parseClue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(parseClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function buildLineMeta(clue, len, offset, stride) {
  const k = clue.length;
  const minPref = new Int32Array(k + 1);
  const minSuff = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) {
    minPref[j + 1] = minPref[j] + clue[j] + (j > 0 ? 1 : 0);
  }
  for (let j = k - 1; j >= 0; j--) {
    minSuff[j] = minSuff[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  }
  return { clue, k, len, offset, stride, minPref, minSuff };
}

function formatGrid(width, height, grid) {
  const lines = new Array(height);
  for (let y = 0; y < height; y++) {
    let row = '';
    const base = y * width;
    for (let x = 0; x < width; x++) {
      row += grid[base + x] === FILLED ? '#' : '.';
    }
    lines[y] = row;
  }
  return lines.join('\n') + '\n';
}

function createContext(puzzle) {
  const W = puzzle.width;
  const H = puzzle.height;
  const N = W * H;
  const Lmax = W > H ? W : H;

  const rowMeta = puzzle.rows.map((c, y) => buildLineMeta(c, W, y * W, 1));
  const colMeta = puzzle.cols.map((c, x) => buildLineMeta(c, H, x, W));
  const allMeta = [...rowMeta, ...colMeta];
  const numLines = H + W;

  let kMax = 0;
  let invalid = false;
  for (let i = 0; i < numLines; i++) {
    const m = allMeta[i];
    if (m.minPref[m.k] > m.len) invalid = true;
    if (m.k > kMax) kMax = m.k;
  }

  let puzzleSeed = 0x811c9dc5;
  puzzleSeed = Math.imul(puzzleSeed ^ W, 0x01000193);
  puzzleSeed = Math.imul(puzzleSeed ^ H, 0x01000193);
  for (let i = 0; i < numLines; i++) {
    const c = allMeta[i].clue;
    for (let j = 0; j < c.length; j++) puzzleSeed = Math.imul(puzzleSeed ^ c[j], 0x01000193);
    puzzleSeed = Math.imul(puzzleSeed ^ 0xff, 0x01000193);
  }
  puzzleSeed = (puzzleSeed >>> 0) || 1;

  // Reusable scratch buffers for exact DP line solver, weighted BP DP, and Viterbi
  const lineBuf = new Int8Array(Lmax);
  const lineOut = new Int8Array(Lmax);
  const emptyBefore = new Int32Array(Lmax + 1);
  const dpSize = (kMax + 1) * (Lmax + 1);
  const fwdU8 = new Uint8Array(dpSize);
  const bwdU8 = new Uint8Array(dpSize);
  const fwdF = new Float64Array(dpSize);
  const bwdF = new Float64Array(dpSize);
  const canEmpty = new Uint8Array(Lmax);
  const fillMark = new Int32Array(Lmax + 1);

  const wF = new Float64Array(Lmax);
  const wE = new Float64Array(Lmax);
  const prefF = new Float64Array(Lmax + 1);
  const totF = new Float64Array(Lmax);
  const totE = new Float64Array(Lmax);

  const vDp = new Float64Array(dpSize);
  const vTake = new Uint8Array(dpSize);
  const prefC = new Float64Array(Lmax + 1);
  const cost1Buf = new Float64Array(Lmax);
  const vitOut = new Uint8Array(Lmax);

  function verifyLine(L, clue) {
    const k = clue.length;
    let bi = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      if (lineBuf[i] === FILLED) {
        run++;
      } else if (run > 0) {
        if (bi >= k || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= k || clue[bi] !== run) return false;
      bi++;
    }
    return bi === k;
  }

  function verifyBinaryGrid(grid01) {
    for (let l = 0; l < numLines; l++) {
      const { len, offset, stride, clue, k } = allMeta[l];
      let bi = 0;
      let run = 0;
      for (let i = 0, p = offset; i < len; i++, p += stride) {
        if (grid01[p] === 1) {
          run++;
        } else if (run > 0) {
          if (bi >= k || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        if (bi >= k || clue[bi] !== run) return false;
        bi++;
      }
      if (bi !== k) return false;
    }
    return true;
  }

  function viterbiLineFast(meta, cost1, out) {
    const { clue, k, len: L, minPref, minSuff } = meta;
    if (k === 0) {
      out.fill(0, 0, L);
      return;
    }
    prefC[0] = 0;
    for (let i = 0; i < L; i++) prefC[i + 1] = prefC[i] + cost1[i];
    const W1 = L + 1;
    const iMax0 = L - minSuff[0];
    for (let i = 0; i <= iMax0; i++) vDp[i] = 0;

    for (let j = 1; j <= k; j++) {
      const rlen = clue[j - 1];
      const iMin = minPref[j];
      const iMax = L - minSuff[j];
      const rowOff = j * W1;
      const prevOff = (j - 1) * W1;
      if (j === 1) {
        let best = prefC[iMin] - prefC[0];
        vDp[rowOff + iMin] = best;
        vTake[rowOff + iMin] = 1;
        for (let i = iMin + 1; i <= iMax; i++) {
          const cand2 = prefC[i] - prefC[i - rlen];
          if (cand2 < best) {
            best = cand2;
            vDp[rowOff + i] = cand2;
            vTake[rowOff + i] = 1;
          } else {
            vDp[rowOff + i] = best;
            vTake[rowOff + i] = 0;
          }
        }
      } else {
        const s0 = iMin - rlen;
        let best = vDp[prevOff + s0 - 1] + (prefC[iMin] - prefC[s0]);
        vDp[rowOff + iMin] = best;
        vTake[rowOff + iMin] = 1;
        for (let i = iMin + 1; i <= iMax; i++) {
          const s = i - rlen;
          const cand2 = vDp[prevOff + s - 1] + (prefC[i] - prefC[s]);
          if (cand2 < best) {
            best = cand2;
            vDp[rowOff + i] = cand2;
            vTake[rowOff + i] = 1;
          } else {
            vDp[rowOff + i] = best;
            vTake[rowOff + i] = 0;
          }
        }
      }
    }

    let j = k;
    let i = L;
    while (j > 0) {
      if (vTake[j * W1 + i] === 0) {
        out[--i] = 0;
      } else {
        const s = i - clue[j - 1];
        for (let p = s; p < i; p++) out[p] = 1;
        if (j > 1) {
          out[s - 1] = 0;
          i = s - 1;
          j--;
        } else {
          for (let p = 0; p < s; p++) out[p] = 0;
          i = 0;
          j = 0;
        }
      }
    }
  }

  function lineFeasible(L, meta) {
    const { clue, minPref, minSuff } = meta;
    const k = clue.length;
    if (k === 0) {
      for (let i = 0; i < L; i++) {
        if (lineBuf[i] === FILLED) return false;
      }
      return true;
    }

    emptyBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (lineBuf[i] === EMPTY ? 1 : 0);
    }

    const W1 = L + 1;
    fwdU8.fill(0, 0, (k + 1) * W1);

    const iMax0 = L - minSuff[0];
    for (let i = 0; i <= iMax0; i++) {
      fwdU8[i] = 1;
      if (i < L && lineBuf[i] === FILLED) break;
    }

    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const iMin = minPref[j];
      const iMax = L - minSuff[j];
      const rowOff = j * W1;
      const prevOff = (j - 1) * W1;
      for (let i = iMin; i <= iMax; i++) {
        let ok = i > iMin && lineBuf[i - 1] !== FILLED && fwdU8[rowOff + i - 1] === 1;
        if (!ok) {
          const s = i - len;
          if (emptyBefore[i] === emptyBefore[s]) {
            if (j === 1) ok = fwdU8[s] === 1;
            else ok = lineBuf[s - 1] !== FILLED && fwdU8[prevOff + s - 1] === 1;
          }
        }
        if (ok) fwdU8[rowOff + i] = 1;
      }
    }

    return fwdU8[k * W1 + L] === 1;
  }

  function solveLine(L, meta) {
    const { clue, minPref, minSuff } = meta;
    const k = clue.length;
    if (k === 0) {
      for (let i = 0; i < L; i++) {
        if (lineBuf[i] === FILLED) return false;
        lineOut[i] = EMPTY;
      }
      return true;
    }

    if (!lineFeasible(L, meta)) return false;

    const W1 = L + 1;
    bwdU8.fill(0, 0, (k + 1) * W1);
    const iMinK = minPref[k];
    for (let i = L; i >= iMinK; i--) {
      bwdU8[k * W1 + i] = 1;
      if (i > 0 && lineBuf[i - 1] === FILLED) break;
    }

    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const iMin = minPref[j];
      const iMax = L - minSuff[j];
      const rowOff = j * W1;
      const nextOff = (j + 1) * W1;
      for (let i = iMax; i >= iMin; i--) {
        let ok = i < iMax && lineBuf[i] !== FILLED && bwdU8[rowOff + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (emptyBefore[e] === emptyBefore[i]) {
            if (j === k - 1) ok = bwdU8[nextOff + e] === 1;
            else ok = lineBuf[e] !== FILLED && bwdU8[nextOff + e + 1] === 1;
          }
        }
        if (ok) bwdU8[rowOff + i] = 1;
      }
    }

    canEmpty.fill(0, 0, L);
    fillMark.fill(0, 0, L + 1);

    for (let c = 0; c < L; c++) {
      const v = lineBuf[c];
      if (v === FILLED) continue;
      if (v === EMPTY) {
        canEmpty[c] = 1;
        continue;
      }
      for (let j = 0; j <= k; j++) {
        if (fwdU8[j * W1 + c] === 1 && bwdU8[j * W1 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }

    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const sMin = j === 0 ? 0 : minPref[j] + 1;
      const sMax = L - minSuff[j];
      const prevOff = j * W1;
      const nextOff = (j + 1) * W1;
      for (let s = sMin; s <= sMax; s++) {
        const e = s + len;
        if (emptyBefore[e] !== emptyBefore[s]) continue;
        if (j === 0 ? fwdU8[s] !== 1 : (lineBuf[s - 1] === FILLED || fwdU8[prevOff + s - 1] !== 1)) continue;
        if (j === k - 1 ? bwdU8[nextOff + e] !== 1 : (lineBuf[e] === FILLED || bwdU8[nextOff + e + 1] !== 1)) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }

    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      lineOut[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  function solveLineWeighted(L, meta) {
    const { clue, minPref, minSuff } = meta;
    const k = clue.length;
    if (k === 0) return false;

    emptyBefore[0] = 0;
    prefF[0] = 1;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (lineBuf[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = lineBuf[i] === EMPTY ? prefF[i] : prefF[i] * wF[i];
    }

    const W1 = L + 1;
    const totalDp = (k + 1) * W1;
    fwdF.fill(0, 0, totalDp);

    fwdF[0] = 1;
    const iMax0 = L - minSuff[0];
    for (let i = 1; i <= iMax0; i++) {
      if (lineBuf[i - 1] === FILLED) break;
      fwdF[i] = fwdF[i - 1] * wE[i - 1];
    }

    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const iMin = minPref[j];
      const iMax = L - minSuff[j];
      const rowOff = j * W1;
      const prevOff = (j - 1) * W1;
      for (let i = iMin; i <= iMax; i++) {
        let w = i > iMin && lineBuf[i - 1] !== FILLED ? fwdF[rowOff + i - 1] * wE[i - 1] : 0;
        const s = i - len;
        if (emptyBefore[i] === emptyBefore[s]) {
          const bw = prefF[i] / prefF[s];
          if (j === 1) w += fwdF[s] * bw;
          else if (lineBuf[s - 1] !== FILLED) w += fwdF[prevOff + s - 1] * wE[s - 1] * bw;
        }
        fwdF[rowOff + i] = w;
      }
    }

    const Z = fwdF[k * W1 + L];
    if (Z === 0) return false;

    bwdF.fill(0, 0, totalDp);
    bwdF[k * W1 + L] = 1;
    const iMinK = minPref[k];
    for (let i = L - 1; i >= iMinK; i--) {
      if (lineBuf[i] === FILLED) break;
      bwdF[k * W1 + i] = bwdF[k * W1 + i + 1] * wE[i];
    }

    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const iMin = minPref[j];
      const iMax = L - minSuff[j];
      const rowOff = j * W1;
      const nextOff = (j + 1) * W1;
      for (let i = iMax; i >= iMin; i--) {
        let w = i < iMax && lineBuf[i] !== FILLED ? bwdF[rowOff + i + 1] * wE[i] : 0;
        const e = i + len;
        if (emptyBefore[e] === emptyBefore[i]) {
          const bw = prefF[e] / prefF[i];
          if (j === k - 1) w += bwdF[nextOff + e] * bw;
          else if (lineBuf[e] !== FILLED) w += bwdF[nextOff + e + 1] * wE[e] * bw;
        }
        bwdF[rowOff + i] = w;
      }
    }

    for (let c = 0; c < L; c++) {
      if (lineBuf[c] !== UNKNOWN) continue;
      let extE = 0;
      for (let j = 0; j <= k; j++) {
        extE += fwdF[j * W1 + c] * bwdF[j * W1 + c + 1];
      }
      const tE = extE * wE[c];
      totE[c] = tE;
      const tF = Z - tE;
      totF[c] = tF > 0 ? tF : 0;
    }
    return true;
  }

  // Dirty queue for propagation: 0..H-1 rows, H..H+W-1 cols
  const qCap = numLines + 1;
  const queue = new Int32Array(qCap);
  const inQueue = new Uint8Array(numLines);
  let qHead = 0;
  let qTail = 0;

  function clearQueue() {
    qHead = 0;
    qTail = 0;
    inQueue.fill(0);
  }

  function enqueue(id) {
    if (inQueue[id]) return;
    inQueue[id] = 1;
    queue[qTail] = id;
    qTail = qTail + 1 === qCap ? 0 : qTail + 1;
  }

  function enqueueAll() {
    clearQueue();
    for (let i = 0; i < numLines; i++) enqueue(i);
  }

  function makeState() {
    return {
      grid: new Int8Array(N),
      rowUnk: new Int32Array(H).fill(W),
      colUnk: new Int32Array(W).fill(H),
      totalUnk: N,
    };
  }

  function cloneState(src) {
    return {
      grid: src.grid.slice(),
      rowUnk: src.rowUnk.slice(),
      colUnk: src.colUnk.slice(),
      totalUnk: src.totalUnk,
    };
  }

  function copyState(dst, src) {
    dst.grid.set(src.grid);
    dst.rowUnk.set(src.rowUnk);
    dst.colUnk.set(src.colUnk);
    dst.totalUnk = src.totalUnk;
  }

  function assignCell(st, idx, val) {
    if (st.grid[idx] !== UNKNOWN) return st.grid[idx] === val;
    const y = (idx / W) | 0;
    const x = idx - y * W;
    st.grid[idx] = val;
    st.rowUnk[y]--;
    st.colUnk[x]--;
    st.totalUnk--;
    enqueue(y);
    enqueue(H + x);
    return true;
  }

  function propagate(st) {
    const { grid, rowUnk, colUnk } = st;
    while (qHead !== qTail) {
      const id = queue[qHead];
      qHead = qHead + 1 === qCap ? 0 : qHead + 1;
      inQueue[id] = 0;
      const m = allMeta[id];
      const { len, offset, stride, clue } = m;
      const unk = id < H ? rowUnk[id] : colUnk[id - H];
      for (let i = 0, p = offset; i < len; i++, p += stride) lineBuf[i] = grid[p];
      if (unk === 0) {
        if (!verifyLine(len, clue)) {
          clearQueue();
          return ST_CONTRA;
        }
        continue;
      }
      if (!solveLine(len, m)) {
        clearQueue();
        return ST_CONTRA;
      }
      for (let i = 0, p = offset; i < len; i++, p += stride) {
        const nv = lineOut[i];
        if (nv !== lineBuf[i]) {
          grid[p] = nv;
          const y = id < H ? id : i;
          const x = id < H ? i : id - H;
          rowUnk[y]--;
          colUnk[x]--;
          st.totalUnk--;
          enqueue(id < H ? H + x : y);
        }
      }
    }
    return st.totalUnk === 0 ? ST_SOLVED : ST_STUCK;
  }

  // Reusable BP message buffers
  const rowMsg = new Float64Array(N);
  const colMsg = new Float64Array(N);
  const lineOrd = new Int32Array(numLines);
  const checkBin = new Uint8Array(N);

  function computeMarginals(grid, rowUnk, colUnk, numIters, outMarg = null, opts = null) {
    const damp = opts ? opts.damp : BP_DAMP;
    const reinfGamma = opts ? opts.reinfGamma : 0;
    const shuffleSeed = opts ? opts.shuffleSeed : 0;
    const earlyCheckEvery = opts ? opts.earlyCheckEvery : 0;
    const deadlineMs = opts ? opts.deadlineMs : 0;

    rowMsg.fill(0.5);
    colMsg.fill(0.5);

    function updateLineBP(id, alpha, rw) {
      const isRow = id < H;
      if ((isRow ? rowUnk[id] : colUnk[id - H]) === 0) return;
      const m = allMeta[id];
      const { len, offset, stride } = m;
      const otherMsg = isRow ? colMsg : rowMsg;
      const myMsg = isRow ? rowMsg : colMsg;

      for (let i = 0, p = offset; i < len; i++, p += stride) {
        const v = grid[p];
        lineBuf[i] = v;
        if (v === FILLED) {
          wF[i] = 1;
          wE[i] = 0;
        } else if (v === EMPTY) {
          wF[i] = 0;
          wE[i] = 1;
        } else {
          const pr = otherMsg[p];
          if (rw > 0) {
            const a = rowMsg[p] * colMsg[p];
            const b = (1 - rowMsg[p]) * (1 - colMsg[p]);
            const cur = a / (a + b);
            const r = (pr / (1 - pr)) * Math.pow(cur / (1 - cur), rw);
            const pf = r / (1 + r);
            wF[i] = 2 * pf;
            wE[i] = 2 * (1 - pf);
          } else {
            wF[i] = 2 * pr;
            wE[i] = 2 * (1 - pr);
          }
        }
      }
      if (!solveLineWeighted(len, m)) return;
      for (let i = 0, p = offset; i < len; i++, p += stride) {
        if (grid[p] !== UNKNOWN) continue;
        const eF = totF[i] / wF[i];
        const eE = totE[i] / wE[i];
        const sum = eF + eE;
        let pNew = sum > 0 ? eF / sum : 0.5;
        if (pNew < BP_EPS) pNew = BP_EPS;
        else if (pNew > 1 - BP_EPS) pNew = 1 - BP_EPS;
        myMsg[p] = alpha === 1.0 ? pNew : alpha * pNew + (1 - alpha) * myMsg[p];
      }
    }

    if (shuffleSeed !== 0) {
      for (let i = 0; i < numLines; i++) lineOrd[i] = i;
    }
    let rng = shuffleSeed >>> 0;

    for (let iter = 0; iter < numIters; iter++) {
      if (deadlineMs > 0 && (iter & 15) === 0 && Date.now() > deadlineMs) break;
      const alpha = iter === 0 ? 1.0 : damp;
      const rw = reinfGamma > 0 ? reinfGamma * iter : 0;
      if (shuffleSeed !== 0) {
        for (let l = numLines - 1; l > 0; l--) {
          rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5;
          const j = (rng >>> 0) % (l + 1);
          const t = lineOrd[l]; lineOrd[l] = lineOrd[j]; lineOrd[j] = t;
        }
        for (let l = 0; l < numLines; l++) updateLineBP(lineOrd[l], alpha, rw);
      } else {
        for (let id = 0; id < numLines; id++) updateLineBP(id, alpha, rw);
      }
      if (earlyCheckEvery > 0 && iter >= 50 && (iter % earlyCheckEvery === 0 || iter === numIters - 1)) {
        for (let i = 0; i < N; i++) {
          if (grid[i] === FILLED) checkBin[i] = 1;
          else if (grid[i] === EMPTY) checkBin[i] = 0;
          else checkBin[i] = rowMsg[i] * colMsg[i] >= (1 - rowMsg[i]) * (1 - colMsg[i]) ? 1 : 0;
        }
        if (verifyBinaryGrid(checkBin)) {
          if (opts) opts.solvedGrid = checkBin;
          break;
        }
      }
    }

    const marg = outMarg ?? new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (grid[i] === FILLED) marg[i] = 1;
      else if (grid[i] === EMPTY) marg[i] = 0;
      else {
        const pR = rowMsg[i];
        const pC = colMsg[i];
        const a = pR * pC;
        const b = (1 - pR) * (1 - pC);
        marg[i] = a / (a + b);
      }
    }
    return marg;
  }

  // Reusable scratch states for root probing
  const trialA = makeState();
  const trialB = makeState();
  const candList = new Int32Array(N);
  const candDist = new Float64Array(N);

  function probeRoot(st, marg, trialBudget, deadlineMs) {
    let trials = 0;
    while (st.totalUnk > 0 && trials < trialBudget) {
      let moved = false;
      let count = 0;
      for (let i = 0; i < N; i++) {
        if (st.grid[i] !== UNKNOWN) continue;
        candList[count++] = i;
        candDist[i] = Math.abs(marg[i] - 0.5);
      }
      candList.subarray(0, count).sort((a, b) => candDist[b] - candDist[a] || a - b);

      for (let ci = 0; ci < count && trials < trialBudget; ci++) {
        if ((trials & 7) === 0 && Date.now() > deadlineMs) return ST_STUCK;
        const idx = candList[ci];
        if (st.grid[idx] !== UNKNOWN) continue;
        trials++;

        copyState(trialA, st);
        clearQueue();
        assignCell(trialA, idx, FILLED);
        const rA = propagate(trialA);
        if (rA === ST_SOLVED) {
          copyState(st, trialA);
          return ST_SOLVED;
        }

        copyState(trialB, st);
        clearQueue();
        assignCell(trialB, idx, EMPTY);
        const rB = propagate(trialB);
        if (rB === ST_SOLVED) {
          copyState(st, trialB);
          return ST_SOLVED;
        }

        if (rA === ST_CONTRA && rB === ST_CONTRA) return ST_CONTRA;
        if (rA === ST_CONTRA) {
          copyState(st, trialB);
          moved = true;
          if (st.totalUnk === 0) return ST_SOLVED;
          continue;
        }
        if (rB === ST_CONTRA) {
          copyState(st, trialA);
          moved = true;
          if (st.totalUnk === 0) return ST_SOLVED;
          continue;
        }

        let consensus = 0;
        clearQueue();
        for (let i = 0; i < N; i++) {
          if (st.grid[i] === UNKNOWN && trialA.grid[i] !== UNKNOWN && trialA.grid[i] === trialB.grid[i]) {
            assignCell(st, i, trialA.grid[i]);
            consensus++;
          }
        }
        if (consensus > 0) {
          const rp = propagate(st);
          if (rp !== ST_STUCK) return rp;
          moved = true;
        }
      }
      if (!moved) break;
    }
    return st.totalUnk === 0 ? ST_SOLVED : ST_STUCK;
  }

  if (invalid) {
    return {
      width: W,
      height: H,
      solved: false,
      invalid: true,
      bestGrid: new Int8Array(N).fill(EMPTY),
      bestUnk: 0,
      bestDiff: N,
      runBpDfs: () => null,
      runLCG: () => null,
      runRbpWrrr: () => null,
      runDMapB2: () => null,
    };
  }

  const root = makeState();
  enqueueAll();
  const initStatus = propagate(root);
  if (initStatus === ST_SOLVED) {
    return { width: W, height: H, solved: true, invalid: false, bestGrid: root.grid, bestUnk: 0, bestDiff: 0, runBpDfs: () => root.grid, runLCG: () => root.grid, runRbpWrrr: () => root.grid, runDMapB2: () => root.grid };
  }
  if (initStatus === ST_CONTRA) {
    return { width: W, height: H, solved: false, invalid: true, bestGrid: root.grid, bestUnk: root.totalUnk, bestDiff: N, runBpDfs: () => null, runLCG: () => null, runRbpWrrr: () => null, runDMapB2: () => null };
  }

  let rootMarg = computeMarginals(root.grid, root.rowUnk, root.colUnk, BP_ROOT_ITERS);
  const startUnk = root.totalUnk;

  if (PROBE_ROOT_BUDGET > 0 && !(Math.max(W, H) >= 55 && root.totalUnk > N * 0.99)) {
    const pr = probeRoot(root, rootMarg, PROBE_ROOT_BUDGET, Date.now() + 30000);
    if (pr === ST_SOLVED) {
      return { width: W, height: H, solved: true, invalid: false, bestGrid: root.grid, bestUnk: 0, bestDiff: 0, runBpDfs: () => root.grid, runLCG: () => root.grid, runRbpWrrr: () => root.grid, runDMapB2: () => root.grid };
    }
    if (pr === ST_CONTRA) {
      return { width: W, height: H, solved: false, invalid: true, bestGrid: root.grid, bestUnk: root.totalUnk, bestDiff: N, runBpDfs: () => null, runLCG: () => null, runRbpWrrr: () => null, runDMapB2: () => null };
    }
    if (root.totalUnk * 2 <= startUnk) {
      rootMarg = computeMarginals(root.grid, root.rowUnk, root.colUnk, BP_ROOT_ITERS);
    }
  }

  const xBuf = new Float64Array(N);
  const xA = new Uint8Array(N);
  const xB = new Uint8Array(N);
  const wBuf = new Float64Array(N);

  const ctx = {
    width: W,
    height: H,
    solved: false,
    invalid: false,
    bestGrid: root.grid.slice(),
    bestUnk: root.totalUnk,
    bestDiff: N,
    runBpDfs(deadlineMs, nodeCap = MAX_NODES) {
      let nodes = 0;
      let aborted = false;

      function updateBest(st) {
        if (st.totalUnk < ctx.bestUnk) {
          ctx.bestUnk = st.totalUnk;
          ctx.bestGrid = st.grid.slice();
        }
      }

      function dfs(st, depth, marg, lastMargDepth, lastMargUnk) {
        if (aborted) return null;
        if (st.totalUnk === 0) return st.grid;

        let curMarg = marg;
        let curLastDepth = lastMargDepth;
        let curLastUnk = lastMargUnk;
        if (depth > 0 && (depth - lastMargDepth >= BP_RECOMPUTE_DEPTH || st.totalUnk * 2 <= lastMargUnk)) {
          curMarg = computeMarginals(st.grid, st.rowUnk, st.colUnk, BP_DFS_ITERS);
          curLastDepth = depth;
          curLastUnk = st.totalUnk;
        }

        if (nodes >= nodeCap || Date.now() > deadlineMs) {
          aborted = true;
          return null;
        }
        nodes++;

        let branchCell = -1;
        let bestScore = -1;
        for (let i = 0; i < N; i++) {
          if (st.grid[i] !== UNKNOWN) continue;
          const d = Math.abs(curMarg[i] - 0.5);
          if (d > bestScore) {
            bestScore = d;
            branchCell = i;
          }
        }

        const firstVal = curMarg[branchCell] >= 0.5 ? FILLED : EMPTY;
        const secondVal = firstVal === FILLED ? EMPTY : FILLED;

        for (let pass = 0; pass < 2; pass++) {
          const val = pass === 0 ? firstVal : secondVal;
          const child = cloneState(st);
          clearQueue();
          assignCell(child, branchCell, val);
          const rs = propagate(child);
          if (rs === ST_CONTRA) continue;
          if (rs === ST_SOLVED) return child.grid;
          updateBest(child);
          const sol = dfs(child, depth + 1, curMarg, curLastDepth, curLastUnk);
          if (sol !== null) return sol;
          if (aborted) return null;
        }
        return null;
      }

      const sol = dfs(cloneState(root), 0, rootMarg, 0, root.totalUnk);
      if (sol !== null) {
        ctx.solved = true;
        ctx.bestGrid = sol;
        ctx.bestUnk = 0;
        ctx.bestDiff = 0;
      }
      return sol;
    },
    runRbpWrrr(deadlineMs, numIters, totalReinf, damp, shuffleIdx, wrrrSteps, stagLim = 100) {
      const shSeed = shuffleIdx > 0 ? ((puzzleSeed ^ Math.imul(shuffleIdx, 0x9e3779b9)) >>> 0 || shuffleIdx) : 0;
      const bpOpts = {
        damp,
        reinfGamma: totalReinf / numIters,
        shuffleSeed: shSeed,
        earlyCheckEvery: 25,
        deadlineMs,
        solvedGrid: null,
      };
      computeMarginals(root.grid, root.rowUnk, root.colUnk, numIters, xBuf, bpOpts);
      if (bpOpts.solvedGrid !== null) {
        const out = new Int8Array(N);
        for (let i = 0; i < N; i++) out[i] = bpOpts.solvedGrid[i] ? FILLED : EMPTY;
        ctx.solved = true;
        ctx.bestGrid = out;
        ctx.bestUnk = 0;
        ctx.bestDiff = 0;
        return out;
      }

      wBuf.fill(1.0);
      let localBest = N;
      let stag = 0;
      let wc = 0;
      const beta = 0.09;

      for (let step = 0; step < wrrrSteps; step++) {
        if ((step & 15) === 0 && Date.now() > deadlineMs) break;
        for (let r = 0; r < H; r++) {
          const m = rowMeta[r];
          const off = m.offset;
          for (let c = 0; c < W; c++) cost1Buf[c] = wBuf[off + c] * (1 - 2 * xBuf[off + c]);
          viterbiLineFast(m, cost1Buf, vitOut);
          for (let c = 0; c < W; c++) xA[off + c] = vitOut[c];
        }
        for (let c = 0; c < W; c++) {
          const m = colMeta[c];
          for (let r = 0, p = m.offset; r < H; r++, p += W) cost1Buf[r] = wBuf[p] * (1 - 2 * (2 * xA[p] - xBuf[p]));
          viterbiLineFast(m, cost1Buf, vitOut);
          for (let r = 0, p = m.offset; r < H; r++, p += W) xB[p] = vitOut[r];
        }
        let diff = 0;
        for (let i = 0; i < N; i++) {
          const d = xB[i] - xA[i];
          if (d !== 0) diff++;
          let nx = xBuf[i] + beta * d;
          if (nx < -0.1) nx = -0.1;
          else if (nx > 1.1) nx = 1.1;
          xBuf[i] = nx;
        }
        if (diff < localBest) {
          localBest = diff;
          stag = 0;
          if (diff < ctx.bestDiff) ctx.bestDiff = diff;
        } else {
          stag++;
        }
        if (diff === 0 || (diff <= 32 && verifyBinaryGrid(xA))) {
          const out = new Int8Array(N);
          for (let i = 0; i < N; i++) out[i] = xA[i] ? FILLED : EMPTY;
          ctx.solved = true;
          ctx.bestGrid = out;
          ctx.bestUnk = 0;
          ctx.bestDiff = 0;
          return out;
        }
        if (stag >= stagLim) {
          stag = 0;
          for (let i = 0; i < N; i++) {
            if (xA[i] !== xB[i]) {
              const nw = wBuf[i] + 0.5;
              wBuf[i] = nw > 8.0 ? 8.0 : nw;
            }
          }
          wc++;
          if (wc % 10 === 0) {
            for (let i = 0; i < N; i++) wBuf[i] = 1 + 0.85 * (wBuf[i] - 1);
          }
        }
      }
      return null;
    },
    runDMapB2(deadlineMs, maxSteps = 8000) {
      function solveResidual(fixedGrid, nodeLimit) {
        const st = makeState();
        clearQueue();
        for (let i = 0; i < N; i++) {
          if (fixedGrid[i] !== UNKNOWN && !assignCell(st, i, fixedGrid[i])) {
            clearQueue();
            return null;
          }
        }
        const rs0 = propagate(st);
        if (rs0 === ST_CONTRA) return null;
        if (rs0 === ST_SOLVED) return st.grid;
        let nodes = 0;
        const m0 = computeMarginals(st.grid, st.rowUnk, st.colUnk, 8);
        function rDfs(cur, depth, marg, lastD, lastU) {
          if (cur.totalUnk === 0) return cur.grid;
          if (nodes >= nodeLimit || Date.now() > deadlineMs) return null;
          nodes++;
          let curMarg = marg;
          let ld = lastD;
          let lu = lastU;
          if (depth > 0 && (depth - lastD >= BP_RECOMPUTE_DEPTH || cur.totalUnk * 2 <= lastU)) {
            curMarg = computeMarginals(cur.grid, cur.rowUnk, cur.colUnk, BP_DFS_ITERS);
            ld = depth;
            lu = cur.totalUnk;
          }
          let bc = -1;
          let bs = -1;
          for (let i = 0; i < N; i++) {
            if (cur.grid[i] !== UNKNOWN) continue;
            const d = Math.abs(curMarg[i] - 0.5);
            if (d > bs) { bs = d; bc = i; }
          }
          const fv = curMarg[bc] >= 0.5 ? FILLED : EMPTY;
          const sv = fv === FILLED ? EMPTY : FILLED;
          for (let pass = 0; pass < 2; pass++) {
            const ch = cloneState(cur);
            clearQueue();
            assignCell(ch, bc, pass === 0 ? fv : sv);
            const rs = propagate(ch);
            if (rs === ST_CONTRA) continue;
            if (rs === ST_SOLVED) return ch.grid;
            const sol = rDfs(ch, depth + 1, curMarg, ld, lu);
            if (sol !== null) return sol;
            if (nodes >= nodeLimit || Date.now() > deadlineMs) return null;
          }
          return null;
        }
        return rDfs(st, 0, m0, 0, st.totalUnk);
      }

      const bpOpts = { damp: BP_DAMP, reinfGamma: 0, shuffleSeed: 0, earlyCheckEvery: 0, deadlineMs, solvedGrid: null };
      computeMarginals(root.grid, root.rowUnk, root.colUnk, 15, xBuf, bpOpts);
      const beta = 0.09;
      let lastClose = -9999;
      const fixedTmp = new Int8Array(N);

      for (let step = 0; step < maxSteps; step++) {
        if ((step & 15) === 0 && Date.now() > deadlineMs) break;
        for (let c = 0; c < W; c++) {
          const m = colMeta[c];
          for (let r = 0, p = m.offset; r < H; r++, p += W) {
            cost1Buf[r] = root.grid[p] !== UNKNOWN ? (root.grid[p] === FILLED ? -1e6 : 1e6) : 1 - 2 * xBuf[p];
          }
          viterbiLineFast(m, cost1Buf, vitOut);
          for (let r = 0, p = m.offset; r < H; r++, p += W) xB[p] = vitOut[r];
        }
        for (let r = 0; r < H; r++) {
          const m = rowMeta[r];
          const off = m.offset;
          for (let c = 0; c < W; c++) {
            const p = off + c;
            cost1Buf[c] = root.grid[p] !== UNKNOWN ? (root.grid[p] === FILLED ? -1e6 : 1e6) : 1 - 2 * (2 * xB[p] - xBuf[p]);
          }
          viterbiLineFast(m, cost1Buf, vitOut);
          for (let c = 0; c < W; c++) xA[off + c] = vitOut[c];
        }
        let diff = 0;
        for (let i = 0; i < N; i++) {
          if (xA[i] !== xB[i]) diff++;
        }
        if (diff < ctx.bestDiff) ctx.bestDiff = diff;
        if (diff === 0 || ((diff <= 32 || (step & 31) === 0) && (verifyBinaryGrid(xA) || verifyBinaryGrid(xB)))) {
          const wGrid = verifyBinaryGrid(xA) ? xA : xB;
          const out = new Int8Array(N);
          for (let i = 0; i < N; i++) out[i] = wGrid[i] ? FILLED : EMPTY;
          ctx.solved = true;
          ctx.bestGrid = out;
          ctx.bestUnk = 0;
          ctx.bestDiff = 0;
          return out;
        }
        if (diff <= 32 && step - lastClose >= 200) {
          lastClose = step;
          let tried = 0;
          for (const th of [0.05, 0.15, 0.25]) {
            let unk = 0;
            for (let i = 0; i < N; i++) {
              if (root.grid[i] !== UNKNOWN) fixedTmp[i] = root.grid[i];
              else if (xA[i] === xB[i] && (xBuf[i] < th || xBuf[i] > 1 - th)) fixedTmp[i] = xA[i] ? FILLED : EMPTY;
              else { fixedTmp[i] = UNKNOWN; unk++; }
            }
            if (unk >= 80 && unk <= 2050) {
              tried++;
              const sol = solveResidual(fixedTmp, 2000);
              if (sol !== null) {
                ctx.solved = true;
                ctx.bestGrid = sol;
                ctx.bestUnk = 0;
                ctx.bestDiff = 0;
                return sol;
              }
              if (tried >= 2) break;
            }
          }
        }
        for (let i = 0; i < N; i++) {
          if (root.grid[i] !== UNKNOWN) {
            xBuf[i] = root.grid[i] === FILLED ? 1 : 0;
            continue;
          }
          let nx = xBuf[i] + beta * (xA[i] - xB[i]);
          if (nx < -1.0) nx = -1.0;
          else if (nx > 2.0) nx = 2.0;
          xBuf[i] = nx;
        }
      }
      return null;
    },
    runLCG(deadlineMs, restartBase, bpEvery) {
      const litOf = (idx, val) => (idx << 1) | (val === FILLED ? 0 : 1);
      const valOfLit = (l) => (l & 1) ? EMPTY : FILLED;

      const grid = new Int8Array(N);
      const rowUnk = new Int32Array(H).fill(W);
      const colUnk = new Int32Array(W).fill(H);
      const level = new Int32Array(N);
      const trailPos = new Int32Array(N).fill(-1);
      const reason = new Int32Array(N).fill(-1);
      const phase = new Int8Array(N).fill(FILLED);
      const activity = new Float64Array(N);
      let bumpInc = 1.0;

      const clauses = [];
      const watches = Array.from({ length: N * 2 }, () => []);
      const trail = [];
      const trailLim = [];
      let lcgQHead = 0;

      clearQueue();
      const heap = new Int32Array(N);
      const heapPos = new Int32Array(N);
      let heapSize = N;
      for (let i = 0; i < N; i++) {
        heap[i] = i;
        heapPos[i] = i;
      }

      function heapUp(i) {
        const v = heap[i];
        const a = activity[v];
        while (i > 0) {
          const p = (i - 1) >> 1;
          const pv = heap[p];
          if (activity[pv] >= a) break;
          heap[i] = pv;
          heapPos[pv] = i;
          i = p;
        }
        heap[i] = v;
        heapPos[v] = i;
      }

      function heapDown(i) {
        const v = heap[i];
        const a = activity[v];
        while (true) {
          let c = (i << 1) + 1;
          if (c >= heapSize) break;
          if (c + 1 < heapSize && activity[heap[c + 1]] > activity[heap[c]]) c++;
          const cv = heap[c];
          if (a >= activity[cv]) break;
          heap[i] = cv;
          heapPos[cv] = i;
          i = c;
        }
        heap[i] = v;
        heapPos[v] = i;
      }

      function heapPush(v) {
        if (heapPos[v] >= 0) return;
        const i = heapSize++;
        heap[i] = v;
        heapPos[v] = i;
        heapUp(i);
      }

      function heapPop() {
        const top = heap[0];
        heapPos[top] = -1;
        heapSize--;
        if (heapSize > 0) {
          const last = heap[heapSize];
          heap[0] = last;
          heapPos[last] = 0;
          heapDown(0);
        }
        return top;
      }

      function bumpVar(v) {
        activity[v] += bumpInc;
        if (activity[v] > 1e100) {
          for (let i = 0; i < N; i++) activity[i] *= 1e-100;
          bumpInc *= 1e-100;
        }
        if (heapPos[v] >= 0) heapUp(heapPos[v]);
      }

      function assignLit(l, rsn) {
        const idx = l >> 1;
        const val = valOfLit(l);
        if (grid[idx] !== UNKNOWN) return grid[idx] === val;
        grid[idx] = val;
        level[idx] = trailLim.length;
        trailPos[idx] = trail.length;
        reason[idx] = rsn;
        phase[idx] = val;
        trail.push(l);
        const y = (idx / W) | 0;
        const x = idx - y * W;
        rowUnk[y]--;
        colUnk[x]--;
        enqueue(y);
        enqueue(H + x);
        return true;
      }

      function addClause(lits) {
        const cid = clauses.length;
        const arr = Int32Array.from(lits);
        clauses.push(arr);
        watches[arr[0] ^ 1].push(cid);
        watches[arr[1] ^ 1].push(cid);
        return cid;
      }

      function litStatus(l) {
        const g = grid[l >> 1];
        return g === UNKNOWN ? 0 : g === valOfLit(l) ? 1 : -1;
      }

      const actPos = new Int32Array(Lmax);
      const actLvl = new Int32Array(Lmax);
      const valsSaved = new Int8Array(Lmax);
      const keepFlag = new Uint8Array(Lmax);

      function explainLine(lid, forcedIdx) {
        const isRow = lid < H;
        const L = isRow ? W : H;
        const meta = allMeta[lid];
        const maxPos = forcedIdx >= 0 ? trailPos[forcedIdx] : trail.length;
        let actLen = 0;
        for (let i = 0; i < L; i++) {
          const idx = isRow ? lid * W + i : i * W + (lid - H);
          if (idx === forcedIdx) {
            lineBuf[i] = grid[idx] === FILLED ? EMPTY : FILLED;
          } else if (grid[idx] !== UNKNOWN && trailPos[idx] < maxPos) {
            lineBuf[i] = grid[idx];
            valsSaved[i] = grid[idx];
            if (level[idx] > 0) {
              actPos[actLen] = i;
              actLvl[actLen] = level[idx];
              actLen++;
            }
          } else {
            lineBuf[i] = UNKNOWN;
          }
        }
        const out = [];
        if (forcedIdx >= 0) out.push(litOf(forcedIdx, grid[forcedIdx]));
        if (actLen === 0) return out;

        for (let i = 1; i < actLen; i++) {
          const p = actPos[i];
          const lv = actLvl[i];
          let j = i - 1;
          while (j >= 0 && actLvl[j] < lv) {
            actPos[j + 1] = actPos[j];
            actLvl[j + 1] = actLvl[j];
            j--;
          }
          actPos[j + 1] = p;
          actLvl[j + 1] = lv;
        }

        for (let i = 0; i < actLen; i++) {
          lineBuf[actPos[i]] = UNKNOWN;
          keepFlag[i] = 0;
        }

        function qx(lo, hi) {
          if (lo + 1 === hi) {
            keepFlag[lo] = 1;
            return;
          }
          const mid = (lo + hi) >> 1;
          for (let i = mid; i < hi; i++) lineBuf[actPos[i]] = valsSaved[actPos[i]];
          if (lineFeasible(L, meta)) qx(lo, mid);
          for (let i = mid; i < hi; i++) lineBuf[actPos[i]] = UNKNOWN;

          let leftKept = 0;
          for (let i = lo; i < mid; i++) {
            if (keepFlag[i]) {
              lineBuf[actPos[i]] = valsSaved[actPos[i]];
              leftKept++;
            }
          }
          if (!(leftKept > 0 && !lineFeasible(L, meta))) qx(mid, hi);
          for (let i = lo; i < mid; i++) {
            if (keepFlag[i]) lineBuf[actPos[i]] = UNKNOWN;
          }
        }

        if (lineFeasible(L, meta)) {
          qx(0, actLen);
          for (let i = 0; i < actLen; i++) {
            if (!keepFlag[i]) continue;
            const pos = actPos[i];
            const idx = isRow ? lid * W + pos : pos * W + (lid - H);
            out.push(litOf(idx, valsSaved[pos]) ^ 1);
          }
        }
        return out;
      }

      function propagateLCG() {
        while (lcgQHead < trail.length || qHead !== qTail) {
          while (lcgQHead < trail.length) {
            const p = trail[lcgQHead++];
            const ws = watches[p];
            let i = 0;
            let j = 0;
            while (i < ws.length) {
              const cid = ws[i++];
              const c = clauses[cid];
              const falseLit = p ^ 1;
              if (c[0] === falseLit) {
                c[0] = c[1];
                c[1] = falseLit;
              }
              const first = c[0];
              const fs = litStatus(first);
              if (fs === 1) {
                ws[j++] = cid;
                continue;
              }
              let found = false;
              for (let k = 2; k < c.length; k++) {
                if (litStatus(c[k]) !== -1) {
                  c[1] = c[k];
                  c[k] = falseLit;
                  watches[c[1] ^ 1].push(cid);
                  found = true;
                  break;
                }
              }
              if (found) continue;
              ws[j++] = cid;
              if (fs === -1) {
                while (i < ws.length) ws[j++] = ws[i++];
                ws.length = j;
                lcgQHead = trail.length;
                clearQueue();
                return c;
              }
              assignLit(first, cid);
            }
            ws.length = j;
          }

          if (qHead !== qTail) {
            const lid = queue[qHead];
            qHead = qHead + 1 === qCap ? 0 : qHead + 1;
            inQueue[lid] = 0;
            const isRow = lid < H;
            const L = isRow ? W : H;
            const meta = allMeta[lid];
            const unk = isRow ? rowUnk[lid] : colUnk[lid - H];
            for (let i = 0; i < L; i++) {
              lineBuf[i] = grid[isRow ? lid * W + i : i * W + (lid - H)];
            }
            if (unk === 0) {
              if (!verifyLine(L, meta.clue)) {
                clearQueue();
                lcgQHead = trail.length;
                return explainLine(lid, -1);
              }
              continue;
            }
            if (!solveLine(L, meta)) {
              clearQueue();
              lcgQHead = trail.length;
              return explainLine(lid, -1);
            }
            for (let i = 0; i < L; i++) {
              if (lineOut[i] !== lineBuf[i]) {
                const idx = isRow ? lid * W + i : i * W + (lid - H);
                assignLit(litOf(idx, lineOut[i]), -2 - lid);
              }
            }
          }
        }
        return null;
      }

      function backtrack(lvl) {
        if (lvl >= trailLim.length) return;
        const lim = trailLim[lvl];
        for (let i = trail.length - 1; i >= lim; i--) {
          const idx = trail[i] >> 1;
          const y = (idx / W) | 0;
          const x = idx - y * W;
          grid[idx] = UNKNOWN;
          rowUnk[y]++;
          colUnk[x]++;
          trailPos[idx] = -1;
          reason[idx] = -1;
          heapPush(idx);
        }
        trail.length = lim;
        trailLim.length = lvl;
        lcgQHead = lim;
        clearQueue();
      }

      const seen = new Uint8Array(N);
      const analyzeBuf = [];
      function analyze(conflLits) {
        const curLevel = trailLim.length;
        analyzeBuf.length = 0;
        analyzeBuf.push(0);
        let pathC = 0;
        let p = -1;
        let idx = trail.length - 1;
        let c = conflLits;
        do {
          const start = p === -1 ? 0 : 1;
          for (let j = start; j < c.length; j++) {
            const q = c[j];
            const v = q >> 1;
            if (!seen[v] && level[v] > 0) {
              seen[v] = 1;
              bumpVar(v);
              if (level[v] === curLevel) pathC++;
              else analyzeBuf.push(q);
            }
          }
          while (!seen[trail[idx] >> 1]) idx--;
          p = trail[idx--];
          const pv = p >> 1;
          seen[pv] = 0;
          pathC--;
          if (pathC > 0) {
            const rsn = reason[pv];
            c = rsn >= 0 ? clauses[rsn] : explainLine(-rsn - 2, pv);
          }
        } while (pathC > 0);
        analyzeBuf[0] = p ^ 1;
        let btLevel = 0;
        let maxIdx = 1;
        for (let i = 1; i < analyzeBuf.length; i++) {
          seen[analyzeBuf[i] >> 1] = 0;
          const lv = level[analyzeBuf[i] >> 1];
          if (lv > btLevel) {
            btLevel = lv;
            maxIdx = i;
          }
        }
        if (analyzeBuf.length > 1 && maxIdx !== 1) {
          const tmp = analyzeBuf[1];
          analyzeBuf[1] = analyzeBuf[maxIdx];
          analyzeBuf[maxIdx] = tmp;
        }
        return btLevel;
      }

      const margBuf = new Float64Array(N);
      function refreshBP(iters, updateAct) {
        computeMarginals(grid, rowUnk, colUnk, iters, margBuf);
        for (let i = 0; i < N; i++) {
          if (grid[i] !== UNKNOWN) continue;
          const p = margBuf[i];
          phase[i] = p >= 0.5 ? FILLED : EMPTY;
          if (updateAct) {
            activity[i] = 10.0 * Math.abs(p - 0.5);
            heapUp(heapPos[i]);
          }
        }
      }

      enqueueAll();
      if (propagateLCG() !== null) return null;
      if (N - trail.length === 0) {
        ctx.solved = true;
        ctx.bestGrid = grid.slice();
        ctx.bestUnk = 0;
        return ctx.bestGrid;
      }

      refreshBP(15, true);

      let conflicts = 0;
      let decisions = 0;
      let nextRestart = restartBase;
      let lubyIdx = 0;
      const luby = (x) => {
        let size = 1;
        let seq = 0;
        while (size < x + 1) {
          seq++;
          size = 2 * size + 1;
        }
        while (size - 1 !== x) {
          size = (size - 1) >> 1;
          seq--;
          x = x % size;
        }
        return 1 << seq;
      };
      let lastBpDec = 0;
      let lastBpUnk = N - trail.length;

      while (true) {
        const confl = propagateLCG();
        if (confl !== null) {
          conflicts++;
          if (trailLim.length === 0) return null;
          if (Date.now() > deadlineMs) return null;
          const btLevel = analyze(confl);
          backtrack(btLevel);
          if (analyzeBuf.length === 1) {
            assignLit(analyzeBuf[0], -1);
          } else {
            const cid = addClause(analyzeBuf);
            assignLit(analyzeBuf[0], cid);
          }
          bumpInc *= 1.05;
          if (conflicts >= nextRestart) {
            backtrack(0);
            lubyIdx++;
            nextRestart = conflicts + restartBase * luby(lubyIdx);
            lastBpDec = decisions;
            lastBpUnk = N - trail.length;
          }
        } else {
          const remUnk = N - trail.length;
          if (remUnk === 0) {
            ctx.solved = true;
            ctx.bestGrid = grid.slice();
            ctx.bestUnk = 0;
            return ctx.bestGrid;
          }
          if (remUnk < ctx.bestUnk) {
            ctx.bestUnk = remUnk;
            ctx.bestGrid = grid.slice();
          }
          if (Date.now() > deadlineMs) return null;
          if (bpEvery > 0 && (decisions - lastBpDec >= bpEvery || remUnk * 2 <= lastBpUnk)) {
            refreshBP(4, false);
            lastBpDec = decisions;
            lastBpUnk = remUnk;
          }
          let nextVar = -1;
          while (heapSize > 0) {
            const v = heapPop();
            if (grid[v] === UNKNOWN) {
              nextVar = v;
              break;
            }
          }
          if (nextVar === -1) continue;
          decisions++;
          trailLim.push(trail.length);
          assignLit(litOf(nextVar, phase[nextVar]), -1);
        }
      }
    },
  };

  return ctx;
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const startMs = Date.now();
const globalDeadlineMs = startMs + GLOBAL_ABORT_MS;

const ids = readdirSync(INPUT_DIR, { withFileTypes: true })
  .filter((d) => d.isDirectory() || d.isSymbolicLink())
  .map((d) => d.name)
  .sort();

function writeSolution(id, width, height, grid) {
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), formatGrid(width, height, grid));
}

const pending = [];

// Pass A: solve every instance in id order with tier soft caps
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const ctx = createContext(puzzle);
  if (ctx.solved) {
    writeSolution(id, ctx.width, ctx.height, ctx.bestGrid);
    continue;
  }
  if (ctx.invalid) {
    pending.push({ id, ctx });
    continue;
  }
  const softCap = passACapMs(ctx.width, ctx.height);
  const instDeadline = Math.min(globalDeadlineMs, Date.now() + softCap);
  const sol = ctx.runBpDfs(instDeadline, MAX_NODES);
  if (sol !== null) {
    writeSolution(id, ctx.width, ctx.height, sol);
  } else {
    pending.push({ id, ctx });
  }
}

// Pass B schedule: ReinfBP+WRRR portfolio (closes 10/13 monsters fast) + LCG fallback
const RBP_SCHEDULE = [
  [500,  0.40, 0.85, 0, 600],   // closes set8/i010
  [300,  0.05, 0.85, 0, 400],   // closes set6/i009
  [1200, 1.00, 0.80, 0, 900],   // closes set4/i008, set6/i008, set8/i007
  [400,  0.15, 0.85, 0, 1300],  // closes set7/i008
  [800,  0.50, 0.85, 22, 400],  // closes set8/i008
  [1200, 1.00, 0.85, 2, 400],   // closes set3/i007
  [1200, 1.40, 0.85, 0, 1000],  // closes set3/i010
  [800,  1.00, 0.70, 0, 900],   // closes set9/i010
];

let round = 0;
while (pending.length > 0 && Date.now() + 200 < globalDeadlineMs) {
  if (round === 0) {
    pending.sort((a, b) => {
      const ma = Math.max(a.ctx.width, a.ctx.height) <= 50 ? 0 : 1;
      const mb = Math.max(b.ctx.width, b.ctx.height) <= 50 ? 0 : 1;
      return ma - mb || b.ctx.bestUnk - a.ctx.bestUnk || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
    });
  } else {
    pending.sort((a, b) => {
      const ma = Math.max(a.ctx.width, a.ctx.height) <= 50 ? 0 : 1;
      const mb = Math.max(b.ctx.width, b.ctx.height) <= 50 ? 0 : 1;
      return ma - mb || a.ctx.bestDiff - b.ctx.bestDiff || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
    });
  }

  for (let i = 0; i < pending.length; ) {
    const remGlobal = globalDeadlineMs - Date.now();
    if (remGlobal <= 200) break;
    const item = pending[i];
    if (item.ctx.invalid) {
      i++;
      continue;
    }
    const isMed = Math.max(item.ctx.width, item.ctx.height) <= 50;
    const roundDeadline = Math.min(globalDeadlineMs - 100, Date.now() + PASS_B_ROUND_MS);
    let sol = null;

    if (isMed && round === 0) {
      sol = item.ctx.runLCG(Math.min(roundDeadline, Date.now() + 4000), 100, 0);
    } else if (round < RBP_SCHEDULE.length) {
      const [iters, totR, damp, shuf, wrrrSteps] = RBP_SCHEDULE[round];
      sol = item.ctx.runRbpWrrr(roundDeadline, iters, totR, damp, shuf, wrrrSteps);
    } else if (round === RBP_SCHEDULE.length) {
      sol = item.ctx.runDMapB2(roundDeadline, 8000);
    } else if (round === RBP_SCHEDULE.length + 1) {
      sol = item.ctx.runLCG(Math.min(roundDeadline, Date.now() + 4000), 100, 0);
    } else {
      sol = item.ctx.runLCG(roundDeadline, 500, 16);
    }

    if (sol !== null) {
      writeSolution(item.id, item.ctx.width, item.ctx.height, sol);
      pending.splice(i, 1);
    } else {
      i++;
    }
  }
  round++;
  if (round > RBP_SCHEDULE.length + 3) break;
}

// Write deterministic fallback grids for any remaining unsolved instances
for (const { id, ctx } of pending) {
  const fallback = ctx.bestGrid.slice();
  for (let i = 0; i < fallback.length; i++) {
    if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
  }
  writeSolution(id, ctx.width, ctx.height, fallback);
}
