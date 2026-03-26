const fs   = require("fs");
const path = require("path");

// ─── Config ────────────────────────────────────────────────────────────────
const MAX_WORDS   = 5000;                     // cap for speed; set 0 for full run
const VOCAB_SIZES = [500, 1000, 2000, 4000];  // reduced set for fast execution
const ROOT        = path.resolve(__dirname, "..");
const DATA_DIR    = path.join(ROOT, "data");
const OUT_BASE    = path.join(ROOT, "outputs", "bpe");

const CORPORA = [
  {
    lang    : "hindi",
    file    : path.join(DATA_DIR, "dictionary_hin.txt"),
    filter  : isDevanagariWord,
  },
  {
    lang    : "english",
    file    : path.join(DATA_DIR, "dictionary_eng.txt"),
    filter  : isEnglishWord,
  },
];
// ───────────────────────────────────────────────────────────────────────────

// ── Helpers ────────────────────────────────────────────────────────────────
function readLines(filePath) {
  const raw = fs.readFileSync(filePath, "utf8");
  return raw.split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
}

function isDevanagariWord(w) { return /^[\u0900-\u097F]+$/.test(w); }
function isEnglishWord(w)    { return /^[a-zA-Z]+$/.test(w); }

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

function nowMs() {
  const [s, ns] = process.hrtime();
  return s * 1000 + ns / 1e6;
}

function avg(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function estimateMemory(obj) {
  const seen = new Set();
  function sizeOf(o) {
    if (o === null || o === undefined) return 0;
    if (typeof o === "string")  return o.length * 2;
    if (typeof o === "number")  return 8;
    if (typeof o !== "object")  return 0;
    if (seen.has(o)) return 0;
    seen.add(o);
    let bytes = 0;
    if (Array.isArray(o)) {
      for (const v of o) bytes += sizeOf(v);
    } else if (o instanceof Map) {
      for (const [k, v] of o) bytes += sizeOf(k) + sizeOf(v);
    } else if (o instanceof Set) {
      for (const v of o) bytes += sizeOf(v);
    } else {
      for (const k of Object.keys(o)) bytes += sizeOf(k) + sizeOf(o[k]);
    }
    return bytes;
  }
  return sizeOf(obj);
}

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ── BPE core ───────────────────────────────────────────────────────────────
function wordToSymbols(word) {
  return [...Array.from(word), "</w>"];
}

function buildWordCounts(words) {
  const counts = new Map();
  for (const w of words) counts.set(w, (counts.get(w) || 0) + 1);
  return counts;
}

function getPairCounts(wordSymbols, wordCounts) {
  const pairCounts = new Map();
  for (const [word, count] of wordCounts) {
    const syms = wordSymbols.get(word);
    for (let i = 0; i < syms.length - 1; i++) {
      const pair = syms[i] + " " + syms[i + 1];
      pairCounts.set(pair, (pairCounts.get(pair) || 0) + count);
    }
  }
  return pairCounts;
}

function mergePair(wordSymbols, pairStr) {
  const [a, b] = pairStr.split(" ");
  const merged = a + b;
  for (const [word, syms] of wordSymbols) {
    const out = [];
    let i = 0;
    while (i < syms.length) {
      if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) {
        out.push(merged); i += 2;
      } else {
        out.push(syms[i]); i++;
      }
    }
    wordSymbols.set(word, out);
  }
}

/**
 * Train BPE up to maxVocabSize tokens.
 * Returns { merges, baseVocab } so we can slice merges for smaller sizes.
 */
function trainBPE(words, maxVocabSize) {
  const wordCounts  = buildWordCounts(words);
  const wordSymbols = new Map();
  for (const w of wordCounts.keys()) wordSymbols.set(w, wordToSymbols(w));

  const baseVocab = new Set();
  for (const syms of wordSymbols.values()) for (const s of syms) baseVocab.add(s);

  const merges = [];
  while (baseVocab.size + merges.length < maxVocabSize) {
    const pairCounts = getPairCounts(wordSymbols, wordCounts);
    let bestPair = null, bestCount = 0;
    for (const [pair, cnt] of pairCounts) {
      if (cnt > bestCount) { bestCount = cnt; bestPair = pair; }
    }
    if (!bestPair) break;
    merges.push(bestPair);
    mergePair(wordSymbols, bestPair);
  }
  return { merges, baseVocab };
}

function applyBPE(word, merges) {
  let syms = wordToSymbols(word);
  for (const pair of merges) {
    const [a, b] = pair.split(" ");
    const merged = a + b;
    const out = [];
    let i = 0;
    while (i < syms.length) {
      if (i < syms.length - 1 && syms[i] === a && syms[i + 1] === b) {
        out.push(merged); i += 2;
      } else { out.push(syms[i]); i++; }
    }
    syms = out;
  }
  return syms;
}

function countOOV(words, baseVocab) {
  let oov = 0;
  for (const w of words) {
    if (Array.from(w).some((c) => !baseVocab.has(c))) oov++;
  }
  return oov;
}

function tokenizeWords(words, merges) {
  const tokensPerWord = [];
  const tokenFreq = new Map();
  for (const w of words) {
    const toks = applyBPE(w, merges).filter((t) => t !== "</w>");
    tokensPerWord.push(toks.length);
    for (const t of toks) tokenFreq.set(t, (tokenFreq.get(t) || 0) + 1);
  }
  return { tokensPerWord, tokenFreq };
}

// ── SVG plot generator ─────────────────────────────────────────────────────
function svgLineChart(xs, ys, title, yLabel, outPath) {
  const W = 640, H = 360, P = 60;
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const sx = (x) => maxX === minX ? P : P + ((x - minX) / (maxX - minX)) * (W - 2 * P);
  const sy = (y) => maxY === minY ? H - P : H - P - ((y - minY) / (maxY - minY)) * (H - 2 * P);

  const pathD = xs.map((x, i) => (i === 0 ? "M" : "L") + ` ${sx(x)} ${sy(ys[i])}`).join(" ");
  const dots  = xs.map((x, i) => `<circle cx="${sx(x)}" cy="${sy(ys[i])}" r="5" fill="#4f8ef7"/>`).join("\n  ");

  // X-axis tick labels
  const ticks = xs.map((x, i) => {
    const cx = sx(x);
    const label = x >= 1000 ? (x / 1000) + "K" : String(x);
    return `<text x="${cx}" y="${H - P + 18}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#555">${label}</text>
  <line x1="${cx}" y1="${H - P}" x2="${cx}" y2="${H - P + 5}" stroke="#999"/>`;
  }).join("\n  ");

  // Y-axis ticks (4 steps)
  const ySteps = 4;
  const yTicks = Array.from({ length: ySteps + 1 }, (_, k) => {
    const val = minY + ((maxY - minY) * k) / ySteps;
    const cy  = sy(val);
    const label = val > 1000 ? Math.round(val / 1000) + "K" : val.toFixed(3).replace(/\.?0+$/, "");
    return `<text x="${P - 8}" y="${cy + 4}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#555">${label}</text>
  <line x1="${P - 4}" y1="${cy}" x2="${P}" y2="${cy}" stroke="#999"/>
  <line x1="${P}" y1="${cy}" x2="${W - P}" y2="${cy}" stroke="#eee" stroke-dasharray="4 4"/>`;
  }).join("\n  ");

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <rect width="${W}" height="${H}" fill="#fff" rx="6"/>
  <!-- Title -->
  <text x="${W / 2}" y="26" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold" fill="#222">${title}</text>
  <!-- Grid + Y ticks -->
  ${yTicks}
  <!-- Axes -->
  <line x1="${P}" y1="${P}" x2="${P}" y2="${H - P}" stroke="#333" stroke-width="1.5"/>
  <line x1="${P}" y1="${H - P}" x2="${W - P}" y2="${H - P}" stroke="#333" stroke-width="1.5"/>
  <!-- X ticks -->
  ${ticks}
  <!-- Axis labels -->
  <text x="${W / 2}" y="${H - 8}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#444">Vocab Size</text>
  <text x="14" y="${H / 2}" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#444" transform="rotate(-90 14 ${H / 2})">${yLabel}</text>
  <!-- Line -->
  <path d="${pathD}" fill="none" stroke="#4f8ef7" stroke-width="2.5" stroke-linejoin="round"/>
  <!-- Dots -->
  ${dots}
</svg>`;
  fs.writeFileSync(outPath, svg, "utf8");
}

// ── Per-language runner ────────────────────────────────────────────────────
function runForCorpus({ lang, file, filter }) {
  console.log(`\n${"=".repeat(50)}`);
  console.log(`Language: ${lang.toUpperCase()}`);
  console.log(`Corpus  : ${file}`);

  if (!fs.existsSync(file)) {
    console.error(`  ✗ File not found: ${file}`);
    return null;
  }

  const outDir = path.join(OUT_BASE, lang);
  fs.mkdirSync(path.join(outDir, "plots"), { recursive: true });

  // Load + filter corpus
  let allWords = readLines(file).filter(filter);
  console.log(`  Raw words matching filter: ${allWords.length}`);
  if (MAX_WORDS && allWords.length > MAX_WORDS) {
    allWords = shuffle(allWords).slice(0, MAX_WORDS);
    console.log(`  Capped to: ${MAX_WORDS}`);
  } else {
    shuffle(allWords);
  }

  const splitIdx  = Math.floor(allWords.length * 0.9);
  const trainWords = allWords.slice(0, splitIdx);
  const testWords  = allWords.slice(splitIdx);
  console.log(`  Train: ${trainWords.length}  Test: ${testWords.length}`);

  // Train once up to the largest vocab size
  const maxTarget = Math.max(...VOCAB_SIZES);
  console.log(`  Training BPE (max vocab ${maxTarget}) …`);
  const t0 = nowMs();
  const model = trainBPE(trainWords, maxTarget);
  const trainTime = nowMs() - t0;
  console.log(`  Training done in ${trainTime.toFixed(0)} ms  | merges learned: ${model.merges.length}`);

  const allMetrics = [];

  for (const vocabSize of VOCAB_SIZES) {
    const neededMerges = Math.max(0, vocabSize - model.baseVocab.size);
    const merges       = model.merges.slice(0, neededMerges);

    // Build vocab set
    const vocabSet = new Set(model.baseVocab);
    for (const m of merges) vocabSet.add(m.split(" ").join(""));
    const vocabArray = Array.from(vocabSet).sort();

    // OOV
    const oovTrain = countOOV(trainWords, model.baseVocab);
    const oovTest  = countOOV(testWords,  model.baseVocab);

    // Tokenize
    const t1 = nowMs();
    const trainTok = tokenizeWords(trainWords, merges);
    const testTok  = tokenizeWords(testWords,  merges);
    const tokTime  = nowMs() - t1;

    const avgTrain = avg(trainTok.tokensPerWord);
    const avgTest  = avg(testTok.tokensPerWord);

    const totalChars      = allWords.map((w) => w.length).reduce((a, b) => a + b, 0);
    const compressionRatio = totalChars ? vocabArray.length / totalChars : 0;

    const memoryBytes = estimateMemory({ vocab: vocabArray, merges });

    // Top tokens
    const topTokens = Array.from(trainTok.tokenFreq.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 50)
      .map(([t, c]) => `${t}\t${c}`);

    const topMerges = merges.slice(0, 50);

    // Sample segmentations
    const samples = testWords.slice(0, 20).map((w) => {
      const toks = applyBPE(w, merges).filter((t) => t !== "</w>");
      return `${w}\t${toks.join(" | ")}`;
    });

    // Write per-vocab files
    const prefix = path.join(outDir, `bpe_${vocabSize}`);
    writeLines(prefix + "_vocab.txt",      vocabArray);
    writeLines(prefix + "_merges.txt",     merges);
    writeLines(prefix + "_top_tokens.txt", topTokens);
    writeLines(prefix + "_top_merges.txt", topMerges);
    writeLines(prefix + "_examples.txt",   samples);

    allMetrics.push({
      vocab_size             : vocabArray.length,
      target_vocab_size      : vocabSize,
      train_words            : trainWords.length,
      test_words             : testWords.length,
      avg_tokens_per_word_train : avgTrain,
      avg_tokens_per_word_test  : avgTest,
      oov_rate_train         : trainWords.length ? oovTrain / trainWords.length : 0,
      oov_rate_test          : testWords.length  ? oovTest  / testWords.length  : 0,
      compression_ratio      : compressionRatio,
      train_time_ms          : trainTime,
      tokenization_time_ms   : tokTime,
      memory_bytes_est       : memoryBytes,
    });

    console.log(`  vocab=${vocabArray.length.toString().padStart(6)}  avgTok=${avgTest.toFixed(2)}  oovTest=${(oovTest / testWords.length * 100).toFixed(1)}%  tok=${tokTime.toFixed(0)}ms`);
  }

  // Write metrics
  writeJSON(path.join(outDir, "metrics.json"), allMetrics);
  const csvHeader = Object.keys(allMetrics[0]).join(",");
  const csvRows   = allMetrics.map((m) => Object.values(m).join(","));
  writeLines(path.join(outDir, "metrics.csv"), [csvHeader, ...csvRows]);

  // SVG plots
  const sizes = allMetrics.map((m) => m.target_vocab_size);
  const plotDefs = [
    ["avg_tokens_per_word_test", "Avg Tokens/Word (test)",  "avg_tokens_per_word_test.svg"],
    ["oov_rate_test",            "OOV Rate (test)",         "oov_rate_test.svg"],
    ["compression_ratio",        "Compression Ratio",       "compression_ratio.svg"],
    ["train_time_ms",            "Train Time (ms)",         "train_time_ms.svg"],
    ["tokenization_time_ms",     "Tokenization Time (ms)",  "tokenization_time_ms.svg"],
    ["memory_bytes_est",         "Memory Estimate (bytes)", "memory_bytes_est.svg"],
    ["vocab_size",               "Actual Vocab Size",       "actual_vocab_size.svg"],
  ];
  for (const [key, title, filename] of plotDefs) {
    const ys = allMetrics.map((m) => m[key]);
    const fullTitle = `${lang.charAt(0).toUpperCase() + lang.slice(1)} – ${title}`;
    svgLineChart(sizes, ys, fullTitle, title, path.join(outDir, "plots", filename));
  }
  console.log(`  Plots written to ${path.join(outDir, "plots")}`);

  return allMetrics;
}

// ── Entry point ────────────────────────────────────────────────────────────
function main() {
  fs.mkdirSync(OUT_BASE, { recursive: true });
  const allResults = {};

  for (const corpus of CORPORA) {
    const metrics = runForCorpus(corpus);
    if (metrics) allResults[corpus.lang] = metrics;
  }

  // Combined summary CSV (all langs together)
  const rows = [];
  for (const [lang, metrics] of Object.entries(allResults)) {
    for (const m of metrics) rows.push({ language: lang, ...m });
  }
  if (rows.length) {
    const header = Object.keys(rows[0]).join(",");
    const lines  = rows.map((r) => Object.values(r).join(","));
    writeLines(path.join(OUT_BASE, "summary.csv"), [header, ...lines]);
    console.log(`\nCombined summary: ${path.join(OUT_BASE, "summary.csv")}`);
  }

  console.log("\nAll done! Outputs in:", OUT_BASE);
}

main();