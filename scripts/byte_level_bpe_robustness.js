const fs   = require("fs");
const path = require("path");

const MAX_WORDS   = 2000;
const VOCAB_SIZES = [500, 1000, 2000];
const NOISE_TYPES = ["spelling", "ocr", "transliteration"];
const NOISE_LEVELS = [0.05, 0.1, 0.15];
const ROOT        = path.resolve(__dirname, "..");
const DATA_DIR    = path.join(ROOT, "data");
const OUT_BASE    = path.join(ROOT, "outputs", "byte_bpe_robustness");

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

const OCR_CONFUSIONS = {
  "a": ["e", "o"], "e": ["a", "c"], "o": ["0", "e"],
  "l": ["1", "I"], "1": ["l", "I"], "I": ["1", "l"],
  "O": ["0"], "0": ["O"],
  "rn": ["m"], "m": ["rn"],
};

const TRANSLITERATION_MUTATIONS = {
  // Devanagari to Latin-like
  "क": ["k", "q"], "च": ["ch", "c"], "श": ["sh", "s"], "ष": ["sh", "s"],
  "ध": ["dh", "d"], "त": ["t", "th"], "थ": ["th", "t"], "ज": ["j", "z"],
  "य": ["y", "j"], "व": ["v", "w"], "ण": ["n"], "न": ["n"],
  // Latin to similar
  "k": ["q", "c"], "c": ["k", "s"], "s": ["sh", "c"],
  "z": ["s", "x"], "x": ["z", "ks"],
};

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

function stdDev(arr) {
  if (arr.length < 2) return 0;
  const m = avg(arr);
  const variance = arr.reduce((a, b) => a + Math.pow(b - m, 2), 0) / arr.length;
  return Math.sqrt(variance);
}

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ── Byte-level BPE core ────────────────────────────────────────────────────
function wordToBytes(word) {
  // Convert string to UTF-8 bytes, then to base64 for unique token IDs
  const bytes = Buffer.from(word, "utf8");
  const encoded = [];
  for (let i = 0; i < bytes.length; i++) {
    encoded.push(String.fromCharCode(bytes[i]));
  }
  encoded.push("</w>");
  return encoded;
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

function trainBPE(words, maxVocabSize) {
  const wordCounts  = buildWordCounts(words);
  const wordSymbols = new Map();
  for (const w of wordCounts.keys()) wordSymbols.set(w, wordToBytes(w));

  const baseVocab = new Set();
  for (const syms of wordSymbols.values()) for (const s of syms) baseVocab.add(s);

  const merges = [];
  while (baseVocab.size + merges.length < maxVocabSize) {
    const pairCounts = getPairCounts(wordSymbols, wordCounts);
    let bestPair = null, bestCount = 0;
    for (const [pair, cnt] of pairCounts) {
      if (cnt > bestCount) { bestCount = cnt; bestPair = pair; }
    }
    if (!bestPair || bestCount <= 1) break;
    merges.push(bestPair);
    mergePair(wordSymbols, bestPair);
  }
  return { merges, baseVocab };
}

function applyBPE(word, merges) {
  let syms = wordToBytes(word);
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

function getTokens(word, merges) {
  return applyBPE(word, merges).filter((t) => t !== "</w>");
}

// ── Noise injection ────────────────────────────────────────────────────────
function injectSpellingNoise(word, level) {
  if (Math.random() > level) return word;
  const chars = [...word];
  const op = Math.random();
  if (op < 0.33 && chars.length > 1) {
    // Swap
    const i = Math.floor(Math.random() * (chars.length - 1));
    [chars[i], chars[i + 1]] = [chars[i + 1], chars[i]];
  } else if (op < 0.66 && chars.length > 1) {
    // Delete
    const i = Math.floor(Math.random() * chars.length);
    chars.splice(i, 1);
  } else {
    // Insert random char (similar to adjacent char)
    const i = Math.floor(Math.random() * chars.length);
    const c = chars[Math.max(0, i - 1)];
    chars.splice(i, 0, Math.random() > 0.5 ? c : String.fromCharCode(c.charCodeAt(0) + 1));
  }
  return chars.join("");
}

function injectOCRNoise(word, level) {
  if (Math.random() > level) return word;
  let chars = [...word];
  const idx = Math.floor(Math.random() * chars.length);
  const c = chars[idx];
  let confusions = OCR_CONFUSIONS[c] || [];
  if (confusions.length === 0) {
    // If no specific confusion, perturb nearby ASCII values
    confusions = [String.fromCharCode(c.charCodeAt(0) - 1), String.fromCharCode(c.charCodeAt(0) + 1)];
  }
  chars[idx] = confusions[Math.floor(Math.random() * confusions.length)];
  return chars.join("");
}

function injectTransliterationNoise(word, level) {
  if (Math.random() > level) return word;
  let chars = [...word];
  const idx = Math.floor(Math.random() * chars.length);
  const c = chars[idx];
  let mutations = TRANSLITERATION_MUTATIONS[c] || [];
  if (mutations.length === 0) {
    // Fallback: random phonetically similar substitution
    mutations = [String.fromCharCode(c.charCodeAt(0) + Math.floor(Math.random() * 3) - 1)];
  }
  chars[idx] = mutations[Math.floor(Math.random() * mutations.length)];
  return chars.join("");
}

function applyNoise(word, noiseType, level) {
  if (noiseType === "spelling") return injectSpellingNoise(word, level);
  if (noiseType === "ocr") return injectOCRNoise(word, level);
  if (noiseType === "transliteration") return injectTransliterationNoise(word, level);
  return word;
}

// ── Robustness metrics ─────────────────────────────────────────────────────
function computeTokenDrift(cleanTokens, noisyTokens) {
  // Measure how often tokenization changes
  if (cleanTokens.length === 0 && noisyTokens.length === 0) return 0;
  if (cleanTokens.length === 0 || noisyTokens.length === 0) return 1;
  
  const drift = cleanTokens.join("|") === noisyTokens.join("|") ? 0 : 1;
  return drift;
}

function computeTokenLengthDelta(cleanLen, noisyLen) {
  if (cleanLen === 0) return 0;
  return ((noisyLen - cleanLen) / cleanLen) * 100; // percent increase
}

function computePerplexity(tokens, vocab) {
  // Simple perplexity proxy: avg log frequency
  if (tokens.length === 0) return 0;
  let logSum = 0;
  for (const t of tokens) {
    const freq = vocab[t] || 1; // OOV gets count 1
    logSum += Math.log(Math.max(freq, 1e-10));
  }
  return -logSum / tokens.length;
}

// ── Main robustness evaluation ─────────────────────────────────────────────
function evaluateRobustness({ lang, file, filter }) {
  console.log(`\n${"=".repeat(60)}`);
  console.log(`Byte-Level BPE Robustness: ${lang.toUpperCase()}`);

  if (!fs.existsSync(file)) {
    console.error(`  ✗ File not found: ${file}`);
    return null;
  }

  const outDir = path.join(OUT_BASE, lang);
  fs.mkdirSync(outDir, { recursive: true });

  // Load corpus
  let allWords = readLines(file).filter(filter);
  console.log(`  Raw words: ${allWords.length}`);
  
  if (MAX_WORDS && allWords.length > MAX_WORDS) {
    allWords = shuffle(allWords).slice(0, MAX_WORDS);
    console.log(`  Capped to: ${MAX_WORDS}`);
  } else {
    shuffle(allWords);
  }

  const splitIdx  = Math.floor(allWords.length * 0.8);
  const trainWords = allWords.slice(0, splitIdx);
  const testWords  = allWords.slice(splitIdx);
  console.log(`  Train: ${trainWords.length}  Test: ${testWords.length}`);

  // Train once up to max vocab size
  const maxTarget = Math.max(...VOCAB_SIZES);
  console.log(`  Training byte-level BPE (max vocab ${maxTarget}) …`);
  const t0 = nowMs();
  const model = trainBPE(trainWords, maxTarget);
  const trainTime = nowMs() - t0;
  console.log(`  Training done in ${trainTime.toFixed(0)} ms | merges: ${model.merges.length}`);

  const allMetrics = [];
  const failureCases = [];

  for (const vocabSize of VOCAB_SIZES) {
    console.log(`\n  Evaluating vocab size ${vocabSize} …`);
    
    const neededMerges = Math.max(0, vocabSize - model.baseVocab.size);
    const merges       = model.merges.slice(0, neededMerges);

    // Build vocab frequency map
    const vocabFreq = new Map();
    for (const w of testWords) {
      const tokens = getTokens(w, merges);
      for (const t of tokens) {
        vocabFreq.set(t, (vocabFreq.get(t) || 0) + 1);
      }
    }

    const metrics = {
      lang,
      vocab_size: vocabSize,
      test_words: testWords.length,
      noise_type_results: {},
      avg_token_drift: 0,
      avg_token_length_delta: 0,
      avg_perplexity_delta: 0,
      max_token_length_delta: 0,
      vocabulary_inflation: 0,
      robust_tokens_pct: 0,
    };

    let totalDrift = 0, totalLengthDelta = 0, totalPerpDelta = 0;
    let maxLengthDelta = 0;
    const robustTokensCount = new Map();
    const inflatedVocab = new Set();

    for (const noiseType of NOISE_TYPES) {
      const typeResults = {
        noise_type: noiseType,
        noise_level_results: {},
      };

      let typeDrift = 0, typeLengthDelta = 0, typePerpDelta = 0;

      for (const noiseLevel of NOISE_LEVELS) {
        const levelResults = {
          noise_level: noiseLevel,
          token_drift_rate: 0,
          token_length_delta_pct: 0,
          perplexity_delta: 0,
          oov_count: 0,
          new_tokens: [],
        };

        let driftSum = 0, lengthDeltaSum = 0, perpDeltaSum = 0;
        let oovSum = 0;
        const newTokenSet = new Set();

        // Sample 50 words for noise testing (for speed)
        const sampleSize = Math.min(50, testWords.length);
        const samples = testWords.slice(0, sampleSize);

        for (const word of samples) {
          const cleanTokens = getTokens(word, merges);
          const noisyWord = applyNoise(word, noiseType, noiseLevel);
          const noisyTokens = getTokens(noisyWord, merges);

          const drift = computeTokenDrift(cleanTokens, noisyTokens);
          const lengthDelta = computeTokenLengthDelta(cleanTokens.length, noisyTokens.length);
          
          // Detect OOV (tokens not in training vocab)
          let oovCount = 0;
          for (const t of noisyTokens) {
            if (!vocabFreq.has(t)) {
              oovCount++;
              newTokenSet.add(t);
            }
          }

          driftSum += drift;
          lengthDeltaSum += lengthDelta;
          perpDeltaSum += drift; // proxy
          oovSum += oovCount;

          if (drift === 1) {
            failureCases.push({
              word, noiseType, noiseLevel, noisyWord,
              cleanTokens: cleanTokens.join(" | "),
              noisyTokens: noisyTokens.join(" | "),
            });
          }
        }

        levelResults.token_drift_rate = driftSum / sampleSize;
        levelResults.token_length_delta_pct = lengthDeltaSum / sampleSize;
        levelResults.perplexity_delta = perpDeltaSum / sampleSize;
        levelResults.oov_count = oovSum;
        levelResults.new_tokens = Array.from(newTokenSet).slice(0, 10);

        typeResults.noise_level_results[noiseLevel] = levelResults;

        typeDrift += driftSum / sampleSize;
        typeLengthDelta += lengthDeltaSum / sampleSize;
        typePerpDelta += perpDeltaSum / sampleSize;

        for (const nt of newTokenSet) inflatedVocab.add(nt);
      }

      metrics.noise_type_results[noiseType] = {
        avg_drift: typeDrift / NOISE_LEVELS.length,
        avg_length_delta: typeLengthDelta / NOISE_LEVELS.length,
        avg_perplexity_delta: typePerpDelta / NOISE_LEVELS.length,
        level_results: typeResults.noise_level_results,
      };

      totalDrift += typeDrift / NOISE_LEVELS.length;
      totalLengthDelta += typeLengthDelta / NOISE_LEVELS.length;
      totalPerpDelta += typePerpDelta / NOISE_LEVELS.length;
    }

    metrics.avg_token_drift = totalDrift / NOISE_TYPES.length;
    metrics.avg_token_length_delta = totalLengthDelta / NOISE_TYPES.length;
    metrics.avg_perplexity_delta = totalPerpDelta / NOISE_TYPES.length;
    metrics.max_token_length_delta = Math.max(...testWords
      .slice(0, 20)
      .map(w => computeTokenLengthDelta(
        getTokens(w, merges).length,
        getTokens(applyNoise(w, "ocr", 0.15), merges).length
      ))
    );
    metrics.vocabulary_inflation = inflatedVocab.size;
    metrics.robust_tokens_pct = (1 - metrics.avg_token_drift) * 100;

    allMetrics.push(metrics);

    console.log(`    Avg drift: ${metrics.avg_token_drift.toFixed(3)} | Length Δ: ${metrics.avg_token_length_delta.toFixed(1)}% | Inflation: ${metrics.vocabulary_inflation}`);
  }

  // Write outputs
  writeJSON(path.join(outDir, "robustness_metrics.json"), allMetrics);
  
  const csvRows = allMetrics.map(m => ({
    lang: m.lang,
    vocab_size: m.vocab_size,
    avg_token_drift: m.avg_token_drift.toFixed(4),
    avg_token_length_delta: m.avg_token_length_delta.toFixed(2),
    max_token_length_delta: m.max_token_length_delta.toFixed(2),
    vocabulary_inflation: m.vocabulary_inflation,
    robust_tokens_pct: m.robust_tokens_pct.toFixed(2),
  }));
  const csvHeader = Object.keys(csvRows[0]).join(",");
  const csvLines = csvRows.map(r => Object.values(r).join(","));
  writeLines(path.join(outDir, "robustness_metrics.csv"), [csvHeader, ...csvLines]);

  // Write failure cases
  if (failureCases.length > 0) {
    const failureLines = failureCases.slice(0, 100).map(f =>
      `[${f.noiseType}@${(f.noiseLevel*100).toFixed(0)}%] ${f.word} → ${f.noisyWord}\n` +
      `  Clean: ${f.cleanTokens}\n` +
      `  Noisy: ${f.noisyTokens}`
    );
    writeLines(path.join(outDir, "failure_cases.txt"), failureLines);
  }

  console.log(`  ✓ Outputs written to ${outDir}`);
  return allMetrics;
}

// ── Entry point ────────────────────────────────────────────────────────────
function main() {
  console.log("Byte-Level BPE Robustness Evaluation");
  console.log("=====================================\n");

  fs.mkdirSync(OUT_BASE, { recursive: true });
  const allResults = {};

  for (const corpus of CORPORA) {
    const metrics = evaluateRobustness(corpus);
    if (metrics) allResults[corpus.lang] = metrics;
  }

  // Summary across languages
  const rows = [];
  for (const [lang, metrics] of Object.entries(allResults)) {
    for (const m of metrics) rows.push({ language: lang, ...m });
  }
  if (rows.length) {
    const header = Object.keys(rows[0]).join(",");
    const lines  = rows.map((r) => Object.values(r).join(","));
    writeLines(path.join(OUT_BASE, "summary.csv"), [header, ...lines]);
    console.log(`\n✓ Combined summary: ${path.join(OUT_BASE, "summary.csv")}`);
  }

  console.log(`✓ All robustness evaluations complete!`);
  console.log(`  Outputs: ${OUT_BASE}`);
}

main();
