const fs   = require("fs");
const path = require("path");

// ─── Config ────────────────────────────────────────────────────────────────
const MAX_WORDS_PER_LANG      = 1000;   // reduced for speed
const VOCAB_SIZES             = [500, 1000, 2000];  // fast set
const CODEMIXED_SAMPLE_SIZE   = 300;    // synthetic code-mixed examples
const ROOT                    = path.resolve(__dirname, "..");
const DATA_DIR                = path.join(ROOT, "data");
const OUT_BASE                = path.join(ROOT, "outputs", "codemixed");

// ─── Script Detection ──────────────────────────────────────────────────────
const SCRIPT_RANGES = {
  devanagari: { start: 0x0900, end: 0x097F, name: "Devanagari",      lang: "hindi" },
  latin:      { start: 0x0041, end: 0x005A, name: "Latin Upper",     lang: "english" },
  latin_l:    { start: 0x0061, end: 0x007A, name: "Latin Lower",     lang: "english" },
  number:     { start: 0x0030, end: 0x0039, name: "Number",          lang: "universal" },
  space:      { start: 0x0020, end: 0x0020, name: "Space",           lang: "universal" },
  punct:      { start: 0x0021, end: 0x002F, name: "Punctuation",     lang: "universal" },
};

function detectScript(char) {
  const code = char.charCodeAt(0);
  for (const [_key, range] of Object.entries(SCRIPT_RANGES)) {
    if (code >= range.start && code <= range.end) {
      return { script: range.name, lang: range.lang };
    }
  }
  return { script: "Other", lang: "unknown" };
}

function segmentByScript(text) {
  // Split text into contiguous script segments
  if (!text || text.length === 0) return [];
  
  const segments = [];
  let current = text[0];
  let currentScript = detectScript(text[0]).script;

  for (let i = 1; i < text.length; i++) {
    const char = text[i];
    const charScript = detectScript(char).script;

    if (charScript === currentScript || charScript === "Space") {
      current += char;
    } else {
      if (current.trim()) {
        segments.push({ text: current, script: currentScript });
      }
      current = char;
      currentScript = charScript;
    }
  }
  if (current.trim()) {
    segments.push({ text: current, script: currentScript });
  }

  return segments;
}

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

function avg(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ── BPE Core (Script-specific) ─────────────────────────────────────────────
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

function getTokens(word, merges) {
  return applyBPE(word, merges).filter((t) => t !== "</w>");
}

// ── Code-Mixed Tokenization ────────────────────────────────────────────────
function tokenizeCodemixed(text, englishModel, hindiModel) {
  // Segment by script, then apply language-specific tokenization
  const segments = segmentByScript(text);
  const allTokens = [];

  for (const seg of segments) {
    const trimmed = seg.text.trim();
    if (!trimmed) continue;

    let tokens;
    if (seg.script.includes("Latin")) {
      tokens = getTokens(trimmed.toLowerCase(), englishModel.merges);
    } else if (seg.script === "Devanagari") {
      tokens = getTokens(trimmed, hindiModel.merges);
    } else {
      // Numbers/punctuation: single char tokenization
      tokens = trimmed.split("");
    }

    allTokens.push(...tokens);
  }

  return allTokens;
}

// ── Evaluation Metrics ─────────────────────────────────────────────────────
function computeFragmentationRate(tokens, vocab) {
  // Fragmentation = % of tokens that are single chars or OOV
  let fragCount = 0;
  for (const token of tokens) {
    if (token.length === 1 || !vocab.has(token)) {
      fragCount++;
    }
  }
  return tokens.length > 0 ? (fragCount / tokens.length) * 100 : 0;
}

function computeTokenEfficiency(text, tokens) {
  // Token efficiency = chars per token (higher is worse, lower is better)
  const charCount = text.length;
  const tokenCount = tokens.length;
  return charCount / Math.max(tokenCount, 1);
}

function computeCompressionRatio(text, tokens) {
  // Compression ratio = original_size / tokenized_size
  return text.length / Math.max(tokens.length, 1);
}

function analyzeSegmentation(text, englishModel, hindiModel) {
  const segments = segmentByScript(text);
  const segmentStats = {
    total_segments: segments.length,
    script_distribution: {},
    segment_lengths: segments.map(s => s.text.length),
  };

  for (const seg of segments) {
    if (!segmentStats.script_distribution[seg.script]) {
      segmentStats.script_distribution[seg.script] = 0;
    }
    segmentStats.script_distribution[seg.script]++;
  }

  return segmentStats;
}

// ── Main Analysis ──────────────────────────────────────────────────────────
function runCodemixedAnalysis() {
  console.log("\n" + "=".repeat(70));
  console.log("CODE-MIXED TEXT TOKENIZER ANALYSIS (English-Hindi)");
  console.log("=".repeat(70));

  fs.mkdirSync(OUT_BASE, { recursive: true });

  // Load English and Hindi corpora
  const engFile = path.join(DATA_DIR, "dictionary_eng.txt");
  const hinFile = path.join(DATA_DIR, "dictionary_hin.txt");

  if (!fs.existsSync(engFile) || !fs.existsSync(hinFile)) {
    console.error("  ✗ Dictionary files not found");
    return;
  }

  let engWords = readLines(engFile).filter(isEnglishWord);
  let hinWords = readLines(hinFile).filter(isDevanagariWord);

  console.log(`\n[ENGLISH] Loaded ${engWords.length} words`);
  if (engWords.length > MAX_WORDS_PER_LANG) {
    engWords = shuffle(engWords).slice(0, MAX_WORDS_PER_LANG);
    console.log(`  Capped to ${MAX_WORDS_PER_LANG}`);
  }

  console.log(`[HINDI] Loaded ${hinWords.length} words`);
  if (hinWords.length > MAX_WORDS_PER_LANG) {
    hinWords = shuffle(hinWords).slice(0, MAX_WORDS_PER_LANG);
    console.log(`  Capped to ${MAX_WORDS_PER_LANG}`);
  }

  // Train separate BPE models
  const maxVocab = Math.max(...VOCAB_SIZES);
  console.log(`\nTraining separate BPE models (max vocab ${maxVocab})…`);

  const englishModel = trainBPE(engWords, maxVocab);
  const hindiModel = trainBPE(hinWords, maxVocab);

  console.log(`  English: ${englishModel.baseVocab.size} base vocab, ${englishModel.merges.length} merges`);
  console.log(`  Hindi:   ${hindiModel.baseVocab.size} base vocab, ${hindiModel.merges.length} merges`);

  // Generate synthetic code-mixed examples
  console.log(`\nGenerating ${CODEMIXED_SAMPLE_SIZE} synthetic code-mixed examples…`);
  const codemixedTexts = generateCodemixedExamples(engWords, hinWords, CODEMIXED_SAMPLE_SIZE);

  const allMetrics = [];
  const scriptAnalysis = [];
  const segmentationExamples = [];

  // Analyze each vocab size
  for (const vocabSize of VOCAB_SIZES) {
    console.log(`\n${"─".repeat(70)}`);
    console.log(`VOCAB SIZE: ${vocabSize}`);

    const neededMerges = Math.max(0, vocabSize - Math.max(englishModel.baseVocab.size, hindiModel.baseVocab.size));
    const engMerges = englishModel.merges.slice(0, neededMerges);
    const hinMerges = hindiModel.merges.slice(0, neededMerges);

    // Build vocab sets
    const engVocab = new Set();
    const hinVocab = new Set();
    for (const w of engWords) {
      for (const t of getTokens(w, engMerges)) engVocab.add(t);
    }
    for (const w of hinWords) {
      for (const t of getTokens(w, hinMerges)) hinVocab.add(t);
    }

    // Evaluate on pure English, pure Hindi, and code-mixed
    const engMetrics = evaluateTokenization("English", engWords.slice(0, 100), engMerges, engVocab);
    const hinMetrics = evaluateTokenization("Hindi", hinWords.slice(0, 100), hinMerges, hinVocab);
    const mixedMetrics = evaluateCodemixed("Code-Mixed", codemixedTexts.slice(0, 100), {
      english: { model: { merges: engMerges }, vocab: engVocab },
      hindi: { model: { merges: hinMerges }, vocab: hinVocab },
    });

    const vocabMetrics = {
      vocab_size: vocabSize,
      english: engMetrics,
      hindi: hinMetrics,
      codemixed: mixedMetrics,
      cross_lingual_gap: Math.abs(engMetrics.avg_fragmentation - hinMetrics.avg_fragmentation),
    };

    allMetrics.push(vocabMetrics);

    // Script analysis for code-mixed
    let totalSegments = 0, latinCount = 0, devanagaraCount = 0, otherCount = 0;
    for (const text of codemixedTexts) {
      const segs = segmentByScript(text);
      totalSegments += segs.length;
      for (const seg of segs) {
        if (seg.script.includes("Latin")) latinCount++;
        else if (seg.script === "Devanagari") devanagaraCount++;
        else otherCount++;
      }
    }

    scriptAnalysis.push({
      vocab_size: vocabSize,
      avg_segments_per_text: (totalSegments / codemixedTexts.length).toFixed(2),
      latin_segments_pct: ((latinCount / totalSegments) * 100).toFixed(1),
      devanagari_segments_pct: ((devanagaraCount / totalSegments) * 100).toFixed(1),
      other_segments_pct: ((otherCount / totalSegments) * 100).toFixed(1),
    });

    // Collect examples
    if (vocabSize === VOCAB_SIZES[0]) {
      for (let i = 0; i < 5; i++) {
        const text = codemixedTexts[i];
        const tokens = tokenizeCodemixed(text, {merges: engMerges}, {merges: hinMerges});
        const segs = segmentByScript(text);
        segmentationExamples.push({
          text,
          segment_count: segs.length,
          token_count: tokens.length,
          tokens: tokens.join(" | "),
          fragmentation: computeFragmentationRate(tokens, new Set([...engVocab, ...hinVocab])),
        });
      }
    }

    console.log(`  English:    frag=${engMetrics.avg_fragmentation.toFixed(1)}%, eff=${engMetrics.avg_efficiency.toFixed(2)}`);
    console.log(`  Hindi:      frag=${hinMetrics.avg_fragmentation.toFixed(1)}%, eff=${hinMetrics.avg_efficiency.toFixed(2)}`);
    console.log(`  Code-Mixed: frag=${mixedMetrics.avg_fragmentation.toFixed(1)}%, eff=${mixedMetrics.avg_efficiency.toFixed(2)}`);
    console.log(`  Cross-lingual gap: ${vocabMetrics.cross_lingual_gap.toFixed(1)}%`);
  }

  // Write outputs
  console.log(`\n${"=".repeat(70)}`);
  console.log("WRITING OUTPUTS…");

  writeJSON(path.join(OUT_BASE, "model_metrics.json"), allMetrics);
  writeJSON(path.join(OUT_BASE, "script_analysis.json"), scriptAnalysis);

  // CSV for metrics
  const csvRows = allMetrics.map(m => ({
    vocab_size: m.vocab_size,
    eng_frag_pct: m.english.avg_fragmentation.toFixed(2),
    hin_frag_pct: m.hindi.avg_fragmentation.toFixed(2),
    mix_frag_pct: m.codemixed.avg_fragmentation.toFixed(2),
    eng_eff: m.english.avg_efficiency.toFixed(2),
    hin_eff: m.hindi.avg_efficiency.toFixed(2),
    mix_eff: m.codemixed.avg_efficiency.toFixed(2),
    cross_lingual_gap_pct: m.cross_lingual_gap.toFixed(2),
  }));
  const csvHeader = Object.keys(csvRows[0]).join(",");
  const csvLines = csvRows.map(r => Object.values(r).join(","));
  writeLines(path.join(OUT_BASE, "model_metrics.csv"), [csvHeader, ...csvLines]);

  // Segmentation examples
  const exampleLines = segmentationExamples.map(ex =>
    `TEXT: "${ex.text}"\n` +
    `  Segments: ${ex.segment_count} | Tokens: ${ex.token_count} | Fragmentation: ${ex.fragmentation.toFixed(1)}%\n` +
    `  Tokenization: ${ex.tokens}`
  );
  writeLines(path.join(OUT_BASE, "segmentation_examples.txt"), exampleLines);

  console.log(`✓ Model metrics: model_metrics.json, model_metrics.csv`);
  console.log(`✓ Script analysis: script_analysis.json`);
  console.log(`✓ Examples: segmentation_examples.txt`);
  console.log(`\n✓ All outputs written to: ${OUT_BASE}\n`);
}

// ── Helper: Evaluation on monolingual text ─────────────────────────────────
function evaluateTokenization(label, words, merges, vocab) {
  const fragRates = [];
  const efficiencies = [];

  for (const word of words) {
    const tokens = getTokens(word, merges);
    fragRates.push(computeFragmentationRate(tokens, vocab));
    efficiencies.push(computeTokenEfficiency(word, tokens));
  }

  return {
    label,
    sample_count: words.length,
    avg_fragmentation: avg(fragRates),
    avg_efficiency: avg(efficiencies),
    max_fragmentation: Math.max(...fragRates),
    min_efficiency: Math.min(...efficiencies),
  };
}

// ── Helper: Evaluation on code-mixed text ──────────────────────────────────
function evaluateCodemixed(label, texts, models) {
  const fragRates = [];
  const efficiencies = [];

  for (const text of texts) {
    const tokens = tokenizeCodemixed(text, models.english.model, models.hindi.model);
    const combinedVocab = new Set([...models.english.vocab, ...models.hindi.vocab]);
    fragRates.push(computeFragmentationRate(tokens, combinedVocab));
    efficiencies.push(computeTokenEfficiency(text, tokens));
  }

  return {
    label,
    sample_count: texts.length,
    avg_fragmentation: avg(fragRates),
    avg_efficiency: avg(efficiencies),
    max_fragmentation: Math.max(...fragRates),
    min_efficiency: Math.min(...efficiencies),
  };
}

// ── Helper: Generate synthetic code-mixed examples ──────────────────────────
function generateCodemixedExamples(engWords, hinWords, count) {
  const examples = [];
  const engSample = engWords.slice(0, Math.min(50, engWords.length));
  const hinSample = hinWords.slice(0, Math.min(50, hinWords.length));

  for (let i = 0; i < count; i++) {
    const ratio = Math.random();
    const engCount = Math.ceil(ratio * 3);
    const hinCount = Math.ceil((1 - ratio) * 3);

    let text = "";
    for (let j = 0; j < engCount; j++) {
      text += engSample[Math.floor(Math.random() * engSample.length)] + " ";
    }
    for (let j = 0; j < hinCount; j++) {
      text += hinSample[Math.floor(Math.random() * hinSample.length)] + " ";
    }

    examples.push(text.trim());
  }

  return examples;
}

// ── Main Entry Point ───────────────────────────────────────────────────────
if (require.main === module) {
  const t0 = Date.now();
  runCodemixedAnalysis();
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`Completed in ${elapsed}s\n`);
}

module.exports = { runCodemixedAnalysis };
