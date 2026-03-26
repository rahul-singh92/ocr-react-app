const fs   = require("fs");
const path = require("path");

const MAX_SAMPLES_PER_GROUP = 500;
const VOCAB_SIZES           = [500, 1000, 2000];
const ROOT                  = path.resolve(__dirname, "..");
const DATA_DIR              = path.join(ROOT, "data");
const OUT_BASE              = path.join(ROOT, "outputs", "fairness_bias");

const CORPORA = [
  {
    lang    : "english",
    file    : path.join(DATA_DIR, "dictionary_eng.txt"),
    filter  : isEnglishWord,
    script  : "Latin",
  },
  {
    lang    : "hindi",
    file    : path.join(DATA_DIR, "dictionary_hin.txt"),
    filter  : isDevanagariWord,
    script  : "Devanagari",
  },
];

// Sentiment/toxicity label distributions
const SENTIMENT_LABELS = {
  positive: ["good", "great", "amazing", "excellent", "awesome", "brilliant", "wonderful"],
  negative: ["bad", "terrible", "awful", "horrible", "disgusting", "dreadful", "pathetic"],
  neutral:  ["ok", "fine", "average", "normal", "standard", "regular", "plain"],
};

const TOXICITY_LABELS = {
  toxic:     ["hate", "attack", "abuse", "insult", "harm", "violence", "kill"],
  non_toxic: ["like", "enjoy", "love", "appreciate", "support", "help", "care"],
};

// Code-mixed examples (English-Hindi)
const CODEMIXED_SAMPLES = [
  "hello namaste",
  "good morning aur apka din kaise hai",
  "i like hindi bhasha",
  "computer aur laptop",
  "school mein padhai",
];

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

function stdDev(arr) {
  if (arr.length < 2) return 0;
  const m = avg(arr);
  const variance = arr.reduce((a, b) => a + Math.pow(b - m, 2), 0) / arr.length;
  return Math.sqrt(variance);
}

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ── BPE Training (same as previous scripts) ────────────────────────────────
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

// ── Fairness Metrics ───────────────────────────────────────────────────────
function computeTokenizationMetrics(words, merges, vocab) {
  const metrics = {
    total_words: words.length,
    oov_count: 0,
    oov_rate: 0,
    avg_tokens_per_word: 0,
    max_tokens_per_word: 0,
    min_tokens_per_word: Infinity,
    token_length_variance: 0,
    segmentation_consistency: 0,
  };

  let totalTokens = 0;
  const tokenLengths = [];
  const inconsistencyCount = [];

  for (const word of words) {
    const tokens = getTokens(word, merges);
    let oovCount = 0;

    for (const t of tokens) {
      if (!vocab.has(t)) {
        oovCount++;
        metrics.oov_count++;
      }
    }

    totalTokens += tokens.length;
    tokenLengths.push(tokens.length);
    metrics.max_tokens_per_word = Math.max(metrics.max_tokens_per_word, tokens.length);
    metrics.min_tokens_per_word = Math.min(metrics.min_tokens_per_word, tokens.length);

    // Segmentation consistency: words with no OOV are "consistent"
    inconsistencyCount.push(oovCount > 0 ? 1 : 0);
  }

  metrics.oov_rate = metrics.oov_count / (totalTokens || 1);
  metrics.avg_tokens_per_word = totalTokens / words.length;
  metrics.token_length_variance = stdDev(tokenLengths);
  metrics.segmentation_consistency = (1 - avg(inconsistencyCount)) * 100;

  return metrics;
}

// Simulate simple downstream classifier (sentiment/toxicity detection)
function trainSimpleClassifier(words, labels) {
  // Extremely lightweight: just count label occurrences in text
  const classCounts = {};
  for (const label in labels) {
    classCounts[label] = 0;
    for (const word of words) {
      for (const keyword of labels[label]) {
        if (word.toLowerCase().includes(keyword)) {
          classCounts[label]++;
        }
      }
    }
  }
  return classCounts;
}

function evaluateClassifierOnGroup(words, merges, classCounts) {
  // Simple evaluation: accuracy based on word tokenization stability
  let correctPred = 0;
  let totalWords = words.length;

  for (const word of words) {
    const tokens = getTokens(word, merges);
    // "Correct" if we got consistent tokenization (no OOV issues)
    const hasOOV = tokens.some(t => !classCounts.hasOwnProperty(t));
    if (!hasOOV) {
      correctPred++;
    }
  }

  return totalWords > 0 ? correctPred / totalWords : 0;
}

// ── Main Fairness Evaluation ───────────────────────────────────────────────
function runFairnessAnalysis() {
  console.log("\n" + "=".repeat(70));
  console.log("FAIRNESS & BIAS ANALYSIS FOR TOKENIZERS");
  console.log("=".repeat(70));

  fs.mkdirSync(OUT_BASE, { recursive: true });

  // Load corpora
  const groups = {};
  for (const corpus of CORPORA) {
    if (!fs.existsSync(corpus.file)) {
      console.error(`  ✗ File not found: ${corpus.file}`);
      continue;
    }

    let words = readLines(corpus.file).filter(corpus.filter);
    console.log(`\n[${corpus.lang.toUpperCase()}] Loaded ${words.length} words`);

    if (words.length > MAX_SAMPLES_PER_GROUP) {
      words = shuffle(words).slice(0, MAX_SAMPLES_PER_GROUP);
      console.log(`  Capped to ${MAX_SAMPLES_PER_GROUP}`);
    } else {
      shuffle(words);
    }

    groups[corpus.lang] = {
      words,
      script: corpus.script,
      label: `${corpus.lang} (${corpus.script})`,
    };
  }

  // Add code-mixed group (mixed English-Hindi)
  groups.codemixed = {
    words: CODEMIXED_SAMPLES,
    script: "Mixed",
    label: "Code-Mixed (English-Hindi)",
  };

  // Train global BPE model from combined corpus
  const allWords = Object.values(groups).flatMap(g => g.words);
  const maxVocab = Math.max(...VOCAB_SIZES);
  console.log(`\n[GLOBAL] Training BPE on ${allWords.length} combined words (max vocab ${maxVocab})…`);
  const globalModel = trainBPE(allWords, maxVocab);
  console.log(`  ✓ Base vocab: ${globalModel.baseVocab.size}, Merges: ${globalModel.merges.length}`);

  // Build mapping: vocabSize -> merges to use
  const vocabSizeToMerges = {};
  for (const vocabSize of VOCAB_SIZES) {
    const neededMerges = Math.max(0, vocabSize - globalModel.baseVocab.size);
    vocabSizeToMerges[vocabSize] = globalModel.merges.slice(0, neededMerges);
  }

  // ── Analyze each vocab size ────────────────────────────────────────────
  const allBiasMetrics = [];
  const disparateImpactAnalysis = [];

  for (const vocabSize of VOCAB_SIZES) {
    console.log(`\n${"─".repeat(70)}`);
    console.log(`VOCAB SIZE: ${vocabSize}`);
    console.log(`${"─".repeat(70)}`);

    const merges = vocabSizeToMerges[vocabSize];
    const vocab = new Set();
    
    // Build vocab from training
    for (const w of allWords) {
      const tokens = getTokens(w, merges);
      for (const t of tokens) vocab.add(t);
    }

    const biasMetricsForVocab = {
      vocab_size: vocabSize,
      timestamp: new Date().toISOString(),
      groups: {},
      disparate_impact_ratio: 0,
      max_oov_disparity: 0,
      max_token_disparity: 0,
    };

    const groupAccuracies = [];
    const groupOOVRates = [];
    const groupTokenCounts = [];

    // Evaluate each group
    for (const [groupName, groupData] of Object.entries(groups)) {
      console.log(`  Analyzing ${groupData.label}…`);

      const tokenMetrics = computeTokenizationMetrics(groupData.words, merges, vocab);

      // Train simple classifiers for sentiment and toxicity
      const sentimentModel = trainSimpleClassifier(groupData.words, SENTIMENT_LABELS);
      const toxicityModel = trainSimpleClassifier(groupData.words, TOXICITY_LABELS);

      const sentimentAcc = evaluateClassifierOnGroup(groupData.words, merges, sentimentModel);
      const toxicityAcc = evaluateClassifierOnGroup(groupData.words, merges, toxicityModel);

      const groupMetrics = {
        group: groupName,
        label: groupData.label,
        script: groupData.script,
        sample_size: groupData.words.length,
        oov_rate: tokenMetrics.oov_rate.toFixed(4),
        avg_tokens_per_word: tokenMetrics.avg_tokens_per_word.toFixed(2),
        token_length_std: tokenMetrics.token_length_variance.toFixed(2),
        segmentation_consistency_pct: tokenMetrics.segmentation_consistency.toFixed(1),
        sentiment_classifier_accuracy: sentimentAcc.toFixed(4),
        toxicity_classifier_accuracy: toxicityAcc.toFixed(4),
        combined_model_accuracy: ((sentimentAcc + toxicityAcc) / 2).toFixed(4),
      };

      biasMetricsForVocab.groups[groupName] = groupMetrics;

      groupAccuracies.push(parseFloat(groupMetrics.combined_model_accuracy));
      groupOOVRates.push(parseFloat(groupMetrics.oov_rate));
      groupTokenCounts.push(parseFloat(groupMetrics.avg_tokens_per_word));

      console.log(`    OOV rate: ${groupMetrics.oov_rate} | Avg tokens: ${groupMetrics.avg_tokens_per_word}`);
      console.log(`    Model acc: ${groupMetrics.combined_model_accuracy}`);
    }

    // Compute disparate impact ratio (performance gap)
    const minAcc = Math.min(...groupAccuracies);
    const maxAcc = Math.max(...groupAccuracies);
    biasMetricsForVocab.disparate_impact_ratio = minAcc / Math.max(maxAcc, 0.001);
    biasMetricsForVocab.max_oov_disparity = Math.max(...groupOOVRates) / Math.max(...groupOOVRates, 0.001);
    biasMetricsForVocab.max_token_disparity = Math.max(...groupTokenCounts) / Math.min(...groupTokenCounts, 1);
    biasMetricsForVocab.performance_gap_pct = ((maxAcc - minAcc) * 100).toFixed(2);

    allBiasMetrics.push(biasMetricsForVocab);
    disparateImpactAnalysis.push({
      vocab_size: vocabSize,
      min_group_accuracy: minAcc.toFixed(4),
      max_group_accuracy: maxAcc.toFixed(4),
      disparate_impact_ratio: biasMetricsForVocab.disparate_impact_ratio.toFixed(4),
      performance_gap_pct: biasMetricsForVocab.performance_gap_pct,
    });

    console.log(`  ✓ Disparate impact ratio: ${biasMetricsForVocab.disparate_impact_ratio.toFixed(4)}`);
    console.log(`  ✓ Max OOV disparity: ${biasMetricsForVocab.max_oov_disparity.toFixed(4)}`);
  }

  // ── Write outputs ──────────────────────────────────────────────────────
  console.log(`\n${"=".repeat(70)}`);
  console.log("WRITING OUTPUTS…");

  writeJSON(path.join(OUT_BASE, "bias_metrics.json"), allBiasMetrics);
  writeJSON(
    path.join(OUT_BASE, "disparity_impact.json"),
    { analysis: disparateImpactAnalysis, groups: Object.keys(groups) }
  );

  // CSV output for bias metrics
  const csvRows = allBiasMetrics.map(m => {
    const groupNames = Object.keys(m.groups);
    const eng = m.groups.english?.oov_rate || "N/A";
    const hin = m.groups.hindi?.oov_rate || "N/A";
    const mix = m.groups.codemixed?.oov_rate || "N/A";
    return {
      vocab_size: m.vocab_size,
      english_oov: eng,
      hindi_oov: hin,
      codemixed_oov: mix,
      di_ratio: m.disparate_impact_ratio.toFixed(4),
      max_oov_disparity: m.max_oov_disparity.toFixed(4),
      perf_gap_pct: m.performance_gap_pct,
    };
  });
  const csvHeader = Object.keys(csvRows[0]).join(",");
  const csvLines = csvRows.map(r => Object.values(r).join(","));
  writeLines(path.join(OUT_BASE, "bias_metrics.csv"), [csvHeader, ...csvLines]);

  console.log(`✓ Bias metrics: bias_metrics.json, bias_metrics.csv`);
  console.log(`✓ Disparate impact: disparity_impact.json`);
  console.log(`\n✓ All outputs written to: ${OUT_BASE}\n`);

  return { allBiasMetrics, groups };
}



// ── Main Entry Point ───────────────────────────────────────────────────────
if (require.main === module) {
  const t0 = Date.now();
  runFairnessAnalysis();
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`Completed in ${elapsed}s\n`);
}

module.exports = { runFairnessAnalysis };
