const fs   = require("fs");
const path = require("path");

const MAX_WORDS_FOR_TRAINING   = 800;
const BENCHMARK_SAMPLES        = 500;
const BATCH_SIZES              = [1, 4, 8, 16, 32];
const ROOT                     = path.resolve(__dirname, "..");
const DATA_DIR                 = path.join(ROOT, "data");
const OUT_BASE                 = path.join(ROOT, "outputs", "edge_device");

// 1. Hash Map Lookup (baseline)
class HashMapVocab {
  constructor(vocab) {
    this.name = "HashMap";
    this.vocab = new Map(vocab.map((v, i) => [v, i]));
    this.memoryBytes = this.vocab.size * 50; // rough estimate
  }

  lookup(token) {
    return this.vocab.has(token) ? this.vocab.get(token) : -1;
  }

  contains(token) {
    return this.vocab.has(token);
  }

  getSize() {
    return this.vocab.size;
  }

  getMemoryMB() {
    return (this.memoryBytes / 1024 / 1024).toFixed(2);
  }
}

// 2. Trie Structure (memory-efficient for character sequences)
class TrieVocab {
  constructor(vocab) {
    this.name = "Trie";
    this.root = {};
    this.index = 0;

    for (const token of vocab) {
      let node = this.root;
      for (let i = 0; i < token.length; i++) {
        const ch = token[i];
        if (!node[ch]) node[ch] = {};
        node = node[ch];
      }
      node.$id = this.index++;
    }
    this.tokenCount = this.index;
    this.memoryBytes = JSON.stringify(this.root).length;
  }

  lookup(token) {
    let node = this.root;
    for (let i = 0; i < token.length; i++) {
      const ch = token[i];
      if (!node[ch]) return -1;
      node = node[ch];
    }
    return node.$id !== undefined ? node.$id : -1;
  }

  contains(token) {
    return this.lookup(token) !== -1;
  }

  getSize() {
    return this.tokenCount;
  }

  getMemoryMB() {
    return (this.memoryBytes / 1024 / 1024).toFixed(2);
  }
}

// 3. Flat Array + Binary Search (cache-friendly, sorted)
class BinarySearchVocab {
  constructor(vocab) {
    this.name = "BinarySearch";
    this.tokens = Array.from(vocab).sort();
    this.idMap = new Map(this.tokens.map((t, i) => [t, i]));
    this.memoryBytes = JSON.stringify(this.tokens).length;
  }

  lookup(token) {
    // Binary search
    let lo = 0, hi = this.tokens.length - 1;
    while (lo <= hi) {
      const mid = Math.floor((lo + hi) / 2);
      const cmp = this.tokens[mid].localeCompare(token);
      if (cmp === 0) return mid;
      if (cmp < 0) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  }

  contains(token) {
    return this.lookup(token) !== -1;
  }

  getSize() {
    return this.tokens.length;
  }

  getMemoryMB() {
    return (this.memoryBytes / 1024 / 1024).toFixed(2);
  }
}

// ─── Tokenizer Implementations ────────────────────────────────────────────

class EdgeTokenizer {
  constructor(merges, vocabStructure) {
    this.merges = merges;
    this.vocab = vocabStructure;
    this.mergeCount = merges.length;
  }

  tokenize(text) {
    // Simple BPE tokenization
    const words = text.toLowerCase().split(/\s+/);
    const allTokens = [];

    for (const word of words) {
      if (!word) continue;
      
      let tokens = this._wordToTokens(word);
      
      // Apply BPE merges
      for (const merge of this.merges) {
        const [a, b] = merge.split(" ");
        const merged = a + b;
        const out = [];
        let i = 0;
        while (i < tokens.length) {
          if (i < tokens.length - 1 && tokens[i] === a && tokens[i + 1] === b) {
            out.push(merged);
            i += 2;
          } else {
            out.push(tokens[i]);
            i++;
          }
        }
        tokens = out;
      }

      allTokens.push(...tokens);
    }

    return allTokens;
  }

  _wordToTokens(word) {
    const tokens = [];
    for (const ch of word) {
      tokens.push(ch);
    }
    tokens.push("</w>");
    return tokens;
  }

  batchTokenize(texts, batchSize = 1) {
    // Process multiple texts and return per-text tokens
    const results = [];
    for (let i = 0; i < texts.length; i += batchSize) {
      const batch = texts.slice(i, i + batchSize);
      for (const text of batch) {
        results.push(this.tokenize(text));
      }
    }
    return results;
  }
}

// ─── Helpers ──────────────────────────────────────────────────────────────
function readLines(filePath) {
  const raw = fs.readFileSync(filePath, "utf8");
  return raw.split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
}

function isEnglishWord(w) { return /^[a-zA-Z]+$/.test(w); }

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

function percentile(arr, p) {
  if (arr.length === 0) return 0;
  const sorted = arr.slice().sort((a, b) => a - b);
  const idx = Math.ceil(sorted.length * p / 100) - 1;
  return sorted[Math.max(0, idx)];
}

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ─── Latency Benchmarking ─────────────────────────────────────────────────

function benchmarkLookup(vocabStructure, testTokens, warmupCount = 100) {
  // Warmup
  for (let i = 0; i < warmupCount; i++) {
    vocabStructure.lookup(testTokens[i % testTokens.length]);
  }

  const times = [];
  for (let i = 0; i < testTokens.length; i++) {
    const t0 = process.hrtime.bigint();
    vocabStructure.lookup(testTokens[i]);
    const t1 = process.hrtime.bigint();
    times.push(Number(t1 - t0) / 1000); // conversion to microseconds
  }

  return {
    name: vocabStructure.name,
    avg_latency_us: avg(times).toFixed(2),
    p50_latency_us: percentile(times, 50).toFixed(2),
    p95_latency_us: percentile(times, 95).toFixed(2),
    p99_latency_us: percentile(times, 99).toFixed(2),
    max_latency_us: Math.max(...times).toFixed(2),
    throughput_kops: ((testTokens.length / avg(times)) * 1000).toFixed(2),
    memory_mb: vocabStructure.getMemoryMB(),
  };
}

function benchmarkTokenization(tokenizer, texts, repetitions = 5) {
  const times = [];

  for (let rep = 0; rep < repetitions; rep++) {
    for (const text of texts) {
      const t0 = process.hrtime.bigint();
      tokenizer.tokenize(text);
      const t1 = process.hrtime.bigint();
      times.push(Number(t1 - t0) / 1000); // microseconds
    }
  }

  return {
    avg_latency_us: avg(times).toFixed(2),
    p50_latency_us: percentile(times, 50).toFixed(2),
    p95_latency_us: percentile(times, 95).toFixed(2),
    p99_latency_us: percentile(times, 99).toFixed(2),
    throughput_docs_per_sec: ((times.length / avg(times)) * 1e6).toFixed(0),
  };
}

function runInferenceE2E(tokenizer, text, device = null) {
  // Step 1: Tokenization
  const t1 = process.hrtime.bigint();
  const tokens = tokenizer.tokenize(text);
  const t2 = process.hrtime.bigint();
  let tokenizeTime = Number(t2 - t1) / 1000; // microseconds

  // Step 2: (Mock) Embedding lookup
  const t3 = process.hrtime.bigint();
  const embeddings = tokens.map(t => Math.random()); // mock
  const t4 = process.hrtime.bigint();
  let embeddingTime = Number(t4 - t3) / 1000;

  // Step 3: (Mock) Neural network forward pass
  const t5 = process.hrtime.bigint();
  const output = embeddings.reduce((a, b) => a + b, 0) / embeddings.length; // mock
  const t6 = process.hrtime.bigint();
  let inferenceTime = Number(t6 - t5) / 1000;

  // Apply device simulation multipliers
  if (device) {
    tokenizeTime *= device.cpu_multiplier;
    embeddingTime *= device.cpu_multiplier;
    inferenceTime *= device.cpu_multiplier;
  }

  const totalTime = tokenizeTime + embeddingTime + inferenceTime;

  return {
    text_length: text.length,
    token_count: tokens.length,
    tokenize_us: tokenizeTime.toFixed(2),
    embedding_us: embeddingTime.toFixed(2),
    inference_us: inferenceTime.toFixed(2),
    total_e2e_us: totalTime.toFixed(2),
    breakdownPercent: {
      tokenize: ((tokenizeTime / totalTime) * 100).toFixed(1),
      embedding: ((embeddingTime / totalTime) * 100).toFixed(1),
      inference: ((inferenceTime / totalTime) * 100).toFixed(1),
    },
  };
}

// ─── Main Edge Device Analysis ─────────────────────────────────────────────

function runEdgeDeviceAnalysis() {
  console.log("\n" + "=".repeat(70));
  console.log("EDGE DEVICE TOKENIZER OPTIMIZATION & BENCHMARKING");
  console.log("=".repeat(70));

  fs.mkdirSync(OUT_BASE, { recursive: true });

  // Load BPE model from previous runs
  const bpePath = path.join(ROOT, "outputs", "bpe", "english", "bpe_2000_merges.txt");
  if (!fs.existsSync(bpePath)) {
    console.error(`  ✗ BPE model not found at ${bpePath}`);
    console.error("  Please run bpe_train.js first");
    return;
  }

  const mergesRaw = readLines(bpePath);
  const merges = mergesRaw.slice(0, 200); // use first 200 for speed
  console.log(`\n✓ Loaded ${merges.length} BPE merges`);

  // Load vocabulary
  const vocabPath = path.join(ROOT, "outputs", "bpe", "english", "bpe_2000_vocab.txt");
  const vocabRaw = readLines(vocabPath);
  const vocab = vocabRaw.slice(0, 500); // subset for edge device
  console.log(`✓ Loaded ${vocab.length} vocabulary tokens`);

  // Generate test data
  const engFile = path.join(DATA_DIR, "dictionary_eng.txt");
  let words = readLines(engFile).filter(isEnglishWord);
  if (words.length > MAX_WORDS_FOR_TRAINING) {
    words = shuffle(words).slice(0, MAX_WORDS_FOR_TRAINING);
  }
  const testTexts = words.slice(0, BENCHMARK_SAMPLES).map(w => w.repeat(Math.floor(Math.random() * 3) + 1));
  console.log(`✓ Generated ${testTexts.length} test texts`);

  // ────────────────────────────────────────────────────────────────────────
  // 1. VOCABULARY LOOKUP STRUCTURE COMPARISON
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("VOCABULARY LOOKUP STRUCTURE ANALYSIS");
  console.log(`${"─".repeat(70)}`);

  const vocabStructures = [
    new HashMapVocab(vocab),
    new TrieVocab(vocab),
    new BinarySearchVocab(vocab),
  ];

  const lookupBenchmarks = [];
  const testTokens = vocab.slice(0, 100).concat(["__OOV__", "unknown"]); // mix of found and not found

  for (const structure of vocabStructures) {
    console.log(`\n  Benchmarking ${structure.name}…`);
    const bench = benchmarkLookup(structure, testTokens, 50);
    lookupBenchmarks.push(bench);
    console.log(`    Avg latency: ${bench.avg_latency_us} µs`);
    console.log(`    Throughput: ${bench.throughput_kops} kops/sec`);
    console.log(`    Memory: ${bench.memory_mb} MB`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // 2. TOKENIZATION LATENCY BENCHMARKING
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("TOKENIZATION LATENCY BENCHMARKING");
  console.log(`${"─".repeat(70)}`);

  const tokenizationBenches = [];

  for (const structure of vocabStructures) {
    console.log(`\n  Tokenizer with ${structure.name}…`);
    const tokenizer = new EdgeTokenizer(merges, structure);
    const bench = benchmarkTokenization(tokenizer, testTexts.slice(0, 50), 3);
    tokenizationBenches.push({
      structure: structure.name,
      ...bench,
    });
    console.log(`    Avg latency: ${bench.avg_latency_us} µs/doc`);
    console.log(`    P95 latency: ${bench.p95_latency_us} µs/doc`);
    console.log(`    Throughput: ${bench.throughput_docs_per_sec} docs/sec`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // 3. BATCH PROCESSING OPTIMIZATION
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("BATCH PROCESSING THROUGHPUT ANALYSIS");
  console.log(`${"─".repeat(70)}`);

  const batchBenches = [];
  const hashTokenizer = new EdgeTokenizer(merges, new HashMapVocab(vocab));

  for (const batchSize of BATCH_SIZES) {
    console.log(`  Batch size ${batchSize}…`);
    const t0 = process.hrtime.bigint();
    hashTokenizer.batchTokenize(testTexts.slice(0, 100), batchSize);
    const t1 = process.hrtime.bigint();
    const timeMs = Number(t1 - t0) / 1e6;
    const throughput = (100 / (timeMs / 1000)).toFixed(0);
    
    batchBenches.push({
      batch_size: batchSize,
      time_ms: timeMs.toFixed(2),
      throughput_docs_per_sec: throughput,
    });
    console.log(`    Throughput: ${throughput} docs/sec`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // 4. DEVICE SIMULATION (Mobile/Edge)
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("END-TO-END INFERENCE PIPELINE (DEVICE SIMULATION)");
  console.log(`${"─".repeat(70)}`);

  const devices = [
    { name: "Desktop (CPU)", memory_mb: 8000, cpu_multiplier: 1.0 },
    { name: "Mobile (Android)", memory_mb: 1024, cpu_multiplier: 2.2 },
    { name: "IoT/Edge", memory_mb: 256, cpu_multiplier: 3.5 },
    { name: "Embedded MCU", memory_mb: 32, cpu_multiplier: 5.0 },
  ];

  const e2eResults = [];
  const sampleText = testTexts[0];

  for (const device of devices) {
    console.log(`\n  ${device.name}…`);
    const result = runInferenceE2E(hashTokenizer, sampleText, device);
    e2eResults.push({ device: device.name, ...result });
    console.log(`    Total E2E: ${result.total_e2e_us} µs`);
    console.log(`    Latency breakdown: Tokenize ${result.breakdownPercent.tokenize}% | ` +
                `Embed ${result.breakdownPercent.embedding}% | ` +
                `Infer ${result.breakdownPercent.inference}%`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // 5. MEMORY PROFILE
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("MEMORY FOOTPRINT ANALYSIS");
  console.log(`${"─".repeat(70)}`);

  const memoryProfile = [];
  for (const structure of vocabStructures) {
    const mergesEstimate = (merges.length * 30); // rough estimate per merge string
    const tokenizatoreEstimate = mergesEstimate + (structure.memoryBytes || 0);
    
    memoryProfile.push({
      structure: structure.name,
      vocab_memory_mb: structure.getMemoryMB(),
      merges_memory_estimate_kb: (mergesEstimate / 1024).toFixed(2),
      total_tokenizer_estimate_mb: (tokenizatoreEstimate / 1024 / 1024).toFixed(2),
    });
    console.log(`  ${structure.name}: ${structure.getMemoryMB()} MB (vocab)`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // Write Outputs
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"=".repeat(70)}`);
  console.log("WRITING OUTPUTS…");

  const benchmarkData = {
    vocabulary_lookup: lookupBenchmarks,
    tokenization: tokenizationBenches,
    batching: batchBenches,
    e2e_inference: e2eResults,
    memory_profile: memoryProfile,
  };
  writeJSON(path.join(OUT_BASE, "performance_benchmarks.json"), benchmarkData);

  // CSV format for lookup structures
  const csvRows = lookupBenchmarks.map(b => ({
    structure: b.name,
    avg_latency_us: b.avg_latency_us,
    p95_latency_us: b.p95_latency_us,
    p99_latency_us: b.p99_latency_us,
    throughput_kops: b.throughput_kops,
    memory_mb: b.memory_mb,
  }));
  const csvHeader = Object.keys(csvRows[0]).join(",");
  const csvLines = csvRows.map(r => Object.values(r).join(","));
  writeLines(path.join(OUT_BASE, "lookup_structures.csv"), [csvHeader, ...csvLines]);

  // CSV for E2E results
  const e2eCSVRows = e2eResults.map(r => ({
    device: r.device,
    token_count: r.token_count,
    total_e2e_us: r.total_e2e_us,
    tokenize_pct: r.breakdownPercent.tokenize,
  }));
  const e2eCSVHeader = Object.keys(e2eCSVRows[0]).join(",");
  const e2eCSVLines = e2eCSVRows.map(r => Object.values(r).join(","));
  writeLines(path.join(OUT_BASE, "e2e_device_profiling.csv"), [e2eCSVHeader, ...e2eCSVLines]);

  // Comparison JSON
  const comparisonData = {
    lookup_structures: lookupBenchmarks.map(b => ({
      structure: b.name,
      efficiency_score: (1.0 / (parseFloat(b.avg_latency_us) / 1000)).toFixed(2),
      memory_footprint: b.memory_mb,
      recommendation: b.name === "HashMap" ? "Best throughput" :
                     b.name === "Trie" ? "Best memory" : "Cache-friendly"
    })),
    best_structure_for_edge: "HashMap (lowest latency) or Trie (lowest memory)",
  };
  writeJSON(path.join(OUT_BASE, "lookup_structure_comparison.json"), comparisonData);

  console.log(`✓ Performance benchmarks: performance_benchmarks.json`);
  console.log(`✓ Lookup comparison: lookup_structure_comparison.json`);
  console.log(`\n✓ All outputs written to: ${OUT_BASE}\n`);

  return benchmarkData;
}

// ─── Main Entry Point ────────────────────────────────────────────────────

if (require.main === module) {
  const t0 = Date.now();
  runEdgeDeviceAnalysis();
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`Completed in ${elapsed}s\n`);
}

module.exports = { runEdgeDeviceAnalysis };
