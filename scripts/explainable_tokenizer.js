const fs   = require("fs");
const path = require("path");

const ROOT                  = path.resolve(__dirname, "..");
const DATA_DIR              = path.join(ROOT, "data");
const OUT_BASE              = path.join(ROOT, "outputs", "explainability");

// Sentiment/emotion keywords for saliency
const SENTIMENT_KEYWORDS = {
  positive: ["good", "great", "amazing", "excellent", "awesome", "brilliant", "wonderful", "love", "happy", "joy"],
  negative: ["bad", "terrible", "awful", "horrible", "hate", "sad", "poor", "worst", "evil", "wrong"],
  neutral:  ["ok", "fine", "normal", "regular", "average", "plain", "simple", "basic"],
};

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

function writeJSON(p, d)  { fs.writeFileSync(p, JSON.stringify(d, null, 2), "utf8"); }
function writeLines(p, l) { fs.writeFileSync(p, l.join("\n") + "\n", "utf8"); }

// ─── Tokenizer Implementations ────────────────────────────────────────────

// Character-level tokenization
function tokenizeCharacterLevel(text) {
  const tokens = [];
  const alignments = [];
  
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === " ") {
      tokens.push("</s>");
      alignments.push({ char: " ", charIdx: i, token: "</s>", tokenIdx: tokens.length - 1 });
    } else {
      tokens.push(char);
      alignments.push({ char, charIdx: i, token: char, tokenIdx: tokens.length - 1 });
    }
  }
  
  return { tokens, alignments };
}

// Word-level tokenization
function tokenizeWordLevel(text) {
  const words = text.split(/\s+/);
  const tokens = [];
  const alignments = [];
  
  let charIdx = 0;
  for (let w = 0; w < words.length; w++) {
    const word = words[w];
    const token = word.toLowerCase();
    tokens.push(token);
    
    for (let i = 0; i < word.length; i++) {
      alignments.push({ 
        char: word[i], 
        charIdx: charIdx + i, 
        token, 
        tokenIdx: tokens.length - 1 
      });
    }
    charIdx += word.length + 1; // +1 for space
  }
  
  return { tokens, alignments };
}

// BPE tokenization with tracking
function tokenizeBPE(text, merges, maxMerges = 50) {
  const words = text.toLowerCase().split(/\s+/);
  const tokens = [];
  const alignments = [];
  const explanations = [];
  
  let charIdx = 0;
  
  for (let wordIdx = 0; wordIdx < words.length; wordIdx++) {
    const word = words[wordIdx];
    let wordTokens = [];
    
    // Initialize with characters
    for (let i = 0; i < word.length; i++) {
      wordTokens.push({
        text: word[i],
        explanation: `char '${word[i]}' at position ${i}`,
        merged: false,
      });
    }
    
    // Apply limited BPE merges
    const appliedMerges = merges.slice(0, maxMerges);
    for (const mergeStr of appliedMerges) {
      const [a, b] = mergeStr.split(" ");
      const out = [];
      let i = 0;
      
      while (i < wordTokens.length) {
        if (i < wordTokens.length - 1 && 
            wordTokens[i].text === a && wordTokens[i + 1].text === b) {
          const merged = a + b;
          out.push({
            text: merged,
            explanation: `merged '${a}' + '${b}'`,
            merged: true,
            originalTokens: [wordTokens[i], wordTokens[i + 1]],
          });
          i += 2;
        } else {
          out.push(wordTokens[i]);
          i++;
        }
      }
      
      wordTokens = out;
    }
    
    // Add word separator
    wordTokens.push({
      text: "</w>",
      explanation: "word boundary",
      merged: false,
    });
    
    // Map to final tokens with char alignments
    for (const wtok of wordTokens) {
      tokens.push(wtok.text);
      explanations.push(wtok.explanation);
      
      // Map to original characters
      for (let i = 0; i < word.length; i++) {
        if (charIdx + i < text.length) {
          alignments.push({
            char: word[i],
            charIdx: charIdx + i,
            token: wtok.text,
            tokenIdx: tokens.length - 1,
            explanation: wtok.explanation,
          });
        }
      }
    }
    
    charIdx += word.length + 1; // +1 for space
  }
  
  return { tokens, alignments, explanations };
}

// ─── Token Saliency & Importance Analysis ────────────────────────────────

function computeTokenSaliency(tokens, text) {
  // Simulate downstream task: sentiment classification
  // Saliency = how much each token contributes to prediction
  
  const saliencyScores = [];
  const textLower = text.toLowerCase();
  
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i].toLowerCase();
    let score = 0;
    let category = "neutral";
    
    // Check against sentiment keywords
    for (const keyword of SENTIMENT_KEYWORDS.positive) {
      if (token.includes(keyword) || keyword.includes(token)) {
        score += 0.8;
        category = "positive";
        break;
      }
    }
    
    for (const keyword of SENTIMENT_KEYWORDS.negative) {
      if (token.includes(keyword) || keyword.includes(token)) {
        score -= 0.8;
        category = "negative";
        break;
      }
    }
    
    // Emphasize longer tokens (more information content)
    score += (token.length / 10) * 0.2;
    
    // Position-based importance (first and last tokens more salient)
    if (i === 0 || i === tokens.length - 1) score += 0.1;
    
    saliencyScores.push({
      token,
      token_idx: i,
      saliency_score: Math.min(1, Math.max(-1, score)),
      category,
      importance: Math.abs(score),
    });
  }
  
  return saliencyScores;
}

function computeTokenContribution(alignments, saliencies) {
  // Map token-level saliency back to character level
  const charContributions = {};
  
  for (const alignment of alignments) {
    const charKey = `${alignment.charIdx}`;
    const tokenSaliency = saliencies.find(s => s.token_idx === alignment.tokenIdx);
    
    if (!charContributions[charKey]) {
      charContributions[charKey] = {
        char: alignment.char,
        charIdx: alignment.charIdx,
        contribution: 0,
        contributors: [],
      };
    }
    
    if (tokenSaliency) {
      charContributions[charKey].contribution += tokenSaliency.saliency_score;
      charContributions[charKey].contributors.push({
        token: tokenSaliency.token,
        saliency: tokenSaliency.saliency_score,
      });
    }
  }
  
  return Object.values(charContributions);
}

// ─── Case Study Generator ──────────────────────────────────────────────────

function generateCasStudies() {
  const caseStudies = [
    {
      title: "Case Study 1: Impact of Token Boundaries on Sentiment",
      input: "This is absolutely wonderful and amazing!",
      description: "Demonstrates how token boundaries affect sentiment prediction",
      analysis: {
        charLevel: "Tokenizes each character separately, diluting sentiment signals",
        wordLevel: "Captures 'wonderful' and 'amazing' as complete units, clear sentiment",
        bpe: "Merges common subwords, efficient representation of sentiment-bearing tokens",
      },
    },
    {
      title: "Case Study 2: Handling of Unknown Words",
      input: "The neuromorphic algorithm optimized performance",
      description: "Shows how tokenizers handle rare/technical vocabulary",
      analysis: {
        charLevel: "Maintains perfect reconstruction but very verbose",
        wordLevel: "Splits on word boundaries, may miss subword patterns",
        bpe: "Can represent 'neuromorphic' as common subunits if pre-trained appropriately",
      },
    },
    {
      title: "Case Study 3: Multilingual Code-Switching",
      input: "We love namaste and samosa",
      description: "Tests tokenization of mixed English-Hindi content",
      analysis: {
        charLevel: "Universal but highly fragmented",
        wordLevel: "Simple but misses script-specific patterns",
        bpe: "Can learn script-aware subwords if trained on multilingual data",
      },
    },
    {
      title: "Case Study 4: Spelling Variations & Robustness",
      input: "Color vs colour - British and American spellings",
      description: "Evaluates robustness to spelling variations",
      analysis: {
        charLevel: "Handles both naturally at cost of more tokens",
        wordLevel: "Treats as completely different tokens, poor generalization",
        bpe: "May map both to shared root 'col' + endings, better generalization",
      },
    },
    {
      title: "Case Study 5: Technical/Scientific Text",
      input: "The pH adjustment decreased CO2 emissions",
      description: "Handling of technical abbreviations and mixed alphanumeric",
      analysis: {
        charLevel: "Preserves all information but verbose",
        wordLevel: "Treats punctuation separately from content",
        bpe: "Can solidify common patterns like 'CO2' as single tokens",
      },
    },
  ];
  
  return caseStudies;
}

function analyzeCaseStudy(text, tokenizeFunc, funcName) {
  const { tokens, alignments, explanations } = tokenizeFunc(text);
  const saliencies = computeTokenSaliency(tokens, text);
  const charContributions = computeTokenContribution(alignments, saliencies);
  
  return {
    text,
    tokenizer: funcName,
    token_count: tokens.length,
    char_count: text.length,
    compression_ratio: (text.length / tokens.length).toFixed(2),
    tokens,
    saliencies,
    char_contributions: charContributions.slice(0, 20), // first 20 chars
  };
}

// ─── Main Explainability Analysis ────────────────────────────────────────

function runExplainabilityAnalysis() {
  console.log("\n" + "=".repeat(70));
  console.log("EXPLAINABLE TOKENIZER - TRANSPARENCY & INTERPRETABILITY");
  console.log("=".repeat(70));

  fs.mkdirSync(OUT_BASE, { recursive: true });

  // Load test data
  const engFile = path.join(DATA_DIR, "dictionary_eng.txt");
  let words = readLines(engFile).filter(isEnglishWord);
  if (words.length > 100) {
    words = shuffle(words).slice(0, 100);
  }
  
  // Load BPE model
  const bpePath = path.join(ROOT, "outputs", "bpe", "english", "bpe_2000_merges.txt");
  const mergesRaw = readLines(bpePath).slice(0, 100); // limit for speed
  
  console.log(`✓ Loaded ${mergesRaw.length} BPE merges`);
  console.log(`✓ Test vocabulary: ${words.length} words`);

  // ────────────────────────────────────────────────────────────────────────
  // 1. Generate Case Studies
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("GENERATING CASE STUDIES");
  console.log(`${"─".repeat(70)}`);

  const caseStudies = generateCasStudies();
  const caseStudyAnalyses = [];

  for (const cs of caseStudies) {
    console.log(`\n  ${cs.title}`);
    console.log(`  Input: "${cs.input}"`);

    const analyses = {
      title: cs.title,
      input: cs.input,
      description: cs.description,
      predicted_analysis: cs.analysis,
      tokenizer_comparisons: [],
    };

    // Analyze with different tokenizers
    const charAnalysis = analyzeCaseStudy(cs.input, tokenizeCharacterLevel, "Character-Level");
    analyses.tokenizer_comparisons.push({
      name: "Character-Level",
      tokens: charAnalysis.tokens.slice(0, 30),
      count: charAnalysis.token_count,
      compression: charAnalysis.compression_ratio,
      top_saliencies: charAnalysis.saliencies.slice(0, 5),
    });

    const wordAnalysis = analyzeCaseStudy(cs.input, tokenizeWordLevel, "Word-Level");
    analyses.tokenizer_comparisons.push({
      name: "Word-Level",
      tokens: wordAnalysis.tokens,
      count: wordAnalysis.token_count,
      compression: wordAnalysis.compression_ratio,
      top_saliencies: wordAnalysis.saliencies.slice(0, 5),
    });

    const bpeAnalyze = (text) => tokenizeBPE(text, mergesRaw, 30);
    const bpeAnalysis = analyzeCaseStudy(cs.input, bpeAnalyze, "BPE");
    analyses.tokenizer_comparisons.push({
      name: "BPE (30 merges)",
      tokens: bpeAnalysis.tokens.slice(0, 30),
      count: bpeAnalysis.token_count,
      compression: bpeAnalysis.compression_ratio,
      top_saliencies: bpeAnalysis.saliencies.slice(0, 5),
    });

    caseStudyAnalyses.push(analyses);
    console.log(`    Character-Level: ${charAnalysis.token_count} tokens`);
    console.log(`    Word-Level: ${wordAnalysis.token_count} tokens`);
    console.log(`    BPE: ${bpeAnalysis.token_count} tokens`);
  }

  // ────────────────────────────────────────────────────────────────────────
  // 2. Generate Alignment Data for Visualization
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("GENERATING ALIGNMENT DATA");
  console.log(`${"─".repeat(70)}`);

  const alignmentExamples = [];
  const sampleTexts = [
    "amazing wonderful good",
    "terrible horrible bad",
    "The quick brown fox",
  ];

  for (const text of sampleTexts) {
    console.log(`  Processing: "${text}"`);

    const charResult = tokenizeCharacterLevel(text);
    const wordResult = tokenizeWordLevel(text);
    const bpeResult = tokenizeBPE(text, mergesRaw, 40);

    alignmentExamples.push({
      text,
      alignments: {
        "character-level": {
          tokens: charResult.tokens,
          alignments: charResult.alignments,
          saliencies: computeTokenSaliency(charResult.tokens, text),
        },
        "word-level": {
          tokens: wordResult.tokens,
          alignments: wordResult.alignments,
          saliencies: computeTokenSaliency(wordResult.tokens, text),
        },
        "bpe": {
          tokens: bpeResult.tokens,
          alignments: bpeResult.alignments,
          explanations: bpeResult.explanations,
          saliencies: computeTokenSaliency(bpeResult.tokens, text),
        },
      },
    });
  }

  // ────────────────────────────────────────────────────────────────────────
  // 3. Global Saliency Analysis
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"─".repeat(70)}`);
  console.log("GLOBAL TOKEN SALIENCY ANALYSIS");
  console.log(`${"─".repeat(70)}`);

  const testSentences = [
    "This is great and wonderful",
    "This is terrible and awful",
    "This is okay and normal",
  ];

  const globalSaliencies = [];
  for (const sent of testSentences) {
    console.log(`  Analyzing: "${sent}"`);
    const { tokens } = tokenizeBPE(sent, mergesRaw, 50);
    const saliencies = computeTokenSaliency(tokens, sent);
    globalSaliencies.push({
      text: sent,
      predictions: {
        sentiment: saliencies.some(s => s.category === "positive") ? "positive" :
                   saliencies.some(s => s.category === "negative") ? "negative" : "neutral",
      },
      top_contributors: saliencies
        .sort((a, b) => Math.abs(b.saliency_score) - Math.abs(a.saliency_score))
        .slice(0, 3),
    });
  }

  // ────────────────────────────────────────────────────────────────────────
  // Write Outputs
  // ────────────────────────────────────────────────────────────────────────

  console.log(`\n${"=".repeat(70)}`);
  console.log("WRITING OUTPUTS…");

  writeJSON(path.join(OUT_BASE, "case_studies.json"), caseStudyAnalyses);
  writeJSON(path.join(OUT_BASE, "alignment_data.json"), alignmentExamples);
  writeJSON(path.join(OUT_BASE, "saliency_analysis.json"), globalSaliencies);

  console.log(`✓ Case studies: case_studies.json`);
  console.log(`✓ Alignment data: alignment_data.json`);
  console.log(`✓ Saliency analysis: saliency_analysis.json`);
  console.log(`\n✓ All outputs written to: ${OUT_BASE}\n`);

  return { caseStudyAnalyses, alignmentExamples, globalSaliencies };
}

// ─── Main Entry Point ──────────────────────────────────────────────────

if (require.main === module) {
  const t0 = Date.now();
  runExplainabilityAnalysis();
  const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
  console.log(`Completed in ${elapsed}s\n`);
}

module.exports = { runExplainabilityAnalysis };
