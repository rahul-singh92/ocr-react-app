import { useState, useEffect } from "react";
import Tesseract from "tesseract.js";
import './index.css';

function App() {
  const [image, setImage] = useState([]);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [dictionary, setDictionary] = useState(new Set());
  const [algorithm, setAlgorithm] = useState("hamming");
  const [highlightedText, setHighlightedText] = useState("");
  const [spellResults, setSpellResults] = useState([]);

  const Image_Upload = (e) => {
    setImage([...e.target.files]);
  };

  const hammingDistance = (a, b) => {
    if (a.length !== b.length) return Infinity;

    let dist = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) dist++;
    }
    return dist;
  };

  const lcsDistance = (a, b) => {
    const m = a.length;
    const n = b.length;

    const dp = Array(m + 1).fill(0).map(() => Array(n + 1).fill(0));

    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        if (a[i - 1] === b[j - 1]) {
          dp[i][j] = dp[i - 1][j - 1] + 1;
        }
        else {
          dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
        }
      }
    }
    const lcsLength = dp[m][n];
    return m + n - 2 * lcsLength;
  };

  const levenshteinDistance = (a, b) => {
    const m = a.length;
    const n = b.length;

    const dp = Array(m + 1)
      .fill(0)
      .map(() => Array(n + 1).fill(0));

    for (let i = 0; i <= m; i++) dp[i][0] = i;
    for (let j = 0; j <= n; j++) dp[0][j] = j;

    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        if (a[i - 1] === b[j - 1]) {
          dp[i][j] = dp[i - 1][j - 1];
        } else {
          dp[i][j] =
            1 +
            Math.min(
              dp[i - 1][j],     // deletion
              dp[i][j - 1],     // insertion
              dp[i - 1][j - 1]  // substitution
            );
        }
      }
    }

    return dp[m][n];
  };

  const jaroDistance = (a, b) => {
    if (a === b) return 0;

    const len1 = a.length;
    const len2 = b.length;

    const matchDistance = Math.floor(Math.max(len1, len2) / 2) - 1;

    const aMatches = new Array(len1).fill(false);
    const bMatches = new Array(len2).fill(false);

    let matches = 0;
    let transpositions = 0;

    for (let i = 0; i < len1; i++) {
      const start = Math.max(0, i - matchDistance);
      const end = Math.min(i + matchDistance + 1, len2);

      for (let j = start; j < end; j++) {
        if (bMatches[j]) continue;
        if (a[i] !== b[j]) continue;

        aMatches[i] = true;
        bMatches[j] = true;
        matches++;
        break;
      }
    }

    if (matches === 0) return Infinity;

    let k = 0;

    for (let i = 0; i < len1; i++) {
      if (!aMatches[i]) continue;

      while (!bMatches[k]) k++;

      if (a[i] !== b[k]) transpositions++;

      k++;
    }

    transpositions /= 2;

    const jaro =
      (matches / len1 +
        matches / len2 +
        (matches - transpositions) / matches) /
      3;

    return 1 - jaro;
  };

  useEffect(() => {
    const loadDictionary = async () => {
      const eng = await fetch("/dictionary_eng.txt").then(r => r.text());
      const hin = await fetch("/dictionary_hin.txt").then(r => r.text());

      const words = (eng + "\n" + hin).split(/\r?\n/).map(w => w.trim().split("/")[0].toLowerCase()).filter(Boolean);
      setDictionary(new Set(words));
    }

    loadDictionary();
  }, []);

  const text_from_image = async () => {
    if (image.length === 0) return;

    setLoading(true);

    let combinedText = "";

    for (let img of image) {
      const result = await Tesseract.recognize(img, "eng+hin");
      combinedText += result.data.text + "\n\n";
    }

    setText(combinedText);
    setHighlightedText("");
    setLoading(false);
  };

  const text_char = (text) => {
    if (!text || typeof text !== "string") {
      return {
        characters: 0,
        words: 0,
        sentences: 0,
        averageWordLength: 0,
      };
    }
    const clean_text = text.replace(/\s+/g, " ").trim();

    const character = clean_text.length;

    const words = clean_text.split(" ").filter(Boolean).length;

    const sentece = clean_text.split(/[.!?।।]+/).filter(Boolean).length;

    const total_worfd_length = clean_text.split(" ").filter(Boolean).reduce(
      (sum, word) => sum + word.length,
      0
    );

    const avg_length = words ? (total_worfd_length / words).toFixed(2) : 0;

    return {
      character,
      words,
      sentece,
      avg_length,
    };
  };

  const segmentWord = (word) => {

    for (let i = word.length - 1; i > 0; i--) {

      const prefix = word.slice(0, i);
      const suffix = word.slice(i);

      if (dictionary.has(prefix)) {
        return {
          prefix,
          suffix
        };
      }

    }

    return null;
  };

  const processSpellCheck = (inputText) => {

    if (!inputText) return "";

    const words = inputText.split(/(\s+)/);

    let results = [];

    const checked = words.map(word => {

      if (/^\s+$/.test(word)) return word;

      const cleanWord = word.replace(/[^\p{L}]/gu, "").toLowerCase();
      if (!cleanWord) return word;

      if (dictionary.has(cleanWord)) {
        return `<span>${word}</span>`;
      }

      let bestMatch = "";
      let bestScore = Infinity;

      dictionary.forEach(dictWord => {

        if (Math.abs(dictWord.length - cleanWord.length) > 3) return;

        let score;

        if (algorithm === "hamming")
          score = hammingDistance(cleanWord, dictWord);

        else if (algorithm === "lcs")
          score = lcsDistance(cleanWord, dictWord);

        else if (algorithm === "levenshtein")
          score = levenshteinDistance(cleanWord, dictWord);

        else if (algorithm === "jaro")
          score = jaroDistance(cleanWord, dictWord);

        else if (algorithm === "all") {
          const h = hammingDistance(cleanWord, dictWord);
          const l = lcsDistance(cleanWord, dictWord);
          const lev = levenshteinDistance(cleanWord, dictWord);
          const j = jaroDistance(cleanWord, dictWord);

          score = Math.min(h, l, lev, j);
        }

        if (score < bestScore) {
          bestScore = score;
          bestMatch = dictWord;
        }

      });

      results.push({
        wrong: cleanWord,
        suggestion: bestMatch,
        score: bestScore
      });

      return `<span class="wrong">${word}</span>`;
    });

    setSpellResults(results);

    return checked.join("");
  };

  const checkSpelling = () => {
    if (!text) return;

    const correctedText = processSpellCheck(text);
    setHighlightedText(correctedText);
  };

  const stats = text_char(text);

  const downloadDoc = () => {
    if (!text) return;

    const blob = new Blob(
      [
        `<html>
        <head><meta charset="utf-8"></head>
        <body><pre>${text}</pre></body>
      </html>`
      ],
      { type: "application/msword" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "Extracted_Text.doc";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="container">
      <h1>OCR Image to Text</h1>

      <input type="file" accept="image/*" multiple onChange={Image_Upload} />
      <button onClick={text_from_image}>Extract Text</button>
      <button onClick={checkSpelling}>Check Spelling</button>
      {loading && <p>Proccessing Image...</p>}
      <div style={{ marginTop: "10px" }}>
        <button onClick={downloadDoc}>Download DOC</button>
      </div>

      <select
        value={algorithm}
        onChange={(e) => setAlgorithm(e.target.value)}
      >
        <option value="hamming">Hamming Distance</option>
        <option value="lcs">LCS</option>
        <option value="levenshtein">Levenshtein</option>
        <option value="jaro">Jaro</option>
        <option value="all">All Algorithms</option>
      </select>

      {text &&
        <>
          <h2>Extracted Text</h2>
          <div className="textBox">
            {highlightedText ? (
              <div dangerouslySetInnerHTML={{ __html: highlightedText }} />
            ) : (
              <pre>{text}</pre>
            )}
          </div>

          <h2>Text Analysis</h2>
          <ul>
            <li>Characters: {stats.character}</li>
            <li>Words: {stats.words}</li>
            <li>Sentence: {stats.sentece}</li>
            <li>Average Length: {stats.avg_length}</li>
          </ul>
        </>
      }
      {spellResults.length > 0 && (
        <>
          <h2>Spell Check Results</h2>

          <table border="1" cellPadding="5">
            <thead>
              <tr>
                <th>Wrong Word</th>
                <th>Best Match</th>
                <th>Distance Score</th>
              </tr>
            </thead>

            <tbody>
              {spellResults.map((item, index) => (
                <tr key={index}>
                  <td>{item.wrong}</td>
                  <td>{item.suggestion}</td>
                  <td>{item.score}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}

export default App;