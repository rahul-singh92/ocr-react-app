import { useState } from "react";
import Tesseract from "tesseract.js";
import './index.css';

function App() {
  const [image, setImage] = useState([]);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);

  const Image_Upload = (e) => {
    setImage([...e.target.files]);
  };

  const text_from_image = async () => {
    if (image.length === 0) return;

    setLoading(true);

    let combinedText = "";

    for (let img of image)
    {
      const result = await Tesseract.recognize(img, "eng+hin");
      combinedText += result.data.text + "\n\n";
    }

    setText(combinedText);
    setLoading(false);

    // Tesseract.recognize(image, "eng+hin")
    //   .then((result) => {
    //     const extracedText = result.data.text;
    //     setText(extracedText);
    //     setLoading(false);
    //   });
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
      {loading && <p>Proccessing Image...</p>}
      <div style={{ marginTop: "10px" }}>
        <button onClick={downloadDoc}>Download DOC</button>
      </div>

      {text &&
        <>
          <h2>Extracted Text</h2>
          <textarea value={text} readOnly />

          <h2>Text Analysis</h2>
          <ul>
            <li>Characters: {stats.character}</li>
            <li>Words: {stats.words}</li>
            <li>Sentence: {stats.sentece}</li>
            <li>Average Length: {stats.avg_length}</li>
          </ul>
        </>
      }
    </div>
  )
}

export default App;