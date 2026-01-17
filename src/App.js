import React, {useState} from "react";
import Tesseract from "tesseract.js";
import './index.css';

function App()
{
  const [image, setImage] = useState(null);
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);

  const Image_Upload = (e) => 
  {
    setImage(e.target.files[0]);
  };

  const text_from_image = () =>
  {
    if(!image) return;

    setLoading(true);

    Tesseract.recognize(image, "eng+hin")
    .then((result) => 
    {
      const extracedText = result.data.text;
      setText(extracedText);
      setLoading(false);
    });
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

  return(
    <div className="container">
      <h1>OCR Image to Text</h1>

      <input type="file" accept="image/*" onChange={Image_Upload} />
      <button onClick={text_from_image}>Extract Text</button>

      {loading && <p>Proccessing Image...</p>}

      {text && 
      <>
        <h2>Extracted Text</h2>
        <textarea value ={text} readOnly/>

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