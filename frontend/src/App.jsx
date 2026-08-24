import "./App.css";

import { useState } from "react";
import { ShieldCheck, Sparkles } from "lucide-react";

import Header from "./components/Header";
import ModerationInput from "./components/ModerationInput";
import ModerationResult from "./components/ModerationResult";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const moderateText = async () => {
    if (!text.trim()) {
      setError("Enter some text to analyze.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const response = await fetch("http://127.0.0.1:8000/moderate", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          text: text.trim(),
        }),
      });

      if (!response.ok) {
        throw new Error("Moderation request failed.");
      }

      const data = await response.json();

      setResult(data);
    } catch (err) {
      setError(
        "Unable to connect to the moderation API. Make sure the backend is running."
      );
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const clearResult = () => {
    setText("");
    setResult(null);
    setError("");
  };

  return (
    <div className="app-shell">
      <div className="background-glow glow-one" />
      <div className="background-glow glow-two" />

      <Header />

      <main className="main-container">
        <section className="hero-copy">
          <div className="eyebrow">
            <Sparkles size={14} />
            AI-POWERED CONTENT MODERATION
          </div>

          <h1>
            Understand content
            <span> before it becomes a problem.</span>
          </h1>

          <p>
            Analyze text with ContentSense's Toxic-BERT moderation engine and
            get an instant breakdown of harmful content signals.
          </p>
        </section>

        <section className="moderation-workspace">
          <div className="workspace-panel input-panel">
            <div className="panel-heading">
              <div>
                <span className="panel-label">INPUT</span>
                <h2>Analyze content</h2>
              </div>

              <div className="panel-icon">
                <ShieldCheck size={20} />
              </div>
            </div>

            <ModerationInput
              text={text}
              setText={setText}
              loading={loading}
              onModerate={moderateText}
            />

            {error && <div className="error-message">{error}</div>}
          </div>

          <div className="workspace-divider" />

          <div className="workspace-panel result-panel">
            <ModerationResult
              result={result}
              loading={loading}
              onClear={clearResult}
            />
          </div>
        </section>
      </main>

      <footer className="footer">
        <span>ContentSense</span>
        <span>•</span>
        <span>Toxic-BERT moderation engine</span>
      </footer>
    </div>
  );
}

export default App;