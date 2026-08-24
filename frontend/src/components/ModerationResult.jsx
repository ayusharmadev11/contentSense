import {
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  CircleHelp,
  RotateCcw,
} from "lucide-react";

import ScoreBars from "./ScoreBars";

function ModerationResult({
  result,
  loading,
  onClear,
}) {
  if (loading) {
    return (
      <div className="result-empty loading-result">
        <div className="large-loader">
          <div className="loader-ring" />
          <ShieldAlert size={25} />
        </div>

        <h3>Analyzing content</h3>

        <p>
          Toxic-BERT is evaluating the content across multiple toxicity
          categories.
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="result-empty">
        <div className="empty-icon">
          <CircleHelp size={25} />
        </div>

        <span className="panel-label">RESULT</span>

        <h3>Waiting for content</h3>

        <p>
          Your moderation result will appear here after you analyze a piece of
          text.
        </p>

        <div className="empty-hint">
          <span />
          Real-time AI analysis
        </div>
      </div>
    );
  }

  const label = result.label || "unknown";

  const isClean = label === "clean";

  const labelTitle = label
    .replaceAll("_", " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());

  return (
    <div className="result-content">
      <div className="result-top">
        <div>
          <span className="panel-label">RESULT</span>
          <h2>Moderation result</h2>
        </div>

        <button
          className="reset-button"
          onClick={onClear}
          title="Analyze another text"
        >
          <RotateCcw size={15} />
        </button>
      </div>

      <div className={`verdict-card ${isClean ? "clean" : "unsafe"}`}>
        <div className="verdict-icon">
          {isClean ? (
            <CheckCircle2 size={30} />
          ) : (
            <AlertTriangle size={30} />
          )}
        </div>

        <div className="verdict-information">
          <span>PRIMARY CLASSIFICATION</span>
          <strong>{labelTitle}</strong>
        </div>

        <div className="verdict-status">
          {isClean ? "SAFE" : "FLAGGED"}
        </div>
      </div>

      <div className="scores-heading">
        <div>
          <span className="panel-label">SIGNALS</span>
          <h3>Toxicity breakdown</h3>
        </div>

        <span className="score-count">
          {Object.keys(result.scores || {}).length} signals
        </span>
      </div>

      <ScoreBars scores={result.scores || {}} />
    </div>
  );
}

export default ModerationResult;