function ScoreBars({ scores }) {
  const orderedLabels = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
  ];

  const formatLabel = (label) => {
    return label
      .replaceAll("_", " ")
      .replace(/\b\w/g, (char) => char.toUpperCase());
  };

  const getScoreClass = (score) => {
    if (score >= 0.75) return "high";
    if (score >= 0.4) return "medium";
    return "low";
  };

  return (
    <div className="score-list">
      {orderedLabels.map((label) => {
        const score = Number(scores[label] || 0);
        const percentage = Math.min(score * 100, 100);

        return (
          <div className="score-row" key={label}>
            <div className="score-info">
              <span>{formatLabel(label)}</span>

              <strong>
                {(score * 100).toFixed(1)}%
              </strong>
            </div>

            <div className="score-track">
              <div
                className={`score-fill ${getScoreClass(score)}`}
                style={{
                  width: `${percentage}%`,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export default ScoreBars;
