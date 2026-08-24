import { Send, RotateCcw } from "lucide-react";

function ModerationInput({
  text,
  setText,
  loading,
  onModerate,
}) {
  const maxLength = 5000;

  const handleKeyDown = (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      onModerate();
    }
  };

  const clearText = () => {
    setText("");
  };

  return (
    <div className="input-content">
      <div className="textarea-wrapper">
        <textarea
          value={text}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={handleKeyDown}
          maxLength={maxLength}
          placeholder="Paste or type the content you want to analyze..."
          disabled={loading}
        />

        <div className="textarea-bottom">
          <span>
            {text.length.toLocaleString()} / {maxLength.toLocaleString()}
          </span>

          {text && (
            <button
              className="clear-text"
              onClick={clearText}
              disabled={loading}
            >
              <RotateCcw size={13} />
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="input-actions">
        <span className="keyboard-hint">
          ⌘ + Enter to analyze
        </span>

        <button
          className="moderate-button"
          onClick={onModerate}
          disabled={loading || !text.trim()}
        >
          {loading ? (
            <>
              <span className="spinner" />
              Analyzing...
            </>
          ) : (
            <>
              Moderate Content
              <Send size={17} />
            </>
          )}
        </button>
      </div>
    </div>
  );
}

export default ModerationInput;