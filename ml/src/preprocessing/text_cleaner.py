import re
import pandas as pd

def clean_text(text: str) -> str:
    """
    Clean user-generated text before ML processing.

    Operations:
    1. Convert text to lowercase
    2. Remove URLs
    3. Normalize whitespace
    """

    if not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "",
        text
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# Load the processed Jigsaw dataset
df = pd.read_csv("./data/processed/toxicity.csv")

# Apply text cleaning
df["clean_text"] = df["comment_text"].apply(clean_text)

# Save the cleaned dataset
df.to_csv(
    "./data/processed/toxicity_cleaned.csv",
    index=False
)

print(f"Saved {len(df)} rows to data/processed/toxicity_cleaned.csv")

