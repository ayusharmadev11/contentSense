import re


def extract_features(text: str) -> dict:
    """
    Extract lightweight structured features from text.
    """

    if not isinstance(text, str):
        text = ""

    length = len(text)

    alpha_chars = [
        char for char in text
        if char.isalpha()
    ]

    uppercase_chars = [
        char for char in alpha_chars
        if char.isupper()
    ]

    caps_ratio = (
        len(uppercase_chars) / len(alpha_chars)
        if alpha_chars
        else 0.0
    )

    punctuation_count = sum(
        1
        for char in text
        if char in "!?.,;:'\"-()[]{}"
    )

    punctuation_density = (
        punctuation_count / length
        if length
        else 0.0
    )

    url_count = len(
        re.findall(
            r"https?://\S+|www\.\S+",
            text
        )
    )

    exclamation_count = text.count("!")

    return {
        "text_length": length,
        "caps_ratio": caps_ratio,
        "punctuation_density": punctuation_density,
        "url_count": url_count,
        "exclamation_count": exclamation_count,
    }