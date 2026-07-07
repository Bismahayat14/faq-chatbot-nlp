"""
preprocess.py
=============
This module contains all the text preprocessing logic used by the FAQ chatbot.

WHY DO WE NEED PREPROCESSING?
------------------------------
Computers cannot directly understand raw human text. Before we can compare
two questions (e.g. the user's question vs. a stored FAQ question), we need
to clean and normalize the text so that:

    "How do I TRACK my order??"
and
    "how can i track my order"

are treated as being about the same thing, even though they are written
differently. This is the job of preprocessing.

Steps performed here:
    1. Lowercasing        -> "Track" and "track" become the same word.
    2. Tokenization        -> Split a sentence into individual words ("tokens").
    3. Punctuation removal  -> "order?" becomes "order".
    4. Stop word removal    -> Remove common words ("the", "is", "a") that
                                carry little meaning for similarity matching.
    5. Lemmatization        -> Reduce words to their base/dictionary form
                                ("tracking" -> "track", "orders" -> "order").
"""

import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def download_nltk_resources() -> None:
    """
    Downloads the NLTK resources required for preprocessing, if they are not
    already present on the machine.

    Why: NLTK ships with many optional datasets (tokenizers, stopword lists,
    lemmatizer dictionaries) that are NOT installed automatically with the
    library. We must download them once before we can use them.

    This function is safe to call multiple times -- if a resource is already
    downloaded, NLTK will simply skip it.
    """
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]

    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            print(f"[setup] Downloading NLTK resource: {download_name} ...")
            nltk.download(download_name, quiet=True)


# Run the resource check once when this module is first imported.
download_nltk_resources()

# Load the English stop word list and the lemmatizer once, so we don't
# reload them every time preprocess_text() is called (this is more efficient).
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set()

LEMMATIZER = WordNetLemmatizer()


def remove_punctuation(text: str) -> str:
    """
    Removes all punctuation characters from a string.

    Example:
        "How do I track my order?" -> "How do I track my order"

    Why: Punctuation marks like '?', '!', ',' do not add semantic meaning
    for a bag-of-words / TF-IDF style comparison, so we strip them out.
    """
    translator = str.maketrans("", "", string.punctuation)
    return text.translate(translator)


def tokenize(text: str) -> list:
    """
    Splits a sentence into a list of individual words (tokens).

    Example:
        "track my order" -> ["track", "my", "order"]

    Why: TF-IDF and most NLP techniques operate on individual words,
    not on the raw sentence string.
    """
    try:
        return word_tokenize(text)
    except LookupError:
        # Fallback in case the NLTK tokenizer data isn't available:
        # a simple whitespace split still lets the chatbot function.
        return text.split()


def remove_stopwords(tokens: list) -> list:
    """
    Removes common English stop words (e.g. "the", "is", "a", "and") from
    a list of tokens.

    Why: Stop words appear very frequently in almost every sentence, so they
    don't help distinguish one FAQ from another. Removing them lets TF-IDF
    focus on the words that actually carry meaning (e.g. "track", "order").
    """
    return [token for token in tokens if token not in STOP_WORDS]


def lemmatize_tokens(tokens: list) -> list:
    """
    Reduces each token to its base dictionary form (lemma).

    Example:
        ["tracking", "orders"] -> ["tracking", "order"]... more precisely:
        "tracking" -> "tracking" (verb form kept unless POS-tagged),
        "orders"   -> "order"

    Why: This groups together different grammatical forms of the same word
    (e.g. "order", "orders", "ordered") so they are treated as one concept
    during similarity comparison.
    """
    return [LEMMATIZER.lemmatize(token) for token in tokens]


def preprocess_text(text: str) -> str:
    """
    Runs the full preprocessing pipeline on a single piece of text and
    returns a clean, space-joined string ready for TF-IDF vectorization.

    Pipeline:
        raw text -> lowercase -> remove punctuation -> tokenize
                 -> remove stopwords -> lemmatize -> join back into a string

    Args:
        text (str): The raw input text (a question).

    Returns:
        str: The cleaned and normalized text.

    Example:
        preprocess_text("How do I track my Order??")
        -> "track order"
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # Step 1: Lowercasing
    text = text.lower()

    # Step 2: Remove punctuation
    text = remove_punctuation(text)

    # Step 3: Tokenization
    tokens = tokenize(text)

    # Step 4: Remove stop words
    tokens = remove_stopwords(tokens)

    # Step 5: Lemmatization
    tokens = lemmatize_tokens(tokens)

    # Join tokens back into a single string, since TfidfVectorizer expects
    # plain strings as input (it does its own internal tokenization too).
    return " ".join(tokens)


if __name__ == "__main__":
    # Small self-test you can run directly with: python preprocess.py
    sample = "How do I TRACK my order??"
    print(f"Original : {sample}")
    print(f"Processed: {preprocess_text(sample)}")
