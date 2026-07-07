"""
similarity.py
=============
This module is responsible for turning text into numbers (vectorization)
and measuring how "similar" two pieces of text are (similarity matching).

WHY TF-IDF?
-----------
TF-IDF stands for "Term Frequency - Inverse Document Frequency". It is a
numeric representation of text that reflects how important a word is to a
specific document (in our case, an FAQ question) relative to a collection
of documents (all FAQ questions).

    - Term Frequency (TF): How often a word appears in a given question.
      A word that appears often in a question is likely important to it.

    - Inverse Document Frequency (IDF): How rare a word is across ALL
      questions. Words that appear in almost every question (like "order"
      if every FAQ mentions orders) are down-weighted, while rare, more
      distinctive words are up-weighted.

TF-IDF is a great fit for a retrieval-based FAQ chatbot because:
    1. It's fast and lightweight -- no GPU or large model needed.
    2. It naturally emphasizes distinctive keywords (e.g. "refund",
       "password", "shipping") that differentiate one FAQ from another.
    3. It's simple to interpret and debug, which is ideal for a learning
       project.

WHY COSINE SIMILARITY?
-----------------------
Once questions are converted into TF-IDF vectors (lists of numbers), we
need a way to measure how "close" two vectors are. Cosine similarity
measures the angle between two vectors rather than their raw distance,
which makes it ideal for text: it doesn't matter if one question is much
longer than another, only whether they "point in the same direction" in
terms of the words they use.

Mathematically, for two vectors A and B:

    cosine_similarity(A, B) = (A . B) / (||A|| * ||B||)

Where:
    - A . B      is the dot product of the two vectors
                 (multiply matching elements and sum them up).
    - ||A||      is the magnitude (length) of vector A.
    - ||B||      is the magnitude (length) of vector B.

The result ranges from -1 to 1:
    - 1   means the two texts point in exactly the same direction
          (they use the same important words in similar proportions) -> very similar.
    - 0   means the two texts share no meaningful overlap -> unrelated.
    - (In practice, since TF-IDF values are non-negative, the score for text
      will always be between 0 and 1.)
"""

from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityEngine:
    """
    Wraps scikit-learn's TfidfVectorizer and cosine_similarity so the rest
    of the chatbot can simply ask: "which FAQ is closest to this question?"
    """

    def __init__(self, corpus: List[str]):
        """
        Args:
            corpus (List[str]): A list of already-preprocessed FAQ questions.
                                 This is the "vocabulary universe" the
                                 vectorizer learns from.
        """
        # We initialize the TF-IDF vectorizer. scikit-learn handles the
        # actual TF-IDF math for us internally.
        self.vectorizer = TfidfVectorizer()

        # fit_transform() does two things at once:
        #   1. "fit"       -> learns the vocabulary (all unique words) from
        #                      the FAQ corpus and computes IDF weights.
        #   2. "transform"  -> converts each FAQ question into a TF-IDF
        #                      vector using that learned vocabulary.
        # The result is a sparse matrix of shape (num_faqs, num_unique_words).
        self.corpus = corpus
        self.faq_vectors = self.vectorizer.fit_transform(self.corpus)

    def get_best_match(self, user_question: str) -> Tuple[int, float]:
        """
        Compares a single (already preprocessed) user question against every
        FAQ question in the corpus, and returns the index of the best match
        along with its similarity score.

        Args:
            user_question (str): The preprocessed user question.

        Returns:
            Tuple[int, float]: (index_of_best_matching_faq, similarity_score)
                                If the corpus is empty, returns (-1, 0.0).
        """
        if not user_question or self.faq_vectors.shape[0] == 0:
            return -1, 0.0

        # Transform the user's question into the SAME vector space as the
        # FAQ questions. We use transform() (not fit_transform()) here
        # because we must reuse the vocabulary already learned from the
        # FAQ corpus -- otherwise the vectors wouldn't be comparable.
        user_vector = self.vectorizer.transform([user_question])

        # Compute cosine similarity between the user's vector and every
        # FAQ vector at once. This returns a 2D array of shape (1, num_faqs).
        similarity_scores = cosine_similarity(user_vector, self.faq_vectors)

        # Flatten to a 1D array of similarity scores, one per FAQ.
        scores = similarity_scores.flatten()

        # Find the index of the highest-scoring FAQ.
        best_index = int(scores.argmax())
        best_score = float(scores[best_index])

        return best_index, best_score


if __name__ == "__main__":
    # Small self-test you can run directly with: python similarity.py
    sample_corpus = [
        "track order",
        "return product",
        "payment method accept",
    ]
    engine = SimilarityEngine(sample_corpus)
    idx, score = engine.get_best_match("track order")
    print(f"Best match index: {idx}, score: {score:.3f}")
