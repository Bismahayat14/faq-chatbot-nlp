"""
chatbot.py
==========
This module defines the FAQChatbot class, which ties together:
    - loading the FAQ dataset,
    - preprocessing (preprocess.py),
    - similarity matching (similarity.py),

into one simple, reusable object that both the CLI (main.py) and the
Streamlit UI (app.py) can use.

NLP PIPELINE OVERVIEW
----------------------
    User's raw question
            |
            v
    Preprocessing (lowercase, remove punctuation, tokenize,
                    remove stopwords, lemmatize)
            |
            v
    TF-IDF Vectorization (convert cleaned text into numeric vectors,
                           using the SAME vocabulary learned from the FAQs)
            |
            v
    Cosine Similarity (compare the user vector against every FAQ vector)
            |
            v
    Best Match Selection (pick the FAQ with the highest similarity score)
            |
            v
    Threshold Check (if the best score is too low, we don't trust the
                      match and return a fallback message instead)
            |
            v
    Answer returned to the user
"""

import json
import os
from typing import List, Dict, Optional

from preprocess import preprocess_text
from similarity import SimilarityEngine


class FAQChatbot:
    """
    A retrieval-based FAQ chatbot.

    "Retrieval-based" means the chatbot never generates new text -- it only
    ever picks the best-matching pre-written answer from its FAQ dataset.
    This makes it predictable, fast, and safe (no risk of hallucinating
    incorrect information), which is exactly why this approach is so common
    for customer-support bots.
    """

    # If the best similarity score is below this threshold, we assume none
    # of the FAQs are actually relevant enough, and we tell the user we
    # don't have an answer rather than guessing.
    DEFAULT_THRESHOLD = 0.35

    def __init__(self, data_path: str = "data/faqs.json", threshold: float = DEFAULT_THRESHOLD):
        """
        Args:
            data_path (str): Path to the JSON file containing the FAQ dataset.
            threshold (float): Minimum cosine similarity score required to
                                trust a match (between 0 and 1).
        """
        self.threshold = threshold
        self.faqs: List[Dict[str, str]] = self._load_faqs(data_path)

        # Preprocess every FAQ question once, up front, so we don't have to
        # repeat this work every time the user asks something.
        self.processed_questions: List[str] = [
            preprocess_text(faq["question"]) for faq in self.faqs
        ]

        # Build the similarity engine using the preprocessed FAQ questions
        # as its reference corpus.
        self.similarity_engine = SimilarityEngine(self.processed_questions)

    @staticmethod
    def _load_faqs(data_path: str) -> List[Dict[str, str]]:
        """
        Loads the FAQ dataset from a JSON file.

        Args:
            data_path (str): Path to the faqs.json file.

        Returns:
            List[Dict[str, str]]: A list of {"question": ..., "answer": ...} dicts.

        Raises:
            FileNotFoundError: If the dataset file does not exist.
            ValueError: If the dataset file is not valid JSON or is empty.
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Could not find FAQ dataset at '{data_path}'. "
                "Make sure data/faqs.json exists."
            )

        try:
            with open(data_path, "r", encoding="utf-8") as file:
                faqs = json.load(file)
        except json.JSONDecodeError as error:
            raise ValueError(f"The FAQ dataset file is not valid JSON: {error}")

        if not isinstance(faqs, list) or len(faqs) == 0:
            raise ValueError("The FAQ dataset must be a non-empty list of Q&A pairs.")

        for entry in faqs:
            if "question" not in entry or "answer" not in entry:
                raise ValueError(
                    "Each FAQ entry must contain both a 'question' and an 'answer' key."
                )

        return faqs

    def get_response(self, user_question: str) -> Dict[str, Optional[object]]:
        """
        Given a raw user question, finds the best matching FAQ and returns
        the answer, along with useful metadata (the matched question and
        the similarity score) for debugging or display purposes.

        Args:
            user_question (str): The user's raw, unprocessed question.

        Returns:
            dict: {
                "answer": str,               # The chatbot's answer
                "matched_question": str|None,# The FAQ question that matched (or None)
                "score": float,               # The cosine similarity score
                "matched": bool,              # Whether a confident match was found
            }
        """
        fallback_answer = "Sorry, I couldn't find a suitable answer."

        # Guard against empty input.
        if not user_question or not user_question.strip():
            return {
                "answer": "Please type a question so I can help you.",
                "matched_question": None,
                "score": 0.0,
                "matched": False,
            }

        try:
            # Step 1: Preprocess the user's question using the same pipeline
            # that was applied to the FAQ questions.
            processed_input = preprocess_text(user_question)

            # Step 2 & 3: Vectorize and compare using cosine similarity.
            best_index, best_score = self.similarity_engine.get_best_match(processed_input)

            # Step 4: Apply the similarity threshold.
            if best_index == -1 or best_score < self.threshold:
                return {
                    "answer": fallback_answer,
                    "matched_question": None,
                    "score": best_score,
                    "matched": False,
                }

            matched_faq = self.faqs[best_index]
            return {
                "answer": matched_faq["answer"],
                "matched_question": matched_faq["question"],
                "score": best_score,
                "matched": True,
            }

        except Exception as error:
            # Catch-all safety net: the chatbot should never crash on bad
            # input. Instead it reports a friendly error message.
            return {
                "answer": f"Sorry, something went wrong while processing your question ({error}).",
                "matched_question": None,
                "score": 0.0,
                "matched": False,
            }


if __name__ == "__main__":
    # Small self-test you can run directly with: python chatbot.py
    bot = FAQChatbot(data_path="data/faqs.json")
    test_questions = [
        "How can I return a product?",
        "Where is my package?",
        "Do you sell cars?",
    ]
    for question in test_questions:
        result = bot.get_response(question)
        print(f"You : {question}")
        print(f"Bot : {result['answer']} (score={result['score']:.2f})")
        print()
