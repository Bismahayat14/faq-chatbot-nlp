# 💬 FAQ Chatbot (Retrieval-Based NLP Project)

A beginner-friendly, retrieval-based FAQ chatbot built with **Python**, **NLTK**, and **scikit-learn**.
The chatbot answers user questions about an **Online Shopping** store by matching them against a
dataset of pre-written FAQs using **TF-IDF vectorization** and **cosine similarity** — no generative
AI or external API calls involved.

---

## 📖 Project Overview

Unlike generative chatbots (like GPT-style models) which *create* new text, this chatbot is
**retrieval-based**: it only ever selects the single best-matching answer from a fixed set of
FAQs. This makes it:

- **Predictable** – it can never "hallucinate" incorrect information.
- **Fast** – no large models, no GPU required.
- **Explainable** – perfect for learning the fundamentals of classic NLP.

### How it works, in one sentence
The user's question and every stored FAQ question are cleaned up with standard NLP preprocessing,
converted into numeric TF-IDF vectors, and compared using cosine similarity — the closest match
(if it's close enough) is returned as the answer.

---

## ✨ Features

- 25-question FAQ dataset (Online Shopping topic), stored in `data/faqs.json`
- Full NLP preprocessing pipeline: lowercasing, tokenization, punctuation removal, stop-word
  removal, and lemmatization
- TF-IDF feature extraction using `scikit-learn`
- Cosine similarity-based matching with a configurable confidence threshold
- Graceful fallback ("Sorry, I couldn't find a suitable answer.") for unrelated questions
- Command-line chat interface (`main.py`)
- Bonus Streamlit web UI (`app.py`) with chat history
- Modular, documented, and easy to extend with new FAQs

---

## 🛠️ Technologies Used

| Technology       | Purpose                                        |
|------------------|-------------------------------------------------|
| Python 3.9+      | Core programming language                       |
| NLTK             | Text preprocessing (tokenization, stopwords, lemmatization) |
| scikit-learn     | TF-IDF vectorization & cosine similarity         |
| Streamlit        | Optional web-based chat interface (bonus)        |
| JSON             | FAQ dataset storage                              |

---

## 📁 Project Structure

```
faq_chatbot/
│
├── data/
│   └── faqs.json          # The FAQ dataset (questions + answers)
│
├── chatbot.py              # Core FAQChatbot class (ties everything together)
├── preprocess.py            # Text preprocessing functions (NLTK)
├── similarity.py            # TF-IDF vectorization + cosine similarity logic
├── app.py                   # Bonus: Streamlit web interface
├── main.py                  # Command-line chat interface (entry point)
├── requirements.txt         # Python dependencies
└── README.md                 # This file
```

---

## ⚙️ Installation

1. **Clone or download** this project folder onto your machine.

2. **(Recommended) Create a virtual environment:**

   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install the dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **NLTK data downloads automatically** the first time you run the chatbot
   (`preprocess.py` checks for and downloads `punkt`, `stopwords`, and `wordnet`
   automatically). You do need an internet connection the first time you run it.

---

## ▶️ Running Instructions

### Option A — Command-Line Chatbot (Required)

From inside the `faq_chatbot/` folder, run:

```bash
python main.py
```

You'll see:

```
========================================
           FAQ CHATBOT
========================================
Ask me anything about our online store!
Type 'exit' or 'quit' to end the conversation.

You: How do I track my order?
Bot: Login to your account and click Track Order. You will see the live
status of your shipment along with an estimated delivery date.

You: exit
Bot: Goodbye! Have a great day.
```

### Option B — Streamlit Web Interface (Bonus)

From inside the `faq_chatbot/` folder, run:

```bash
streamlit run app.py
```

This will open a browser tab with:
- A title and short description
- A text input box and "Ask" button
- A scrolling chat history
- A sidebar with a "Clear Chat History" button

---

## 🖼️ Sample Screenshots

> _(Placeholder — after running the app locally, take a screenshot of your terminal
> or browser window and place it here, e.g. `screenshots/cli_demo.png` and
> `screenshots/streamlit_demo.png`.)_

```
[Screenshot: CLI chatbot in action]
[Screenshot: Streamlit web interface with chat history]
```

---

## 💬 Sample Conversation

```
User: How can I return a product?
Bot:  You can return products within 30 days of delivery. Go to 'My Orders',
      select the item, and click 'Return Item' to start the process.

User: Where is my package?
Bot:  Login to your account and click Track Order. You will see the live
      status of your shipment along with an estimated delivery date.

User: Do you sell cars?
Bot:  Sorry, I couldn't find a suitable answer.
```

Notice how "Where is my package?" was correctly matched to the "track my order" FAQ, even
though it doesn't share any exact words — this is TF-IDF + cosine similarity at work,
recognizing that the *remaining* meaningful words point to the same topic once stop words
are removed and the vocabulary overlap is measured.

---

## 🧠 The NLP Pipeline, Explained

```
Input Question
      │
      ▼
Preprocessing   (lowercase → remove punctuation → tokenize
                  → remove stop words → lemmatize)
      │
      ▼
TF-IDF Vectorization   (convert cleaned text into a numeric vector)
      │
      ▼
Cosine Similarity   (compare the vector against every FAQ vector)
      │
      ▼
Best Match Selection   (pick the FAQ with the highest similarity score)
      │
      ▼
Threshold Check   (score < 0.35 → fallback message instead of a guess)
      │
      ▼
Answer returned to the user
```

### Step 1 — Preprocessing
Raw text is messy: different capitalization, punctuation, and word forms can make two
questions that mean the same thing look completely different to a computer. Preprocessing
normalizes text so that "How do I TRACK my order??" and "track order" are treated the same way.

### Step 2 — TF-IDF Vectorization
**TF-IDF (Term Frequency – Inverse Document Frequency)** converts text into numbers. Every
unique word across all FAQs becomes a "column", and every question becomes a row of numbers —
one per word — describing how important that word is to that specific question:

- **Term Frequency (TF)**: how often a word appears *within* one question.
- **Inverse Document Frequency (IDF)**: how *rare* that word is across *all* questions.
  Common words (like "order", if it appears in nearly every FAQ) get a lower weight; rare,
  distinctive words (like "refund" or "password") get a higher weight.

This produces a vector like `[0.0, 0.71, 0.0, 0.0, 0.55, ...]` for each question, where each
position corresponds to a specific word in the overall vocabulary.

### Step 3 — Cosine Similarity
Once every question is a vector, we need a way to measure how "similar" two vectors are.
**Cosine similarity** measures the angle between two vectors rather than their raw distance:

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

- `A · B` — the **dot product**: multiply matching positions in both vectors and add them up.
- `||A||` and `||B||` — the **magnitude** (length) of each vector.

**In plain language:** imagine each question as an arrow pointing in some direction in a
huge multi-dimensional space (one dimension per unique word). If two arrows point in almost
the same direction, the questions use similar important words in similar proportions — a high
similarity score (close to 1). If the arrows point in very different directions, the questions
are about different things — a low score (close to 0). Cosine similarity ignores the *length*
of the arrows (i.e., how long the question is), which makes it fair to compare a short question
against a longer one.

### Step 4 — Threshold Check
Even the *best* match among the FAQs might still be a poor match overall (e.g., asking "Do you
sell cars?" to a shopping-returns bot). To avoid confidently returning a wrong answer, we only
trust a match if its similarity score is at least `0.35`. Below that, the bot honestly says it
doesn't know.

---

## 🔧 Configuration

You can adjust the similarity threshold when creating the chatbot:

```python
from chatbot import FAQChatbot

bot = FAQChatbot(data_path="data/faqs.json", threshold=0.40)
```

- **Higher threshold** (e.g. 0.5) → stricter matching, fewer wrong answers, but more
  "I don't know" responses.
- **Lower threshold** (e.g. 0.2) → looser matching, fewer "I don't know" responses, but a
  higher risk of matching to the wrong FAQ.

---

## ➕ Adding or Editing FAQs

The FAQ dataset lives in `data/faqs.json` as a simple list of objects:

```json
{
  "question": "How do I track my order?",
  "answer": "Login to your account and click Track Order."
}
```

Just add, edit, or remove entries in that file — no code changes required! The chatbot
rebuilds its TF-IDF vocabulary automatically the next time it starts.

---

## 🚀 Future Improvements

- Add **fuzzy matching** (e.g. `rapidfuzz`) as a fallback for typos the TF-IDF model misses.
- Support **multi-turn context** so the bot can handle follow-up questions.
- Add **synonym expansion** (e.g. via WordNet) to catch more paraphrases.
- Log unanswered questions so the FAQ dataset can be improved over time.
- Add **multi-language support** using language-specific NLTK stop word lists.
- Replace TF-IDF with **sentence embeddings** (e.g. `sentence-transformers`) for more
  semantically aware matching, at the cost of extra dependencies and compute.
- Add automated unit tests (`pytest`) for `preprocess.py`, `similarity.py`, and `chatbot.py`.
- Deploy the Streamlit app to Streamlit Community Cloud for public access.

---

## 📄 License

This project was created for educational purposes as part of an NLP assignment. Feel free to
reuse and adapt it for your own learning.
