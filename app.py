"""
app.py
======
A Streamlit-based web interface for the FAQ Chatbot (Bonus / Option B).

Run this file with:
    streamlit run app.py

Features:
    - Custom themed design (colors, fonts, styled chat bubbles) instead of
      Streamlit's plain default look
    - Title and short description
    - Clickable "suggested question" chips for quick testing
    - Text input box for the user's question
    - "Ask" button
    - Persistent chat history for the session, rendered as styled bubbles
    - Similarity score shown as a small confidence "tag" (useful for an NLP
      assignment, since it visibly demonstrates the matching math working)
"""

import streamlit as st

from chatbot import FAQChatbot


# ---------------------------------------------------------------------------
# A handful of example questions shown as clickable chips, so a first-time
# user (or an examiner in a viva) isn't staring at a blank box wondering
# what to type.
# ---------------------------------------------------------------------------
SUGGESTED_QUESTIONS = [
    "How do I track my order?",
    "How can I return a product?",
    "Do you accept PayPal?",
    "Do you sell cars?",
]


@st.cache_resource
def load_chatbot() -> FAQChatbot:
    """
    Loads and caches the FAQChatbot instance.

    Why @st.cache_resource: Building the TF-IDF vectorizer and loading the
    FAQ dataset is relatively expensive. Streamlit re-runs the whole script
    on every user interaction, so without caching we would rebuild the
    chatbot from scratch every single time the user clicks a button. This
    decorator tells Streamlit to build it once and reuse it.
    """
    return FAQChatbot(data_path="data/faqs.json")


def inject_custom_css() -> None:
    """
    Injects custom CSS to give the app its own visual identity instead of
    Streamlit's plain default gray/white look.

    Design tokens used throughout:
        --bg          #F7F5FF  (soft lavender-white background)
        --surface     #FFFFFF  (card / bubble background)
        --primary     #4B3F72  (deep plum -- header, bot accents)
        --primary-dk  #362C55  (darker plum -- hover states)
        --accent      #F2A65A  (warm marigold -- buttons, highlights, tags)
        --user-bubble #4B3F72  (user message bubble, plum w/ white text)
        --bot-bubble  #FFFFFF  (bot message bubble, white card on lavender bg)
        --text        #241B2F  (near-black plum for body text)
        --muted       #8A8398  (secondary/muted text)

    Fonts:
        Poppins  -- headings / display text (rounded, friendly, retail feel)
        Inter    -- body text (clean, highly readable)
    """
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600;700&family=Inter:wght@400;500;600&display=swap');

        :root {
            --bg: #F7F5FF;
            --surface: #FFFFFF;
            --primary: #4B3F72;
            --primary-dk: #362C55;
            --accent: #F2A65A;
            --text: #241B2F;
            --muted: #8A8398;
        }

        /* Overall page background */
        .stApp {
            background: var(--bg);
        }

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
            color: var(--text);
        }

        /* Header banner */
        .fc-header {
            background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dk) 100%);
            padding: 28px 32px;
            border-radius: 18px;
            margin-bottom: 22px;
            box-shadow: 0 6px 20px rgba(75, 63, 114, 0.25);
        }
        .fc-header h1 {
            font-family: 'Poppins', sans-serif;
            color: #FFFFFF;
            font-size: 28px;
            margin: 0 0 4px 0;
        }
        .fc-header p {
            color: #E4DEF7;
            margin: 0;
            font-size: 15px;
        }

        /* Suggested question chips */
        .stButton>button {
            border-radius: 999px;
            border: 1.5px solid var(--primary);
            background: var(--surface);
            color: var(--primary);
            font-size: 13px;
            font-weight: 500;
            padding: 6px 16px;
            transition: all 0.15s ease;
        }
        .stButton>button:hover {
            background: var(--primary);
            color: #FFFFFF;
            border-color: var(--primary);
        }

        /* "Ask" submit button (primary form button) gets the accent color */
        [data-testid="stFormSubmitButton"] button {
            background: var(--accent) !important;
            border: none !important;
            color: #2B1B00 !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 8px 22px !important;
        }
        [data-testid="stFormSubmitButton"] button:hover {
            background: #E0913F !important;
        }

        /* Chat bubbles */
        .fc-row { display: flex; margin: 10px 0; }
        .fc-row.user { justify-content: flex-end; }
        .fc-row.bot { justify-content: flex-start; }

        .fc-bubble {
            max-width: 72%;
            padding: 12px 16px;
            border-radius: 16px;
            font-size: 15px;
            line-height: 1.5;
        }
        .fc-bubble.user {
            background: var(--primary);
            color: #FFFFFF;
            border-bottom-right-radius: 4px;
        }
        .fc-bubble.bot {
            background: var(--surface);
            color: var(--text);
            border: 1px solid #EAE6F7;
            border-bottom-left-radius: 4px;
            box-shadow: 0 2px 8px rgba(75, 63, 114, 0.06);
        }

        /* Confidence "price tag" pill shown under a matched bot answer */
        .fc-tag {
            display: inline-block;
            margin-top: 8px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            font-family: 'Inter', sans-serif;
        }
        .fc-tag.high   { background: #E4F6EC; color: #1E8A4C; }
        .fc-tag.low     { background: #FDECEA; color: #C0392B; }

        /* Section label above chat history */
        .fc-section-label {
            font-family: 'Poppins', sans-serif;
            font-weight: 600;
            font-size: 14px;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 18px 0 8px 2px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: var(--primary);
        }
        section[data-testid="stSidebar"] * {
            color: #F1EEFA !important;
        }
        section[data-testid="stSidebar"] .stButton>button {
            background: var(--accent);
            border: none;
            color: #2B1B00;
            font-weight: 600;
            width: 100%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Renders the custom plum-gradient header banner instead of a plain st.title."""
    st.markdown(
        """
        <div class="fc-header">
            <h1>🛍️ Shopwise FAQ Assistant</h1>
            <p>Ask me about orders, shipping, returns, payments, and more.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_suggested_chips(bot: FAQChatbot) -> None:
    """
    Renders a row of clickable example-question buttons. Clicking one runs it
    through the chatbot immediately, the same as typing it and hitting Ask.
    """
    st.markdown('<div class="fc-section-label">Try asking</div>', unsafe_allow_html=True)
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    for col, question in zip(cols, SUGGESTED_QUESTIONS):
        with col:
            if st.button(question, key=f"chip_{question}"):
                _ask(bot, question)


def render_bubble(sender: str, message: str, score: float = None, matched: bool = None) -> None:
    """Renders a single chat message as a styled HTML bubble."""
    role = "user" if sender == "You" else "bot"
    html = f'<div class="fc-row {role}"><div class="fc-bubble {role}">{message}'

    # Add a small confidence "price tag" pill under matched bot answers.
    if role == "bot" and score is not None and matched is not None:
        if matched:
            tag_class = "high" if score >= 0.6 else "low"
            html += f'<br><span class="fc-tag {tag_class}">Match confidence: {score:.0%}</span>'
        else:
            html += '<br><span class="fc-tag low">No confident match</span>'

    html += "</div></div>"
    st.markdown(html, unsafe_allow_html=True)


def _ask(bot: FAQChatbot, question: str) -> None:
    """Runs a question through the chatbot and appends the exchange to history."""
    result = bot.get_response(question)
    st.session_state.chat_history.append(
        {
            "sender": "You",
            "message": question,
            "score": None,
            "matched": None,
        }
    )
    st.session_state.chat_history.append(
        {
            "sender": "Bot",
            "message": result["answer"],
            "score": result["score"],
            "matched": result["matched"],
        }
    )


def main() -> None:
    """Sets up and runs the Streamlit page."""
    st.set_page_config(page_title="Shopwise FAQ Assistant", page_icon="🛍️", layout="centered")
    inject_custom_css()
    render_header()

    # Load the chatbot (cached, so this is fast after the first run).
    try:
        bot = load_chatbot()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not start chatbot: {error}")
        return

    # Initialize chat history in Streamlit's session state, so it persists
    # across re-runs (Streamlit reruns the script on every interaction).
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # list of dicts (see _ask())

    # --- Suggested question chips ---
    render_suggested_chips(bot)

    # --- Input area ---
    with st.form(key="question_form", clear_on_submit=True):
        input_col, button_col = st.columns([5, 1])
        with input_col:
            user_question = st.text_input(
                "Type your question here:",
                key="user_input",
                label_visibility="collapsed",
                placeholder="e.g. How do I track my order?",
            )
        with button_col:
            submitted = st.form_submit_button("Ask")

    if submitted and user_question.strip():
        _ask(bot, user_question)

    # --- Chat history display ---
    st.markdown('<div class="fc-section-label">Conversation</div>', unsafe_allow_html=True)

    if not st.session_state.chat_history:
        st.info("No messages yet. Tap a suggestion above or type your own question to get started!")
    else:
        for entry in st.session_state.chat_history:
            render_bubble(entry["sender"], entry["message"], entry["score"], entry["matched"])

    # --- Sidebar with helpful info ---
    with st.sidebar:
        st.header("ℹ️ About")
        st.write(
            "This is a retrieval-based FAQ chatbot built with "
            "NLTK preprocessing, TF-IDF vectorization, and cosine similarity. "
            "No generative AI is involved -- every answer comes from a "
            "fixed FAQ dataset."
        )
        st.divider()
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()


if __name__ == "__main__":
    main()
