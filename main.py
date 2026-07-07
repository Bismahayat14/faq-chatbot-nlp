"""
main.py
=======
The command-line entry point for the FAQ Chatbot.

Run this file with:
    python main.py

The chatbot will keep running in a loop, accepting one question at a time,
until the user types "exit" or "quit".
"""

from chatbot import FAQChatbot


def print_banner() -> None:
    """Prints a simple welcome banner for the CLI chatbot."""
    print("=" * 40)
    print("           FAQ CHATBOT")
    print("=" * 40)
    print("Ask me anything about our online store!")
    print("Type 'exit' or 'quit' to end the conversation.\n")


def run_cli_chat() -> None:
    """
    Runs the main command-line chat loop.

    Why a loop: A chatbot needs to keep accepting new questions until the
    user decides to stop, rather than answering just one question and
    exiting immediately.
    """
    print_banner()

    try:
        bot = FAQChatbot(data_path="data/faqs.json")
    except (FileNotFoundError, ValueError) as error:
        # If the FAQ dataset is missing or malformed, we can't start the
        # chatbot at all, so we show a clear error and exit gracefully.
        print(f"[Error] Could not start chatbot: {error}")
        return

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Handles Ctrl+D / Ctrl+C gracefully instead of crashing.
            print("\nBot: Goodbye!")
            break

        if user_input.lower() in ("exit", "quit"):
            print("Bot: Goodbye! Have a great day.")
            break

        if not user_input:
            print("Bot: Please type a question.\n")
            continue

        result = bot.get_response(user_input)
        print(f"Bot: {result['answer']}\n")


if __name__ == "__main__":
    run_cli_chat()
