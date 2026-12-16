from learning.vocabulary import (
    initialize_vocabulary,
    learn_word,
    get_pending_words
)

from memory.database import get_curiosities

from brain.conversation import EdenConversation

from learning.curiosity import (
    develop_curiosity,
    express_curiosity
)


def automatic_learning(conversation_history):

    recent_messages = conversation_history[-6:]

    conversation_context = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in recent_messages
    )

    develop_curiosity(conversation_context)


def main():

    print("==============================")
    print("          EDEN AI")
    print("==============================")

    print("\nInitializing learning system...")

    initialize_vocabulary()

    eden = EdenConversation()

    conversation_count = 0

    print("\nEden is awake!")
    print("Type 'exit' to end the conversation.")

    while True:

        user_message = input("\nYou: ").strip()

        if user_message.lower() == "exit":
            print("\nEden: Goodbye!")
            break

        if user_message.lower() == "pending":

            print("\n=== EDEN'S PENDING VOCABULARY ===")

            pending = get_pending_words()

            if not pending:
                print("Nothing waiting to be learned!")
            else:
                for word, encounters in pending:
                    print(f"{word} — encountered {encounters} times")

            continue

        if not user_message:
            continue

        while True:

            action, result = eden.respond(user_message)

            if action == "teach":

                word = result

                print(
                    f"\nEden: I've encountered '{word}', "
                    f"but I don't know what it means. "
                    f"Could you teach me?"
                )

                definition = input("\nYou (teacher): ").strip()

                if not definition:
                    print(
                        "\nEden: I'll keep that word "
                        "on my learning list."
                    )
                    break

                learn_word(word, definition)

                print(
                    f"\nEden: Thank you! "
                    f"I've learned '{word}'."
                )

                continue

            if action == "clarify":

                print(f"\nEden: {result['prompt']}")

                print(
                    "\nPossible answers: "
                    + ", ".join(result["options"])
                )

                correct_information = input(
                    "\nYou (teacher): "
                ).strip()

                if not correct_information:
                    print(
                        "\nEden: I'll keep this "
                        "information unresolved for now."
                    )
                    break

                success = eden.resolve_conflict(
                    result,
                    correct_information
                )

                if success:
                    print(
                        "\nEden: Thank you for clarifying. "
                        "I'll use that information from now on."
                    )
                else:
                    print(
                        "\nEden: I couldn't resolve "
                        "that information."
                    )

                break

            if action == "answer":

                print(f"\nEden: {result}")
                break

        if action == "answer":

            conversation_count += 1

            if conversation_count % 3 == 0:
                automatic_learning(eden.history)


if __name__ == "__main__":
    main()