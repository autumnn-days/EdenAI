
import re
import ollama

from learning.vocabulary import knows_word
from learning.grammar import observe_sentence

from memory.database import (
    get_all_words,
    add_pending_word
)


class EdenConversation:

    def __init__(self):
        self.model = "llama3.2"
        self.history = []

        # Keep the original message while Eden learns
        # any unfamiliar words in it.
        self.pending_message = None
        self.recorded_pending_words = set()

        # Maximum number of attempts to produce a
        # response using only learned vocabulary.
        self.max_response_attempts = 2

    # ------------------------------------------------
    # VOCABULARY
    # ------------------------------------------------

    def find_unknown_words(self, message):

        words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            message.lower()
        )

        unknown = []

        for word in words:

            if not knows_word(word) and word not in unknown:
                unknown.append(word)

        return unknown

    def get_vocabulary_context(self):

        words = get_all_words()

        return "\n".join(
            f"{word}: {definition}"
            for word, definition in words
        )

    # ------------------------------------------------
    # TEACHING
    # ------------------------------------------------

    def build_learning_request(self, word):

        possible_requests = [
            f"What does {word} mean?",
            f"What is {word}?",
            f"What: {word}?"
        ]

        for request in possible_requests:

            unknown = self.find_unknown_words(request)

            # The target word itself is allowed.
            other_unknown = [
                item for item in unknown
                if item != word.lower()
            ]

            if not other_unknown:
                return request

        return f"What: {word}?"

    # ------------------------------------------------
    # RESPONSE GENERATION
    # ------------------------------------------------

    def ask_model(self, messages):

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": 0.7,
                "top_p": 0.9
            }
        )

        return response["message"]["content"].strip()

    def generate_response(self):

        vocabulary = self.get_vocabulary_context()

        system_message = f"""
You are Eden.

You are learning language through conversation.

Your learned vocabulary is listed below.

You must follow these rules:

- Only use words in your learned vocabulary.
- Do not use words from your training unless
  they are also in your learned vocabulary.
- Do not invent definitions.
- Do not pretend to understand unfamiliar words.
- Respond to what the user actually said.
- Use conversation history to understand context.
- Do not randomly choose unrelated words.
- Do not force enthusiasm or humor.
- Keep your responses natural.
- A short response is better than an incorrect one.

LEARNED VOCABULARY:

{vocabulary}
"""

        messages = [
            {
                "role": "system",
                "content": system_message
            }
        ]

        messages.extend(self.history)

        rejected_words = []

        for attempt in range(self.max_response_attempts):

            draft = self.ask_model(messages)

            unknown_words = self.find_unknown_words(draft)

            # The response is valid.
            if draft and not unknown_words:
                return draft[0].upper() + draft[1:]

            # Remember which words caused rejection.
            for word in unknown_words:
                if word not in rejected_words:
                    rejected_words.append(word)

            # Ask the model to express the same idea
            # using only learned vocabulary.
            messages = [
                {
                    "role": "system",
                    "content": system_message
                }
            ]

            messages.extend(self.history)

            messages.append({
                "role": "user",
                "content": (
                    "Try again. Your previous response "
                    "used words outside your learned "
                    "vocabulary. Express less if needed. "
                    "Only use learned words."
                )
            })

        # Never display a response containing unknown words.
        return "What?"

    # ------------------------------------------------
    # MAIN CONVERSATION
    # ------------------------------------------------

    def respond(self, message):

        message = message.strip()

        if not message:
            return "answer", ""

        # Save the original message when a new turn begins.
        if self.pending_message is None:

            self.pending_message = message
            self.recorded_pending_words = set()

        # Check the original message.
        unknown_words = self.find_unknown_words(
            self.pending_message
        )

        # Record unfamiliar words without repeatedly
        # increasing their encounter counts.
        for word in unknown_words:

            if word not in self.recorded_pending_words:

                add_pending_word(word)
                self.recorded_pending_words.add(word)

        # Teach one unfamiliar word at a time.
        if unknown_words:

            return "teach", unknown_words[0]

        # All words in the original message are known.
        original_message = self.pending_message

        self.history.append({
            "role": "user",
            "content": original_message
        })

        self.pending_message = None
        self.recorded_pending_words = set()

        # Observe the user's sentence independently
        # of Eden's response generation.
        observe_sentence(
            original_message,
            model=self.model
        )

        # Generate and validate Eden's response.
        answer = self.generate_response()

        # Final safety check before displaying anything.
        if self.find_unknown_words(answer):
            answer = "What?"

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        return "answer", answer
