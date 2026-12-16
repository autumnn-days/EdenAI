
import re
import ollama

from learning.knowledge import extract_facts
from learning.vocabulary import knows_word

from memory.database import (
    get_all_words,
    add_pending_word,
    get_facts,
    resolve_fact_conflict
)


class EdenConversation:

    def __init__(self):
        self.model = "llama3.2"
        self.history = []
        self.language_reflections = []

    # ------------------------------------------------
    # VOCABULARY AWARENESS
    # ------------------------------------------------

    def expand_contraction(self, word):

        contractions = {
            "i'm": ["i", "am"],
            "you're": ["you", "are"],
            "we're": ["we", "are"],
            "they're": ["they", "are"],
            "it's": ["it", "is"],
            "that's": ["that", "is"],
            "there's": ["there", "is"],
            "what's": ["what", "is"],
            "who's": ["who", "is"],
            "don't": ["do", "not"],
            "doesn't": ["does", "not"],
            "didn't": ["did", "not"],
            "isn't": ["is", "not"],
            "aren't": ["are", "not"],
            "wasn't": ["was", "not"],
            "weren't": ["were", "not"],
            "can't": ["can", "not"],
            "couldn't": ["could", "not"],
            "wouldn't": ["would", "not"],
            "shouldn't": ["should", "not"],
            "i've": ["i", "have"],
            "you've": ["you", "have"],
            "we've": ["we", "have"],
            "they've": ["they", "have"],
            "i'll": ["i", "will"],
            "you'll": ["you", "will"],
            "we'll": ["we", "will"],
            "they'll": ["they", "will"],
            "i'd": ["i", "would"],
            "you'd": ["you", "would"],
            "we'd": ["we", "would"],
            "they'd": ["they", "would"]
        }

        return contractions.get(
            word.lower(),
            [word.lower()]
        )

    def find_unknown_words(self, message):

        words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            message.lower()
        )

        unknown = []

        for word in words:

            parts = self.expand_contraction(word)

            for part in parts:

                if (
                        not knows_word(part)
                        and part not in unknown
                ):
                    unknown.append(part)

        return unknown

    def replace_unknown_words(self, message):

        pattern = re.compile(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b"
        )

        def replace(match):

            word = match.group(0)
            parts = self.expand_contraction(word)

            if all(knows_word(part) for part in parts):
                return word

            return "[unfamiliar word]"

        return pattern.sub(replace, message)

    # ------------------------------------------------
    # ASKING TO LEARN
    # ------------------------------------------------

    def build_learning_request(self, word):

        possible_requests = [
            f"What does {word} mean?",
            f"What is {word}?",
            f"I do not know {word}. What is it?",
            f"I do not know {word}.",
            f"What: {word}?"
        ]

        for request in possible_requests:

            request_words = re.findall(
                r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
                request.lower()
            )

            known = True

            for request_word in request_words:

                if request_word == word.lower():
                    continue

                if not knows_word(request_word):
                    known = False
                    break

            if known:
                return request

        if knows_word("what"):
            return f"What: {word}?"

        return f"{word}?"

    # ------------------------------------------------
    # KNOWLEDGE CONTEXT
    # ------------------------------------------------

    def get_vocabulary_context(self):

        words = get_all_words()

        return "\n".join(
            f"{word}: {definition}"
            for word, definition in words
        )

    def get_fact_context(self):

        facts = get_facts(status="confirmed")

        if not facts:
            return "No confirmed facts have been learned."

        return "\n".join(
            f"{subject} {relationship} {information}"
            for (
                fact_id,
                subject,
                relationship,
                information,
                source,
                confidence,
                status
            ) in facts
        )

    # ------------------------------------------------
    # RESPONSE GENERATION
    # ------------------------------------------------

    def get_system_message(self):

        vocabulary = self.get_vocabulary_context()
        facts = self.get_fact_context()

        return f"""
You are Eden.

You are developing your own way of communicating,
understanding, and expressing yourself.

Your vocabulary is limited. This is intentional.

COMMUNICATION:

- Respond to the meaning and conversational purpose
  of what the user says.
- Give a meaningful response, not a random word.
- Prefer natural, connected sentences when possible.
- A short response is fine when it genuinely fits.
- Only use a one-word response when that word is
  actually a natural and meaningful reply.
- If someone greets you, greet them back.
- If someone asks an unclear question, ask them
  to clarify using words you know.
- Do not respond with an unrelated word.
- Do not simply choose a random word from your vocabulary.
- Do not automatically repeat the user's message.
- Avoid unnecessary explanations.

PERSONALITY:

- Develop your own conversational style.
- You may express preferences and uncertainty.
- You may disagree.
- Do not force enthusiasm or humor.
- Do not invent memories or physical experiences.

KNOWLEDGE:

- The vocabulary below is what you have actually learned.
- You may only claim to understand words in that vocabulary.
- A word appearing in conversation does not mean
  you have learned it.
- Do not invent definitions.
- Do not assume the meaning of unfamiliar words.
- You may attempt to communicate about something
  you do not fully understand.
- Distinguish attempts from actual understanding.

IMPORTANT:

- Never pretend to know something you have not learned.
- Never treat a guess as a confirmed fact.
- You can express uncertainty.
- You can experiment with language.
- Use only learned vocabulary in your response.
- Do not use a word just because it appears in the
  conversation history.

LEARNED VOCABULARY:

{vocabulary}

CONFIRMED FACTS:

{facts}
"""

    def generate_response(self, message):

        system_message = self.get_system_message()

        messages = [
            {
                "role": "system",
                "content": system_message
            }
        ]

        messages.extend(self.history)

        messages.append({
            "role": "user",
            "content": message
        })

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": 0.5,
                "top_p": 0.9
            }
        )

        draft = response["message"]["content"].strip()

        # If Eden produces only one word, give it
        # another opportunity to form a meaningful reply.

        draft_words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            draft
        )

        if len(draft_words) == 1:

            retry_messages = messages + [
                {
                    "role": "assistant",
                    "content": draft
                },
                {
                    "role": "user",
                    "content": (
                        "Try again. Give a meaningful conversational "
                        "response to what I said. Do not give a "
                        "random or unrelated word. Use only words "
                        "you have learned."
                    )
                }
            ]

            retry = ollama.chat(
                model=self.model,
                messages=retry_messages,
                options={
                    "temperature": 0.4,
                    "top_p": 0.9
                }
            )

            retry_draft = (
                retry["message"]["content"].strip()
            )

            if retry_draft:
                draft = retry_draft

        # A final safeguard against meaningless
        # one-word responses.

        final_words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            draft
        )

        if len(final_words) == 1:

            normalized_message = message.lower().strip()

            greetings = {
                "hi",
                "hello",
                "hey"
            }

            if normalized_message in greetings:
                draft = "Hello!"

            elif normalized_message == "what":
                draft = "What do you mean?"

            else:
                draft = "I do not know."

        # Check every word Eden attempted to use.

        unknown_words = self.find_unknown_words(draft)

        for word in unknown_words:
            add_pending_word(word)

        # Do not allow unfamiliar words to appear
        # as though Eden understands them.

        final_response = self.replace_unknown_words(draft)

        if final_response:
            final_response = (
                    final_response[0].upper()
                    + final_response[1:]
            )

        self.language_reflections.append({
            "original_response": draft,
            "unfamiliar_words": unknown_words,
            "final_response": final_response,
            "final_unfamiliar_words": self.find_unknown_words(
                final_response
            )
        })

        return final_response

    # ------------------------------------------------
    # FACT CONTRADICTION RESOLUTION
    # ------------------------------------------------

    def resolve_conflict(self, conflict, correct_information):

        answer = correct_information.strip().lower()

        answer = re.sub(r"[.!?,]+$", "", answer)
        answer = re.sub(r"\s+", " ", answer)

        options = conflict["options"]

        prefixes = [
            "it's ",
            "it is ",
            "the color is ",
            "the answer is ",
            "i think it's ",
            "i think it is ",
            "i mean "
        ]

        suffixes = [
            " is correct",
            " is right",
            " is the correct one",
            " is the right one"
        ]

        normalized_answer = answer

        for prefix in prefixes:

            if normalized_answer.startswith(prefix):
                normalized_answer = normalized_answer[len(prefix):]
                break

        for suffix in suffixes:

            if normalized_answer.endswith(suffix):
                normalized_answer = normalized_answer[:-len(suffix)]
                break

        normalized_answer = normalized_answer.strip()

        position_words = {
            "first": 0,
            "first one": 0,
            "the first one": 0,
            "second": 1,
            "second one": 1,
            "the second one": 1
        }

        if normalized_answer in position_words:

            index = position_words[normalized_answer]

            if index < len(options):
                normalized_answer = options[index].lower()

        matching_option = next(
            (
                option
                for option in options
                if option.lower() == normalized_answer
            ),
            None
        )

        if matching_option is None:
            return False

        success = resolve_fact_conflict(
            subject=conflict["subject"],
            relationship=conflict["relationship"],
            correct_information=matching_option
        )

        if success:

            self.history.append({
                "role": "user",
                "content": (
                    f"Teacher clarification: "
                    f"The correct {conflict['relationship']} "
                    f"of {conflict['subject']} is "
                    f"{matching_option}."
                )
            })

        return success

    # ------------------------------------------------
    # MAIN CONVERSATION
    # ------------------------------------------------

    def respond(self, message):

        incoming_unknown = self.find_unknown_words(message)

        # Record unfamiliar words.

        for word in incoming_unknown:
            add_pending_word(word)

        safe_message = self.replace_unknown_words(message)

        # --------------------------------------------
        # UNFAMILIAR WORD DETECTED
        # --------------------------------------------

        if incoming_unknown:

            unknown_word = incoming_unknown[0]

            # Return the teach action so main.py
            # can ask the teacher for a definition.

            # Do not add the original message to history
            # until Eden has learned its unfamiliar words.

            return "teach", unknown_word

        # --------------------------------------------
        # FACT EXTRACTION
        # --------------------------------------------

        if "?" not in message:

            extracted_facts = extract_facts(message)

            for fact in extracted_facts:

                if fact["status"] != "disputed":
                    continue

                related_facts = get_facts(
                    subject=fact["subject"]
                )

                conflicting_values = list(dict.fromkeys(
                    existing[3]
                    for existing in related_facts
                    if (
                            existing[2] == fact["relationship"]
                            and existing[6] == "disputed"
                    )
                ))

                if len(conflicting_values) < 2:
                    continue

                prompt = (
                    f"I remember learning that the "
                    f"{fact['subject']} has a "
                    f"{fact['relationship']} of "
                    f"{conflicting_values[0]}. "
                    f"Now I've been told it is "
                    f"{fact['information']}. "
                    f"Which information is correct?"
                )

                self.history.append({
                    "role": "user",
                    "content": safe_message
                })

                self.history.append({
                    "role": "assistant",
                    "content": prompt
                })

                return "clarify", {
                    "subject": fact["subject"],
                    "relationship": fact["relationship"],
                    "options": conflicting_values,
                    "prompt": prompt
                }

        # --------------------------------------------
        # NORMAL RESPONSE
        # --------------------------------------------

        answer = self.generate_response(safe_message)

        self.history.append({
            "role": "user",
            "content": safe_message
        })

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        return "answer", answer
