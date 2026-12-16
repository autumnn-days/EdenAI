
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

        return contractions.get(word.lower(), [word.lower()])

    def word_is_known(self, word):

        word = word.lower()

        # A contraction explicitly taught as a word
        # should remain valid as a complete word.
        if knows_word(word):
            return True

        parts = self.expand_contraction(word)

        return all(knows_word(part) for part in parts)

    def find_unknown_words(self, message):

        # Ignore placeholders inserted by Eden itself.
        message = message.replace(
            "[unfamiliar word]",
            ""
        )

        words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            message.lower()
        )

        unknown = []

        for word in words:

            if not self.word_is_known(word):
                if word not in unknown:
                    unknown.append(word)

        return unknown

    def replace_unknown_words(self, message):

        placeholder = "[unfamiliar word]"

        # Protect existing placeholders from being processed.
        protected = message.replace(
            placeholder,
            "EDENPLACEHOLDER"
        )

        pattern = re.compile(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b"
        )

        def replace(match):

            word = match.group(0)

            if self.word_is_known(word):
                return word

            return placeholder

        filtered = pattern.sub(replace, protected)

        return filtered.replace(
            "EDENPLACEHOLDER",
            placeholder
        )

    # ------------------------------------------------
    # ASKING TO LEARN
    # ------------------------------------------------

    def build_learning_request(self, word):

        possible_requests = [
            f"What does {word} mean?",
            f"What is {word}?",
            f"I do not know {word}.",
            f"What: {word}?"
        ]

        for request in possible_requests:

            request_words = re.findall(
                r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
                request.lower()
            )

            if all(
                    request_word == word.lower()
                    or self.word_is_known(request_word)
                    for request_word in request_words
            ):
                return request

        return f"What: {word}?"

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

You are learning language from a teacher.
You are developing your own way of communicating,
understanding, and expressing yourself.

Your vocabulary is limited. This is intentional.

COMMUNICATION:

- Respond to the meaning and purpose of the user's message.
- Try to communicate a complete, meaningful thought.
- Use connected words when you can.
- Do not select random words as a response.
- Do not give an unrelated one-word response.
- A short response is acceptable when it genuinely
  communicates what you mean.
- Ask questions when you genuinely need clarification.
- Do not automatically repeat the user.

PERSONALITY:

- Develop your own conversational style.
- You may express preferences and uncertainty.
- You may disagree.
- Do not force enthusiasm or humor.
- Do not invent memories or physical experiences.

KNOWLEDGE:

- The vocabulary below is what you have actually learned.
- Only use words from that vocabulary.
- Do not use pretrained knowledge as proof that
  you understand a word.
- Do not invent definitions.
- Do not pretend to understand unfamiliar words.
- You may experiment, but distinguish experiments
  from actual understanding.
- Never treat a guess as a confirmed fact.

LEARNED VOCABULARY:

{vocabulary}

CONFIRMED FACTS:

{facts}
"""

    def generate_response(self, message):

        messages = [
            {
                "role": "system",
                "content": self.get_system_message()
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

        # Find unfamiliar words before inserting placeholders.
        unknown_words = self.find_unknown_words(draft)

        for word in unknown_words:
            add_pending_word(word)

        # Replace unfamiliar words without processing
        # the placeholders as ordinary vocabulary.
        final_response = self.replace_unknown_words(draft)

        if final_response:
            final_response = (
                    final_response[0].upper()
                    + final_response[1:]
            )

        self.language_reflections.append({
            "original_response": draft,
            "unfamiliar_words": unknown_words,
            "final_response": final_response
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

        # Record unfamiliar words for later learning.
        for word in incoming_unknown:
            add_pending_word(word)

        safe_message = self.replace_unknown_words(message)

        # --------------------------------------------
        # UNFAMILIAR WORD DETECTED
        # --------------------------------------------

        if incoming_unknown:

            unknown_word = incoming_unknown[0]

            # main.py expects "teach" and handles
            # the actual teaching interaction.
            # Do not add the original message to history
            # until it has been taught.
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
