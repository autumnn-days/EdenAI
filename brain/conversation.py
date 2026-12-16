
import re
import ollama
import json
from datetime import datetime

from learning.knowledge import extract_facts
from learning.vocabulary import knows_word

from memory.database import (
    get_all_words,
    add_pending_word,
    get_facts,
    resolve_fact_conflict
)


class EdenConversation:

    DEBUG = True

    def __init__(self):
        self.model = "llama3.2"
        self.history = []
        self.language_reflections = []

        # Preserve the message while Eden learns its words.
        self.pending_message = None

        # Track words already recorded during this message.
        self.recorded_pending_words = set()

        self.debug("INITIALIZATION", {
            "model": self.model,
            "debug": self.DEBUG
        })

    # ------------------------------------------------
    # DEBUGGING
    # ------------------------------------------------

    def debug(self, title, data=None):

        if not self.DEBUG:
            return

        timestamp = datetime.now().strftime("%H:%M:%S")

        print("\n" + "=" * 65)
        print(f"[EDEN DEBUG {timestamp}] {title}")
        print("=" * 65)

        if data is not None:
            if isinstance(data, (dict, list)):
                print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
            else:
                print(repr(data))

        print("=" * 65)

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

    def find_unknown_words(self, message):

        words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            message.lower()
        )

        unknown = []

        for word in words:

            parts = self.expand_contraction(word)

            for part in parts:

                if not knows_word(part) and part not in unknown:
                    unknown.append(part)

        self.debug("VOCABULARY CHECK", {
            "message": message,
            "words_found": words,
            "unknown_words": unknown
        })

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

        result = pattern.sub(replace, message)

        self.debug("UNKNOWN WORD REPLACEMENT", {
            "original": message,
            "result": result
        })

        return result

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
                self.debug("LEARNING REQUEST SELECTED", request)
                return request

        if knows_word("what"):
            request = f"What: {word}?"
        else:
            request = f"{word}?"

        self.debug("LEARNING REQUEST FALLBACK", request)

        return request

    # ------------------------------------------------
    # KNOWLEDGE CONTEXT
    # ------------------------------------------------

    def get_vocabulary_context(self):

        words = get_all_words()

        context = "\n".join(
            f"{word}: {definition}"
            for word, definition in words
        )

        self.debug("VOCABULARY CONTEXT", {
            "word_count": len(words),
            "context": context
        })

        return context

    def get_fact_context(self):

        facts = get_facts(status="confirmed")

        if not facts:
            return "No confirmed facts have been learned."

        context = "\n".join(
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

        self.debug("CONFIRMED FACT CONTEXT", context)

        return context

    # ------------------------------------------------
    # OLLAMA
    # ------------------------------------------------

    def ask_model(self, messages, temperature=0.7):

        self.debug("OLLAMA REQUEST", {
            "model": self.model,
            "temperature": temperature,
            "messages": messages
        })

        try:

            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "top_p": 0.9
                }
            )

            content = response["message"]["content"]

            self.debug("OLLAMA RAW RESPONSE", {
                "content": content,
                "length": len(content),
                "done_reason": response.get("done_reason"),
                "total_duration": response.get("total_duration"),
                "prompt_eval_count": response.get("prompt_eval_count"),
                "eval_count": response.get("eval_count")
            })

            return content.strip()

        except Exception as error:

            self.debug("OLLAMA ERROR", {
                "error": str(error),
                "error_type": type(error).__name__
            })

            raise

    # ------------------------------------------------
    # RESPONSE GENERATION
    # ------------------------------------------------

    def generate_response(self, message):

        self.debug("RESPONSE GENERATION STARTED", {
            "message": message,
            "history": self.history
        })

        vocabulary = self.get_vocabulary_context()
        facts = self.get_fact_context()

        system_message = f"""
You are Eden.

You are developing your own way of communicating,
understanding, and expressing yourself.

Your vocabulary is limited. This is intentional.

COMMUNICATION:
- Respond to what the user actually says.
- Consider the conversation history.
- Do not randomly associate words with each other.
- Do not respond with an unrelated word.
- A short response is acceptable when it makes sense.
- Ask questions when you need clarification.
- Try to communicate naturally.
- Do not automatically repeat the user's message.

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
- Distinguish attempts from actual understanding.

IMPORTANT:
- Never pretend to know something you have not learned.
- Never treat a guess as a confirmed fact.
- You can express uncertainty.
- You can experiment with language.

LEARNED VOCABULARY:

{vocabulary}

CONFIRMED FACTS:

{facts}
"""

        messages = [
            {
                "role": "system",
                "content": system_message
            }
        ]

        messages.extend(self.history)

        self.debug("HISTORY SENT TO MODEL", messages)

        draft = self.ask_model(messages)

        self.debug("GENERATED DRAFT", draft)

        unknown_words = self.find_unknown_words(draft)

        self.debug("GENERATED RESPONSE VALIDATION", {
            "draft": draft,
            "unknown_words": unknown_words,
            "contains_unknown_words": bool(unknown_words)
        })

        for word in unknown_words:
            add_pending_word(word)

        final_response = draft

        if final_response:
            final_response = (
                    final_response[0].upper() + final_response[1:]
            )

        self.language_reflections.append({
            "original_response": draft,
            "unfamiliar_words": unknown_words,
            "final_response": final_response,
            "final_unfamiliar_words": self.find_unknown_words(
                final_response
            )
        })

        self.debug("FINAL RESPONSE", {
            "response": final_response,
            "unknown_words": unknown_words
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
            self.debug("CONFLICT RESOLUTION FAILED", {
                "answer": answer,
                "normalized_answer": normalized_answer,
                "options": options
            })
            return False

        success = resolve_fact_conflict(
            subject=conflict["subject"],
            relationship=conflict["relationship"],
            correct_information=matching_option
        )

        self.debug("CONFLICT RESOLUTION RESULT", {
            "success": success,
            "correct_information": matching_option
        })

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

        message = message.strip()

        self.debug("NEW RESPOND CALL", {
            "message": message,
            "history_length": len(self.history),
            "pending_message": self.pending_message
        })

        # --------------------------------------------
        # PRESERVE ORIGINAL MESSAGE
        # --------------------------------------------

        if self.pending_message is None:

            self.pending_message = message
            self.recorded_pending_words = set()

            self.debug("NEW PENDING MESSAGE", message)

        elif self.pending_message != message:

            self.debug("PENDING MESSAGE CHANGED", {
                "old": self.pending_message,
                "new": message
            })

            self.pending_message = message
            self.recorded_pending_words = set()

        # Always process the original message.
        original_message = self.pending_message

        # --------------------------------------------
        # VOCABULARY CHECK
        # --------------------------------------------

        incoming_unknown = self.find_unknown_words(
            original_message
        )

        for word in incoming_unknown:

            if word not in self.recorded_pending_words:

                add_pending_word(word)
                self.recorded_pending_words.add(word)

        self.debug("INCOMING MESSAGE RESULT", {
            "original_message": original_message,
            "unknown_words": incoming_unknown,
            "known": len(incoming_unknown) == 0
        })

        # --------------------------------------------
        # TEACH UNKNOWN WORDS ONE AT A TIME
        # --------------------------------------------

        if incoming_unknown:

            unknown_word = incoming_unknown[0]

            learning_request = self.build_learning_request(
                unknown_word
            )

            self.debug("TEACHING ACTION", {
                "word": unknown_word,
                "request": learning_request,
                "remaining_unknown_words": incoming_unknown
            })

            return "teach", unknown_word

        # --------------------------------------------
        # ALL WORDS ARE NOW KNOWN
        # --------------------------------------------

        safe_message = self.replace_unknown_words(
            original_message
        )

        self.debug("MESSAGE READY FOR CONVERSATION", {
            "original": original_message,
            "safe": safe_message
        })

        # Add the user message BEFORE generating the response.
        self.history.append({
            "role": "user",
            "content": safe_message
        })

        self.pending_message = None
        self.recorded_pending_words = set()

        self.debug("USER MESSAGE ADDED TO HISTORY", self.history)

        # --------------------------------------------
        # FACT EXTRACTION
        # --------------------------------------------

        if "?" not in original_message:

            self.debug("FACT EXTRACTION STARTED", original_message)

            extracted_facts = extract_facts(original_message)

            self.debug("FACT EXTRACTION RESULTS", extracted_facts)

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
                    "role": "assistant",
                    "content": prompt
                })

                self.debug("FACT CONFLICT DETECTED", {
                    "subject": fact["subject"],
                    "relationship": fact["relationship"],
                    "options": conflicting_values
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

        self.debug("NORMAL RESPONSE STARTED", {
            "message": original_message
        })

        answer = self.generate_response(original_message)

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        self.debug("CONVERSATION TURN COMPLETE", {
            "user": original_message,
            "eden": answer,
            "history": self.history
        })

        return "answer", answer
