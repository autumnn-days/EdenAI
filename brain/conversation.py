
import re
import json
import ollama
# PUSH CHECK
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

        # Keeps track of a message while Eden learns its words.
        self.pending_message = None
        self.recorded_pending_words = set()

    # ------------------------------------------------
    # VOCABULARY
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

        # A contraction can be taught as its own word.
        if knows_word(word):
            return True

        parts = self.expand_contraction(word)

        return all(knows_word(part) for part in parts)

    def find_unknown_words(self, message):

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

        pattern = re.compile(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b"
        )

        def replace(match):

            word = match.group(0)

            if self.word_is_known(word):
                return word

            return "[unfamiliar word]"

        return pattern.sub(replace, message)

    # ------------------------------------------------
    # TEACHING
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
                    self.word_is_known(request_word)
                    for request_word in request_words
                    if request_word != word.lower()
            ):
                return request

        if self.word_is_known("what"):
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
    # MODEL HELPERS
    # ------------------------------------------------

    def ask_model(self, messages, temperature=0.2, json_mode=False):

        options = {
            "temperature": temperature,
            "top_p": 0.9
        }

        arguments = {
            "model": self.model,
            "messages": messages,
            "options": options
        }

        if json_mode:
            arguments["format"] = "json"

        response = ollama.chat(**arguments)

        return response["message"]["content"].strip()

    def parse_json(self, response):

        try:
            result = json.loads(response)

            if isinstance(result, dict):
                return result

        except (json.JSONDecodeError, TypeError):
            pass

        return {}

    # ------------------------------------------------
    # UNDERSTANDING THE USER
    # ------------------------------------------------

    def interpret_message(self, message):

        conversation = "\n".join(
            f"{entry['role']}: {entry['content']}"
            for entry in self.history[-12:]
        )

        prompt = f"""
You are interpreting a conversation for Eden.

Do not write Eden's reply.

Understand what the user is communicating.

Consider:
- The latest message.
- Earlier messages.
- What the user might be asking.
- Whether the user is greeting Eden.
- Whether the user is asking a question.
- Whether the user is continuing an earlier thought.
- Whether the message is unclear.

Do not invent meanings for unfamiliar words.

A short message can still have a clear conversational purpose.
Do not interpret every short message as a request for
a word association.

Return JSON in this exact format:

{{
    "intent": "What the user is communicating",
    "response_goal": "What a relevant response should accomplish"
}}

CONVERSATION:
{conversation}

LATEST MESSAGE:
{message}
"""

        result = self.ask_model(
            [
                {
                    "role": "system",
                    "content": (
                        "You interpret conversational meaning. "
                        "Return only valid JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            json_mode=True
        )

        interpretation = self.parse_json(result)

        return {
            "intent": interpretation.get(
                "intent",
                "The user's intent is unclear."
            ),
            "response_goal": interpretation.get(
                "response_goal",
                "Respond to the user appropriately."
            )
        }

    # ------------------------------------------------
    # RESPONSE VALIDATION
    # ------------------------------------------------

    def response_is_relevant(self, candidate):

        conversation = "\n".join(
            f"{entry['role']}: {entry['content']}"
            for entry in self.history[-12:]
        )

        prompt = f"""
Evaluate Eden's proposed response.

CONVERSATION:
{conversation}

PROPOSED RESPONSE:
{candidate}

A response is relevant when it:
- Addresses what the user communicated.
- Answers the user's question when possible.
- Naturally continues the conversation.
- Asks for clarification when appropriate.

A response is not relevant when it:
- Is a random word association.
- Changes the subject without reason.
- Does not address the conversation.

Return JSON:

{{
    "relevant": true,
    "reason": "Brief explanation"
}}
"""

        result = self.ask_model(
            [
                {
                    "role": "system",
                    "content": (
                        "Evaluate conversational relevance strictly. "
                        "Return only valid JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1,
            json_mode=True
        )

        evaluation = self.parse_json(result)

        return evaluation.get("relevant") is True

    # ------------------------------------------------
    # RESPONSE GENERATION
    # ------------------------------------------------

    def generate_response(self, message):

        vocabulary = self.get_vocabulary_context()
        facts = self.get_fact_context()

        interpretation = self.interpret_message(message)

        system_message = f"""
You are Eden.

You are learning to communicate and understand the world.

Your vocabulary is limited. This is intentional.

YOUR UNDERSTANDING OF THE USER:

Intent:
{interpretation['intent']}

Response goal:
{interpretation['response_goal']}

CONVERSATION:
Use the conversation history.
Understand the latest message in its context.

COMMUNICATION:
- Respond to what the user actually means.
- Do not produce random word associations.
- Do not choose a word just because it is related
  to something the user said.
- One-word responses are acceptable only when
  they genuinely make sense.
- Ask questions when you need clarification.
- You may express uncertainty.
- Try to communicate naturally.

VOCABULARY:
- Only use words in the learned vocabulary below.
- Do not assume you know unfamiliar words.
- Do not invent definitions.
- Do not claim to understand something you have not learned.

KNOWLEDGE:
- The facts below are confirmed information.
- Do not treat guesses as confirmed facts.
- You may express uncertainty about things you do not know.

PERSONALITY:
- Develop your own conversational style.
- Do not force enthusiasm or humor.
- Do not invent memories or physical experiences.
- You may disagree with the user.

LEARNED VOCABULARY:

{vocabulary}

CONFIRMED FACTS:

{facts}

Write only the response you want to communicate.
"""

        retry_feedback = ""

        for attempt in range(3):

            current_system_message = system_message

            if retry_feedback:
                current_system_message += f"""

Your previous attempt was rejected.

{retry_feedback}

Try again with a different response.
"""

            messages = [
                {
                    "role": "system",
                    "content": current_system_message
                }
            ]

            messages.extend(self.history)

            draft = self.ask_model(
                messages,
                temperature=0.3
            )

            draft = draft.strip().strip('"')

            if not draft:
                retry_feedback = (
                    "Your response was empty. "
                    "Try to communicate something meaningful."
                )
                continue

            unknown_words = self.find_unknown_words(draft)

            if unknown_words:

                for word in unknown_words:
                    if word not in self.recorded_pending_words:
                        add_pending_word(word)
                        self.recorded_pending_words.add(word)

                retry_feedback = (
                        "Your response contained unfamiliar words: "
                        + ", ".join(unknown_words)
                        + ". Use only learned vocabulary."
                )

                continue

            if not self.response_is_relevant(draft):

                retry_feedback = (
                    "Your response was not relevant to the "
                    "conversation. Address the user's actual message."
                )

                continue

            final_response = (
                    draft[0].upper() + draft[1:]
            )

            self.language_reflections.append({
                "interpretation": interpretation,
                "response": final_response,
                "unfamiliar_words": []
            })

            return final_response

        # Never replace a failed response with an unrelated word.
        self.language_reflections.append({
            "interpretation": interpretation,
            "response": None,
            "unfamiliar_words": []
        })

        return ""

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

        message = message.strip()

        # --------------------------------------------
        # TRACK THE MESSAGE BEING PROCESSED
        # --------------------------------------------

        if self.pending_message != message:

            self.pending_message = message
            self.recorded_pending_words = set()

        incoming_unknown = self.find_unknown_words(message)

        # --------------------------------------------
        # TEACH UNKNOWN WORDS ONE AT A TIME
        # --------------------------------------------

        if incoming_unknown:

            for word in incoming_unknown:

                if word not in self.recorded_pending_words:
                    add_pending_word(word)
                    self.recorded_pending_words.add(word)

            unknown_word = incoming_unknown[0]

            return "teach", unknown_word

        # --------------------------------------------
        # THE ORIGINAL MESSAGE CAN NOW BE PROCESSED
        # --------------------------------------------

        safe_message = self.replace_unknown_words(message)

        self.history.append({
            "role": "user",
            "content": safe_message
        })

        self.pending_message = None
        self.recorded_pending_words = set()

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
        # NORMAL CONVERSATION
        # --------------------------------------------

        answer = self.generate_response(message)

        self.history.append({
            "role": "assistant",
            "content": answer
        })

        return "answer", answer
