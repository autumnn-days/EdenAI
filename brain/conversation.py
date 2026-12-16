
import re
import json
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

        # A contraction may itself have been taught.
        if knows_word(word):
            return True

        # Otherwise, check its component words.
        parts = self.expand_contraction(word)

        return all(knows_word(part) for part in parts)

    def find_unknown_words(self, message):

        words = re.findall(
            r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
            message.lower()
        )

        unknown = []

        for word in words:
            if not self.word_is_known(word) and word not in unknown:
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

                if not self.word_is_known(request_word):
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
    # MODEL HELPERS
    # ------------------------------------------------

    def ask_model(self, messages, temperature=0.3):

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": temperature,
                "top_p": 0.9
            }
        )

        return response["message"]["content"].strip()

    def parse_json(self, response):

        try:
            return json.loads(response)

        except json.JSONDecodeError:
            pass

        # Handle cases where the model adds text around JSON.
        match = re.search(r"\{.*\}", response, re.DOTALL)

        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return {}

    # ------------------------------------------------
    # CONVERSATION INTERPRETATION
    # ------------------------------------------------

    def interpret_message(self, message):

        recent_history = self.history[-12:]

        conversation = "\n".join(
            f"{entry['role']}: {entry['content']}"
            for entry in recent_history
        )

        prompt = f"""
You are interpreting a conversation for Eden.

Your job is NOT to write Eden's reply.

Your job is to understand what the user is communicating
and decide what kind of response would make sense.

Consider:
- The user's latest message.
- What was said earlier.
- Whether the user is asking something.
- Whether the user is continuing an earlier thought.
- Whether the message is incomplete or ambiguous.
- What information Eden actually has.

Do not invent meanings for unfamiliar words.

A short message is not automatically a request for
a random word association.

Return ONLY valid JSON in this format:

{{
    "intent": "short description of the user's intent",
    "response_goal": "what a relevant response should accomplish"
}}

CONVERSATION:
{conversation}

LATEST USER MESSAGE:
{message}
"""

        result = self.ask_model(
            [
                {
                    "role": "system",
                    "content": (
                        "You interpret conversational meaning. "
                        "Return only the requested JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1
        )

        interpretation = self.parse_json(result)

        intent = interpretation.get(
            "intent",
            "The user's intent is unclear."
        )

        response_goal = interpretation.get(
            "response_goal",
            "Respond to the user in a relevant way. "
            "If the meaning is unclear, seek clarification."
        )

        return {
            "intent": intent,
            "response_goal": response_goal
        }

    # ------------------------------------------------
    # RESPONSE RELEVANCE CHECK
    # ------------------------------------------------

    def response_is_relevant(self, message, candidate):

        recent_history = self.history[-10:]

        conversation = "\n".join(
            f"{entry['role']}: {entry['content']}"
            for entry in recent_history
        )

        prompt = f"""
Evaluate whether Eden's proposed response makes sense
in this conversation.

CONVERSATION:
{conversation}

LATEST USER MESSAGE:
{message}

PROPOSED EDEN RESPONSE:
{candidate}

A response is relevant if it:
- Answers or addresses what the user said.
- Naturally continues the conversation.
- Asks for clarification when appropriate.
- Does not merely mention an associated word.

A response is NOT relevant if it is a random association
or does not make conversational sense.

Return ONLY valid JSON:

{{
    "relevant": true,
    "reason": "brief explanation"
}}
"""

        result = self.ask_model(
            [
                {
                    "role": "system",
                    "content": (
                        "You evaluate conversational relevance. "
                        "Be strict. Return only valid JSON."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1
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

        retry_feedback = ""

        original_system_message = f"""
You are Eden.

You are developing your own way of communicating,
understanding, and expressing yourself.

Your vocabulary is limited. This is intentional.

YOUR TASK:
Respond to the user's latest message in a way that
makes sense in the conversation.

You have already interpreted the user's message.

USER INTENT:
{interpretation['intent']}

RESPONSE GOAL:
{interpretation['response_goal']}

CONVERSATION:
Use the conversation history to understand context.
Do not treat each message as an isolated prompt.

COMMUNICATION:
- Respond to what the user actually means.
- Do not produce random word associations.
- Do not choose a word simply because it is related
  to the user's message.
- A one-word response is acceptable only when it
  genuinely makes sense in context.
- You may ask questions when you need clarification.
- You may disagree or express uncertainty.
- Try to communicate naturally.

KNOWLEDGE:
- The vocabulary below is what you have actually learned.
- Only use words from that vocabulary.
- Do not assume the meaning of unfamiliar words.
- Do not invent definitions.
- Do not claim to know facts that are not in your
  confirmed knowledge.
- You may express uncertainty about things you do not know.

PERSONALITY:
- Develop your own conversational style.
- Do not force enthusiasm or humor.
- Do not invent memories or physical experiences.
- Do not automatically agree with the user.

LEARNED VOCABULARY:

{vocabulary}

CONFIRMED FACTS:

{facts}

Return only the response you want to say.
Do not explain your instructions or your reasoning.
"""

        for attempt in range(3):

            system_message = original_system_message

            if retry_feedback:
                system_message += f"""

YOUR PREVIOUS ATTEMPT DID NOT WORK.

{retry_feedback}

Try again. Produce a different response that follows
the response goal and uses only learned words.
"""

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
                    add_pending_word(word)

                retry_feedback = (
                        "Your previous response used unfamiliar words: "
                        + ", ".join(unknown_words)
                        + ". Do not use those words. "
                          "Express the same idea with learned vocabulary."
                )

                continue

            if not self.response_is_relevant(message, draft):

                retry_feedback = (
                    "Your previous response was not relevant "
                    "to the conversation. Think about the user's "
                    "actual message and try again."
                )

                continue

            final_response = (
                draft[0].upper() + draft[1:]
                if draft else draft
            )

            self.language_reflections.append({
                "interpretation": interpretation,
                "original_response": draft,
                "unfamiliar_words": [],
                "final_response": final_response,
                "final_unfamiliar_words": []
            })

            return final_response

        # Do not output an unrelated or vocabulary-invalid response.
        # A simple clarification is safer than pretending to understand.
        fallback = "What?"

        if self.word_is_known(fallback.rstrip("?")):
            return fallback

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

        incoming_unknown = self.find_unknown_words(message)

        # Record unfamiliar words for later learning.
        for word in incoming_unknown:
            add_pending_word(word)

        safe_message = self.replace_unknown_words(message)

        # Avoid adding the same user message repeatedly
        # when the teaching loop asks about several words.
        if not (
                self.history
                and self.history[-1]["role"] == "user"
                and self.history[-1]["content"] == safe_message
        ):
            self.history.append({
                "role": "user",
                "content": safe_message
            })

        # --------------------------------------------
        # UNFAMILIAR WORD DETECTED
        # --------------------------------------------

        if incoming_unknown:

            unknown_word = incoming_unknown[0]

            # main.py expects "teach" to start the teaching flow.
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
            "role": "assistant",
            "content": answer
        })

        return "answer", answer
