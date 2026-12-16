
import json
import re
import ollama

from memory.database import (
    get_all_words,
    get_curiosities,
    save_curiosity,
    update_curiosity_explanation,
    update_curiosity_status
)


def get_known_words():
    vocabulary = get_all_words()

    return {
        word.lower()
        for word, definition in vocabulary
    }


def find_unknown_words(text):
    known_words = get_known_words()

    words = re.findall(r"\b[a-zA-Z']+\b", text.lower())

    return list(dict.fromkeys(
        word for word in words
        if word not in known_words
    ))


def develop_curiosity(conversation_context=""):

    vocabulary = get_all_words()

    if len(vocabulary) < 2:
        return None

    vocabulary_text = "\n".join(
        f"{word}: {definition}"
        for word, definition in vocabulary
    )

    existing_curiosities = get_curiosities()

    existing_text = "\n".join(
        curiosity[1]
        for curiosity in existing_curiosities
    )

    prompt = f"""
You are helping Eden develop its own curiosity.
Recent conversation:

{conversation_context}

Use this conversation as Eden's recent experience.
Prefer developing a curiosity that grows naturally from
something discussed in this conversation.
Eden has learned these words and definitions:

{vocabulary_text}

Things Eden is already curious about:

{existing_text}

Think of ONE new thing Eden might genuinely wonder about.

Rules:
- Base the curiosity on Eden's learned knowledge.
- Eden is allowed to wonder about things it does not understand.
- Do not pretend Eden knows the answer.
- Do not simply turn a definition into a relationship.
- Avoid repeating existing curiosities.

Return JSON:

{{
    "curiosity": "What Eden wonders about",
    "origin": "What made Eden wonder about it",
    "reasoning": "Why Eden became curious"
}}

Return only valid JSON.
"""

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "user", "content": prompt}
        ],
        format="json"
    )

    try:
        result = json.loads(response["message"]["content"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None

    curiosity = result.get("curiosity", "").strip()
    origin = result.get("origin", "").strip()
    reasoning = result.get("reasoning", "").strip()

    if not curiosity or not origin or not reasoning:
        return None

    curiosity_id = save_curiosity(
        curiosity,
        origin,
        reasoning
    )

    return {
        "id": curiosity_id,
        "curiosity": curiosity,
        "origin": origin,
        "reasoning": reasoning
    }


def express_curiosity(curiosity_id):

    curiosities = get_curiosities()

    curiosity_data = next(
        (item for item in curiosities if item[0] == curiosity_id),
        None
    )

    if not curiosity_data:
        return None

    curiosity = curiosity_data[1]

    unknown_words = find_unknown_words(curiosity)
    if not unknown_words:
        update_curiosity_explanation(
            curiosity_id,
            curiosity
        )

        update_curiosity_status(
            curiosity_id,
            "expressible"
        )

        return curiosity

    vocabulary = get_all_words()

    vocabulary_text = "\n".join(
        f"{word}: {definition}"
        for word, definition in vocabulary
    )

    prompt = f"""
You are helping Eden express its own curiosity.

Eden wonders:

{curiosity}

However, Eden does not know these words:

{", ".join(unknown_words)}

Here is Eden's complete known vocabulary:

{vocabulary_text}

Rewrite Eden's curiosity using ONLY words in its
known vocabulary.

Rules:
- Preserve the original meaning as much as possible.
- Do not introduce new words.
- Do not change the curiosity into an unrelated question.
- If it cannot be expressed, return an empty string.
- Do not use punctuation that introduces extra words.

Return JSON:

{{
    "expression": "The rewritten curiosity"
}}

Return only valid JSON.
"""

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "user", "content": prompt}
        ],
        format="json"
    )

    try:
        result = json.loads(response["message"]["content"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None

    expression = result.get("expression", "").strip()

    if not expression:
        return None

    # Independently verify every word.
    if find_unknown_words(expression):
        return None

    update_curiosity_explanation(
        curiosity_id,
        expression
    )

    update_curiosity_status(
        curiosity_id,
        "expressible"
    )

    return expression
