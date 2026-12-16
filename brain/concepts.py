
import json
import ollama

from memory.database import (
    get_all_words,
    save_relationship,
    get_relationships
)


def discover_relationship():

    vocabulary = get_all_words()

    if len(vocabulary) < 2:
        return None

    vocabulary_text = "\n".join(
        f"{word}: {definition}"
        for word, definition in vocabulary
    )

    existing = get_relationships()

    existing_text = "\n".join(
        f"{subject} {relation} {obj} ({status})"
        for subject, relation, obj, status, reasoning in existing
    )

    prompt = f"""
You are helping Eden discover relationships between
concepts it has learned.

Here are Eden's learned words and definitions:

{vocabulary_text}

Here are relationships Eden has already considered:

{existing_text}

Find ONE logical relationship that can be reasonably
inferred from the definitions.

Do not invent facts that the definitions do not support.
Do not use concepts that are not in the learned vocabulary.
Do not repeat an existing relationship.

If no reliable relationship can be inferred, return:
{{"found": false}}

Otherwise return JSON in exactly this structure:

{{
    "found": true,
    "subject": "word",
    "relation": "relationship",
    "object": "word",
    "reasoning": "Explain why this relationship may be true."
}}

This is only a hypothesis, not a confirmed fact.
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

    if not result.get("found"):
        return None

    subject = result.get("subject", "").lower().strip()
    relation = result.get("relation", "").lower().strip()
    obj = result.get("object", "").lower().strip()
    reasoning = result.get("reasoning", "").strip()

    known_words = {
        word.lower() for word, definition in vocabulary
    }

    if subject not in known_words or obj not in known_words:
        return None

    if not subject or not relation or not obj:
        return None

    save_relationship(
        subject,
        relation,
        obj,
        reasoning
    )

    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "reasoning": reasoning
    }
