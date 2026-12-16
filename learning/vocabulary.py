
from memory.database import (
    initialize_database,
    teach_word,
    get_word,
    get_all_words,
    add_pending_word,
    get_pending_words,
    remove_pending_word
)

import re

FOUNDATIONAL_WORDS = {
    "hello": "A greeting used when meeting someone.",
    "hi": "An informal greeting used when meeting someone.",
    "goodbye": "A word used when leaving someone.",
    "yes": "A word expressing agreement.",
    "no": "A word expressing disagreement or refusal.",
    "i": "The person speaking.",
    "you": "The person being spoken to.",
    "what": "A word used to ask about something.",
    "why": "A word used to ask for a reason.",
    "how": "A word used to ask about a method or condition.",
    "is": "A word used to describe or identify something.",
    "are": "A word used to describe or identify people or things.",
    "have": "To possess or hold something.",
    "want": "To desire something.",
    "know": "To have information or understanding.",
    "think": "To form an idea or opinion.",
    "mean": "To express or signify something.",
    "and": "A word used to connect things or ideas.",
    "the": "A word used before a specific noun.",
    "a": "A word used before a general singular noun.",
    "this": "Something being referred to.",
    "that": "Something being referred to, often farther away.",
    "isn't": "A contraction meaning is not.",
    "don't": "A contraction meaning do not.",
    "an": "A word used before a singular noun beginning with a vowel sound.",
    "of": "A word used to show a relationship between things.",
    "in": "A word meaning inside or within something.",
    "on": "A word meaning touching or resting on a surface.",
    "where": "A word used to ask about a place.",
    "when": "A word used to ask about a time.",
    "who": "A word used to ask about a person.",
    "with": "A word meaning together or accompanied by something.",
    "it": "A word used to refer to a thing or animal.",
    "my": "A word showing that something belongs to me.",
    "your": "A word showing that something belongs to you.",
    "can": "A word used to express ability or possibility.",
    "do": "A word used to ask or talk about an action.",
    "to": "Used primarily to show direction, a destination, a receiver, or the basic form of a verb."
}


def initialize_vocabulary():

    initialize_database()

    for word, definition in FOUNDATIONAL_WORDS.items():

        if get_word(word) is None:
            teach_word(word, definition)


def knows_word(word):

    return get_word(word) is not None


def learn_word(word, definition):

    word = word.lower().strip()

    # Save the teacher's definition.
    teach_word(word, definition)

    # Remove the newly learned word from pending vocabulary.
    remove_pending_word(word)

    # Find unfamiliar words inside the definition.
    words = re.findall(
        r"\b[a-zA-Z']+\b",
        definition.lower()
    )

    for new_word in set(words):

        if not knows_word(new_word):
            add_pending_word(new_word)


def show_vocabulary():

    words = get_all_words()

    print("\n=== EDEN'S VOCABULARY ===")

    for word, definition in words:
        print(f"{word}: {definition}")

    print(f"\nTotal learned words: {len(words)}")
