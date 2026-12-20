
import json
import re
import ollama
import traceback

from memory.database import (
    save_grammar_pattern,
    get_grammar_patterns
)


def get_pattern_evidence(pattern):
    saved_patterns = get_grammar_patterns()
    matching_examples = []

    for record in saved_patterns:
        if record[1].strip().lower() == pattern.strip().lower():
            matching_examples.append({
                "example": record[2],
                "observation": record[3],
                "reasoning": record[4],
                "status": record[5]
            })

    return {
        "pattern": pattern,
        "evidence_count": len(matching_examples),
        "examples": matching_examples
    }


def phrase_appears_in_sentence(phrase, sentence):
    if not isinstance(phrase, str) or not phrase.strip():
        return False

    phrase_words = re.findall(
        r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
        phrase.lower()
    )

    sentence_words = re.findall(
        r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
        sentence.lower()
    )

    phrase_length = len(phrase_words)

    if phrase_length == 0:
        return False

    for index in range(len(sentence_words) - phrase_length + 1):
        if sentence_words[index:index + phrase_length] == phrase_words:
            return True

    return False


def normalize_role(value):
    """
    Convert string representations of null into Python None.
    Preserve valid strings and reject unexpected data types.
    """

    if value is None:
        return None

    if isinstance(value, str):
        value = value.strip()

        if value.lower() in ("null", "none", ""):
            return None

        return value

    return value


def observe_sentence(sentence, model="llama3.2"):

    sentence = sentence.strip()

    words = re.findall(
        r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b",
        sentence
    )

    if len(words) < 2:
        print("[GRAMMAR] Rejected: sentence too short.")
        return None

    prompt = f"""
Examine the grammatical structure of this sentence:

{sentence}

Identify the grammatical roles explicitly present.

Return JSON with these fields:
- subject: the subject
- verb: the main verb or verb phrase
- object: the direct object, or null
- complement: a subject complement, or null
- reasoning: briefly explain your choices

Rules:
- Only extract words or phrases appearing in the sentence.
- Do not invent missing words.
- Do not invent an implied subject.
- Distinguish a direct object from a subject complement.
- Do not force every sentence into SVO.
- If the roles cannot be identified, return an empty JSON object.
- Use actual JSON null, not the string "null", for missing roles.

Examples:

Sentence: I want music.
subject: I
verb: want
object: music
complement: null

Sentence: I am a musician.
subject: I
verb: am
object: null
complement: a musician

Sentence: You know me.
subject: You
verb: know
object: me
complement: null

Return only valid JSON.
"""

    try:

        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            format="json",
            options={"temperature": 0}
        )

        content = response["message"]["content"]

        print("\n[GRAMMAR] RAW MODEL RESPONSE:")
        print(content)

        result = json.loads(content)

        print("[GRAMMAR] PARSED RESPONSE:")
        print(result)

        if not isinstance(result, dict):
            print("[GRAMMAR] Rejected: response is not a dictionary.")
            return None

        if not result:
            print("[GRAMMAR] Rejected: model returned empty JSON.")
            return None

        subject = result.get("subject")
        verb = result.get("verb")
        object_role = result.get("object")
        complement = result.get("complement")
        reasoning = result.get("reasoning", "")

        # Subject and verb are required.
        if not isinstance(subject, str):
            print("[GRAMMAR] Rejected: subject is missing or invalid.")
            return None

        if not isinstance(verb, str):
            print("[GRAMMAR] Rejected: verb is missing or invalid.")
            return None

        subject = subject.strip()
        verb = verb.strip()

        if not subject or not verb:
            print("[GRAMMAR] Rejected: subject or verb is empty.")
            return None

        # Normalize optional grammatical roles.
        object_role = normalize_role(object_role)
        complement = normalize_role(complement)

        # Validate optional role types.
        if object_role is not None and not isinstance(object_role, str):
            print("[GRAMMAR] Rejected: object has invalid type.")
            return None

        if complement is not None and not isinstance(complement, str):
            print("[GRAMMAR] Rejected: complement has invalid type.")
            return None

        if object_role and complement:
            print("[GRAMMAR] Rejected: both object and complement assigned.")
            return None

        if not isinstance(reasoning, str):
            reasoning = ""

        reasoning = reasoning.strip()

        # Verify that extracted roles appear in the original sentence.
        if not phrase_appears_in_sentence(subject, sentence):
            print("[GRAMMAR] Rejected: subject does not appear in sentence.")
            return None

        if not phrase_appears_in_sentence(verb, sentence):
            print("[GRAMMAR] Rejected: verb does not appear in sentence.")
            return None

        if object_role:
            if not phrase_appears_in_sentence(object_role, sentence):
                print("[GRAMMAR] Rejected: object does not appear in sentence.")
                return None

        if complement:
            if not phrase_appears_in_sentence(complement, sentence):
                print("[GRAMMAR] Rejected: complement does not appear in sentence.")
                return None

        # Determine the pattern from the extracted roles.
        if object_role:
            pattern = "SVO"

        elif complement:
            pattern = "SVC"

        else:
            pattern = "SV"

        observation = (
            f"Subject: {subject}; "
            f"Verb: {verb}; "
            f"Object: {object_role or 'None'}; "
            f"Complement: {complement or 'None'}"
        )

        # Save the observation.
        save_grammar_pattern(
            pattern=pattern,
            example=sentence,
            observation=observation,
            reasoning=reasoning
        )

        # Retrieve supporting examples.
        evidence = get_pattern_evidence(pattern)

        print("[GRAMMAR] Observation saved successfully.")

        return {
            "pattern": pattern,
            "example": sentence,
            "subject": subject,
            "verb": verb,
            "object": object_role,
            "complement": complement,
            "observation": observation,
            "reasoning": reasoning,
            "evidence_count": evidence["evidence_count"],
            "supporting_examples": evidence["examples"],
            "status": "hypothesis"
        }

    except Exception:
        print("[GRAMMAR] ERROR:")
        traceback.print_exc()
        return None
