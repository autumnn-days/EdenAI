
import json
import ollama

from memory.database import (
    save_fact,
    get_facts,
    update_fact_status
)


def extract_facts(message):

    prompt = f"""
You are Eden's fact extraction system.

Identify information explicitly stated by the teacher.

Teacher's message:
{message}

RULES:

- Extract only information directly stated.
- Never use outside knowledge.
- Never invent details.
- Never turn questions into facts.
- Ignore greetings and statements without useful facts.
- Represent facts using subject, relationship,
  and information.

STATUS RULES:

- Clearly stated facts are "confirmed".
- Uncertain statements are "hypothesis".
- Look for phrases such as "I think", "maybe",
  "possibly", "might", and "probably".
- Uncertain statements must still be extracted.
- Do not discard information because it is uncertain.

Example:

Message: I think the shark might be blue.

Result:
{{
    "facts": [
        {{
            "subject": "shark",
            "relationship": "color",
            "information": "blue",
            "status": "hypothesis"
        }}
    ]
}}

Return JSON in this format:

{{
    "facts": []
}}
"""

    try:
        response = ollama.chat(
            model="llama3.2",
            messages=[
                {"role": "user", "content": prompt}
            ],
            format="json"
        )

        result = json.loads(
            response["message"]["content"]
        )

    except (json.JSONDecodeError, KeyError, TypeError):
        return []

    if not isinstance(result, dict):
        return []

    extracted = result.get("facts", [])

    if not isinstance(extracted, list):
        return []

    saved_facts = []

    for fact in extracted:

        if not isinstance(fact, dict):
            continue

        subject = fact.get("subject", "")
        relationship = fact.get("relationship", "")
        information = fact.get("information", "")

        if not all(
                isinstance(value, str) and value.strip()
                for value in (subject, relationship, information)
        ):
            continue

        subject = subject.strip().lower()
        relationship = relationship.strip().lower()
        information = information.strip().lower()

        status = fact.get("status", "hypothesis")

        if status not in ("confirmed", "hypothesis"):
            status = "hypothesis"

        # Retrieve existing facts about this subject.
        existing_facts = get_facts(subject)

        # Only compare facts with the same relationship.
        related_facts = [
            existing
            for existing in existing_facts
            if existing[2].strip().lower() == relationship
        ]

        # Find an existing version of this exact fact.
        matching_fact = next(
            (
                existing
                for existing in related_facts
                if existing[3].strip().lower() == information
            ),
            None
        )

        # ------------------------------------------------
        # HYPOTHESIS HANDLING
        # ------------------------------------------------

        if status == "hypothesis":

            # Never downgrade an already confirmed fact.
            if matching_fact and matching_fact[6] == "confirmed":
                status = "confirmed"

            # Never automatically resolve disputed knowledge.
            elif matching_fact and matching_fact[6] == "disputed":
                status = "disputed"

        # ------------------------------------------------
        # CONFIRMED FACT HANDLING
        # ------------------------------------------------

        else:

            # Find different facts that are confirmed
            # or already disputed.
            conflicting_facts = [
                existing
                for existing in related_facts
                if existing[3].strip().lower() != information
                   and existing[6] in ("confirmed", "disputed")
            ]

            if conflicting_facts:

                # A new assertion cannot automatically
                # resolve an existing contradiction.
                for existing in conflicting_facts:

                    if existing[6] == "confirmed":
                        update_fact_status(
                            existing[0],
                            "disputed"
                        )

                status = "disputed"

            elif matching_fact and matching_fact[6] == "disputed":

                # An unresolved disputed fact needs
                # further investigation or teacher clarification.
                status = "disputed"

            else:

                # No conflicting confirmed knowledge exists.
                # This also upgrades a matching hypothesis.
                status = "confirmed"

        confidence = {
            "confirmed": 1.0,
            "hypothesis": 0.5,
            "disputed": 0.25
        }[status]

        save_fact(
            subject=subject,
            relationship=relationship,
            information=information,
            source="teacher",
            confidence=confidence,
            status=status
        )

        saved_facts.append({
            "subject": subject,
            "relationship": relationship,
            "information": information,
            "status": status
        })

    return saved_facts
