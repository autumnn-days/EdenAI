
from learning.knowledge import extract_facts
from memory.database import get_facts, get_connection

# Reset only shark facts for a clean test.
with get_connection() as connection:
    connection.execute(
        "DELETE FROM facts WHERE subject = ?",
        ("shark",)
    )

print("\n=== TEST 1: CONFIRMED FACT ===")
print(extract_facts("The shark is gray."))

print("\n=== TEST 2: UNCERTAIN CONFLICT ===")
print(extract_facts("I think the shark might be blue."))

print("\n=== TEST 3: CONFIRMING THE HYPOTHESIS ===")
print(extract_facts("The shark is blue."))

print("\n=== FINAL KNOWLEDGE ===")

for fact in get_facts("shark"):
    print(fact)
