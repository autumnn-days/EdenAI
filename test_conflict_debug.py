from learning.knowledge import extract_facts
from memory.database import get_facts

print("\n=== EXISTING SHARK FACTS ===")

for fact in get_facts("shark"):
    print(fact)

print("\n=== EXTRACTING BLUE FACT ===")

result = extract_facts("The shark is blue.")

print("Extraction result:", result)

print("\n=== UPDATED SHARK FACTS ===")

for fact in get_facts("shark"):
    print(fact)