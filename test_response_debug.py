from memory.database import get_facts

print("=== SHARK KNOWLEDGE ===")

for fact in get_facts("shark"):
    print(fact)