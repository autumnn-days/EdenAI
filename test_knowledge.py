
from learning.knowledge import extract_facts
from memory.database import get_facts

message = "I think the shark might be gray."

print("Extracting facts...")

result = extract_facts(message)

print("\nExtracted facts:")
print(result)

print("\nSaved facts:")
for fact in get_facts("shark"):
    print(fact)
