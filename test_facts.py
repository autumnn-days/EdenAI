
from memory.database import (
    initialize_database,
    save_fact,
    get_facts
)

initialize_database()

save_fact(
    subject="shark",
    relationship="color",
    information="gray",
    source="teacher"
)

facts = get_facts("shark")

for fact in facts:
    print(fact)
