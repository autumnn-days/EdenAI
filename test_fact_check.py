from memory.database import get_connection

with get_connection() as connection:
    connection.execute(
        "DELETE FROM facts WHERE subject = ?",
        ("shark",)
    )

print("Shark test facts cleared.")