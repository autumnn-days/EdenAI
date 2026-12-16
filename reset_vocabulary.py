
from memory.database import get_connection
from learning.vocabulary import initialize_vocabulary, get_all_words


TABLES_TO_RESET = [
    "vocabulary",
    "pending_words",
    "facts",
    "relationships",
    "curiosities",
]


def reset_eden():
    print("=" * 45)
    print("EDEN FULL MEMORY RESET")
    print("=" * 45)

    print("\nThis will erase Eden's stored learning:")
    for table in TABLES_TO_RESET:
        print(f"- {table}")

    print("\nFoundational vocabulary will be restored.")
    print("The database structure will remain intact.")

    confirmation = input(
        "\nType FULL RESET to continue: "
    ).strip()

    if confirmation != "FULL RESET":
        print("\nReset cancelled.")
        return

    connection = get_connection()

    try:
        existing_tables = {
            row[0]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                """
            ).fetchall()
        }

        print("\nClearing stored learning...")

        for table in TABLES_TO_RESET:
            if table in existing_tables:
                connection.execute(f"DELETE FROM {table}")
                print(f"Cleared: {table}")
            else:
                print(f"Not found: {table}")

        connection.commit()

        remaining_tables = sorted(
            existing_tables - set(TABLES_TO_RESET)
        )

        print("\nOther database tables preserved:")
        for table in remaining_tables:
            if not table.startswith("sqlite_"):
                print(f"- {table}")

    finally:
        connection.close()

    print("\nRestoring foundational vocabulary...")
    initialize_vocabulary()

    words = get_all_words()

    print(f"\nFoundational words restored: {len(words)}")

    connection = get_connection()

    try:
        print("\nVerifying reset:")

        for table in TABLES_TO_RESET:
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            print(f"{table}: {count} records")

    finally:
        connection.close()

    print("\nFull reset complete!")
    print("=" * 45)


if __name__ == "__main__":
    reset_eden()
