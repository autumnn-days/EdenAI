
import sqlite3
from pathlib import Path


DATABASE_PATH = Path(__file__).parent.parent / "data" / "eden.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    with get_connection() as connection:

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS vocabulary (
                                                                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                                                                     word TEXT NOT NULL COLLATE NOCASE UNIQUE,
                                                                     definition TEXT NOT NULL,
                                                                     learned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                           )
                           """)

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS pending_words (
                                                                        word TEXT PRIMARY KEY COLLATE NOCASE,
                                                                        encounters INTEGER DEFAULT 1,
                                                                        added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                           )
                           """)

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS relationships (
                                                                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                                                                        subject TEXT NOT NULL,
                                                                        relation TEXT NOT NULL,
                                                                        object TEXT NOT NULL,
                                                                        status TEXT NOT NULL DEFAULT 'hypothesis',
                                                                        reasoning TEXT DEFAULT '',
                                                                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                                                        UNIQUE(subject, relation, object)
                               )
                           """)

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS curiosities (
                                                                      id INTEGER PRIMARY KEY AUTOINCREMENT,
                                                                      curiosity TEXT NOT NULL,
                                                                      origin TEXT DEFAULT '',
                                                                      reasoning TEXT DEFAULT '',
                                                                      attempted_explanation TEXT DEFAULT '',
                                                                      status TEXT NOT NULL DEFAULT 'developing',
                                                                      created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                           )
                           """)

        # Upgrade older relationship databases safely.
        columns = [
            row[1] for row in
            connection.execute("PRAGMA table_info(relationships)")
        ]

        if "reasoning" not in columns:
            connection.execute("""
                               ALTER TABLE relationships
                                   ADD COLUMN reasoning TEXT DEFAULT ''
                               """)

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS facts (
                                                                id INTEGER PRIMARY KEY AUTOINCREMENT,
                                                                subject TEXT NOT NULL,
                                                                relationship TEXT NOT NULL,
                                                                information TEXT NOT NULL,
                                                                source TEXT NOT NULL,
                                                                confidence REAL DEFAULT 1.0,
                                                                status TEXT NOT NULL DEFAULT 'confirmed',
                                                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                                                UNIQUE(subject, relationship, information)
                               )
                           """)

        # ----------------------------------------
        # GRAMMAR PATTERNS
        # ----------------------------------------

        connection.execute("""
                           CREATE TABLE IF NOT EXISTS grammar_patterns (
                                                                           id INTEGER PRIMARY KEY AUTOINCREMENT,
                                                                           pattern TEXT NOT NULL,
                                                                           example TEXT NOT NULL,
                                                                           observation TEXT NOT NULL,
                                                                           reasoning TEXT DEFAULT '',
                                                                           status TEXT NOT NULL DEFAULT 'hypothesis',
                                                                           created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                                                           UNIQUE(pattern, example)
                               )
                           """)

        connection.commit()


# -------------------------
# VOCABULARY
# -------------------------

def teach_word(word, definition):
    with get_connection() as connection:
        connection.execute("""
                           INSERT INTO vocabulary (word, definition)
                           VALUES (?, ?)
                               ON CONFLICT(word) DO UPDATE SET
                               definition = excluded.definition
                           """, (word.lower().strip(), definition.strip()))


def get_word(word):
    with get_connection() as connection:
        result = connection.execute(
            "SELECT definition FROM vocabulary WHERE word = ?",
            (word.lower().strip(),)
        ).fetchone()

    return result[0] if result else None


def get_all_words():
    with get_connection() as connection:
        return connection.execute("""
                                  SELECT word, definition
                                  FROM vocabulary
                                  ORDER BY word
                                  """).fetchall()


# -------------------------
# PENDING WORDS
# -------------------------

def add_pending_word(word):
    word = word.lower().strip()

    if not word:
        return 0

    with get_connection() as connection:
        connection.execute("""
                           INSERT INTO pending_words (word)
                           VALUES (?)
                               ON CONFLICT(word) DO UPDATE SET
                               encounters = encounters + 1
                           """, (word,))

        result = connection.execute(
            "SELECT encounters FROM pending_words WHERE word = ?",
            (word,)
        ).fetchone()

    return result[0]


def get_pending_words():
    with get_connection() as connection:
        return connection.execute("""
                                  SELECT word, encounters
                                  FROM pending_words
                                  ORDER BY encounters DESC, word
                                  """).fetchall()


def remove_pending_word(word):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM pending_words WHERE word = ?",
            (word.lower().strip(),)
        )


# -------------------------
# RELATIONSHIPS
# -------------------------

def save_relationship(subject, relation, obj, reasoning=""):
    with get_connection() as connection:
        connection.execute("""
                           INSERT OR IGNORE INTO relationships
                (subject, relation, object, reasoning)
            VALUES (?, ?, ?, ?)
                           """, (
                               subject.lower().strip(),
                               relation.lower().strip(),
                               obj.lower().strip(),
                               reasoning.strip()
                           ))


def confirm_relationship(subject, relation, obj):
    with get_connection() as connection:
        connection.execute("""
                           UPDATE relationships
                           SET status = 'confirmed'
                           WHERE subject = ?
                             AND relation = ?
                             AND object = ?
                           """, (
                               subject.lower().strip(),
                               relation.lower().strip(),
                               obj.lower().strip()
                           ))


def reject_relationship(subject, relation, obj):
    with get_connection() as connection:
        connection.execute("""
                           UPDATE relationships
                           SET status = 'rejected'
                           WHERE subject = ?
                             AND relation = ?
                             AND object = ?
                           """, (
                               subject.lower().strip(),
                               relation.lower().strip(),
                               obj.lower().strip()
                           ))


def get_relationships(status=None):
    with get_connection() as connection:

        if status:
            return connection.execute("""
                                      SELECT subject, relation, object, status, reasoning
                                      FROM relationships
                                      WHERE status = ?
                                      ORDER BY subject
                                      """, (status,)).fetchall()

        return connection.execute("""
                                  SELECT subject, relation, object, status, reasoning
                                  FROM relationships
                                  ORDER BY subject
                                  """).fetchall()


# -------------------------
# CURIOSITIES
# -------------------------

def save_curiosity(curiosity, origin="", reasoning=""):
    with get_connection() as connection:
        cursor = connection.execute("""
                                    INSERT INTO curiosities
                                        (curiosity, origin, reasoning)
                                    VALUES (?, ?, ?)
                                    """, (
                                        curiosity.strip(),
                                        origin.strip(),
                                        reasoning.strip()
                                    ))

        return cursor.lastrowid


def update_curiosity_explanation(curiosity_id, explanation):
    with get_connection() as connection:
        connection.execute("""
                           UPDATE curiosities
                           SET attempted_explanation = ?
                           WHERE id = ?
                           """, (explanation.strip(), curiosity_id))


def update_curiosity_status(curiosity_id, status):
    allowed_statuses = {
        "developing",
        "expressible",
        "asked",
        "answered"
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid curiosity status.")

    with get_connection() as connection:
        connection.execute("""
                           UPDATE curiosities
                           SET status = ?
                           WHERE id = ?
                           """, (status, curiosity_id))


def get_curiosities(status=None):
    with get_connection() as connection:

        if status:
            return connection.execute("""
                                      SELECT id, curiosity, origin, reasoning,
                                             attempted_explanation, status
                                      FROM curiosities
                                      WHERE status = ?
                                      ORDER BY created_at
                                      """, (status,)).fetchall()

        return connection.execute("""
                                  SELECT id, curiosity, origin, reasoning,
                                         attempted_explanation, status
                                  FROM curiosities
                                  ORDER BY created_at
                                  """).fetchall()


# -------------------------
# FACTS AND KNOWLEDGE
# -------------------------

def save_fact(subject, relationship, information,
              source, confidence=1.0, status="confirmed"):

    with get_connection() as connection:
        connection.execute("""
                           INSERT INTO facts
                           (subject, relationship, information,
                            source, confidence, status)
                           VALUES (?, ?, ?, ?, ?, ?)
                               ON CONFLICT(subject, relationship, information)
            DO UPDATE SET
                               source = excluded.source,
                                                  confidence = excluded.confidence,
                                                  status = excluded.status
                           """, (
                               subject.lower().strip(),
                               relationship.lower().strip(),
                               information.lower().strip(),
                               source.lower().strip(),
                               confidence,
                               status.lower().strip()
                           ))


def get_facts(subject=None, status=None):

    with get_connection() as connection:

        query = """
                SELECT id, subject, relationship, information,
                       source, confidence, status
                FROM facts
                WHERE 1 = 1 \
                """

        parameters = []

        if subject:
            query += " AND subject = ?"
            parameters.append(subject.lower().strip())

        if status:
            query += " AND status = ?"
            parameters.append(status.lower().strip())

        query += " ORDER BY created_at"

        return connection.execute(
            query, parameters
        ).fetchall()


def update_fact_status(fact_id, status):

    allowed_statuses = {
        "confirmed",
        "hypothesis",
        "disputed",
        "rejected"
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid fact status.")

    with get_connection() as connection:
        connection.execute("""
                           UPDATE facts
                           SET status = ?
                           WHERE id = ?
                           """, (status, fact_id))


def resolve_fact_conflict(subject, relationship, correct_information):

    subject = subject.lower().strip()
    relationship = relationship.lower().strip()
    correct_information = correct_information.lower().strip()

    if not all((subject, relationship, correct_information)):
        return False

    with get_connection() as connection:

        # Save or update the teacher's clarification.
        connection.execute("""
                           INSERT INTO facts (
                               subject,
                               relationship,
                               information,
                               source,
                               confidence,
                               status
                           )
                           VALUES (?, ?, ?, 'teacher', 1.0, 'confirmed')
                               ON CONFLICT(subject, relationship, information)
            DO UPDATE SET
                               source = 'teacher',
                                                  confidence = 1.0,
                                                  status = 'confirmed'
                           """, (
                               subject,
                               relationship,
                               correct_information
                           ))

        # Mark every competing version as rejected.
        connection.execute("""
                           UPDATE facts
                           SET status = 'rejected'
                           WHERE subject = ?
                             AND relationship = ?
                             AND information != ?
                           """, (
                               subject,
                               relationship,
                               correct_information
                           ))

    return True


# -------------------------
# GRAMMAR LEARNING
# -------------------------

def save_grammar_pattern(pattern, example, observation, reasoning=""):

    if not all((pattern.strip(), example.strip(), observation.strip())):
        return False

    with get_connection() as connection:
        connection.execute("""
                           INSERT OR IGNORE INTO grammar_patterns
                (pattern, example, observation, reasoning)
            VALUES (?, ?, ?, ?)
                           """, (
                               pattern.strip(),
                               example.strip(),
                               observation.strip(),
                               reasoning.strip()
                           ))

    return True


def get_grammar_patterns(status=None):

    with get_connection() as connection:

        if status:
            return connection.execute("""
                                      SELECT id, pattern, example, observation,
                                             reasoning, status
                                      FROM grammar_patterns
                                      WHERE status = ?
                                      ORDER BY created_at
                                      """, (status,)).fetchall()

        return connection.execute("""
                                  SELECT id, pattern, example, observation,
                                         reasoning, status
                                  FROM grammar_patterns
                                  ORDER BY created_at
                                  """).fetchall()


def update_grammar_pattern_status(pattern_id, status):

    allowed_statuses = {
        "hypothesis",
        "confirmed",
        "rejected"
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid grammar pattern status.")

    with get_connection() as connection:
        connection.execute("""
                           UPDATE grammar_patterns
                           SET status = ?
                           WHERE id = ?
                           """, (status, pattern_id))
