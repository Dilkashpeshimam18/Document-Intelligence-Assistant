import json
import sqlite3

from pathlib import Path
from langchain_core.documents import Document


class SQLiteParentStore:

    def __init__(self, database_path="data/parent_store.db"):

        self.database_path = str(Path(database_path).resolve())

        Path(self.database_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    def _connect(self):

        return sqlite3.connect(self.database_path)

    def _initialize_database(self):

        with self._connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS parents (
                    parent_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    page_content TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_parents_document_id
                ON parents(document_id)
            """)

    def add_documents(self, documents):

        if not documents:
            return 0

        records = []

        for document in documents:

            parent_id = document.metadata.get("parent_id")
            document_id = document.metadata.get("document_id")

            if not parent_id or not document_id:
                raise ValueError(
                    "Parent document must contain parent_id and document_id."
                )

            records.append(
                (
                    parent_id,
                    document_id,
                    document.page_content,
                    json.dumps(document.metadata, default=str),
                )
            )

        with self._connect() as connection:

            connection.executemany(
                """
                INSERT OR REPLACE INTO parents (
                    parent_id,
                    document_id,
                    page_content,
                    metadata
                )
                VALUES (?, ?, ?, ?)
            """,
                records,
            )

        return len(records)

    def get(self, parent_id):

        if not parent_id:
            return None

        with self._connect() as connection:

            row = connection.execute(
                """
                SELECT page_content, metadata
                FROM parents
                WHERE parent_id = ?
            """,
                (parent_id,),
            ).fetchone()

        if row is None:
            return None

        return Document(
            page_content=row[0],
            metadata=json.loads(row[1]),
        )

    def get_many(self, parent_ids):

        if not parent_ids:
            return []

        # Preserve the requested order and remove duplicate IDs.
        unique_ids = list(dict.fromkeys(parent_ids))

        placeholders = ",".join("?" for _ in unique_ids)

        with self._connect() as connection:

            rows = connection.execute(
                f"""
                SELECT parent_id, page_content, metadata
                FROM parents
                WHERE parent_id IN ({placeholders})
                """,
                unique_ids,
            ).fetchall()

        documents_by_id = {
            parent_id: Document(
                page_content=content,
                metadata=json.loads(metadata),
            )
            for parent_id, content, metadata in rows
        }

        return [
            documents_by_id[parent_id]
            for parent_id in unique_ids
            if parent_id in documents_by_id
        ]

    def delete_document(self, document_id, except_ids=None):

        except_ids = list(except_ids or [])

        with self._connect() as connection:

            if except_ids:

                placeholders = ",".join("?" for _ in except_ids)

                cursor = connection.execute(
                    f"""
                    DELETE FROM parents
                    WHERE document_id = ?
                    AND parent_id NOT IN ({placeholders})
                    """,
                    [document_id] + except_ids,
                )

            else:

                cursor = connection.execute(
                    """
                    DELETE FROM parents
                    WHERE document_id = ?
                """,
                    (document_id,),
                )

            return cursor.rowcount

    def count(self):

        with self._connect() as connection:

            result = connection.execute("SELECT COUNT(*) FROM parents").fetchone()

        return result[0]

    def has_document(self, document_id):

        with self._connect() as connection:

            result = connection.execute(
                """
                SELECT 1
                FROM parents
                WHERE document_id = ?
                LIMIT 1
                """,
                (document_id,),
            ).fetchone()

            return result is not None
