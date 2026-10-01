"""SQLite transaction context that also closes its file handles promptly.

sqlite3.Connection.__exit__ commits/rolls back but does NOT close. Long-lived
polling services must not rely on cyclic garbage collection to release WALs.
"""
import sqlite3


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, *error):
        try:
            return super().__exit__(*error)
        finally:
            self.close()
