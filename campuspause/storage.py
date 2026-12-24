"""Only explicitly saved personal records go to disk. No free-form conversation."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from .runtime import validate_diary


class Records:
    def __init__(self, root):
        self.path = Path(root) / "diary.sqlite3"

    @staticmethod
    def key(owner):
        return hashlib.sha256(owner.encode("ascii")).hexdigest()

    def connect(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not self.path.exists():
            fd = os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
            os.close(fd)
        conn = sqlite3.connect(self.path, timeout=3)
        conn.execute("PRAGMA secure_delete=ON")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS records (owner TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        return conn

    def read(self, owner):
        if not self.path.exists():
            return None
        with closing(self.connect()) as db:
            row = db.execute("SELECT payload FROM records WHERE owner=?", (self.key(owner),)).fetchone()
        if not row:
            return None
        data = json.loads(row[0])
        validate_diary(data["diary"])
        return data

    def save(self, owner, ctx):
        data = {key: ctx[key] for key in ("diary", "feedback", "entered")}
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO records VALUES(?,?)",
                (self.key(owner), json.dumps(data, ensure_ascii=False)),
            )

    def remove(self, owner):
        if self.path.exists():
            with closing(self.connect()) as db, db:
                db.execute("DELETE FROM records WHERE owner=?", (self.key(owner),))
