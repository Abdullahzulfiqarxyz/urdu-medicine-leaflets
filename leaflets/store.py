"""Crash-safe, resumable result store.

Every generated output is appended as one JSON line and flushed + fsynced straight
away, so a Colab disconnect loses at most the item being generated. On restart,
keys already present are skipped. Point the work directory at Google Drive.
"""
import json, os

class ResultStore:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.done = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        self.done.add(json.loads(line)["key"])
                    except (json.JSONDecodeError, KeyError):
                        pass   # a half-written last line from a disconnect is ignored

    @staticmethod
    def key(**parts):
        return "|".join(f"{k}={parts[k]}" for k in sorted(parts))

    def has(self, key):
        return key in self.done

    def add(self, record):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        self.done.add(record["key"])

def read_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out
