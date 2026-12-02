"""Optional trace of validated drafts, reviews and routing decisions."""

import json
from datetime import datetime, timezone
from pathlib import Path


class Trace:
    def __init__(self, path: Path | None):
        self.path = path

    def write(self, event, **data):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **data}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
