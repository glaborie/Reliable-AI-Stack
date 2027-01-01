from __future__ import annotations

import os
from pathlib import Path

from ras_commerce_mock.app import default_db_path, default_seed_path, seed_database
from ras_state import SQLiteStateStore, seed_memories


def main() -> None:
    db_path = default_db_path()
    seed_path = default_seed_path()
    seed_database(db_path, seed_path)
    memories_path = seed_path.parent / "memories.json"
    runtime_db = Path(os.environ.get("RAS_DB_PATH", "data/reliable.db"))
    store = SQLiteStateStore(runtime_db)
    memories = seed_memories(store, memories_path)
    print(f"seeded {db_path} from {seed_path}")
    print(f"seeded {len(memories)} memories into {runtime_db}")


if __name__ == "__main__":
    main()
