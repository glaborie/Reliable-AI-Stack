from __future__ import annotations

from pathlib import Path

from ras_commerce_mock.app import default_seed_path, seed_database
from ras_runtime.config import Settings
from ras_state import SQLiteStateStore, seed_memories


def main() -> None:
    settings = Settings.from_env()
    db_path = Path(settings.commerce_db)
    seed_path = default_seed_path()
    seed_database(db_path, seed_path)
    memories_path = seed_path.parent / "memories.json"
    runtime_db = Path(settings.db_path)
    store = SQLiteStateStore(runtime_db)
    memories = seed_memories(store, memories_path)
    print(f"seeded {db_path} from {seed_path}")
    print(f"seeded {len(memories)} memories into {runtime_db}")


if __name__ == "__main__":
    main()
