from ras_commerce_mock.app import default_db_path, default_seed_path, seed_database


def main() -> None:
    db_path = default_db_path()
    seed_path = default_seed_path()
    seed_database(db_path, seed_path)
    print(f"seeded {db_path} from {seed_path}")


if __name__ == "__main__":
    main()
