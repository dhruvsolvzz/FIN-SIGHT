
import json
from pathlib import Path


DOCUMENT_ID = "b2f2e396-2845-4552-a8b5-fcf1e5993055"

JSON_PATH = (
    Path("data/processed")
    / f"{DOCUMENT_ID}.json"
)


def inspect_structure(data, path="root", depth=0):

    indent = "  " * depth

    if isinstance(data, dict):

        print(f"{indent}{path}: DICT")

        for key, value in data.items():

            if isinstance(value, list):

                print(
                    f"{indent}  {key}: LIST "
                    f"(length={len(value)})"
                )

                if key.lower() in {
                    "tables",
                    "texts",
                    "pictures",
                    "groups",
                }:

                    for index, item in enumerate(value[:3]):

                        print(
                            f"{indent}    "
                            f"{key}[{index}]: "
                            f"{type(item).__name__}"
                        )

                        if isinstance(item, dict):
                            print(
                                f"{indent}      "
                                f"keys: {list(item.keys())}"
                            )

            elif isinstance(value, dict):

                print(
                    f"{indent}  {key}: DICT"
                )

                if depth < 2:
                    inspect_structure(
                        value,
                        f"{path}.{key}",
                        depth + 1
                    )

            else:

                print(
                    f"{indent}  {key}: "
                    f"{type(value).__name__}"
                )


def find_table_references(data, path="root"):

    if isinstance(data, dict):

        for key, value in data.items():

            if "table" in key.lower():

                if isinstance(value, list):
                    print(
                        f"FOUND: {path}.{key} "
                        f"(length={len(value)})"
                    )
                else:
                    print(
                        f"FOUND: {path}.{key} "
                        f"({type(value).__name__})"
                    )

            find_table_references(
                value,
                f"{path}.{key}"
            )

    elif isinstance(data, list):

        for index, item in enumerate(data):

            find_table_references(
                item,
                f"{path}[{index}]"
            )


def main():

    if not JSON_PATH.exists():
        raise FileNotFoundError(JSON_PATH)

    data = json.loads(
        JSON_PATH.read_text(encoding="utf-8")
    )

    print("\n========== TOP LEVEL KEYS ==========")
    print(list(data.keys()))

    print("\n========== DOCUMENT STRUCTURE ==========")
    inspect_structure(data)

    print("\n========== TABLE REFERENCES ==========")
    find_table_references(data)


if __name__ == "__main__":
    main()
