
import json
from pathlib import Path


NORMALIZED_DIR = Path(__file__).resolve().parent / "data" / "normalized"


def main():
    files = list(NORMALIZED_DIR.glob("*_tables.json"))

    if not files:
        raise FileNotFoundError("No normalized JSON files found.")

    input_path = files[0]

    with input_path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    print(f"DOCUMENT: {input_path.name}")
    print(f"DOCUMENT ID: {document['document_id']}")
    print(f"TOTAL TABLES: {document['table_count']}")

    for table in document["tables"]:
        print("\n" + "=" * 80)
        print(
            f"TABLE: {table['table_index']} | "
            f"DIMENSIONS: {table['dimensions']} | "
            f"PAGES: {table['pages']}"
        )
        print("=" * 80)

        for row in table["grid"]:
            cells = []

            for cell in row:
                if not cell.get("is_anchor"):
                    continue

                value = cell.get("text", "").strip()

                if value:
                    cells.append(f"C{cell['col']}={value!r}")

            print(f"ROW {row[0]['row']:02d}: {' | '.join(cells)}")


if __name__ == "__main__":
    main()
