
import argparse
import json
from pathlib import Path
from typing import Any


PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"

SEARCH_TERMS = [
    "RETAINED EARNINGS",
    "2,610,800",
    "1,900,300",
]


def resolve_json_path(json_path: Path | None) -> Path:
    """Resolve the JSON file to inspect."""

    if json_path is not None:
        resolved_path = json_path.resolve()

        if not resolved_path.exists():
            raise FileNotFoundError(
                f"JSON file does not exist: {resolved_path}"
            )

        return resolved_path

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed directory does not exist: {PROCESSED_DIR}"
        )

    json_files = list(PROCESSED_DIR.glob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found in: {PROCESSED_DIR}"
        )

    return max(json_files, key=lambda path: path.stat().st_mtime)


def load_json(json_path: Path) -> dict[str, Any]:
    """Load serialized Docling JSON."""

    with json_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def recursive_search(
    obj: Any,
    search_term: str,
    path: str = "root",
) -> None:
    """Find occurrences of a search term recursively."""

    if isinstance(obj, dict):
        for key, value in obj.items():
            recursive_search(
                value,
                search_term,
                f"{path}.{key}",
            )

    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            recursive_search(
                value,
                search_term,
                f"{path}[{index}]",
            )

    elif isinstance(obj, str):
        if search_term.lower() in obj.lower():
            print(f"\nMATCH: {search_term}")
            print(f"PATH:  {path}")
            print(f"TEXT:  {obj}")


def inspect_search_terms(data: dict[str, Any]) -> None:
    """Search for important financial values and labels."""

    print("\n" + "=" * 80)
    print("RECURSIVE SEARCH")
    print("=" * 80)

    for term in SEARCH_TERMS:
        print(f"\nSearching for: {term}")
        recursive_search(data, term)


def inspect_document_structure(data: dict[str, Any]) -> None:
    """Print high-level Docling document structure."""

    print("\n" + "=" * 80)
    print("DOCUMENT STRUCTURE")
    print("=" * 80)

    print("Schema:", data.get("schema_name"))
    print("Version:", data.get("version"))
    print("Name:", data.get("name"))

    print("\nTop-level keys:")

    for key, value in data.items():
        if isinstance(value, (list, dict)):
            print(f"{key}: {type(value).__name__}, count={len(value)}")
        else:
            print(f"{key}: {value}")


def inspect_table_metadata(data: dict[str, Any]) -> None:
    """Inspect dimensions, provenance, and cell metadata."""

    tables = data.get("tables", [])

    print("\n" + "=" * 80)
    print("TABLE METADATA")
    print("=" * 80)

    print("Total tables:", len(tables))

    for index, table in enumerate(tables):
        table_data = table.get("data", {})
        table_cells = table_data.get("table_cells", [])
        grid = table_data.get("grid", [])
        provenance = table.get("prov", [])

        page_numbers = [
            item.get("page_no")
            for item in provenance
            if isinstance(item, dict)
        ]

        print(f"\nTABLE {index + 1}")
        print("-" * 60)

        print("Label:", table.get("label"))
        print("Rows:", table_data.get("num_rows"))
        print("Columns:", table_data.get("num_cols"))
        print("Orientation:", table_data.get("orientation"))
        print("Table cells:", len(table_cells))
        print("Grid rows:", len(grid))
        print("Page numbers:", page_numbers)

        if table_cells:
            print("\nFirst cell:")
            print(
                json.dumps(
                    table_cells[0],
                    indent=2,
                    ensure_ascii=False,
                )[:2000]
            )

            print("\nLast cell:")
            print(
                json.dumps(
                    table_cells[-1],
                    indent=2,
                    ensure_ascii=False,
                )[:2000]
            )


def inspect_grid_structure(data: dict[str, Any]) -> None:
    """Inspect every grid position without changing its contents."""

    tables = data.get("tables", [])

    print("\n" + "=" * 80)
    print("GRID STRUCTURE INSPECTION")
    print("=" * 80)

    for table_index, table in enumerate(tables):
        table_data = table.get("data", {})
        grid = table_data.get("grid", [])

        print(f"\nTABLE {table_index + 1}")
        print("-" * 80)

        print("Declared rows:", table_data.get("num_rows"))
        print("Declared columns:", table_data.get("num_cols"))
        print("Actual grid rows:", len(grid))

        if not grid:
            print("Grid is empty.")
            continue

        empty_positions = []
        populated_positions = 0

        for row_index, row in enumerate(grid):
            if not isinstance(row, list):
                print(
                    f"Unexpected row format at row {row_index}: "
                    f"{type(row).__name__}"
                )
                continue

            for col_index, cell in enumerate(row):
                if cell is None:
                    empty_positions.append((row_index, col_index))
                    continue

                if isinstance(cell, dict):
                    text_value = cell.get("text", "")

                    if text_value is None or text_value == "":
                        empty_positions.append(
                            (row_index, col_index)
                        )
                    else:
                        populated_positions += 1
                else:
                    if cell == "":
                        empty_positions.append(
                            (row_index, col_index)
                        )
                    else:
                        populated_positions += 1

        print("Populated positions:", populated_positions)
        print("Empty positions:", len(empty_positions))

        if empty_positions:
            print("\nFirst 30 empty positions:")
            print(empty_positions[:30])

        print("\nFIRST GRID ROW:")

        print(
            json.dumps(
                grid[0],
                indent=2,
                ensure_ascii=False,
            )[:4000]
        )

        if len(grid) > 1:
            print("\nSECOND GRID ROW:")

            print(
                json.dumps(
                    grid[1],
                    indent=2,
                    ensure_ascii=False,
                )[:4000]
            )

        print("\nGRID AS TEXT MATRIX:")

        for row_index, row in enumerate(grid):
            if not isinstance(row, list):
                continue

            values = []

            for cell in row:
                if cell is None:
                    values.append("<NONE>")

                elif isinstance(cell, dict):
                    values.append(str(cell.get("text", "")))

                else:
                    values.append(str(cell))

            print(f"Row {row_index:02}: {values}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect serialized Docling PDF extraction."
    )

    parser.add_argument(
        "json_path",
        nargs="?",
        type=Path,
        help="Optional path to a specific Docling JSON file.",
    )

    args = parser.parse_args()

    json_path = resolve_json_path(args.json_path)

    print("=" * 80)
    print("DOCLING JSON INSPECTOR")
    print("=" * 80)

    print("File:", json_path)

    data = load_json(json_path)

    inspect_document_structure(data)
    inspect_search_terms(data)
    inspect_table_metadata(data)
    inspect_grid_structure(data)

    print("\n" + "=" * 80)
    print("INSPECTION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
