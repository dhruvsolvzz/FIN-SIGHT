
import json
from pathlib import Path


DOCUMENT_ID = "b2f2e396-2845-4552-a8b5-fcf1e5993055"

JSON_PATH = (
    Path("data/processed")
    / f"{DOCUMENT_ID}.json"
)


def main():

    data = json.loads(
        JSON_PATH.read_text(encoding="utf-8")
    )

    print("TOTAL TEXT ELEMENTS:", len(data["texts"]))

    for index, item in enumerate(data["texts"]):

        print("\n" + "=" * 70)

        print("INDEX:", index)
        print("LABEL:", item.get("label"))
        print("ORIGINAL:", item.get("orig"))
        print("TEXT:", item.get("text"))

        print("PROVENANCE:", item.get("prov"))


if __name__ == "__main__":
    main()
