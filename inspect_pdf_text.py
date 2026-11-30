
from pathlib import Path
from pypdf import PdfReader

PDF_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "uploads"
    / "sample_report.pdf"
)


def main():

    reader = PdfReader(str(PDF_PATH))

    print("TOTAL PDF PAGES:", len(reader.pages))

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text() or ""

        print("\n" + "=" * 60)
        print(f"PAGE: {page_number}")
        print(f"CHARACTERS: {len(text)}")
        print("CONTENT PREVIEW:")
        print(text[:300])


if __name__ == "__main__":
    main()
