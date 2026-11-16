import pymupdf

pdf_path = "samplePaperForProject.pdf"

with pymupdf.open(pdf_path) as document:

    for page_number, page in enumerate(document):

        if page_number == 14:

            print("DEFAULT EXTRACTION:")
            print(page.get_text())

            print("\nSORTED EXTRACTION:")
            print(page.get_text("text", sort=True))