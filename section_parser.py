import re


def identify_sections(paper_text):

    heading_pattern = (
        r"(?m)^[ \t]*"
        r"(\d{1,2}(?:\.\d{1,2})*)"
        r"[ \t]+"
        r"([A-Z][^\n]{0,100})"
        r"[ \t]*$"
    )

    # Step 1: Find all possible headings
    matches = list(re.finditer(heading_pattern, paper_text))

    # Step 2: Remove invalid heading matches
    valid_matches = []

    for match in matches:

        title = match.group(2).strip()

        if (
            "Scaled Dot-Product Attention" in title
            and "Multi-Head Attention" in title
        ):
            continue

        if title.endswith((".", "!", "?")):
            continue

        if len(title.split()) > 12:
            continue

        valid_matches.append(match)

    # Step 3: Extract section content
    sections = {}

    for index, match in enumerate(valid_matches):

        section_number = match.group(1)
        section_title = match.group(2).strip()

        start_position = match.end()

        current_level = section_number.count(".")

        end_position = len(paper_text)

        # Find the next heading at the same or higher level
        for next_match in valid_matches[index + 1:]:

            next_number = next_match.group(1)
            next_level = next_number.count(".")

            if next_level <= current_level:

                end_position = next_match.start()
                break

        section_content = paper_text[
            start_position:end_position
        ].strip()

        sections[section_number] = {
            "title": section_title,
            "content": section_content
        }

    return sections


def select_relevant_sections(sections):

    relevant_keywords = [
        "abstract",
        "introduction",
        "background",
        "model architecture",
        "methodology",
        "proposed method",
        "training",
        "training data",
        "optimizer",
        "regularization",
        "experiments",
        "results",
        "machine translation",
        "model variations",
        "conclusion"
    ]

    selected_sections = {}

    for number, section in sections.items():

        title = section["title"].lower()

        if any(
            keyword in title
            for keyword in relevant_keywords
        ):

            selected_sections[number] = section

    return selected_sections


def get_sections_for_field(sections, field):

    field_section_mapping = {

        "research_problem": [
            "background"
        ],

        "methodology": [
            "model architecture",
            "training"
        ],

        "model": [
            "model architecture"
        ],

        "dataset": [
            "training data and batching",
            "machine translation"
        ],

        "optimizer": [
            "optimizer"
        ],

        "evaluation_metrics": [
            "results"
        ]
    }

    relevant_titles = field_section_mapping.get(field, [])

    selected_content = []

    for number, section in sections.items():

        title = section["title"].lower()

        if title in relevant_titles:

            selected_content.append(section["content"])

    return "\n\n".join(selected_content)


if __name__ == "__main__":

    from pdf_reader import extract_text_from_pdf

    pdf_path = "samplePaperForProject.pdf"

    try:

        # Step 1: Extract PDF text
        paper_text = extract_text_from_pdf(pdf_path)

        print("PDF extracted successfully!")

        # Step 2: Identify sections
        sections = identify_sections(paper_text)

        print("\nTotal sections identified:", len(sections))

        # Step 3: Select relevant sections
        relevant_sections = select_relevant_sections(sections)

        print(
            "Relevant sections selected:",
            len(relevant_sections)
        )

        # Step 4: Extract information field by field
        fields = [
            "research_problem",
            "methodology",
            "model",
            "dataset",
            "optimizer",
            "evaluation_metrics"
        ]

        for field in fields:

            content = get_sections_for_field(
                sections,
                field
            )

            print(f"\nFIELD: {field}")
            print("-" * 45)

            print("Characters extracted:", len(content))

            print("\nExtracted content:")
            print(content[:500])

    except Exception as error:

        print("Section extraction failed:", error)