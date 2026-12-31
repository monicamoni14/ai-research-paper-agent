import re
import json

from pydantic import BaseModel, Field, ValidationError

from llm_connector import generate_response
from pdf_reader import extract_text_from_pdf
from section_parser import identify_sections


# -----------------------------------------
# 1. PYDANTIC DATA MODEL
# -----------------------------------------

class ResearchPaperInfo(BaseModel):

    research_problem: str | None = None
    methodology: str | None = None
    model: str | None = None
    dataset: list[str] = Field(default_factory=list)
    optimizer: str | None = None
    evaluation_metrics: list[str] = Field(default_factory=list)


# -----------------------------------------
# 2. FIELD-TO-SECTION MAPPING
# -----------------------------------------

FIELD_SECTION_MAPPING = {

    "research_problem": [
        "background",
        "why self-attention"
    ],

    "methodology": [
        "model architecture",
        "training"
    ],

    "model": [
        "model architecture"
    ],

    "dataset": [
        "training"
    ],

    "optimizer": [
        "optimizer"
    ],

    "evaluation_metrics": [
        "results"
    ]
}


# -----------------------------------------
# 3. GET RELEVANT TEXT FOR EACH FIELD
# -----------------------------------------

def get_field_context(sections, field):

    relevant_titles = FIELD_SECTION_MAPPING.get(field, [])

    selected_content = []

    for number, section in sections.items():

        title = section["title"].lower()

        if title in relevant_titles:

            selected_content.append(
                section["content"]
            )

    context = "\n\n".join(selected_content)

    # Keep the prompt within a manageable size
    max_context_length = 3500

    return context[:max_context_length]


# -----------------------------------------
# 4. CREATE FIELD-SPECIFIC PROMPT
# -----------------------------------------

def create_field_prompt(field, context):

    field_instructions = {

        "research_problem":
            "Identify the main research problem addressed by the authors. "
            "Do not describe problems belonging to previously cited studies.",

        "methodology":
            "Explain the methodology proposed and used by the authors. "
            "Focus on their own approach.",

        "model":
            "Identify the primary model or architecture proposed by the authors. "
            "Do not list unrelated models mentioned in previous research.",

        "dataset":
            "Identify the datasets actually used by the authors in their experiments. "
            "Do not include datasets mentioned only in related work.",

        "optimizer":
            "Identify the optimizer used by the authors and its parameters.",

        "evaluation_metrics":
            "Identify the evaluation metrics used by the authors. "
            "Return each metric as a separate list item."
    }

    instruction = field_instructions[field]

    if field in ["evaluation_metrics", "dataset"]:
       output_example = {
          field: ["item 1", "item 2"]
      }
    else:
       output_example = {
        field: "extracted information or null"
     }
       
    prompt = f"""
You are an expert scientific research paper information extractor.

TASK:
Extract the following information:

{field}

INSTRUCTIONS:

{instruction}

Rules:
1. Use only the supplied research paper context.
2. Focus on the authors' own research.
3. Do not confuse cited research with the authors' contributions.
4. Do not invent missing information.
5. If the information is unavailable, return null.
6. For evaluation_metrics, return an empty list if unavailable.
7. Return valid JSON only.
8. Do not use Markdown code fences.
9. Do not include explanations outside JSON.

RESEARCH PAPER CONTEXT:

{context}

EXPECTED JSON FORMAT:

{json.dumps(output_example, indent=4)}
"""

    return prompt


# -----------------------------------------
# 5. PARSE GEMMA JSON RESPONSE
# -----------------------------------------

def parse_llm_response(response):

    response = response.strip()

    response = re.sub(
        r"^```(?:json)?\s*",
        "",
        response,
        flags=re.IGNORECASE
    )

    response = re.sub(
        r"\s*```$",
        "",
        response
    )

    try:

        extracted_data = json.loads(response)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Gemma returned invalid JSON: {response}"
        ) from error

    if not isinstance(extracted_data, dict):

        raise ValueError("Gemma response must be a JSON object.")

    return extracted_data


# -----------------------------------------
# 6. EXTRACT ONE FIELD USING GEMMA
# -----------------------------------------

def extract_single_field(field, context):

    if not context.strip():

        print(f"No context available for {field}")

        if field == "evaluation_metrics":
            return []

        return None

    prompt = create_field_prompt(field, context)

    response = generate_response(prompt)

    extracted_data = parse_llm_response(response)

    if field not in extracted_data:

        raise ValueError(
            f"Gemma did not return the field: {field}"
        )

    return extracted_data[field]


# -----------------------------------------
# 7. COMPLETE RESEARCH INFORMATION EXTRACTION
# -----------------------------------------

def extract_research_information(paper_text):

    # Step 1: Identify paper sections

    sections = identify_sections(paper_text)

    print("\nTotal sections identified:", len(sections))

    # Step 2: Extract each field separately

    extracted_data = {}

    fields = [
        "research_problem",
        "methodology",
        "model",
        "dataset",
        "optimizer",
        "evaluation_metrics"
    ]

    for field in fields:

        print(f"\nExtracting: {field}")

        context = get_field_context(
            sections,
            field
        )

        print("Context characters:", len(context))

        try:

            value = extract_single_field(
                field,
                context
            )

            extracted_data[field] = value

            print("Extraction successful!")

        except (ValueError, TypeError) as error:

            print(f"Extraction failed for {field}: {error}")

            if field == "evaluation_metrics":
                extracted_data[field] = []
            else:
                extracted_data[field] = None

    # Step 3: Validate final information

    try:

        research_info = ResearchPaperInfo.model_validate(
            extracted_data
        )

    except ValidationError as error:

        raise ValueError(
            f"Research information validation failed: {error}"
        ) from error

    return research_info


# -----------------------------------------
# 8. MAIN PROGRAM
# -----------------------------------------

if __name__ == "__main__":

    pdf_path = "samplePaperForProject.pdf"

    try:

        # Step 1: Extract PDF text

        paper_text = extract_text_from_pdf(pdf_path)

        print("PDF extracted successfully!")

        print(
            "Total characters:",
            len(paper_text)
        )

        # Step 2: Extract research information

        research_info = extract_research_information(
            paper_text
        )

        # Step 3: Display final result

        print("\nFINAL RESEARCH PAPER INFORMATION")
        print("----------------------------------")

        print(
            research_info.model_dump_json(indent=4)
        )

    except Exception as error:

        print("\nExtraction failed:", error)