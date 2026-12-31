import json
import re
import unicodedata

from pydantic import BaseModel, Field

from llm_connector import generate_response
from information_extractor import extract_research_information
from pdf_reader import extract_text_from_pdf
from section_parser import identify_sections


# ==================================================
# STEP 1: DATA MODELS
# ==================================================

class EvidenceItem(BaseModel):

    field: str

    value: str

    source_section: str

    evidence: str

    verified: bool = False


class ExperimentPlan(BaseModel):

    objective: str

    model: str | None = None

    dataset: list[str] = Field(default_factory=list)

    paper_reported: dict = Field(default_factory=dict)

    evidence: list[EvidenceItem] = Field(default_factory=list)

    derived: dict = Field(default_factory=dict)

    recommended: dict = Field(default_factory=dict)

    experiment_steps: list[str] = Field(default_factory=list)


# ==================================================
# STEP 2: EXTRACT RELEVANT PAPER CONTEXT
# ==================================================

def get_evidence_context(paper_text):

    sections = identify_sections(paper_text)

    relevant_keywords = [
        "introduction",
        "background",
        "model architecture",
        "attention",
        "training",
        "training data",
        "optimizer",
        "regularization",
        "results",
        "conclusion"
    ]

    selected_sections = []

    for number, section in sections.items():

        title = section["title"].lower()

        if any(
            keyword in title
            for keyword in relevant_keywords
        ):

            selected_sections.append(
                f"SECTION: {section['title']}\n"
                f"{section['content']}"
            )

    max_context_length = 6000

    context_parts = []
    current_length = 0

    for section_text in selected_sections:

        remaining = max_context_length - current_length

        if remaining <= 0:
            break

        section_text = section_text[:remaining]

        context_parts.append(section_text)

        current_length += len(section_text)

    context = "\n\n".join(context_parts)

    if not context.strip():

        context = paper_text[:max_context_length]

    return context


# ==================================================
# STEP 3: CREATE EXPERIMENT PLANNING PROMPT
# ==================================================

def create_experiment_prompt(research_info, paper_context):

    research_data = research_info.model_dump()

    prompt = f"""
You are an expert scientific research assistant.

Create a structured experiment plan using the supplied
research information and research paper context.

EXTRACTED RESEARCH INFORMATION:

{json.dumps(research_data, indent=4)}

RESEARCH PAPER CONTEXT:

{paper_context}

INSTRUCTIONS:

1. Identify the main research objective.

2. Identify the primary model and datasets.

3. Extract architecture details and hyperparameters
   explicitly mentioned in the paper.

4. Separate optimizer parameters from learning-rate settings.

5. Extract the learning-rate schedule and warmup steps
   if explicitly available.

6. Do not invent missing hyperparameter values.

7. Do not confuse optimizer parameters with learning rate.

8. Remove duplicate evaluation metrics.
   For example, PPL and perplexity are the same metric.

9. Separate information into three categories:

   paper_reported:
   Facts explicitly stated in the paper.

   derived:
   Reasonable conclusions derived from paper information.

   recommended:
   New suggestions for conducting experiments.

10. Do not present recommendations as paper-reported facts.

11. Every evidence item must contain an exact quotation
    copied from the supplied research paper context.

12. Do not paraphrase evidence quotations.

13. If supporting evidence is unavailable, omit the evidence item.

14. Do not confuse previous research mentioned in the paper
    with the authors' own contributions.

15. Return valid JSON only.

EXPECTED JSON FORMAT:

{{
    "objective": "Research objective",

    "model": "Model name",

    "dataset": [],

    "paper_reported": {{
        "architecture": [],
        "optimizer": "",
        "optimizer_parameters": {{}},
        "learning_rate_schedule": "",
        "evaluation_metrics": []
    }},

    "evidence": [
        {{
            "field": "Field name",
            "value": "Extracted value",
            "source_section": "Section name",
            "evidence": "Exact quotation from the paper"
        }}
    ],

    "derived": {{}},

    "recommended": {{
        "preprocessing_steps": [],
        "additional_experiments": []
    }},

    "experiment_steps": []
}}
"""

    return prompt


# ==================================================
# STEP 4: PARSE LLM RESPONSE
# ==================================================

def parse_llm_response(response):

    response = response.strip()

    # Remove Markdown code fences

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

        data = json.loads(response)

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Gemma returned invalid JSON: {response}"
        ) from error

    if not isinstance(data, dict):

        raise ValueError(
            "Gemma response must be a JSON object."
        )

    return data


# ==================================================
# STEP 5: NORMALIZE TEXT FOR EVIDENCE COMPARISON
# ==================================================

def normalize_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    # Remove whitespace differences
    text = re.sub(r"\s+", "", text)

    return text


# ==================================================
# STEP 6: VERIFY EVIDENCE
# ==================================================

def validate_evidence(plan, paper_text):

    normalized_paper = normalize_text(paper_text)

    verified_count = 0
    unverified_count = 0

    updated_evidence = []

    for item in plan.evidence:

        quotation = item.evidence.strip()

        normalized_quote = normalize_text(quotation)

        is_verified = (
            bool(normalized_quote)
            and normalized_quote in normalized_paper
        )

        if is_verified:

            verified_count += 1

        else:

            unverified_count += 1

            print(
                f"WARNING: Evidence not verified for "
                f"{item.field}"
            )

        updated_evidence.append(
            item.model_copy(
                update={"verified": is_verified}
            )
        )

    # Update evidence records with verification status

    updated_plan = plan.model_copy(
        update={"evidence": updated_evidence}
    )

    print("\nEVIDENCE VALIDATION SUMMARY")
    print("---------------------------")

    print("Total evidence:", len(updated_evidence))
    print("Verified:", verified_count)
    print("Unverified:", unverified_count)

    return updated_plan


# ==================================================
# STEP 7: REMOVE DUPLICATE METRICS
# ==================================================

def remove_duplicate_metrics(metrics):

    unique_metrics = []
    seen = set()

    for metric in metrics:

        normalized_metric = metric.strip().lower()

        # Treat PPL and perplexity as equivalent

        if normalized_metric in ["ppl", "perplexity"]:

            normalized_metric = "perplexity"

        if normalized_metric not in seen:

            seen.add(normalized_metric)

            unique_metrics.append(metric)

    return unique_metrics


# ==================================================
# STEP 8: GENERATE EXPERIMENT PLAN
# ==================================================

def generate_experiment_plan(research_info, paper_text):

    print("\nPreparing research paper context...")

    paper_context = get_evidence_context(paper_text)

    print(
        "Evidence context characters:",
        len(paper_context)
    )

    print("\nCreating experiment planning prompt...")

    prompt = create_experiment_prompt(
        research_info,
        paper_context
    )

    print("\nSending request to Gemma...")

    response = generate_response(prompt)

    print("\nParsing Gemma response...")

    plan_data = parse_llm_response(response)

    print("\nValidating experiment plan...")

    experiment_plan = ExperimentPlan.model_validate(
        plan_data
    )

    # Remove duplicate evaluation metrics

    if isinstance(
        experiment_plan.paper_reported.get("evaluation_metrics"),
        list
    ):

        experiment_plan.paper_reported[
            "evaluation_metrics"
        ] = remove_duplicate_metrics(
            experiment_plan.paper_reported["evaluation_metrics"]
        )

    print("\nChecking supporting evidence...")

    experiment_plan = validate_evidence(
        experiment_plan,
        paper_text
    )

    return experiment_plan


# ==================================================
# STEP 9: MAIN EXECUTION
# ==================================================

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

        print("\nExtracting research information...")

        research_info = extract_research_information(
            paper_text
        )

        print(
            "\nResearch information extracted successfully!"
        )

        # Step 3: Generate experiment plan

        print(
            "\nGenerating experiment plan using Gemma..."
        )

        experiment_plan = generate_experiment_plan(
            research_info,
            paper_text
        )

        # Step 4: Display final result

        print("\nFINAL EXPERIMENT PLAN")
        print("---------------------")

        print(
            experiment_plan.model_dump_json(indent=4)
        )

        # Step 5: Save JSON file

        output_file = "experiment_plan.json"

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                experiment_plan.model_dump_json(indent=4)
            )

        print(
            f"\nExperiment plan saved to {output_file}"
        )

    except Exception as error:

        print("\nExperiment planning failed:", error)