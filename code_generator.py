import ast
import json
import re

from pydantic import BaseModel, Field

from llm_connector import generate_response
from experiment_planner import ExperimentPlan


# ==================================================
# STEP 1: GENERATED CODE DATA MODEL
# ==================================================

class GeneratedCode(BaseModel):

    python_code: str

    dependencies: list[str] = Field(default_factory=list)

    assumptions: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)


# ==================================================
# STEP 2: CREATE CODE GENERATION PROMPT
# ==================================================

def create_code_generation_prompt(experiment_plan):

    plan_data = experiment_plan.model_dump()

    prompt = f"""
You are an expert Python and PyTorch engineer.

Generate a Python implementation based on this research
experiment plan.

EXPERIMENT PLAN:

{json.dumps(plan_data, indent=4)}

IMPLEMENTATION REQUIREMENTS:

1. Generate complete, valid Python 3 code.
2. Use PyTorch where appropriate.
3. Use nn.Module for neural network components.
4. Initialize all class attributes before using them.
5. Implement attention with correct tensor dimensions.
6. Implement scaled dot-product attention correctly.
7. Split and combine attention heads correctly.
8. Include residual connections and layer normalization
   where appropriate.
9. Do not invent missing research parameters.
10. Clearly document assumptions in Python comments.
11. Include a small dummy-input example.
12. Ensure every assert statement is syntactically complete.
13. Use parentheses for multiline assert statements.
14. Never split an assert statement after a comma
    without parentheses.
15. Do not use eval(), exec(), compile() or __import__().
16. Do not import os, subprocess or socket.
17. Do not use filesystem operations or shell commands.
18. Do not execute the generated implementation.

IMPORTANT OUTPUT RULES:

Return only Python code.

Do not return JSON.

Do not include explanations.

Do not include text before or after the code.

Wrap the complete implementation between:

<START_PYTHON>

Python implementation here

<END_PYTHON>
"""

    return prompt


# ==================================================
# STEP 3: EXTRACT PYTHON CODE
# ==================================================

def extract_python_code(response):

    if not isinstance(response, str) or not response.strip():

        raise ValueError(
            "Gemma returned an empty response."
        )

    response = response.strip()

    # First preference: custom markers

    if "<START_PYTHON>" in response:

        response = response.split(
            "<START_PYTHON>", 1
        )[1]

        if "<END_PYTHON>" in response:

            response = response.split(
                "<END_PYTHON>", 1
            )[0]

    else:

        # Second preference: Markdown Python code block

        match = re.search(
            r"```(?:python|py)?\s*(.*?)```",
            response,
            flags=re.IGNORECASE | re.DOTALL
        )

        if match:

            response = match.group(1)

    # Remove possible Markdown fences

    response = re.sub(
        r"^```(?:python|py)?\s*",
        "",
        response.strip(),
        flags=re.IGNORECASE
    )

    response = re.sub(
        r"\s*```$",
        "",
        response.strip()
    )

    response = response.strip()

    if not response:

        raise ValueError(
            "No Python implementation could be extracted."
        )

    return response


# ==================================================
# STEP 4: SAFETY VALIDATION
# ==================================================

DANGEROUS_MODULES = {
    "os",
    "subprocess",
    "socket",
    "shutil",
    "ctypes",
    "multiprocessing",
    "pickle",
    "importlib",
    "http",
    "urllib",
    "ftplib",
    "telnetlib"
}


DANGEROUS_FUNCTIONS = {
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "__import__"
}


DANGEROUS_METHODS = {
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "Popen",
    "run",
    "call",
    "check_call",
    "check_output",
    "connect"
}


def validate_python_code(python_code):

    if not isinstance(python_code, str):

        raise ValueError(
            "Generated code must be a string."
        )

    if not python_code.strip():

        raise ValueError(
            "Generated Python code is empty."
        )

    # Check Python syntax

    try:

        tree = ast.parse(python_code)

    except SyntaxError as error:

        raise ValueError(
            f"Python syntax error: {error}"
        ) from error

    # Inspect Python AST

    for node in ast.walk(tree):

        # Import statements

        if isinstance(node, ast.Import):

            for alias in node.names:

                module_name = alias.name.split(".")[0]

                if module_name in DANGEROUS_MODULES:

                    raise ValueError(
                        f"Unsafe module import: {module_name}"
                    )

        # From-import statements

        elif isinstance(node, ast.ImportFrom):

            if node.module:

                module_name = node.module.split(".")[0]

                if module_name in DANGEROUS_MODULES:

                    raise ValueError(
                        f"Unsafe module import: {module_name}"
                    )

        # Function calls

        elif isinstance(node, ast.Call):

            if isinstance(node.func, ast.Name):

                if node.func.id in DANGEROUS_FUNCTIONS:

                    raise ValueError(
                        f"Unsafe function: {node.func.id}"
                    )

            elif isinstance(node.func, ast.Attribute):

                if node.func.attr in DANGEROUS_METHODS:

                    raise ValueError(
                        f"Potentially unsafe method: "
                        f"{node.func.attr}"
                    )

    return True


# ==================================================
# STEP 5: REPAIR INVALID CODE
# ==================================================

def repair_generated_code(python_code, error_message):

    print("\nRequesting one code correction from Gemma...")

    repair_prompt = f"""
You are an expert Python debugging engineer.

Correct the following Python implementation.

ORIGINAL CODE:

{python_code}

ERROR:

{error_message}

REQUIREMENTS:

1. Return the entire corrected Python implementation.
2. Fix the reported syntax or validation error.
3. Preserve the intended functionality.
4. Initialize all required attributes.
5. Ensure tensor dimensions are correct.
6. Use correct Python 3 syntax.
7. Do not use eval(), exec(), compile() or __import__().
8. Do not import os, subprocess or socket.
9. Do not use filesystem operations or shell commands.
10. Do not execute the code.
11. Do not return JSON.
12. Do not provide explanations.

Return Python code only.

You may use these markers:

<START_PYTHON>

Corrected Python code

<END_PYTHON>
"""

    response = generate_response(repair_prompt)

    corrected_code = extract_python_code(response)

    return corrected_code


# ==================================================
# STEP 6: GENERATE PYTHON IMPLEMENTATION
# ==================================================

def generate_python_code(experiment_plan):

    prompt = create_code_generation_prompt(
        experiment_plan
    )

    print("\nSending code generation request to Gemma...")

    response = generate_response(prompt)

    print("\nExtracting Python implementation...")

    python_code = extract_python_code(response)

    # Save initial draft

    with open(
        "generated_implementation_draft.py",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(python_code)

    print("\nGenerated draft saved.")

    # First validation

    print("\nChecking generated Python code...")

    try:

        validate_python_code(python_code)

    except ValueError as first_error:

        print("\nInitial validation failed:")
        print(first_error)

        # Request one correction

        python_code = repair_generated_code(
            python_code,
            str(first_error)
        )

        # Save corrected draft

        with open(
            "generated_implementation_draft.py",
            "w",
            encoding="utf-8"
        ) as file:

            file.write(python_code)

        # Validate corrected code

        print("\nValidating corrected implementation...")

        validate_python_code(python_code)

    print("\nCode generation and syntax validation successful!")

    generated_code = GeneratedCode(
        python_code=python_code,
        dependencies=["torch"],
        assumptions=[
            "Implementation details may require assumptions "
            "where the experiment plan lacks parameters."
        ],
        limitations=[
            "Syntax and selected AST checks do not establish "
            "mathematical correctness or execution safety."
        ]
    )

    return generated_code


# ==================================================
# STEP 7: MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    try:

        print("Loading experiment plan...")

        with open(
            "experiment_plan.json",
            "r",
            encoding="utf-8"
        ) as file:

            plan_data = json.load(file)

        experiment_plan = ExperimentPlan.model_validate(
            plan_data
        )

        print("Experiment plan loaded successfully!")

        print("\nGenerating Python implementation...")

        generated_code = generate_python_code(
            experiment_plan
        )

        # Save implementation

        with open(
            "generated_implementation.py",
            "w",
            encoding="utf-8"
        ) as file:

            file.write(generated_code.python_code)

        # Save metadata

        metadata = {
            "dependencies": generated_code.dependencies,
            "assumptions": generated_code.assumptions,
            "limitations": generated_code.limitations
        }

        with open(
            "generated_code_metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        print("\n===================================")
        print("CODE GENERATION COMPLETED")
        print("===================================")

        print("\nGenerated files:")

        print("- generated_implementation.py")
        print("- generated_code_metadata.json")

        print("\nGenerated implementation was NOT executed.")

    except Exception as error:

        print("\nCode generation failed:")
        print(error)