import ast
import subprocess
import json
from pathlib import Path
from datetime import datetime, timezone


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

GENERATED_FILE = PROJECT_ROOT / "generated_implementation.py"

DOCKERFILE_PATH = PROJECT_ROOT / "execution" / "Dockerfile"

IMAGE_NAME = "research-paper-executor:latest"

EXECUTION_TIMEOUT = 120

MEMORY_LIMIT = "2g"

CPU_LIMIT = "2"

PID_LIMIT = "128"

RESULTS_DIR = PROJECT_ROOT / "execution" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# STEP 1: VALIDATE PYTHON SYNTAX
# ==================================================

def validate_code(code):

    if not isinstance(code, str) or not code.strip():

        raise ValueError("Generated code is empty.")

    try:

        ast.parse(code)

    except SyntaxError as error:

        raise ValueError(
            f"Python syntax error: {error}"
        ) from error

    return True


# ==================================================
# STEP 2: BUILD DOCKER IMAGE
# ==================================================

def build_docker_image():

    if not DOCKERFILE_PATH.is_file():

        raise FileNotFoundError(
            "Dockerfile not found: "
            f"{DOCKERFILE_PATH}"
        )

    print("\nBuilding Docker execution image...")

    command = [
        "docker",
        "build",
        "-t",
        IMAGE_NAME,
        "-f",
        str(DOCKERFILE_PATH),
        str(DOCKERFILE_PATH.parent)
    ]

    try:

        result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900
 )

    except subprocess.TimeoutExpired as error:

        raise RuntimeError(
            "Docker image build timed out."
        ) from error

    if result.returncode != 0:

        raise RuntimeError(
            "Docker image build failed:\n"
            + result.stderr[-5000:]
        )

    print("Docker image built successfully!")


# ==================================================
# STEP 3: CHECK DOCKER AVAILABILITY
# ==================================================

def check_docker():

    try:

        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=20
        )

    except FileNotFoundError as error:

        raise RuntimeError(
            "Docker CLI was not found."
        ) from error

    except subprocess.TimeoutExpired as error:

        raise RuntimeError(
            "Docker did not respond in time."
        ) from error

    if result.returncode != 0:

        raise RuntimeError(
            "Docker Engine is not available:\n"
            + result.stderr[-2000:]
        )

    print("Docker Engine is available!")


# ==================================================
# STEP 4: EXECUTE CODE IN RESTRICTED CONTAINER
# ==================================================

def execute_generated_code():

    if not GENERATED_FILE.is_file():

        raise FileNotFoundError(
            "Generated implementation not found."
        )

    print("\nReading generated implementation...")

    code = GENERATED_FILE.read_text(
        encoding="utf-8"
    )

    validate_code(code)

    print("Python syntax validation passed.")

    check_docker()

    if not DOCKERFILE_PATH.is_file():

        raise FileNotFoundError(
            "Execution Dockerfile is missing."
        )

    # Build image only when needed.
    # This checks for the image locally.

    image_check = subprocess.run(
        [
            "docker",
            "image",
            "inspect",
            IMAGE_NAME
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if image_check.returncode != 0:

        build_docker_image()

    print("\nStarting isolated execution...")

    command = [
        "docker",
        "run",

        "--rm",

        # Disable network access
        "--network",
        "none",

        # Resource restrictions
        "--memory",
        MEMORY_LIMIT,

        "--cpus",
        CPU_LIMIT,

        "--pids-limit",
        PID_LIMIT,

        # Disable privilege escalation
        "--security-opt",
        "no-new-privileges",

        # Remove unnecessary Linux capabilities
        "--cap-drop",
        "ALL",

        # Run as non-root
        "--user",
        "10001:10001",

        # Read-only root filesystem
        "--read-only",

        # Temporary writable storage
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",

        # Disable Python bytecode writes
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",

        # Mount ONLY the generated implementation
        # as a read-only file
        "--mount",
        (
            f"type=bind,"
            f"source={GENERATED_FILE.resolve()},"
            f"target=/workspace/generated_implementation.py,"
            f"readonly"
        ),

        IMAGE_NAME,

        "python",
        "/workspace/generated_implementation.py"
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=EXECUTION_TIMEOUT
        )

    except subprocess.TimeoutExpired:

        print("\nExecution timed out!")

        return {
            "success": False,
            "stdout": "",
            "stderr": "Execution exceeded time limit.",
            "return_code": None
        }

    execution_result = {

        "success": result.returncode == 0,

        "stdout": result.stdout,

        "stderr": result.stderr,

        "return_code": result.returncode
    }

    return execution_result


def save_execution_results(result):

    timestamp = datetime.now(timezone.utc).isoformat()

    report = {
        "timestamp": timestamp,
        "success": result["success"],
        "return_code": result["return_code"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
        "execution_timeout": EXECUTION_TIMEOUT,
        "memory_limit": MEMORY_LIMIT,
        "cpu_limit": CPU_LIMIT
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = RESULTS_DIR / "experiment_result.json"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nExecution results saved to:")

    print(output_file)

# ==================================================
# STEP 5: DISPLAY RESULTS
# ==================================================

def display_results(result):

    print("\n====================================")

    print("EXPERIMENT EXECUTION RESULTS")

    print("====================================")

    if result["success"]:

        print("\nExecution successful!")

    else:

        print("\nExecution failed!")

    print("\nRETURN CODE:")

    print(result["return_code"])

    print("\nSTANDARD OUTPUT:")

    print(result["stdout"] or "No output.")

    print("\nERROR OUTPUT:")

    print(result["stderr"] or "No errors.")

    print("\n====================================")


# ==================================================
# STEP 6: MAIN
# ==================================================

def main():

    print("AI Research Paper-to-Experiment Agent")

    print("Safe Execution Engine")

    print("------------------------------------")

    try:

        result = execute_generated_code()

        display_results(result)
        save_execution_results(result)

    except Exception as error:

        print("\nExecution system error:")

        print(error)


if __name__ == "__main__":

    main()