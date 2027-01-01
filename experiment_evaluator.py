import json
import math
from pathlib import Path
from datetime import datetime, timezone


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_ROOT / "execution" / "results"

EXECUTION_RESULT_FILE = RESULTS_DIR / "experiment_result.json"

BENCHMARK_FILE = RESULTS_DIR / "model_benchmark.json"

EVALUATION_REPORT_FILE = RESULTS_DIR / "evaluation_report.json"


# ==========================================
# LOAD JSON FILE
# ==========================================

def load_json_file(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid JSON structure in {file_path.name}"
        )

    return data


# ==========================================
# LOAD EXECUTION RESULTS
# ==========================================

def load_execution_results():

    return load_json_file(EXECUTION_RESULT_FILE)


# ==========================================
# LOAD BENCHMARK RESULTS
# ==========================================

def load_benchmark_results():

    return load_json_file(BENCHMARK_FILE)


# ==========================================
# EXECUTION VALIDATION
# ==========================================

def evaluate_execution(results):

    success = results.get("success")

    return_code = results.get("return_code")

    passed = (
        success is True
        and return_code == 0
    )

    return {
        "status": "PASSED" if passed else "FAILED",
        "return_code": return_code,
        "message": (
            "Experiment executed successfully."
            if passed
            else "Experiment execution was unsuccessful."
        )
    }


# ==========================================
# OUTPUT VALIDATION
# ==========================================

def validate_model_output(results):

    stdout = results.get("stdout", "")

    if not isinstance(stdout, str):
        stdout = ""

    expected_tests = {
        "basic_transformer_test":
            "Basic Transformer test passed!",

        "attention_mask_test":
            "Attention mask test passed!",

        "invalid_head_configuration_test":
            "Invalid head configuration test passed!",

        "all_tests":
            "All basic tests passed!"
    }

    checks = {}

    for test_name, expected_text in expected_tests.items():

        passed = expected_text in stdout

        checks[test_name] = {
            "status": "PASSED" if passed else "FAILED"
        }

    passed_count = sum(
        item["status"] == "PASSED"
        for item in checks.values()
    )

    total_count = len(checks)

    return {
        "checks": checks,
        "passed": passed_count,
        "total": total_count,
        "status": (
            "PASSED"
            if passed_count == total_count
            else "FAILED"
        )
    }


# ==========================================
# MODEL SHAPE VALIDATION
# ==========================================

def validate_model_shapes(results):

    stdout = results.get("stdout", "")

    if not isinstance(stdout, str):
        stdout = ""

    input_shape = None
    output_shape = None

    for line in stdout.splitlines():

        if line.startswith("Input shape:"):
            input_shape = line.split(":", 1)[1].strip()

        elif line.startswith("Output shape:"):
            output_shape = line.split(":", 1)[1].strip()

    passed = (
        input_shape is not None
        and output_shape is not None
        and input_shape == output_shape
    )

    return {
        "input_shape": input_shape,
        "output_shape": output_shape,
        "status": "PASSED" if passed else "FAILED"
    }


# ==========================================
# BENCHMARK VALIDATION
# ==========================================

def evaluate_benchmark(benchmark):

    parameters = benchmark.get("parameter_metrics", {})

    inference = benchmark.get("inference_metrics", {})

    output = benchmark.get("output_analysis", {})

    throughput = benchmark.get(
        "throughput_samples_per_second"
    )

    total_parameters = parameters.get("total_parameters")

    trainable_parameters = parameters.get(
        "trainable_parameters"
    )

    average_time = inference.get(
        "average_inference_time_ms"
    )

    median_time = inference.get(
        "median_inference_time_ms"
    )

    checks = {}

    checks["parameter_count"] = (
        isinstance(total_parameters, int)
        and total_parameters > 0
        and isinstance(trainable_parameters, int)
        and 0 <= trainable_parameters <= total_parameters
    )

    checks["inference_time"] = (
        isinstance(average_time, (int, float))
        and math.isfinite(average_time)
        and average_time > 0
        and isinstance(median_time, (int, float))
        and math.isfinite(median_time)
        and median_time > 0
    )

    checks["throughput"] = (
        isinstance(throughput, (int, float))
        and math.isfinite(throughput)
        and throughput > 0
    )

    checks["output_shape"] = (
        isinstance(output.get("input_shape"), list)
        and isinstance(output.get("output_shape"), list)
        and output.get("input_shape") == output.get("output_shape")
    )

    checks["numerical_stability"] = (
        output.get("contains_nan") is False
        and output.get("contains_infinity") is False
    )

    passed_count = sum(checks.values())

    total_count = len(checks)

    return {
        "checks": checks,
        "passed": passed_count,
        "total": total_count,
        "status": (
            "PASSED"
            if passed_count == total_count
            else "FAILED"
        )
    }


# ==========================================
# COMBINE EXPERIMENT EVALUATIONS
# ==========================================

def evaluate_experiment(execution, benchmark):

    execution_report = evaluate_execution(execution)

    output_report = validate_model_output(execution)

    shape_report = validate_model_shapes(execution)

    benchmark_report = evaluate_benchmark(benchmark)

    overall_passed = (
        execution_report["status"] == "PASSED"
        and output_report["status"] == "PASSED"
        and shape_report["status"] == "PASSED"
        and benchmark_report["status"] == "PASSED"
    )

    report = {

        "evaluation_timestamp": (
            datetime.now(timezone.utc).isoformat()
        ),

        "overall_status": (
            "PASSED" if overall_passed else "FAILED"
        ),

        "execution_evaluation": execution_report,

        "output_validation": output_report,

        "model_shape_validation": shape_report,

        "benchmark_evaluation": benchmark_report,

        "performance_metrics": {
            "total_parameters": benchmark[
                "parameter_metrics"
            ]["total_parameters"],

            "trainable_parameters": benchmark[
                "parameter_metrics"
            ]["trainable_parameters"],

            "average_inference_time_ms": benchmark[
                "inference_metrics"
            ]["average_inference_time_ms"],

            "median_inference_time_ms": benchmark[
                "inference_metrics"
            ]["median_inference_time_ms"],

            "throughput_samples_per_second": benchmark[
                "throughput_samples_per_second"
            ]
        },

        "output_analysis": benchmark["output_analysis"],

        "limitations": [
            "Evaluation validates execution and basic model tests.",
            "Benchmark measurements depend on hardware and workload.",
            "No training or dataset-based accuracy evaluation is performed.",
            "BLEU and perplexity are not calculated.",
            "Successful execution does not establish research paper reproduction."
        ]
    }

    return report


# ==========================================
# SAVE EVALUATION REPORT
# ==========================================

def save_evaluation_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        EVALUATION_REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nEvaluation report saved successfully!")
    print(EVALUATION_REPORT_FILE)


# ==========================================
# DISPLAY EVALUATION REPORT
# ==========================================

def display_evaluation_report(report):

    print("\n" + "=" * 55)
    print("INTEGRATED EXPERIMENT EVALUATION REPORT")
    print("=" * 55)

    print("\nOverall Status:", report["overall_status"])

    print(
        "\nExecution:",
        report["execution_evaluation"]["status"]
    )

    print(
        "Output Validation:",
        report["output_validation"]["status"]
    )

    print(
        "Tests Passed:",
        f'{report["output_validation"]["passed"]}/'
        f'{report["output_validation"]["total"]}'
    )

    print(
        "\nModel Shape Validation:",
        report["model_shape_validation"]["status"]
    )

    print(
        "Input Shape:",
        report["model_shape_validation"]["input_shape"]
    )

    print(
        "Output Shape:",
        report["model_shape_validation"]["output_shape"]
    )

    print("\n--- Performance Metrics ---")

    metrics = report["performance_metrics"]

    print("Total Parameters:", metrics["total_parameters"])

    print(
        "Trainable Parameters:",
        metrics["trainable_parameters"]
    )

    print(
        "Average Inference Time:",
        metrics["average_inference_time_ms"],
        "ms"
    )

    print(
        "Median Inference Time:",
        metrics["median_inference_time_ms"],
        "ms"
    )

    print(
        "Throughput:",
        metrics["throughput_samples_per_second"],
        "samples/second"
    )

    print("\n--- Benchmark Validation ---")

    benchmark = report["benchmark_evaluation"]

    print(
        "Benchmark Checks:",
        f'{benchmark["passed"]}/{benchmark["total"]}'
    )

    print(
        "Benchmark Status:",
        benchmark["status"]
    )

    print("\n" + "=" * 55)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\nAI Research Paper-to-Experiment Agent")
    print("Integrated Experiment Evaluation Engine")
    print("-" * 55)

    try:

        print("\nLoading execution results...")

        execution = load_execution_results()

        print("Execution results loaded.")

        print("\nLoading benchmark results...")

        benchmark = load_benchmark_results()

        print("Benchmark results loaded.")

        print("\nEvaluating experiment...")

        report = evaluate_experiment(
            execution,
            benchmark
        )

        display_evaluation_report(report)

        save_evaluation_report(report)

    except (
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
        KeyError,
        TypeError
    ) as error:

        print("\nEvaluation failed:")
        print(type(error).__name__, error)


if __name__ == "__main__":

    main()