import json
import time
import statistics
from pathlib import Path

import torch

from generated_implementation import Transformer


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

RESULTS_DIR = PROJECT_ROOT / "execution" / "results"

BENCHMARK_FILE = RESULTS_DIR / "model_benchmark.json"

DEVICE = torch.device("cpu")

BATCH_SIZE = 2
SEQ_LEN = 8
D_MODEL = 128
NUM_HEADS = 8
NUM_LAYERS = 6
D_FF = 512

WARMUP_RUNS = 5
BENCHMARK_RUNS = 30


# ==========================================
# CREATE MODEL
# ==========================================

def create_model():

    model = Transformer(
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        dropout=0.1
    )

    model = model.to(DEVICE)
    model.eval()

    return model


# ==========================================
# COUNT MODEL PARAMETERS
# ==========================================

def count_parameters(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters
    }


# ==========================================
# BENCHMARK INFERENCE TIME
# ==========================================

def measure_inference_time(model, dummy_input):

    inference_times = []

    with torch.inference_mode():

        # Warm-up runs
        for _ in range(WARMUP_RUNS):
            model(dummy_input)

        # Actual benchmark runs
        for _ in range(BENCHMARK_RUNS):

            start_time = time.perf_counter()

            model(dummy_input)

            end_time = time.perf_counter()

            inference_times.append(
                (end_time - start_time) * 1000
            )

    average_time = statistics.mean(inference_times)

    median_time = statistics.median(inference_times)

    return {
        "average_inference_time_ms": round(
            average_time, 4
        ),
        "median_inference_time_ms": round(
            median_time, 4
        ),
        "minimum_inference_time_ms": round(
            min(inference_times), 4
        ),
        "maximum_inference_time_ms": round(
            max(inference_times), 4
        )
    }


# ==========================================
# CALCULATE THROUGHPUT
# ==========================================

def calculate_throughput(inference_time):

    average_seconds = inference_time / 1000

    if average_seconds <= 0:
        raise ValueError("Invalid inference time.")

    throughput = BATCH_SIZE / average_seconds

    return round(throughput, 2)


# ==========================================
# ANALYZE MODEL OUTPUT
# ==========================================

def analyze_model_output(model, dummy_input):

    with torch.inference_mode():

        output = model(dummy_input)

    return {
        "input_shape": list(dummy_input.shape),
        "output_shape": list(output.shape),
        "output_mean": round(
            output.mean().item(), 6
        ),
        "output_std": round(
            output.std().item(), 6
        ),
        "contains_nan": bool(
            torch.isnan(output).any().item()
        ),
        "contains_infinity": bool(
            torch.isinf(output).any().item()
        )
    }


# ==========================================
# RUN COMPLETE BENCHMARK
# ==========================================

def run_benchmark():

    print("\nCreating Transformer model...")

    model = create_model()

    dummy_input = torch.randn(
        BATCH_SIZE,
        SEQ_LEN,
        D_MODEL,
        device=DEVICE
    )

    print("Model created successfully!")

    print("\nCounting model parameters...")

    parameter_results = count_parameters(model)

    print("\nMeasuring inference time...")

    timing_results = measure_inference_time(
        model,
        dummy_input
    )

    print("\nCalculating throughput...")

    throughput = calculate_throughput(
        timing_results["average_inference_time_ms"]
    )

    print("\nAnalyzing model output...")

    output_results = analyze_model_output(
        model,
        dummy_input
    )

    benchmark_report = {

        "model": "Transformer Encoder",

        "device": str(DEVICE),

        "configuration": {
            "batch_size": BATCH_SIZE,
            "sequence_length": SEQ_LEN,
            "d_model": D_MODEL,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "d_ff": D_FF
        },

        "parameter_metrics": parameter_results,

        "inference_metrics": timing_results,

        "throughput_samples_per_second": throughput,

        "output_analysis": output_results,

        "benchmark_settings": {
            "warmup_runs": WARMUP_RUNS,
            "benchmark_runs": BENCHMARK_RUNS
        }

    }

    return benchmark_report


# ==========================================
# SAVE BENCHMARK REPORT
# ==========================================

def save_benchmark_report(report):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        BENCHMARK_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nBenchmark report saved:")
    print(BENCHMARK_FILE)


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(report):

    print("\n" + "=" * 50)
    print("TRANSFORMER PERFORMANCE BENCHMARK")
    print("=" * 50)

    print(
        "\nTotal Parameters:",
        report["parameter_metrics"]["total_parameters"]
    )

    print(
        "Trainable Parameters:",
        report["parameter_metrics"]["trainable_parameters"]
    )

    print(
        "\nAverage Inference Time:",
        report["inference_metrics"]["average_inference_time_ms"],
        "ms"
    )

    print(
        "Median Inference Time:",
        report["inference_metrics"]["median_inference_time_ms"],
        "ms"
    )

    print(
        "\nThroughput:",
        report["throughput_samples_per_second"],
        "samples/second"
    )

    print(
        "\nInput Shape:",
        report["output_analysis"]["input_shape"]
    )

    print(
        "Output Shape:",
        report["output_analysis"]["output_shape"]
    )

    print(
        "\nOutput Mean:",
        report["output_analysis"]["output_mean"]
    )

    print(
        "Output Standard Deviation:",
        report["output_analysis"]["output_std"]
    )

    print(
        "\nContains NaN:",
        report["output_analysis"]["contains_nan"]
    )

    print(
        "Contains Infinity:",
        report["output_analysis"]["contains_infinity"]
    )

    print("\n" + "=" * 50)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\nAI Research Paper-to-Experiment Agent")
    print("Model Performance Benchmark")
    print("-" * 50)

    try:

        report = run_benchmark()

        display_results(report)

        save_benchmark_report(report)

    except Exception as error:

        print("\nBenchmark failed:")
        print(type(error).__name__, error)


if __name__ == "__main__":

    main()