"""Generate Markdown and CSV reports for a benchmark experiment."""

import argparse

from ollama_benchmark.report_generator import ReportGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate benchmark reports."
    )
    parser.add_argument(
        "experiment_id",
        help="UUID of the benchmark experiment.",
    )
    args = parser.parse_args()

    generator = ReportGenerator()

    try:
        report_path = generator.save_report(args.experiment_id)
        csv_path = generator.export_csv(args.experiment_id)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print("Reports generated successfully:")
    print(f"  Markdown: {report_path}")
    print(f"  CSV:      {csv_path}")


if __name__ == "__main__":
    main()