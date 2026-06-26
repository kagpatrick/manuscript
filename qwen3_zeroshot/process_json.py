"""
Decision-tree label generation from Qwen3-VL per-video JSON answers.

Reads the `*_results.json` files produced by the analysis script and assigns
each video one of four labels: Positive, Negative, Uncertain, Poor Quality.

Examples:
    # Process every *_results.json in a directory and dump a CSV
    python process_json.py --input-dir ./results --output-csv ./labels.csv

    # Inspect a single JSON file
    python process_json.py --json-file ./results/video123_results.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def parse_answer(answer_text: str) -> str:
    """Extract and lowercase the substring after the last 'Answer: ' marker."""
    if "Answer: " in answer_text:
        answer = answer_text.split("Answer: ")[-1].strip()
    else:
        answer = answer_text.strip()
    return answer.lower()


def determine_label(results: List[Dict]) -> Tuple[str, Dict]:
    """
    Decision tree over Q1..Q4 answers.

    Q1 (lighting)    -> 'poor'         -> Poor Quality (terminal)
                     -> 'good'/'fair'  -> continue to Q2

    Q2 (face)        -> 'unclear face' -> Uncertain (terminal)
                     -> 'no face'      -> Poor Quality (terminal)
                     -> 'clear face'   -> continue to Q3

    Q3 (action)      -> 'no action'    -> Negative (terminal)


    Q4 (pill)        -> starts with 'yes' -> Positive
                     -> starts with 'no'  -> Uncertain

    """
    answers = {}
    for result in results:
        qid = result["question_id"]
        answers[f"q{qid}"] = parse_answer(result["answer"])

    q1_answer = answers.get("q1", "")
    if "poor" in q1_answer:
        return "Poor Quality", answers

    if "good" in q1_answer or "fair" in q1_answer:
        q2_answer = answers.get("q2", "")

        if "unclear face" in q2_answer:
            return "Uncertain", answers
        if "no face" in q2_answer:
            return "Poor Quality", answers

        if "clear face" in q2_answer:
            q3_answer = answers.get("q3", "")

            if "no action" in q3_answer:
                return "Negative", answers

            if "yes" in q3_answer:
                q4_answer = answers.get("q4", "")
                if q4_answer.startswith("yes"):
                    return "Positive", answers
                if q4_answer.startswith("no"):
                    return "Uncertain", answers
                return "Uncertain", answers

            return "Uncertain", answers

        return "Uncertain", answers

    return "Poor Quality", answers


def process_json_files(input_dir: str, output_csv: str = None) -> pd.DataFrame:
    """Process every `*_results.json` file in input_dir, optionally save a CSV."""
    json_files = list(Path(input_dir).glob("*_results.json"))
    print(f"Found {len(json_files)} JSON files to process")

    results_data = []

    for json_file in json_files:
        print(f"\nProcessing: {json_file.name}")

        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        label, parsed_answers = determine_label(data["results"])

        result_entry = {
            "file_name": json_file.name,
            "video_name": data.get("video_name", json_file.stem),
            "original_label": data.get("video_label", "Unknown"),
            "predicted_label": label,
            "q1_lighting": parsed_answers.get("q1", ""),
            "q2_face": parsed_answers.get("q2", ""),
            "q3_action": parsed_answers.get("q3", ""),
            "q4_pill": parsed_answers.get("q4", ""),
        }
        results_data.append(result_entry)

        print(f"  Video: {result_entry['video_name']}")
        print(f"  Original Label: {result_entry['original_label']}")
        print(f"  Predicted Label: {label}")
        print(f"  Q1 (Lighting): {parsed_answers.get('q1', '')[:50]}...")
        print(f"  Q2 (Face): {parsed_answers.get('q2', '')[:50]}...")
        print(f"  Q3 (Action): {parsed_answers.get('q3', '')[:50]}...")
        print(f"  Q4 (Pill): {parsed_answers.get('q4', '')[:50]}...")

    df = pd.DataFrame(results_data)

    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\nResults saved to: {output_csv}")

    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Total videos processed: {len(df)}")
    print("\nPredicted Label Distribution:")
    print(df["predicted_label"].value_counts())

    if "original_label" in df.columns:
        print("\nOriginal Label Distribution:")
        print(df["original_label"].value_counts())

        if df["original_label"].notna().any():
            agreement = (df["predicted_label"] == df["original_label"]).sum()
            total = len(df[df["original_label"].notna()])
            print(
                f"\nAgreement with original labels: {agreement}/{total} "
                f"({agreement/total*100:.1f}%)"
            )

    return df


def process_single_file(json_path: str) -> str:
    """Process one JSON file and print its label."""
    print(f"Processing: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    label, parsed_answers = determine_label(data["results"])

    print(f"Video: {data.get('video_name', Path(json_path).stem)}")
    print(f"Original Label: {data.get('video_label', 'Unknown')}")
    print(f"Predicted Label: {label}")
    print("\nParsed Answers:")
    for q, ans in parsed_answers.items():
        print(f"  {q}: {ans}")

    return label


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate decision-tree labels from Qwen3-VL JSON answers."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory containing *_results.json files to label.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path to write the aggregated label CSV.",
    )
    parser.add_argument(
        "--json-file",
        type=str,
        default=None,
        help="Process a single JSON file instead of a directory.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.json_file:
        if not os.path.exists(args.json_file):
            raise FileNotFoundError(f"File not found: {args.json_file}")
        label = process_single_file(args.json_file)
        print(f"\nFinal Label: {label}")
        return

    if not args.input_dir:
        raise SystemExit(
            "Provide either --input-dir <dir> or --json-file <path>. "
            "See --help for details."
        )

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(f"Directory not found: {args.input_dir}")

    df = process_json_files(args.input_dir, args.output_csv)

    if "original_label" in df.columns and df["original_label"].notna().any():
        print("\n" + "=" * 70)
        print("CONFUSION MATRIX")
        print("=" * 70)
        confusion_matrix = pd.crosstab(
            df["original_label"],
            df["predicted_label"],
            rownames=["Original"],
            colnames=["Predicted"],
            margins=True,
        )
        print(confusion_matrix)


if __name__ == "__main__":
    main()
