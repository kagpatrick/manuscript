"""
Qwen3-VL video analysis script.

Runs a fixed set of medical-context prompts (lighting, face, medication action,
pill detection) over every video listed in an Excel sheet and saves one JSON
file of answers per video, plus an aggregated experimental summary.

Example:
    python qwen3.py \
        --csv-path ./data/videos.xlsx \
        --base-path ./data/videos \
        --output-dir ./results \
        --model Qwen/Qwen3-VL-32B-Instruct
"""

import argparse
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Qwen3-VL on a batch of videos listed in an Excel file."
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        required=True,
        help="Path to an Excel file with a 'video_name' column (relative paths).",
    )
    parser.add_argument(
        "--base-path",
        type=str,
        required=True,
        help="Directory that 'video_name' entries are resolved against.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to write per-video JSON results and the summary into.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-32B-Instruct",
        help="HuggingFace model id or local path for the Qwen3-VL checkpoint.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=288 * 352,
        help="Max pixels per video frame fed to the model.",
    )
    parser.add_argument("--fps", type=int, default=10, help="Frames per second to sample.")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Max tokens to generate per question.",
    )
    return parser.parse_args()


QUESTIONS = [
    # Q1: Lighting quality
    "[OUTPUT FORMAT: Answer: <rating>]"
    "Rate lighting quality **ONLY** based on visual evidence around the person and action area, with medical context:"
    "- good: ≥80% of face or body clearly visible, no harsh shadows"
    "- fair: 25-80% visible, mild shadows OR visible during key actions (e.g., medication-taking)"
    "- poor: <25% visible AND face/human NOT visible AT ALL during ANY key action (e.g., putting something in mouth)"
    "[RULES]"
    "1. IF face/body is visible during medication-taking (even if dark elsewhere) → NOT poor"
    "2. IF hand-to-mouth action is clear → rate as fair even if overall dark"
    "3. IGNORE global darkness if key moments are illuminated (e.g., by flashlight)"
    "4. 'Key action' = any moment involving mouth contact or pill handling"
    "Answer: ",

    # Q2: Face detection
    "[OUTPUT FORMAT: Answer: <status> [: <reason>]]"
    "Check for faces **using visual evidence ONLY**:"
    "- clear face: Face visible in ANY video frame, even if partially illuminated (e.g., by flashlight)"
    "- unclear face: ONLY if face completely hidden OR severe occlusion by hat/cloth/mask"
    "- no face: No human present in entire video"
    "[RULES]"
    "1. IF face is visible during key actions (e.g., medication-taking) → ALWAYS 'clear face'"
    "2. If mouth not visible → ALWAYS use 'mouth not visible'"
    "3. ONLY use 'blurred or occluded' when mouth IS visible but other issues exist"
    "4. 'Face is small but visible' = clear face"
    "5. 'Partially visible due to darkness' = clear face (if eyes/nose/mouth discernible)"
    "6. MUST add ': <reason>' for 'unclear face'"
    "7. NO other reasons allowed"
    " Answer: ",

    # Q3: medication-taking detection
    "[OUTPUT FORMAT: Answer: <status>]"
    "VERIFY **ONLY VISIBLE ACTIONS** (ignore swallowing if unclear):"
    "✓ **Mouth contact**: ANY object (hand/cup/pill) touches lips/jaw area"
    "✓ **Water Drinking**: Drinking water within 10 seconds BEFORE or AFTER mouth contact"
    "[CRITICAL RULES]"
    "1. IGNORE pills' visibility and swallowing motion (often invisible)"
    "2. Object contact WITHOUT water → still valid"
    "→ Answer: yes, clear action (mouth contact + water Drinking are both visible)"
    "→ Answer: yes, but unclear (mouth contact visible BUT water timing unclear)"
    "→ Answer: no action (no mouth contact)"
    "[DO NOT mention pills]"
    "Answer: ",

    # Q4: Pills detection
    "[OUTPUT FORMAT: Answer: <status> [: <details>] ]"
    "DETECT PILLS USING TWO LAYERS:"
    "LAYER 1: STATIC FEATURES (if clear)"
    "✓ Color: ANY SOLID COLOR (white/pink/yellow/blue/etc.)"
    "✓ Size: Usually grain-to-rice to fingernail, BUT can be RELATIVE TO CONTEXT (tiny if far, larger if near)"
    "✓ Shape: Round OR oval OR capsule OR small solid particles"
    "✓ Location: Hand OR mouth OR plates OR container"
    "→ If ≥1 object matches → Answer: yes, pill visible: [location] "

    "LAYER 2: BEHAVIOR CONTEXT (if Layer 1 ambiguous)"
    "IF NO CLEAR OBJECT IN LAYER 1, CHECK FOR 'Display Behavior':"
    "STEP 1: LOOK FOR DISPLAY ACTIONS (PRIMARY CRITERIA)"
    "✓ Hand holds small object and shows it to camera"
    "✓ Palm opens to display object"
    "✓ Mouth opens to show pill on tongue or inside mouth"
    "✓ Object placed in cup and shown before drinking"
    "IF ANY DISPLAY ACTION OBSERVED → GO TO STEP 2"
    "STEP 2: VERIFY OBJECT FEATURES DURING DISPLAY"
    "✓ Color: ANY SOLID COLOR (white/pink/yellow/blue/etc.)"
    "✓ Size: Usually grain-to-rice to fingernail, BUT can be RELATIVE TO CONTEXT (tiny if far, larger if near)"
    "✓ Shape: Round OR oval OR capsule OR small solid particles"
    "✓ Location: Hand OR mouth OR plates OR container"

    "→ IF DISPLAY + FEATURES MATCH → Answer: yes, pill visible: [location during display]"
    "→ IF NONE OF THE ABOVE IS MET → Answer: no"
    "[RULES]"
    "ACCEPT LOW-CONFIDENCE DETECTIONS if display is clear but features blurry"
    "Answer: ",
]


def main():
    args = parse_args()

    csv_path = args.csv_path
    base_path = args.base_path
    output_dir = args.output_dir
    model_name = args.model
    max_pixels = args.max_pixels
    fps = args.fps
    max_new_tokens = args.max_new_tokens

    os.makedirs(output_dir, exist_ok=True)

    print("Loading model...")
    experiment_start_time = time.time()
    model_load_start = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name, dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_name)
    model_load_time = time.time() - model_load_start
    print(f"Model loaded successfully in {model_load_time:.2f} seconds!\n")

    df = pd.read_excel(csv_path)
    print(f"Loaded {len(df)} videos from {csv_path}\n")

    processed_count = 0
    skipped_count = 0
    video_processing_times = []
    question_processing_times = []
    processing_start_time = time.time()

    for video_idx, row in df.iterrows():
        relative_path = row["video_name"]
        video_path = os.path.join(base_path, relative_path)
        video_name = Path(relative_path).stem
        safe_video_name = video_name.replace("/", "_").replace("\\", "_")

        json_filename = os.path.join(output_dir, f"{safe_video_name}_results.json")

        if os.path.exists(json_filename):
            print(f"[{video_idx + 1}/{len(df)}] Skipping (already processed): {relative_path}")
            skipped_count += 1
            continue

        print("\n" + "=" * 70)
        print(f"Processing video {video_idx + 1}/{len(df)}")
        print(f"Video: {relative_path}")
        print("=" * 70 + "\n")

        video_start_time = time.time()

        if not os.path.exists(video_path):
            print(f"Warning: Video not found, skipping: {video_path}\n")
            continue

        all_outputs = []

        for idx, question in enumerate(QUESTIONS, 1):
            print(f"  [{idx}/{len(QUESTIONS)}] {question[:80]}...")
            question_start_time = time.time()

            try:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": video_path,
                                "max_pixels": max_pixels,
                                "fps": fps,
                            },
                            {"type": "text", "text": question},
                        ],
                    }
                ]

                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = inputs.to("cuda")

                generated_ids = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False
                )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

                answer = output_text[0]
                question_time = time.time() - question_start_time
                question_processing_times.append(question_time)
                print(f"  Done in {question_time:.2f}s")

                all_outputs.append(
                    {
                        "question_id": idx,
                        "question": question,
                        "answer": answer,
                        "processing_time_seconds": question_time,
                    }
                )

            except Exception as e:
                question_time = time.time() - question_start_time
                error_msg = f"Error: {str(e)}"
                print(f"  {error_msg} (after {question_time:.2f}s)")
                all_outputs.append(
                    {
                        "question_id": idx,
                        "question": question,
                        "answer": error_msg,
                        "error": True,
                        "processing_time_seconds": question_time,
                    }
                )

        video_processing_time = time.time() - video_start_time
        video_processing_times.append(video_processing_time)

        output_data = {
            "video_name": relative_path,
            "analysis_time": datetime.now().isoformat(),
            "video_processing_time_seconds": video_processing_time,
            "config": {
                "max_pixels": max_pixels,
                "fps": fps,
                "max_new_tokens": max_new_tokens,
            },
            "total_questions": len(QUESTIONS),
            "results": all_outputs,
        }

        with open(json_filename, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        processed_count += 1
        print(f"  Results saved to: {json_filename}")
        print(f"  Video processed in {video_processing_time:.2f}s\n")

    print("\n" + "=" * 70)
    print("Batch Processing Complete!")
    print(f"Total videos: {len(df)}")
    print(f"Processed: {processed_count}")
    print(f"Skipped: {skipped_count}")

    total_experiment_time = time.time() - experiment_start_time
    total_processing_time = time.time() - processing_start_time

    print("\nTIMING STATISTICS:")
    print(f"Model loading time: {model_load_time:.2f}s")
    print(
        f"Total experiment time: {total_experiment_time:.2f}s "
        f"({total_experiment_time/60:.1f}min)"
    )
    print(
        f"Total video processing time: {total_processing_time:.2f}s "
        f"({total_processing_time/60:.1f}min)"
    )

    if processed_count > 0:
        avg_video_time = sum(video_processing_times) / len(video_processing_times)
        avg_question_time = sum(question_processing_times) / len(question_processing_times)
        print(f"Average time per video: {avg_video_time:.2f}s")
        print(f"Average time per question: {avg_question_time:.2f}s")
        print(
            f"Processing throughput: {processed_count/total_processing_time:.3f} videos/second"
        )

    try:
        import psutil

        memory_info = psutil.virtual_memory()
    except ImportError:
        memory_info = None

    cpu_info = platform.processor() or platform.machine()
    gpu_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory / 1024**3
        if torch.cuda.is_available()
        else 0
    )

    experimental_summary = {
        "experiment_info": {
            "experiment_name": "Qwen3-VL Video Analysis",
            "timestamp": datetime.now().isoformat(),
            "dataset": os.path.basename(csv_path),
            "output_directory": output_dir,
            "total_videos_in_dataset": len(df),
            "videos_processed": processed_count,
            "videos_skipped": skipped_count,
        },
        "model_config": {
            "model_name": model_name,
            "model_type": "Vision-Language Model",
            "inference_precision": "auto",
            "device_map": "auto",
        },
        "processing_config": {
            "max_pixels": max_pixels,
            "fps": fps,
            "max_new_tokens": max_new_tokens,
            "total_questions": len(QUESTIONS),
            "sampling_method": "deterministic (do_sample=False)",
        },
        "system_config": {
            "platform": platform.system(),
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_name": gpu_info,
            "gpu_memory_gb": round(gpu_memory, 1) if gpu_memory > 0 else None,
            "cpu_info": cpu_info,
            "total_system_memory_gb": round(memory_info.total / 1024**3, 1)
            if memory_info
            else None,
        },
        "performance_metrics": {
            "model_load_time_seconds": round(model_load_time, 2),
            "total_experiment_time_seconds": round(total_experiment_time, 2),
            "total_experiment_time_minutes": round(total_experiment_time / 60, 2),
            "total_processing_time_seconds": round(total_processing_time, 2),
            "total_processing_time_minutes": round(total_processing_time / 60, 2),
            "average_time_per_video_seconds": round(
                sum(video_processing_times) / len(video_processing_times), 3
            )
            if video_processing_times
            else None,
            "average_time_per_question_seconds": round(
                sum(question_processing_times) / len(question_processing_times), 3
            )
            if question_processing_times
            else None,
            "processing_throughput_videos_per_second": round(
                processed_count / total_processing_time, 4
            )
            if total_processing_time > 0
            else None,
            "total_questions_processed": len(question_processing_times),
        },
        "timing_statistics": {
            "video_processing_times": {
                "min_seconds": round(min(video_processing_times), 2)
                if video_processing_times
                else None,
                "max_seconds": round(max(video_processing_times), 2)
                if video_processing_times
                else None,
                "median_seconds": round(
                    sorted(video_processing_times)[len(video_processing_times) // 2], 2
                )
                if video_processing_times
                else None,
                "std_seconds": round(
                    torch.tensor(video_processing_times).std().item(), 2
                )
                if video_processing_times
                else None,
            },
            "question_processing_times": {
                "min_seconds": round(min(question_processing_times), 3)
                if question_processing_times
                else None,
                "max_seconds": round(max(question_processing_times), 3)
                if question_processing_times
                else None,
                "median_seconds": round(
                    sorted(question_processing_times)[len(question_processing_times) // 2],
                    3,
                )
                if question_processing_times
                else None,
                "std_seconds": round(
                    torch.tensor(question_processing_times).std().item(), 3
                )
                if question_processing_times
                else None,
            },
        },
        "questions_config": [
            {
                "question_id": i,
                "question_type": [
                    "lighting_quality",
                    "face_detection",
                    "medication_action",
                    "pill_detection",
                ][i - 1],
                "question_preview": q[:100] + "..." if len(q) > 100 else q,
            }
            for i, q in enumerate(QUESTIONS, 1)
        ],
    }

    summary_json_path = os.path.join(output_dir, "experimental_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(experimental_summary, f, ensure_ascii=False, indent=2)

    summary_data = []
    for key, value in experimental_summary.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if isinstance(subvalue, dict):
                    for subsubkey, subsubvalue in subvalue.items():
                        summary_data.append(
                            {
                                "category": key,
                                "subcategory": subkey,
                                "parameter": subsubkey,
                                "value": subsubvalue,
                            }
                        )
                else:
                    summary_data.append(
                        {
                            "category": key,
                            "subcategory": "",
                            "parameter": subkey,
                            "value": subvalue,
                        }
                    )
        else:
            summary_data.append(
                {"category": "", "subcategory": "", "parameter": key, "value": value}
            )

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(output_dir, "experimental_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    print("\nEXPERIMENTAL SUMMARY SAVED:")
    print(f"  JSON: {summary_json_path}")
    print(f"  CSV:  {summary_csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
