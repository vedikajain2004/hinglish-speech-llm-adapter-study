"""
Simplified OpenAI Whisper Large V3 Baseline for ASR Inference with Code-Switching Support

Usage:
python baselines/whisper_large_v3.py \
    --path_to_test_manifest_file ./data/debug/hindi_train_to_overfit.jsonl \
    --output_dir ./baselines/results/whisper_large_v3 \
    --prompt "This is code-switched speech with Hindi and English. Keep English words in English script and Hindi words in Devanagari script." \
    --language hindi
"""

import argparse
import json
import torch
from pathlib import Path
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from src.utils import calculate_transliterated_wer, save_wer_results_to_consolidated_file
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with OpenAI Whisper model")
    parser.add_argument(
        "--path_to_test_manifest_file",
        type=str,
        required=True,
        help="Path to input jsonl file for inference",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./baselines/results/whisper_large_v3",
        help="Directory to save results",
    )
    parser.add_argument(
        "--word_mapping_file",
        type=str,
        default="./mucs/inference/hin2engwords.txt",
        help="Path to word mapping file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use for inference",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="This is code-switched speech with Hindi and English. Keep English words in English script and Hindi words in Devanagari script.",
        help="Prompt to guide model for code-switching transcription",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="hindi",
        help="Primary language for transcription (e.g., 'hindi', 'english')",
    )
    args = parser.parse_args()
    return args


def load_data_from_jsonl(path_to_jsonl_file):
    """Load data from JSONL manifest file"""
    data_list = []
    with open(path_to_jsonl_file, encoding="utf-8") as fin:
        for line in fin:
            try:
                data_dict = json.loads(line.strip())
                data_list.append(data_dict)
            except:
                continue
    return data_list


def main():
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup device and model configuration
    device = args.device
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model_id = "openai/whisper-large-v3"
    
    print(f"Using device: {device}")
    print(f"Loading model: {model_id}")
    
    # Load model and processor
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=torch_dtype, local_files_only=True
    )
    model.to(device)
    
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    
    # Create prompt for code-switching between Hindi and English
    # This instructs Whisper to maintain language consistency
    print(f"Using prompt: {args.prompt}")
    prompt_ids = processor.get_prompt_ids(args.prompt)
    prompt_ids = torch.tensor(prompt_ids).to(device)
    
    # Create pipeline with generation config for code-switching
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
        generate_kwargs={
            "language": args.language,  # Set primary language from args
            "task": "transcribe",
            "forced_decoder_ids": None,  # Will be set per audio if needed
        }
    )
    
    # Load test data
    print(f"Loading test data from: {args.path_to_test_manifest_file}")
    data_list = load_data_from_jsonl(args.path_to_test_manifest_file)
    print(f"Total samples: {len(data_list)}")
    
    # Setup output files
    test_data_name = Path(args.path_to_test_manifest_file).stem
    path_to_save_gt_file = output_dir / f"whisper_large_v3_{test_data_name}_gt.txt"
    path_to_save_pred_file = output_dir / f"whisper_large_v3_{test_data_name}_pred.txt"
    
    print(f"Ground truth file: {path_to_save_gt_file}")
    print(f"Predictions file: {path_to_save_pred_file}")
    
    # Run inference
    # with open(path_to_save_gt_file, "w") as gt_file, open(path_to_save_pred_file, "w") as pred_file:
    #     for i, data_dict in tqdm(enumerate(data_list), total=len(data_list)):
    #         audio_path = data_dict["source"]
    #         target = data_dict.get("target", "")
    #         key = data_dict.get("key", f"sample_{i}")
            
    #         # Run inference using pipeline with prompt for code-switching
    #         result = pipe(audio_path, generate_kwargs={"prompt_ids": prompt_ids})
    #         prediction = result["text"].strip()
            
    #         # Save results
    #         pred_file.write(key + "\t" + prediction.replace("\n", " ") + "\n")
    #         gt_file.write(key + "\t" + target + "\n")
            
    #         if i % 10 == 0:
    #             print(f"Processed {i+1}/{len(data_list)} samples")
    #             print(f"Sample prediction: {prediction[:100]}...")

    # Calculate WER
    wer_results = calculate_transliterated_wer(path_to_save_gt_file, path_to_save_pred_file, test_data_name, args.word_mapping_file)
    print(f"WER results: {wer_results}")

    # Save WER results to consolidated file
    save_wer_results_to_consolidated_file(wer_results, output_dir, "pretrained_whisper_large_v3")


    print("Inference completed successfully!")
    print(f"Results saved to:")
    print(f"  Ground truth: {path_to_save_gt_file}")
    print(f"  Predictions: {path_to_save_pred_file}")




if __name__ == "__main__":
    main()
