import argparse
import json
import os
from glob import glob

import torch
from jiwer import wer
from whisper_ft.whisper_model import WhisperModel
from tqdm import tqdm

from whisper import whisper
import yaml


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--word_mapping_file",
        type=str,
        default="./mucs/inference/hin2engwords.txt",
        help="Path to Hindi to English word mapping file for transliterated WER calculation",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # basic settings from config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = config["model"]["model_name"]
    lang = config["model"]["lang"]
    task = config["model"]["task"]
    n_mels = config["model"]["mel_size"]
    encoder_adapter_name = config["model"]["encoder_adapter_name"]
    decoder_adapter_name = config["model"]["decoder_adapter_name"]

    # derive checkpoint directory like whisper_train.py
    checkpoints_root = config.get("paths", {}).get("checkpoints_dir", None)
    wandb_name = config["wandb"]["name"]
    checkpoint_dir = None
    checkpoint_path = None
    adapter_base = None
    if checkpoints_root is not None:
        checkpoint_dir = os.path.join(checkpoints_root, wandb_name)
        checkpoint_no_loss = os.path.join(checkpoint_dir, "best_model_no_loss.pt")
        if os.path.exists(checkpoint_no_loss):
            checkpoint_path = checkpoint_no_loss
        else:
            candidates = glob(os.path.join(checkpoint_dir, "best_model_val_loss_*.pt"))
            if len(candidates) > 0:
                checkpoint_path = sorted(
                    candidates, key=lambda x: float(os.path.basename(x).split("_")[-1].split(".")[0])
                )[0]
    if checkpoint_path is None:
        print(f"No checkpoint found or no checkpoints_dir provided. Using original weights of {model_name} model")
        adapter_base = f"original_{model_name}"
        if checkpoint_dir is None:
            checkpoint_dir = os.path.join("./checkpoints", wandb_name)
    else:
        adapter_base = os.path.splitext(os.path.basename(checkpoint_path))[0]

    # manifest path from config
    data_dir = config["paths"]["data_dir"]
    list_of_test_manifest_files = config["paths"]["list_of_test_manifest_files"]
    list_of_path_to_manifest = [os.path.join(data_dir, path_to_manifest) for path_to_manifest in list_of_test_manifest_files]

    # load the model and model weights
    model = WhisperModel(model_name=model_name, lang=lang, device=device, encoder_adapter_name=encoder_adapter_name, decoder_adapter_name=decoder_adapter_name)
    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path)
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint from {checkpoint_path}")

    decoding_options = whisper.DecodingOptions(
        language=lang,
        without_timestamps=True,
        fp16=True,
        task=task,
    )
    model.eval()

    os.makedirs(checkpoint_dir, exist_ok=True)

    # read the eval manifest file
    for path_to_manifest in list_of_path_to_manifest:
        print(f"Processing {path_to_manifest}")
        list_of_samples = []
        with open(path_to_manifest, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    list_of_samples.append(obj)
                except Exception:
                    continue
        # derive names for saving results compatible with infer.py
        test_data_name = os.path.splitext(os.path.basename(path_to_manifest))[0]
        path_to_save_gt_file = os.path.join(checkpoint_dir, f"{adapter_base}_{test_data_name}_gt")
        path_to_save_pred_file = os.path.join(checkpoint_dir, f"{adapter_base}_{test_data_name}_pred")

        list_of_predictions = []
        list_of_gts = []
        list_of_keys = []

        for idx, sample in tqdm(enumerate(list_of_samples), total=len(list_of_samples)):
            audio = whisper.load_audio(sample["source"])
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels).to(device)

            with torch.amp.autocast(enabled=(device == "cuda"), device_type="cuda", dtype=torch.float16):
                whisper_decoding_output = model.model.decode(mel, decoding_options)
            prediction = whisper_decoding_output.text
            gt = sample["target"]
            key = (
                sample.get("key")
                or sample.get("uttid")
                or sample.get("id")
                or os.path.splitext(os.path.basename(sample.get("source", str(idx))))[0]
            )
            
            list_of_predictions.append(prediction)
            list_of_gts.append(gt)
            list_of_keys.append(str(key))

            # Optional per-sample print for quick inspection
            if idx < 5:
                print(f"prediction: {prediction} | gt: {gt}")

        # save the predictions and gts in key-tab-text format expected by get_metrics
        with open(path_to_save_pred_file, "w", encoding="utf-8") as f_pred:
            for key, prediction in zip(list_of_keys, list_of_predictions):
                f_pred.write(str(key) + "\t" + prediction.replace("\n", " ") + "\n")

        with open(path_to_save_gt_file, "w", encoding="utf-8") as f_gt:
            for key, gt in zip(list_of_keys, list_of_gts):
                f_gt.write(str(key) + "\t" + gt + "\n")

        print(f"Ground truth file: {path_to_save_gt_file}")
        print(f"Predictions file: {path_to_save_pred_file}")

    print("Inference completed successfully!")
