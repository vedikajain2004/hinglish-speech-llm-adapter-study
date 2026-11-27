import json
import logging
import os
import random

import numpy as np
import torch
import yaml
from jiwer import wer, cer
from nltk import ngrams

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_random_seed(seed=69):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_model_size(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6


def batch_to_device(batch, device):
    for key in batch.keys():
        if isinstance(batch[key], torch.Tensor):
            batch[key] = batch[key].to(device)
    return batch


def compute_accuracy(pad_outputs, pad_targets, ignore_label):
    mask = pad_targets != ignore_label
    numerator = torch.sum(
        pad_outputs.masked_select(mask) == pad_targets.masked_select(mask)
    )
    denominator = torch.sum(mask)
    return numerator.float() / denominator.float()  # (FIX:MZY):return torch.Tensor type


def save_model(model, speech_encoder, optimizer, path_to_save_model_checkpoint):
    torch.save(
        {
            "model": model.state_dict(),
            "speech_encoder": speech_encoder.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path_to_save_model_checkpoint,
    )


def calculate_rtfx_score(start_time, end_time, audio_length):
    """Calculate RTFX score between start time and end time.

    Args:
        start_time: Start time of inference
        end_time: End time of inference
        audio_length: List of audio lengths in seconds

    Returns:
        float: RTFx score (sum of audio lengths / total inference time)
    """
    total_audio_length = sum(audio_length)
    total_inference_time = end_time - start_time
    return total_audio_length / total_inference_time


def save_rtfx_score_to_consolidated_file(
    rtfx_score: dict, adapter_dir: str, adapter_base: str
):
    """Save RTFX score to a consolidated JSON file that contains all data cuts."""
    logger = logging.getLogger(__name__)
    consolidated_file = os.path.join(
        adapter_dir, f"{adapter_base}_all_rtfx_results.json"
    )
    existing_results = {}
    if os.path.exists(consolidated_file):
        try:
            with open(consolidated_file, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            logger.warning(
                f"Could not load existing results from {consolidated_file}, starting fresh"
            )
            existing_results = {}

    existing_results.update(rtfx_score)

    with open(consolidated_file, "w", encoding="utf-8") as f:
        json.dump(existing_results, f, indent=2, ensure_ascii=False)

    logger.info(f"RTFX results saved to consolidated file: {consolidated_file}")
    return consolidated_file


def calculate_wer_score(ground_truth, prediction):
    """Calculate WER score between ground truth and prediction."""
    return wer(ground_truth, prediction)


def save_wer_results_to_consolidated_file(wer_results, adapter_dir, adapter_base):
    """Save WER results to a consolidated JSON file that contains all data cuts."""
    logger = logging.getLogger(__name__)
    consolidated_file = os.path.join(
        adapter_dir, f"{adapter_base}_all_wer_results.json"
    )

    # Load existing results if file exists
    existing_results = {}
    if os.path.exists(consolidated_file):
        try:
            with open(consolidated_file, "r", encoding="utf-8") as f:
                existing_results = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            logger.warning(
                f"Could not load existing results from {consolidated_file}, starting fresh"
            )
            existing_results = {}

    # Update with new results
    existing_results.update(wer_results)

    # Save consolidated results
    with open(consolidated_file, "w", encoding="utf-8") as f:
        json.dump(existing_results, f, indent=2, ensure_ascii=False)

    logger.info(f"WER results saved to consolidated file: {consolidated_file}")
    return consolidated_file

def calculate_transliterated_wer(gt_file_path, pred_file_path, test_data_name, word_mapping_file):
    """Calculate transliterated WER using EXACT code from compute_wer.py"""
    logger = logging.getLogger(__name__)
    
    # Read files exactly like compute_wer.py
    hyps = {}
    with open(pred_file_path, 'r') as f:
        for line in f:
            line = line.strip().replace(",", "").lower().split()
            uttid = line[0]
            text = ' '.join(line[1:])
            hyps[uttid] = text

    refs = {}
    with open(gt_file_path, 'r') as f:
        for line in f:
            line = line.strip().lower().split()
            uttid = line[0]
            text = ' '.join(line[1:])
            refs[uttid] = text

    # Calculate normal WER first (exactly like compute_wer.py)
    errs = 0
    lengths = 0

    for uttid, ref in refs.items():
        hyp = hyps[uttid]
        if not ref: # Empty ref
            # Important for subtask 2. Some refs are empty.
            # Since length = 0, will not contribute to WER anyways
            continue
        else:
            length = len(ref.split())
            err = wer(ref,hyp)*length
            
            errs += err
            lengths += length

    normal_word_error_rate = (errs/lengths)*100
    logger.info(f"Normal WER: {normal_word_error_rate:.2f}")

    # Applying mapping on hyps for transliterated WER - EXACT CODE from compute_wer.py lines 79-114
    if word_mapping_file and os.path.exists(word_mapping_file):
        # Read mapping
        ind2eng = {}
        with open(word_mapping_file, 'r') as f:
            for line in f:
                line = line.strip().split()
                a = line[0]
                b = ' '.join(line[1:])
                if a not in ind2eng:
                    ind2eng[a] = b

        # DEBUG: 
        logger.info(f"Loaded mappings: {list(ind2eng.items())[:10]}")
        # Apply mapping
        for uttid in hyps:
            hyps[uttid] = ' '.join(ind2eng[word] if word in ind2eng else word for word in hyps[uttid].split())

        errs = 0
        lengths = 0

        for uttid, ref in refs.items():
            hyp = hyps[uttid]
            if not ref: # Empty ref
                # Important for subtask 2. Some refs are empty.
                # Since length = 0, will not contribute to WER anyways
                continue
            else:
                length = len(ref.split())
                err = wer(ref,hyp)*length
                
                errs += err
                lengths += length

        word_error_rate = (errs/lengths)*100
        logger.info(f"Transliterated WER: {word_error_rate:.2f}")
        
        return {
            f"{test_data_name}_wer": normal_word_error_rate / 100,  # Convert to ratio
            f"{test_data_name}_transliterated_wer": word_error_rate / 100  # Convert to ratio
        }
    else:
        logger.error(f"Word mapping file not found: {word_mapping_file}")
        return {test_data_name: normal_word_error_rate / 100}

def calculate_cba_score(gt_file_path, pred_file_path, test_data_name):
    """ from: https://www.isca-archive.org/interspeech_2025/biswas25_interspeech.pdf
    To assess Hindi-English
    code-switched ASR performance, we analyze system accuracy at code-switch points using Code-Switch Bigram Accuracy
    (CBA), which measures correctly recognized bigrams at switch
    points relative to their total count in the test set. Table 2 presents
    CBA scores to compare model performance on code-switching.
    The results indicate that while the pretrained large-v2
    model is state-of-the-art (SOTA) multi-lingual model, it struggles with seamless Hindi-English code-mixing and MER is on
    higher side. The lower-bound baselines (LB1 and LB2), trained
    on the in-domain dataset, achieved 14% and 28.1% error reductions, respectively, over the pretrained model. These serve
    as lower-bound references, as the full T rain set was used
    to fine-tune Whisper. Furthermore, the CBA for both HindiEnglish (HE) and English-Hindi (EH) scenarios showed substantial improvement.
    """

    def is_hindi_word(word):
        # Check if word contains only Devanagari Unicode characters
        return all('\u0900' <= char <= '\u097F' for char in word)
        
    def is_english_word(word):
        # Check if word contains only ASCII letters
        return all(c.isascii() and c.isalpha() for c in word)
    
    def is_he(bigram):
        word1, word2 = bigram
        # word1 must be hindi and word2 must be english
        return is_hindi_word(word1) and is_english_word(word2)
        
    
    def is_eh(bigram):
        word1, word2 = bigram
        return is_english_word(word1) and is_hindi_word(word2)
    
    
    # Read files exactly like compute_wer.py
    hyps = {}
    with open(pred_file_path, 'r') as f:
        for line in f:
            line = line.strip().replace(",", "").lower().split()
            uttid = line[0]
            text = ' '.join(line[1:])
            hyps[uttid] = text

    refs = {}
    with open(gt_file_path, 'r') as f:
        for line in f:
            line = line.strip().lower().split()
            uttid = line[0]
            text = ' '.join(line[1:])
            refs[uttid] = text

    total_he_bigrams = 0
    total_eh_bigrams = 0
    hits_he = 0
    hits_eh = 0

    for uttid, ref in refs.items():
        
        gt_text = refs[uttid]
        gt_bigrams = list(ngrams(gt_text.split(), 2))
        gt_he_bigrams = [bigram for bigram in gt_bigrams if is_he(bigram)]
        gt_eh_bigrams = [bigram for bigram in gt_bigrams if is_eh(bigram)]

        pred_text = hyps[uttid]
        pred_bigrams = list(ngrams(pred_text.split(), 2))
        pred_he_bigrams = [bigram for bigram in pred_bigrams if is_he(bigram)]
        pred_eh_bigrams = [bigram for bigram in pred_bigrams if is_eh(bigram)]
        
        common_he_bigrams = set(gt_he_bigrams) & set(pred_he_bigrams)
        common_eh_bigrams = set(gt_eh_bigrams) & set(pred_eh_bigrams)

        total_he_bigrams += len(gt_he_bigrams)
        total_eh_bigrams += len(gt_eh_bigrams)
        hits_he += len(common_he_bigrams)
        hits_eh += len(common_eh_bigrams)

    return {f"{test_data_name}_cba_he": hits_he / total_he_bigrams, f"{test_data_name}_cba_eh": hits_eh / total_eh_bigrams}

def get_metrics(gt_file_path, pred_file_path, test_data_name, word_mapping_file):
    print("Calculating metrics for: ", gt_file_path, pred_file_path, test_data_name, word_mapping_file)
    transliterated_wer_results = calculate_transliterated_wer(gt_file_path, pred_file_path, test_data_name, word_mapping_file)
    cba_results = calculate_cba_score(gt_file_path, pred_file_path, test_data_name)
    print("WER: ", transliterated_wer_results)
    print("CBA: ", cba_results)
    return {**transliterated_wer_results, **cba_results}