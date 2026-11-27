"""
This script is used to debug different types of speech encoders and LLMs and put them in a format that can be used in the speech_encoder.py and llm.py files.

TODO:
- [ ] Speech Encoders
    - [ ] BharatGen ASR Branchformer [espnet]
    - [ ] IndicWhisper [huggingface]
    - [ ] IndicConformer [nemo]
- [ ] LLM:
    - [ ] BharatGen Param-1 [nemo]
"""

import os

import torch
import transformers

######################## Base Transformer ########################
from src.adapter import BaseTransformer

######################## BharatGen ASR Branchformer ########################
# from espnet2.bin.asr_inference import Speech2Text

# batch_size = 5

# model = Speech2Text(
#     asr_train_config="./pretrained-speech-encoders/BharatGen-ASR/Branchformer1024/config.yaml",
#     asr_model_file="./pretrained-speech-encoders/BharatGen-ASR/Branchformer1024/model.pth",
#     device="cpu",
#     beam_size=5
# )

# # [batch_size, seq_len, num_mels]
# dummy_speech = torch.randn(batch_size, 16_00 * 4, 80)
# # [batch_size]
# dummy_speech_lengths = torch.tensor([16_00 * 4 for _ in range(batch_size)])

# # [batch_size, num_frames, output_size]
# encoder_out = model.asr_model.encoder(dummy_speech, dummy_speech_lengths)

# print(encoder_out)
############################################################################

######################## Dataset and Dataloader Creation ########################
# Hardcoded config values from wavlm_linear_llama-8b-instruct.yaml
# DATA_DIR = "/path/to/datasets/IndicSUPERB"
# TRAIN_DATA = "indicsuperb-manifests/hindi_train.jsonl"

# tokenizer = transformers.AutoTokenizer.from_pretrained("./pretrained-llms/Llama-3.2-3B")
# tokenizer.pad_token = tokenizer.eos_token

# dataset = AsrDataset(
#     tokenizer=tokenizer,
#     prompt="Transcribe speech to text. ",
#     mel_size=80,
#     fix_length_audio=-1,
#     fix_audio_duration=30,
#     inference_mode=False,
#     normalize=True,
#     input_type="mel",
#     path_to_jsonl_file=os.path.join(DATA_DIR, TRAIN_DATA),
#     target_column="processed_target",
# )

# # Create dataloader
# dataloader = torch.utils.data.DataLoader(
#     dataset,
#     batch_size=7,
#     num_workers=4,
#     shuffle=True,
#     pin_memory=True,
#     collate_fn=dataset.collator,
#     drop_last=False,
# )

# batch = next(iter(dataloader))
# print(batch)
################################################################################


batch_size = 5
speech_encoder_dim = 1024
llm_dim = 2048
downsampling_rate = 5
num_layers = 4
intermediate_size = 3072
num_heads = 12

adapter = BaseTransformer(
    speech_encoder_dim=speech_encoder_dim,
    llm_dim=llm_dim,
    downsampling_rate=downsampling_rate,
    num_layers=num_layers,
    intermediate_size=intermediate_size,
    num_heads=num_heads,
)

dummy_speech_encoder_output = torch.randn(
    batch_size, 1600 * 4 // 12, speech_encoder_dim
)

print(f"Dummy speech encoder output shape: {dummy_speech_encoder_output.shape}")

adapter_output = adapter.project(dummy_speech_encoder_output)
print(adapter_output.shape)
################################################################################
