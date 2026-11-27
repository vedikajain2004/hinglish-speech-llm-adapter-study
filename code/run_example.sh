#!/bin/bash

# Example usage of the modified scripts with configuration file

# Training example:
echo "Training Whisper model with config file..."
python finetune_whisper.py --config configs/mucs-whisper-finetune--openai-whisper-large-v3_decoder.yaml

# Inference example using the pretrained model:
echo "Running inference with pretrained model..."
python infer_whisper.py --config configs/mucs-whisper-finetune--openai-whisper-large-v3_decoder.yaml

# Inference example using a custom checkpoint:
echo "Running inference with custom checkpoint..."
python infer_whisper.py --config configs/mucs-whisper-finetune--openai-whisper-large-v3_decoder.yaml --ckpt_dir checkpoints/checkpoint-1000