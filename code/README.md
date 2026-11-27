# Code snapshot

This is a snapshot of my branch of the lab's Speech-Align-LLM codebase as it stood when I left the project (22 April 2026). It's shared with permission. Absolute paths in the scripts and notebooks are replaced with `/path/to/...` placeholders.

- **The lab's work:** the training pipeline, data handling, and the MLP-SLN, multi-resolution Conv and Q-Former baselines. See [References](../README.md#references) in the main README.
- **My additions:** the CTC bottleneck variants, K-means and SVD vocabulary reduction, the CoT-ASR CTC-guided adapter, SpeechMapper, the mixture-of-experts and mixture-of-recursions adapters, and query repetition.

**Not included:** the experiment configs (they held machine-specific paths and W&B account settings), MUCS 2021 data, model weights, checkpoints, cluster job files, third-party model files, and the lab's draft README.

## Setup

The experiments ran on Linux with Python 3.9 in a conda environment and PyTorch 2.6 built for CUDA 12.4, on one RTX 3090 (24 GB).

```bash
pip install -r requirements.txt
pip install -e ./whisper      # the code imports this bundled copy of openai-whisper
```

**Data.**
1. `mucs/SETUP.sh` downloads MUCS 2021 Hindi–English from [OpenSLR (SLR104)](https://www.openslr.org/104/).
2. `scripts/mucs_create_manifest_files.sh` builds the manifests under `mucs/data/processed/`. Set `MUCS_DIR` at the top of the script first.

**Models.**
- Whisper large-v3 downloads automatically from Hugging Face.
- The LLM loads from `pretrained-llms/<model>/`. For Sarvam-1, which every run in this study used:

```bash
huggingface-cli download sarvamai/sarvam-1 --local-dir pretrained-llms/sarvam-1
```

## Running

Each experiment ran from one YAML config with `paths`, `training`, `model`, `env` and `wandb` sections, named after its pipeline (for example `mucs--openai-whisper-large-v3_sln-large_sarvam-1.yaml` for the MLP-SLN baseline). The configs aren't included.

```bash
bash scripts/train.sh <config>.yaml    # trains the adapter
bash scripts/infer.sh <config>.yaml    # decodes the test sets with the best checkpoint
python eval.py                         # WER and T-WER for every model under checkpoints/
```

Set `PYTHON_PATH` at the top of `scripts/train.sh` to your own Python environment first.

## Where things are

| What | Where |
|---|---|
| All adapters, registered by name | `src/adapter.py` |
| MLP-SLN baseline | `LinearLargeProjectorLN`, line 662 |
| Multi-resolution Conv baseline | `MultiResConvLargeProjector`, line 1286 |
| Q-Former baseline | `QFormerProjector`, line 356 |
| CTC bottleneck | `CTCBottleneck`, line 1861 |
| K-means vocabulary reduction | `ClusteredCTCBase`, line 2522 |
| SVD vocabulary reduction | `SVDVocabReducedCTCBase`, line 3140 |
| SpeechMapper | `SpeechMapperProjector` and `SpeechMapperSmallProjector`, lines 3752 and 3836 |
| CoT-ASR CTC-guided adapter | `CTCGuidedModalityAdapter`, line 4009 |
| Mixture of experts | `MoELinearLargeProjectorLN`, line 4175 |
| Mixture of recursions | `MoRExpertRoutedRecWiseCached`, line 4371 |
| CTC loss | `src/model.py`, lines 158–217 |
| Loss weighting | `train.py`, line 285 |
| Query repetition (dataset side) | `src/dataset.py`, `repeat_query` |

The two bugs described in the main README's [Audit](../README.md#audit-two-bugs-and-what-they-change) section are left as they were, so the code matches the runs:
- The CTC logits are detached at `src/adapter.py` lines 1938, 2619 and 3238. The CoT-ASR adapter keeps them live at line 4137.
- `train.py` (lines 120–143) and `infer.py` (line 111) never pass `repeat_query` to the dataset.
