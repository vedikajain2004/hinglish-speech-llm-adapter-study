# Adapters between a frozen Whisper encoder and a frozen LLM for Hindi–English ASR

An experimental study from my M.Tech capstone at IIIT-Delhi (January–April 2026).

Both the speech encoder and the LLM stay frozen; only the adapter between them is trained. I implemented adapter designs from recent papers, plus two vocabulary-reduction methods of my own, and compared them on code-switched Hindi–English speech. This README covers what I built, the results, what I concluded, and what went wrong along the way.

> **Code:** [`code/`](code/) is a snapshot of my branch of the lab's codebase as it stood when I left the project (April 2026), shared with permission. Data and model weights aren't included. [`code/README.md`](code/README.md) covers setup and says where each adapter lives in the code.

### References

This repository is related to and builds upon the following work:

Puneet Singh Bhooi and Vinayak Abrol, "Cross-Modal Alignment of Speech Encoders and Indic LLMs for Hindi-English Code-switching ASR," Proceedings of EUSIPCO 2026.

[Read the paper (PDF)](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2026/pdfs/0000156.pdf)

## At a glance

- **20+ configurations of 9 designs on one 24 GB GPU.** The lab's MLP-SLN baseline from Bhooi & Abrol (21.5M trainable parameters with Sarvam-1) stayed best, at 37–46% WER across three runs on the MUCS 2021 Hindi–English test set.
- **CTC between two frozen models.** CTC over Sarvam-1's 68K-token vocabulary didn't fit in 24 GB. I designed two ways to shrink the CTC vocabulary (K-means clustering and SVD of the LLM's embedding table) to make it fit.
- **A review of CTC in the literature:** where published systems place CTC, what form it takes, and what that means for a pipeline with both models frozen ([details](#ctc-what-the-papers-do-and-what-i-concluded)).

## Setup

| | |
|---|---|
| Speech encoder | Whisper large-v3, frozen (1,280-dim, 1,500 frames per 30 s) |
| LLM | Sarvam-1, 2B parameters, frozen (2,048-dim, 68,096-token vocabulary) |
| Trained | the adapter only (plus a CTC head in the CTC variants) |
| Data | MUCS 2021 Hindi–English code-switched speech, ~90 h of training audio |
| Checkpoint selection | lowest loss on the MUCS `blindtest` split (4,025 utterances) |
| Reported WER | MUCS `test` split (3,128 utterances); T-WER = WER after transliterating to one script |
| Prompt | an instruction to transcribe, with English words in Latin script and Hindi words in Devanagari |
| Training | batch size 4, learning rate 1e-4, 1,000 warm-up steps, 8 epochs, bf16 autocast |
| Hardware | one RTX 3090 (24 GB); 2–5 hours per epoch |

For comparison, Bhooi & Abrol report 21.56% WER and 20.69% T-WER using the same encoder with the 12B Krutrim-2 LLM and the MLP-SLN adapter. They trained for 10 epochs on an H100 and evaluated on a manually cleaned blind test set. In their ablations, Sarvam models did worse than Krutrim-2. This study used the 2B Sarvam-1 on a single RTX 3090 and reports WER on the MUCS test split, so the numbers aren't directly comparable.

```mermaid
flowchart LR
    A["Audio"] --> B["Whisper large-v3 encoder (frozen)"]
    B -- "1,500 × 1,280" --> C["Adapter (trained)"]
    C -- "T × 2,048" --> D["Sarvam-1 2B (frozen)"]
    P["Text prompt"] --> D
    D --> E["Transcript"]
    C -. "CTC variants only" .-> F["CTC head: auxiliary loss"]
```

## The adapters and where they came from

| Adapter | Source | My part |
|---|---|---|
| MLP-SLN (bottleneck MLP with SiLU and LayerNorm) | lab baseline, from Bhooi & Abrol (EUSIPCO 2026) | ran it with Sarvam-1 |
| Multi-resolution Conv | lab baseline, from Bhooi & Abrol (EUSIPCO 2026) | ran it with Sarvam-1 |
| Q-Former | lab baseline (after BLIP-2) | ran it |
| CTC bottleneck, before or after the adapter | LegoSLM (Ma et al.) | implemented; tried both placements with all three baselines |
| K-means and SVD vocabulary reduction for CTC | my own | designed and implemented |
| CTC-guided modality adapter | CoT-ASR (Deng et al.), §3.4 | implemented; swept the downsampling rate k |
| SpeechMapper | Mohapatra et al. | implemented the small variant |
| Token-level mixture of experts on SLN | SMEAR-MoE (Pandey et al.) | adapted from utterance-level to token-level routing, since language switches within an utterance |
| Expert-routed mixture of recursions | Bae et al. | implemented |
| Query repetition | prompt repetition (Leviathan et al.) | adapted to speech: ⟨audio⟩⟨prompt⟩⟨audio⟩⟨prompt⟩ |

## Results

Single runs unless marked. WER above 100% means the model output more words than the reference contains, mostly hallucinated text.

| Adapter | Trainable params | WER % | T-WER % | Notes |
|---|---:|---:|---:|---|
| **Lab baselines** | | | | |
| SLN | 21.5M | 40.06 | 40.29 | repeat run: 37.11; earlier run (January): 45.77 |
| Multi-resolution Conv | 5.0M | 41.92 | 42.16 | repeat run: 46.40 |
| Q-Former | 77.2M | 200.07 | 200.01 | did not converge (train accuracy 65%); repeat run: 175.38 |
| **CTC bottleneck with vocabulary reduction** | | | | |
| K-means CTC (4,096 clusters) before Conv | 12.9M | 49.19 | 49.25 | |
| SVD CTC (2,048 directions) before SLN | 26.7M | 176.09 | 175.97 | |
| SVD CTC before Q-Former | 82.4M | 946.13 | 946.00 | |
| 9 other K-means/SVD placements | – | – | – | stopped early: CTC loss kept rising while LM loss fell |
| **CoT-ASR CTC-guided adapter** (CTC weight 0.5) | | | | |
| downsampling k = 5 | 165.8M | 103.95 | 103.97 | train accuracy 77%; did not generalise |
| downsampling k = 4 | 160.5M | 48.25 | 48.60 | highest train accuracy of any run (97.2%); repeat run: 50.13 |
| downsampling k = 3 | 155.3M | 40.69 | 41.22 | repeat run: 50.70 |
| downsampling k = 1, 2 | 144.8M, 150.0M | – | – | out of memory |
| **Other adapters** | | | | |
| SpeechMapper (small), k = 1 | 111.6M | 171.33 | 171.43 | |
| SpeechMapper (small), k = 5 | 127.3M | 96.84 | 96.84 | trains worse than k = 1 but generalises better |
| Token-level MoE on SLN (2 experts, top-1) | 43.0M | 53.15 | 53.49 | |
| Expert-routed mixture of recursions | 7.5M | 55.11 | 55.57 | |

The "repeat runs" were launched as query-repetition runs. Because the flag never reached the data pipeline (see [Audit](#audit-two-bugs-and-what-they-change)), they ran the same configuration again, so they show how much a single run can vary.

## What the runs show

1. **The baseline holds.** Nothing beat the 21.5M SLN adapter.
2. **Single runs are noisy.** Identical configurations differed by 3.0 WER points (SLN) and 4.5 points (Conv). With one run per configuration, differences of a few points aren't meaningful.
3. **Bigger adapters didn't converge on ~90 h of data.** The Q-Former (77M) and SpeechMapper (111–127M) produced WER above 90%.
4. **Less downsampling helped the CTC-guided adapter.** k = 5, 4 and 3 gave 104%, 48% and 41% WER, and k ≤ 2 ran out of memory. The repeats at about 50% mean the 40.7% may have been a good draw.
5. **Routing-based adapters were worse than the baseline.** Mixture of experts reached 53.2% WER and mixture of recursions 55.1%.
6. **Training overfits after a few epochs.** Validation loss bottoms out around steps 25–40K (epochs 2–3 of 8) and then rises. Checkpoints were selected on validation loss.

**Figure 1.** Validation LM loss of two identical SLN runs.

![Validation LM loss of two identical SLN runs](figures/two_identical_sln_runs_valid_lm_loss.png)

**Figure 2.** CoT-ASR CTC-guided adapter, k = 3: the CTC and LM losses both fall.

![CTC and LM loss both falling](figures/ctc_live_cot_asr_k3.png)

**Figure 3.** K-means CTC before SLN: the LM loss falls while the CTC loss stays near 1,000.

![CTC loss flat near 1,000](figures/ctc_detached_kmeans_before_sln.png)

**Figure 4.** SVD CTC after SLN: the LM loss falls while the CTC loss stays in the low hundreds.

![CTC loss flat in the low hundreds](figures/ctc_detached_svd_after_sln.png)

The flat CTC losses in Figures 3 and 4 are partly due to a bug; see [Audit](#audit-two-bugs-and-what-they-change).

## CTC: what the papers do, and what I concluded

I went back through the CTC papers in my reading list and looked at two things in each: **where CTC sits relative to the adapter**, and **what form the CTC itself takes**: its vocabulary, and how and when it is trained.

Notation: CTC → adapter is a cascade with CTC first, adapter → CTC is the reverse cascade, and adapter ∥ CTC runs the two in parallel. My bottleneck variants tested both cascades: "before" and "after" in the results table are CTC → adapter and adapter → CTC.

| Paper | Where CTC sits | Form of the CTC | Other observations |
|---|---|---|---|
| CTC prompts (Tsunoo et al.) | CTC → LLM: CTC on the encoder output, only non-blank frames passed on | BPE vocabulary of the training data; CTC over the full vocabulary at every frame | nothing makes the CTC itself cheaper; the choice of vocabulary is the only lever |
| SLM (Wang et al.) | CTC → adapter: blank frames filtered out for compression | trained on People's Speech; vocabulary most likely the tokenizer's | strong compression, few implementation details |
| Verdini et al. | CTC as the adapter (content-based, like CIF) | – | CIF and CTC underperform base, Conv and window-level Q-Former in every setting; compression doesn't guarantee transcription quality, so they need pairing with another approach |
| Speech-LLaMA (Wu et al.) | CTC → adapter: CTC compresses, a lightweight trainable audio encoder projects to the LLM | trained standalone first, on tokenized transcripts | frame averaging beats blank removal; a non-causal mask helps CTC |
| Granite Speech (IBM) | CTC trains the encoder; the projector is trained afterwards on the frozen encoder | character-level, 348 symbols (English letters and katakana) | the authors call needing a CTC-trained encoder a drawback |
| LegoSLM (Ma et al.) | CTC → LLM: CTC posteriors × LLM embeddings | the LLM's 256K subword vocabulary, fine-tuned with the encoder; finer-grained vocabularies did better | the LLM is tuned too (or LoRA); switching encoders means refitting the whole pipeline to one shared vocabulary |
| Serialized output prompting (Shi et al.) | CTC → adapter: separator and CTC layers, then the projector | added in a second training stage | CTC disrupted LoRA tuning when trained together; sparse blank-token embeddings hurt until a third stage recovered |
| LAIL (Altinok) | adapter ∥ CTC: connectors to the LLM beside the CTC head | CTC-based ASR encoder | LLM knowledge flows into the encoder; LLM and connectors are dropped after training |
| Two-stage domain adaptation (Zheng et al.) | CTC right after the encoder, before the projector | 41K BPE vocabulary, trained on pseudo-labels | LoRA on encoder and LLM; CTC aligns speech embeddings with the labels |
| CoT-ASR (Deng et al.), implemented here | adapter ∥ CTC: CTC embeddings plus a gated residual from the encoder | the LLM's full vocabulary through its frozen embedding table; low-confidence posteriors zeroed | the only CTC design that converged in my runs |

**My conclusion.** Adding CTC in isolation has rarely worked. It has needed smooth integration with the encoder and heavy mitigation from the LLM.

- **Arrangement decides what CTC buys:**
  - CTC → adapter gives compression and faster inference.
  - adapter → CTC and adapter ∥ CTC give speech–text temporal alignment.
- **Form:** no paper puts a CTC module between two frozen models. CTC is trained standalone first, trained with the encoder, or added in stages with the LLM adapted.
- **Vocabulary:** every paper picks the vocabulary to fit the pipeline: training-data BPE, the LLM's subwords or characters. Whisper's own 51K vocabulary isn't a shortcut. A frozen LLM's 68K vocabulary is what made CTC so expensive here.

That matches my runs. The CTC design that converged is the parallel one. It maps CTC posteriors through the LLM's embedding table *and* adds a gated residual projection of the encoder frames, so the LLM still gets a direct path from the audio.

## Fitting CTC into 24 GB

CTC needs a logit for every frame and every output class. With Sarvam-1's vocabulary plus the blank symbol (68,097 classes), one batch of 4 × 1,500 frames gives a logits tensor of

4 × 1,500 × 68,097 × 4 bytes = **1.52 GiB**,

which is exactly the allocation in the first out-of-memory error. Character-level CTC, with a few dozen classes, needs less than 1 MB for the same tensor, so most CTC recipes never hit this problem.

**What didn't work:** LegoTopS still needs the full 68K-class logits tensor to be computed. Projecting to a lower-dimensional space made the parameter count explode.

**What did:** I designed two ways to reduce the vocabulary while keeping CTC tied to the LLM's embedding space. Both remap every token onto the reduced set.

- **K-means (semantic):** cluster Sarvam-1's 68,096 token embeddings into 4,096 centroids, map each token to its cluster, and run CTC over 4,097 classes. A softmax over the classes, multiplied by the centroid embeddings, gives the LLM-space input.
- **SVD (variance-based):** take 2,048 principal directions of the embedding table and map each token to its nearest direction.

Variants with CTC placed after the adapter started with much smaller CTC losses than variants with CTC placed before it.

Getting there took **148 CTC runs over two months**:

| Outcome | Runs |
|---|---:|
| Ran to the end | 15 |
| Out of memory | 42 |
| Shape mismatches | 40 |
| Diverging, stopped by hand | 29 |
| Other errors | 22 |

## Audit: two bugs, and what they change

After the project ended I went back through the code and the W&B logs and found two bugs.

### 1. Query repetition never ran

**The idea:** in a causal decoder, audio tokens placed before the instruction can't attend to it. Feeding ⟨audio⟩⟨prompt⟩⟨audio⟩⟨prompt⟩ → transcript lets the second copy of the audio attend to both the instruction and the whole first copy.

**The bug:** I changed the dataset preparation to build repeated inputs and added a config flag to switch it on. But the training and inference scripts never passed that flag to the dataset, so the runs labelled "query repetition" trained the plain baseline. Three pieces of evidence: the SLN pair ran at exactly the same speed (12 min 05 s per 1,250 steps), had the same loss at step 0, and their configs differ only in that flag. In the code, see [`train.py`](code/train.py#L120), lines 120–143.

**What changes:** the 40.06% → 37.11% difference I first attributed to query repetition is run-to-run variation. Query repetition is still untested.

### 2. The CTC loss in the bottleneck variants was computed on detached logits

The plan was for the CTC loss to update the bottleneck's CTC head separately from the rest of the pipeline. To do that, the head cached its logits, and the CTC loss was computed on the cache. But the cache was detached:

```python
z = self.ctc_proj(x)               # logits, used in the forward pass
self._cached_logits = z.detach()   # the CTC loss was computed on this
```

In the code: [`src/adapter.py`](code/src/adapter.py#L1938), lines 1938, 2619 and 3238. The CoT-ASR adapter keeps the live logits at [line 4137](code/src/adapter.py#L4137).

`.detach()` cuts the tensor out of the autograd graph. The total loss `lm_loss + 0.5 * ctc_loss` still backpropagated without any error, but the CTC term contributed no gradient. In the bottleneck variants, the CTC head was trained only by the LM loss through the bottleneck. That's why the LM loss fell while the CTC loss rose. The CoT-ASR adapter cached the live logits, so its CTC loss trained normally.

**What changes:** the bottleneck runs can't test my CTC conclusion on their own, because their CTC loss wasn't being optimised. The conclusion rests on the literature review and on the CoT-ASR result, where CTC trained properly and still needed a residual path beside it.

**The fix would have been:** compute the CTC loss on `z` itself, and keep the vocabulary reduction for memory.

## Notes from my experiment log

- Loss underflow is another common CTC failure, alongside memory.
- Most CTC papers I read take one of two routes. Some train a Conformer encoder from scratch with a CTC head. Others put CTC after the encoder for alignment or blank-frame suppression, with no implementation details.
- Ideas I didn't get to:
  - window-level Q-Former (used in SALMONN; U-SAM shows it can be trimmed to fit);
  - more efficient CTC variants (Gram-CTC, Mask-CTC, CR-CTC);
  - CRF with CTC loss ([CAT](https://arxiv.org/abs/2005.13326)).

## What I'd do differently

- Check that every loss term reaches the parameters it is meant to train: `loss.requires_grad` is `True`, and the head's weights have a `.grad` after the first backward pass.
- Make the config loader fail on keys that nothing reads.
- Run at least three seeds before calling a difference real.
- Log routing statistics in mixture-of-experts runs.
- Clip gradients.

## Further references

All the papers I read for this project, grouped by topic.

**Data and benchmarks**
- A. Diwan et al., "MUCS 2021: Multilingual and code-switching ASR challenges for low resource Indian languages," Interspeech 2021. [doi:10.21437/Interspeech.2021-1339](https://doi.org/10.21437/Interspeech.2021-1339) · [Leaderboard](https://navana-tech.github.io/MUCS2021/leaderboard.html)
- T. Javed et al., "IndicSUPERB: A speech processing universal performance benchmark for Indian languages," AAAI 2023. [arXiv:2208.11761](https://arxiv.org/abs/2208.11761)
- Y. Tseng et al., "Evaluation of LLMs in speech is often flawed: Test set contamination in large language models for speech recognition," 2025. [arXiv:2505.22251](https://arxiv.org/abs/2505.22251)

**Speech encoders and ASR models**
- A. Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper), ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- A. Gulati et al., "Conformer: Convolution-augmented Transformer for speech recognition," Interspeech 2020. [arXiv:2005.08100](https://arxiv.org/abs/2005.08100)
- J. Zhao et al., "Adapting Whisper for code-switching through encoding refining and language-aware decoding," ICASSP 2025. [doi:10.1109/ICASSP49660.2025.10889634](https://doi.org/10.1109/ICASSP49660.2025.10889634)
- M. S. I. Ridoy, S. Akter, and M. A. Rahman, "Adaptability of ASR models on low-resource language: A comparative study of Whisper and Wav2Vec-BERT on Bangla," 2025. [arXiv:2507.01931](https://arxiv.org/abs/2507.01931)
- X. Zhang et al., "Mamba in speech: Towards an alternative to self-attention," 2024. [arXiv:2405.12609](https://arxiv.org/abs/2405.12609)

**Language models and text representations**
- A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, "Improving language understanding by generative pre-training" (GPT), OpenAI, 2018.
- M. Moradshahi et al., "HUBERT untangles BERT to improve transfer across NLP tasks," 2019. [arXiv:1910.12647](https://arxiv.org/abs/1910.12647)
- L. Le Breton et al., "NeoBERT: A next-generation BERT," TMLR 2025. [arXiv:2502.19587](https://arxiv.org/abs/2502.19587)
- R. Carlson, J. Bauer, and C. D. Manning, "A new pair of GloVes," 2025. [arXiv:2507.18103](https://arxiv.org/abs/2507.18103)
- E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Y. Leviathan, M. Kalman, and Y. Matias, "Prompt repetition improves non-reasoning LLMs," 2025. [arXiv:2512.14982](https://arxiv.org/abs/2512.14982)

**Connecting speech encoders to LLMs**
- Z. Ma et al., "Speech recognition meets large language model: Benchmarking, models, and exploration" (SLAM-ASR), AAAI 2025. [doi:10.1609/aaai.v39i23.34666](https://doi.org/10.1609/aaai.v39i23.34666). Earlier version: "An embarrassingly simple approach for LLM with strong ASR capacity," [arXiv:2402.08846](https://arxiv.org/abs/2402.08846)
- S. Kumar et al., "Performance evaluation of SLAM-ASR: The good, the bad, the ugly, and the way forward," ICASSP Workshops 2025. [doi:10.1109/ICASSPW65056.2025.11010998](https://doi.org/10.1109/ICASSPW65056.2025.11010998)
- F. Verdini et al., "How to connect speech foundation models and large language models? What matters and what does not," Interspeech 2025. [doi:10.21437/Interspeech.2025-2245](https://doi.org/10.21437/Interspeech.2025-2245)
- J. Wu et al., "On decoder-only architecture for speech-to-text and large language model integration" (Speech-LLaMA), 2023. [arXiv:2307.03917](https://arxiv.org/abs/2307.03917)
- M. Wang et al., "Speech-to-text adapter and speech-to-entity retriever augmented LLMs for speech understanding," 2023. [arXiv:2306.07944](https://arxiv.org/abs/2306.07944)
- C. Tang et al., "SALMONN: Towards generic hearing abilities for large language models," ICLR 2024. [arXiv:2310.13289](https://arxiv.org/abs/2310.13289)
- J. Li et al., "BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models" (Q-Former), ICML 2023. [arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
- B. Mohapatra, M. Z. Boito, and I. Calapodescu, "SpeechMapper: Speech-to-text embedding projector for LLMs," 2026. [arXiv:2601.20417](https://arxiv.org/abs/2601.20417)
- R. Fan et al., "AlignFormer: Modality matching can achieve better zero-shot instruction-following speech-LLM," IEEE JSTSP, 2025. [doi:10.1109/JSTSP.2025.3588378](https://doi.org/10.1109/JSTSP.2025.3588378)
- A. Mittal, D. Prabhu, S. Sarawagi, and P. Jyothi, "SALSA: Speedy ASR-LLM synchronous aggregation," Interspeech 2024. [arXiv:2408.16542](https://arxiv.org/abs/2408.16542)
- A. Mittal, D. Prabhu, S. Sarawagi, and P. Jyothi, "SKIP-SALSA: Skip synchronous fusion of ASR LLM decoders," Interspeech 2025. [doi:10.21437/Interspeech.2025-2669](https://doi.org/10.21437/Interspeech.2025-2669)
- B. Mu et al., "Efficient scaling for LLM-based ASR," 2025. [arXiv:2508.04096](https://arxiv.org/abs/2508.04096)
- J. Yoo et al., "SpeechLLM: Unified speech and language model for enhanced multi-task understanding in low resource settings," 2025. [arXiv:2509.04473](https://arxiv.org/abs/2509.04473)
- A. Dao et al., "Speechless: Speech instruction training without speech for low resource languages," 2025. [arXiv:2505.17417](https://arxiv.org/abs/2505.17417)
- Z. Wang, X. Xia, X. Zhu, and L. Xie, "U-SAM: An audio language model for unified speech, audio, and music understanding," Interspeech 2025. [doi:10.21437/Interspeech.2025-1524](https://doi.org/10.21437/Interspeech.2025-1524)
- H. Shi et al., "Serialized output prompting for large language model-based multi-talker speech recognition," 2025. [arXiv:2509.04488](https://arxiv.org/abs/2509.04488)
- L. Zheng, X. Wang, Q. Zhao, and T. Li, "Two-stage domain adaptation for LLM-based ASR by decoupling linguistic and acoustic factors," Applied Sciences, 16(1), 60. [doi:10.3390/app16010060](https://doi.org/10.3390/app16010060)

**CTC**
- R. Ma, T. Chen, K. Audhkhasi, and B. Ramabhadran, "LegoSLM: Connecting LLM with speech encoder using CTC posteriors," Findings of EMNLP 2025. [arXiv:2505.11352](https://arxiv.org/abs/2505.11352)
- K. Deng, R. Fan, B. Ren, Y. Wang, and J. Li, "Speech LLMs are contextual reasoning transcribers" (CoT-ASR), 2026. [arXiv:2604.00610](https://arxiv.org/abs/2604.00610)
- G. Saon et al., "Self-speculative decoding for LLM-based ASR with CTC encoder drafts" (Granite Speech), 2026. [arXiv:2603.11243](https://arxiv.org/abs/2603.11243)
- E. Tsunoo et al., "Decoder-only architecture for streaming end-to-end speech recognition," Interspeech 2024. [doi:10.21437/Interspeech.2024-705](https://doi.org/10.21437/Interspeech.2024-705)
- D. Altinok, "Boosting CTC-based ASR using LLM-based intermediate loss regularization" (LAIL), 2025. [arXiv:2506.22846](https://arxiv.org/abs/2506.22846)
- B. Mu et al., "LLM-ForcedAligner: A non-autoregressive and accurate LLM-based forced aligner for multilingual and long-form speech," 2026. [arXiv:2601.18220](https://arxiv.org/abs/2601.18220)
- B. Yan and S. Watanabe, "Bayes risk CTC: Controllable CTC alignment in sequence-to-sequence tasks," ICLR 2023. [arXiv:2210.07499](https://arxiv.org/abs/2210.07499)
- Z. Yao et al., "CR-CTC: Consistency regularization on CTC for improved speech recognition," ICLR 2025. [arXiv:2410.05101](https://arxiv.org/abs/2410.05101)
- H. Liu et al., "Gram-CTC: Automatic unit selection and target decomposition for sequence labelling," ICML 2017. [arXiv:1703.00096](https://arxiv.org/abs/1703.00096)
- Y. Higuchi et al., "Mask CTC: Non-autoregressive end-to-end ASR with CTC and mask predict," Interspeech 2020. [arXiv:2005.08700](https://arxiv.org/abs/2005.08700)
- Y. Fujita et al., "LV-CTC: Non-autoregressive ASR with CTC and latent variable models," 2024. [arXiv:2403.19207](https://arxiv.org/abs/2403.19207)
- Z. Nan et al., "Variational connectionist temporal classification for order-preserving sequence modeling," 2023. [arXiv:2309.11983](https://arxiv.org/abs/2309.11983)
- A. Das, J. Li, R. Zhao, and Y. Gong, "Advancing connectionist temporal classification with attention modeling," ICASSP 2018. [arXiv:1803.05563](https://arxiv.org/abs/1803.05563)
- T. Ma, N. Li, H. Huang, and Z. Ou, "大语言模型和采样边缘化驱动的基于音素的语音识别" (phoneme-based speech recognition driven by large language models and sampling marginalization; in Chinese), 2025.

**Architecture, attention and routing**
- T. Ye et al., "Differential Transformer," ICLR 2025. [arXiv:2410.05258](https://arxiv.org/abs/2410.05258)
- Q. Zhang et al., "Vision Transformer with quadrangle attention," 2023. [arXiv:2303.15105](https://arxiv.org/abs/2303.15105)
- A. Lahoti et al., "Mamba-3: Improved sequence modeling using state space principles," 2026. [arXiv:2603.15569](https://arxiv.org/abs/2603.15569)
- Y. Wang et al., "InfoMamba: An attention-free hybrid Mamba-Transformer model," 2026. [arXiv:2603.18031](https://arxiv.org/abs/2603.18031)
- D. Raposo et al., "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models," 2024. [arXiv:2404.02258](https://arxiv.org/abs/2404.02258)
- S. Bae et al., "Mixture-of-Recursions: Learning dynamic recursive depths for adaptive token-level computation," NeurIPS 2025. [arXiv:2507.10524](https://arxiv.org/abs/2507.10524)
- I. Pandey, A. Mittal, V. Bahuguna, and G. Ramakrishnan, "Dynamic multi-expert projectors with stabilized routing for multilingual speech recognition" (SMEAR-MoE), 2026. [arXiv:2601.19451](https://arxiv.org/abs/2601.19451)
- L. Manella Pereira and M. H. Amini, "A survey on optimal transport for machine learning: Theory and applications," IEEE Access, 2025. [doi:10.1109/ACCESS.2025.3539926](https://doi.org/10.1109/ACCESS.2025.3539926)

**Surveys**
- J. Peng et al., "A survey on speech large language models," 2024. [arXiv:2410.18908](https://arxiv.org/abs/2410.18908)
- M. R. Peyghan et al., "Non-intrusive automatic speech recognition refinement: A survey," 2025. [arXiv:2508.07285](https://arxiv.org/abs/2508.07285)

## Code, data and contact

The code in [`code/`](code/) is a snapshot of my branch of the lab's codebase (see [References](#references)). It has no open-source licence, so please ask before reusing it. MUCS 2021 data is available from [OpenSLR](https://www.openslr.org/104/). Whisper large-v3 is by OpenAI and Sarvam-1 by Sarvam AI.

Questions are welcome: [LinkedIn](https://www.linkedin.com/in/vedika-jain-3719b4247/)
