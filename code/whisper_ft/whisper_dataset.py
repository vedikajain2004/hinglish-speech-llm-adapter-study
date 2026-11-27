import json
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset

from whisper import whisper


class WhisperDataset(Dataset):
    def __init__(
        self,
        path_to_manifest_jsonl: str,
        lang: str = "hi",
        n_mels: int = 128,
        max_length: int = 448,
        tokenizer: whisper.tokenizer.Tokenizer = None,
    ):
        self.samples: List[Dict[str, Any]] = []
        with open(path_to_manifest_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    self.samples.append(obj)
                except Exception:
                    continue
        self.tokenizer = tokenizer
        self.n_mels = n_mels
        self.max_length = max_length
        # Precompute language and task tokens
        self.lang_token_ids = self.tokenizer.encode(
            f"<|{lang}|>", disallowed_special=()
        )
        self.task_token_ids = [self.tokenizer.transcribe]

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        text = sample["target"]
        # Audio preprocessing (16kHz mono)
        audio = whisper.load_audio(sample["source"])
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=self.n_mels)

        # Text tokenization with special tokens: SOT, <|lang|>, <|transcribe|>, text, EOT
        ids: List[int] = []
        ids.extend(self.tokenizer.sot_sequence_including_notimestamps)
        ids.extend(self.tokenizer.encode(" " + str(text).strip()))
        ids.append(self.tokenizer.eot)
        # Truncate
        if len(ids) > self.max_length:
            ids = ids[: self.max_length - 1]
            ids.append(self.tokenizer.eot)

        decoder_ids = ids[:-1]
        labels_ids = ids[1:]

        decoder_tokens = torch.tensor(decoder_ids, dtype=torch.long)
        labels_tokens = torch.tensor(labels_ids, dtype=torch.long)
        return mel, labels_tokens, decoder_tokens, text

    def __len__(self) -> int:
        return len(self.samples)

    def collate_fn(self, batch):
        mel_batch = torch.stack([item[0] for item in batch])  # [B, n_mels, n_frames]
        list_of_label_ids = [item[1] for item in batch]
        list_of_decoder_ids = [item[2] for item in batch]
        list_of_texts = [item[3] for item in batch]

        # Get lengths of both labels and decoder inputs
        label_lengths = [len(lab) for lab in list_of_label_ids]
        decoder_lengths = [len(dec) for dec in list_of_decoder_ids]
        max_len = max(label_lengths + decoder_lengths)

        # Pad labels with -100 and decoder inputs with EOT token
        label_ids = torch.stack(
            [
                torch.nn.functional.pad(lab, (0, max_len - lab_len), value=-100)
                for lab, lab_len in zip(list_of_label_ids, label_lengths)
            ]
        )

        decoder_ids = torch.stack(
            [
                torch.nn.functional.pad(
                    dec, (0, max_len - dec_len), value=self.tokenizer.eot
                )
                for dec, dec_len in zip(list_of_decoder_ids, decoder_lengths)
            ]
        )

        return {
            "mels": mel_batch,
            "labels_tokens": label_ids,
            "decoder_tokens": decoder_ids,
            "text": list_of_texts,
        }


# if __name__ == "__main__":
#     path_to_manifest_jsonl = "sample_manifest.jsonl"
#     tokenizer = whisper.tokenizer.get_tokenizer(
#         multilingual=True, language="hi", task="transcribe"
#     )
#     dataset = WhisperDataset(path_to_manifest_jsonl, tokenizer=tokenizer)

#     for i in range(len(dataset)):
#         mel, labels_tokens, decoder_tokens, text = dataset[i]
#         print("mel shape: \t\t", mel.shape)
#         print("labels_tokens shape: \t", labels_tokens.shape)
#         print("labels_tokens: \t\t", labels_tokens)
#         print("labels_tokens: \t", dataset.tokenizer.decode(labels_tokens))
#         print("decoder_tokens shape: \t", decoder_tokens.shape)
#         print("decoder_tokens: \t\t", decoder_tokens)
#         print("decoder_tokens: \t", dataset.tokenizer.decode(decoder_tokens))
#         print("text: \t\t\t", text)
#         break

#     dataloader = DataLoader(
#         dataset, batch_size=3, shuffle=True, collate_fn=dataset.collate_fn
#     )
#     for batch in dataloader:
#         batch_of_mels = batch["mels"]
#         batch_of_labels = batch["labels_tokens"]
#         batch_of_decoder_input_ids = batch["decoder_tokens"]
#         batch_of_texts = batch["text"]
#         print("batch_of_mels shape: \t\t", batch_of_mels.shape)
#         print("batch_of_labels shape: \t\t", batch_of_labels.shape)
#         print("batch_of_decoder_input_ids shape:", batch_of_decoder_input_ids.shape)
#         print("batch_of_texts: \t\t", batch_of_texts)
#         # print("batch_of_labels [0]: \t\t", dataset.tokenizer.decode(batch_of_labels[0])) # cant decode becuase it has -100 as padding
#         print("batch_of_decoder_input_ids [0]: ", dataset.tokenizer.decode(batch_of_decoder_input_ids[0]))
#         print("batch_of_texts [0]: \t\t", batch_of_texts[0])
#         # print("batch_of_labels [1]: \t\t", dataset.tokenizer.decode(batch_of_labels[1])) # cant decode becuase it has -100 as padding
#         print("batch_of_decoder_input_ids [1]: ", dataset.tokenizer.decode(batch_of_decoder_input_ids[1]))
#         print("batch_of_texts [1]: \t\t", batch_of_texts[1])
#         # print("batch_of_labels [2]: \t\t", dataset.tokenizer.decode(batch_of_labels[2])) # cant decode becuase it has -100 as padding
#         print("batch_of_decoder_input_ids [2]: ", dataset.tokenizer.decode(batch_of_decoder_input_ids[2]))
#         print("batch_of_texts [2]: \t\t", batch_of_texts[2])
#         break
