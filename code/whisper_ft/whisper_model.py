from typing import List

import torch
import torch.nn as nn
from jiwer import wer
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from whisper import whisper


class WhisperModel(torch.nn.Module):
    def __init__(
        self,
        model_name: str = "large-v3",
        lang: str = "hi",
        weight_decay: float = 0.01,
        learning_rate: float = 0.0001,
        adam_epsilon: float = 1e-8,
        warmup_steps: int = 2,
        batch_size: int = 16,
        gradient_accumulation_steps: int = 1,
        num_train_epochs: float = 10,
        device: str = "cuda:0" if torch.cuda.is_available() else "cpu",
        encoder_layers_to_train: List[int] = [],
        decoder_layers_to_train: List[int] = [],
        train_dataloader=None,
        eval_dataloader=None,
        tokenizer: whisper.tokenizer.Tokenizer = None,
        encoder_adapter_name: str = None,
        decoder_adapter_name: str = None,
    ) -> None:
        super().__init__()
        self.device = device
        self.options = whisper.DecodingOptions(
            language=lang, without_timestamps=True, task="transcribe"
        )
        self.tokenizer = tokenizer
        self.model = whisper.load_model(model_name, device=device, encoder_adapter_name=encoder_adapter_name, decoder_adapter_name=decoder_adapter_name)

        # only unfreeze the layers that are specified
        for param in self.model.parameters():
            param.requires_grad = False

        if encoder_layers_to_train:
            for layer_idx in encoder_layers_to_train:
                for param in self.model.encoder.blocks[layer_idx].parameters():
                    param.requires_grad = True
        if decoder_layers_to_train:
            for layer_idx in decoder_layers_to_train:
                for param in self.model.decoder.blocks[layer_idx].parameters():
                    param.requires_grad = True
        
        # navigate the model parameters to the adapter parameters
        if encoder_adapter_name:
            for layer_idx in range(len(self.model.encoder.blocks)):
                for param in self.model.encoder.blocks[layer_idx].adapter.parameters():
                    param.requires_grad = True
        if decoder_adapter_name:
            for layer_idx in range(len(self.model.decoder.blocks)):
                for param in self.model.decoder.blocks[layer_idx].adapter.parameters():
                    param.requires_grad = True

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

        self.model_name = model_name
        self.lang = lang
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.adam_epsilon = adam_epsilon
        self.warmup_steps = warmup_steps
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_train_epochs = num_train_epochs
        self.trainloader = train_dataloader
        self.evaloader = eval_dataloader

        print("------------------------------------------------")
        print("MODEL CONFIGURATION")
        print("------------------------------------------------")
        print(f"Model name: {model_name}")
        print(f"Language: {lang}")
        print(f"Encoder layers to train: {encoder_layers_to_train}")
        print(f"Decoder layers to train: {decoder_layers_to_train}")
        print(f"Weight decay: {weight_decay}")
        print(f"Learning rate: {learning_rate}")
        print(f"Adam epsilon: {adam_epsilon}")
        print(f"Warmup steps: {warmup_steps}")
        print(f"Batch size: {batch_size}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"Number of train epochs: {num_train_epochs}")
        print(f"Device: {device}")
        print(
            f"Number of parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.4f}M"
        )
        print(
            f"Number of trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad) / 1e6:.4f}M"
        )
        print("------------------------------------------------")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_id):
        input_ids = batch["mels"].to(self.device)
        labels = batch["labels_tokens"].long().to(self.device)
        dec_input_ids = batch["decoder_tokens"].long().to(self.device)

        audio_features = self.model.encoder(input_ids)

        out = self.model.decoder(dec_input_ids, audio_features)
        loss = self.loss_fn(out.view(-1, out.size(-1)), labels.view(-1))
        return {"train_loss_this_batch": loss}

    def validation_step(self, batch, batch_id):
        input_ids = batch["mels"].to(self.device)
        labels = batch["labels_tokens"].long().to(self.device)
        dec_input_ids = batch["decoder_tokens"].long().to(self.device)

        audio_features = self.model.encoder(input_ids)
        # print(audio_features.shape)
        # print(dec_input_ids.shape)
        out = self.model.decoder(dec_input_ids, audio_features)
        # print(out.shape)

        loss = self.loss_fn(out.view(-1, out.size(-1)), labels.view(-1))

        return {"val_loss_this_batch": loss}

    def train_dataloader(self):
        return self.trainloader

    def val_dataloader(self):
        return self.evaloader


# if __name__ == "__main__":
#     encoder_layers_to_train = []
#     decoder_layers_to_train = [28, 29, 30, 31]
#     from whisper_dataset import WhisperDataset
#     from torch.utils.data import DataLoader
#     dataset = WhisperDataset("sample_manifest.jsonl")
#     dataloader = DataLoader(dataset, batch_size=3, shuffle=True, collate_fn=dataset.collate_fn)
#     model = WhisperModel(model_name="large-v3", lang="hi", encoder_layers_to_train=encoder_layers_to_train, decoder_layers_to_train=decoder_layers_to_train)
#     for batch in dataloader:
#         print(batch)
#         break

#     validation_step_output = model.validation_step(batch, 0)
#     print(validation_step_output)

#     training_step_output = model.training_step(batch, 0)
#     print(training_step_output)
