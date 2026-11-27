"""
Speech Encoder Module

To Extend:
    - Make a new class subclassing `SpeechEncoder` with the following methods:
        - `__init__`: Initialize the speech encoder
        - `encode_speech`: Encode the speech
        - `get_embedding_dim`: Get the dimension of the embedding
"""

from abc import ABC, abstractmethod

import torch
from transformers import AutoModel

SPEECH_ENCODER_REGISTRY = {}


def register_speech_encoder(name):
    """
    Decorator to register speech encoder classes in the SPEECH_ENCODER_REGISTRY dictionary.

    Args:
        name (str): The name of the speech encoder.
    """

    def wrapper(cls):
        SPEECH_ENCODER_REGISTRY[name] = cls
        return cls

    return wrapper


class SpeechEncoder(ABC, torch.nn.Module):
    def __init__(self, model_name: str = None, freeze_layers: bool = True, path_to_speech_encoder_weights: str = None):
        super().__init__()
        self.speech_encoder = None
        if model_name is not None:
            self._initialize_encoder(model_name, path_to_speech_encoder_weights)
            if freeze_layers:
                self._freeze_encoder()

    def _initialize_encoder(self, model_name: str, path_to_speech_encoder_weights: str = None):
        """Initialize the speech encoder model. Override this method for custom initialization."""
        self.speech_encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        if path_to_speech_encoder_weights is not None:
            state_dict = torch.load(path_to_speech_encoder_weights)["speech_encoder"]
            # Handle key prefix transformation: speech_encoder.* -> encoder.*
            # This is needed because checkpoints may save with speech_encoder prefix
            transformed_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("speech_encoder."):
                    new_key = k.replace("speech_encoder.", "encoder.", 1)
                    transformed_state_dict[new_key] = v
                else:
                    transformed_state_dict[k] = v
            # Use strict=False since we may only have encoder weights (not decoder)
            self.speech_encoder.load_state_dict(transformed_state_dict, strict=False)

    def _freeze_encoder(self):
        """Freeze the encoder parameters if they exist."""
        if self.speech_encoder is not None:
            for param in self.speech_encoder.parameters():
                param.requires_grad = False

    @abstractmethod
    def encode_speech(
        self,
        audio=None,
        audio_padding_mask=None,
        audio_mel=None,
        audio_mel_padding_mask=None,
    ):
        pass

    @abstractmethod
    def get_embedding_dim(self):
        pass


def get_speech_encoder_class(name):
    """Get speech encoder class by name from registry"""
    if name not in SPEECH_ENCODER_REGISTRY:
        available_speech_encoders = list(SPEECH_ENCODER_REGISTRY.keys())
        raise ValueError(
            f"Unknown speech encoder class: {name}. Available options: {available_speech_encoders}"
        )
    return SPEECH_ENCODER_REGISTRY[name]



@register_speech_encoder("openai-whisper-large-v3")
class OpenaiWhisperLargeV3SpeechEncoder(SpeechEncoder):
    def __init__(self, model_name="openai/whisper-large-v3", freeze_layers=True, path_to_speech_encoder_weights: str = None):
        super().__init__(model_name, freeze_layers, path_to_speech_encoder_weights)
        self.speech_encoder = self.speech_encoder.encoder

    def get_embedding_dim(self):
        return 1280

    def encode_speech(
        self, audio_mel, audio_mel_padding_mask, audio=None, audio_padding_mask=None
    ):
        # attention mask is ignored in whisper, audio_mel_padding_mask is passed for the sake of consistency
        # NOTE: https://github.com/huggingface/transformers/blob/d7b87b415a5dd4a3152051e1a0abd098a02c5bfa/src/transformers/models/whisper/modeling_whisper.py#L656
        speech_encoder_output = self.speech_encoder(
            input_features=audio_mel, attention_mask=audio_mel_padding_mask
        )
        return speech_encoder_output[0]


@register_speech_encoder("openai-whisper-large-v3-no-ft")
class OpenaiWhisperLargeV3NoFTSpeechEncoder(SpeechEncoder):
    def __init__(self, model_name="openai/whisper-large-v3", freeze_layers=True, path_to_speech_encoder_weights: str = None):
        print("Initializing OpenaiWhisperLargeV3NoFTSpeechEncoder")
        super().__init__(model_name, freeze_layers, None)
        self.speech_encoder = self.speech_encoder.encoder
        self.speech_encoder.requires_grad_(False)

    def get_embedding_dim(self):
        return 1280

    def encode_speech(
        self, audio_mel, audio_mel_padding_mask, audio=None, audio_padding_mask=None
    ):
        # attention mask is ignored in whisper, audio_mel_padding_mask is passed for the sake of consistency
        # NOTE: https://github.com/huggingface/transformers/blob/d7b87b415a5dd4a3152051e1a0abd098a02c5bfa/src/transformers/models/whisper/modeling_whisper.py#L656
        speech_encoder_output = self.speech_encoder(
            input_features=audio_mel, attention_mask=audio_mel_padding_mask
        )
        return speech_encoder_output[0]


@register_speech_encoder("openai-whisper-large-v3-interim-outputs")
class OpenaiWhisperLargeV3InterimOutputsSpeechEncoder(SpeechEncoder):
    def __init__(self, model_name="openai/whisper-large-v3", freeze_layers=True, path_to_speech_encoder_weights: str = None):
        super().__init__(model_name, freeze_layers, path_to_speech_encoder_weights)
        self.speech_encoder = self.speech_encoder.encoder

    def get_embedding_dim(self):
        return 1280

    def encode_speech(
        self, audio_mel, audio_mel_padding_mask, audio=None, audio_padding_mask=None
    ):
        # attention mask is ignored in whisper, audio_mel_padding_mask is passed for the sake of consistency
        # NOTE: https://github.com/huggingface/transformers/blob/d7b87b415a5dd4a3152051e1a0abd098a02c5bfa/src/transformers/models/whisper/modeling_whisper.py#L656
        speech_encoder_output = self.speech_encoder(
            input_features=audio_mel,
            attention_mask=audio_mel_padding_mask,
            output_hidden_states=True
        )
        # GOTCHA: this is a list of tensors, each tensor is of shape [B, L, D]
        # HOTFIX: this breaks the backward compatibility of the speech encoder
        # NOTE: we only consider the last 5 blocks of the speech encoder
        return torch.stack(speech_encoder_output.hidden_states, dim=1) # [B, 33, L, D]

    def get_num_blocks(self):
        return 33

    def get_num_mels(self):
        return 128


@register_speech_encoder("openai-whisper-large-v3-bottleneck-adapter")
class OpenaiWhisperLargeV3BottleneckAdapterSpeechEncoder(SpeechEncoder):
    def __init__(self, model_name="large-v3", freeze_layers=True, path_to_speech_encoder_weights: str = None):
        super().__init__(model_name, freeze_layers, path_to_speech_encoder_weights)
        self._initialize_encoder(model_name, path_to_speech_encoder_weights)

    def _initialize_encoder(self, model_name: str, path_to_speech_encoder_weights: str = None):
        import whisper
        whisper_model = whisper.load_model(model_name, encoder_adapter_name="bottleneck-adapter")
        self.speech_encoder = whisper_model.encoder
        if path_to_speech_encoder_weights is not None:
            state_dict = torch.load(path_to_speech_encoder_weights)["speech_encoder"]
            state_dict = {k.replace("speech_encoder.", ""): v for k, v in state_dict.items()}
            self.speech_encoder.load_state_dict(state_dict, strict=True)

        for name, param in self.speech_encoder.named_parameters():
            if "adapter" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def get_embedding_dim(self):
        return 1280
    
    def encode_speech(self, audio_mel, audio_mel_padding_mask, audio=None, audio_padding_mask=None):
        speech_encoder_output = self.speech_encoder(audio_mel)
        return speech_encoder_output