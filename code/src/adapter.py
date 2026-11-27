"""
Adapter Module

To Extend:
    1. Make a new class subclassing `Adapter` with the following methods:
        - `__init__`: Initialize the adapter
        - `forward`: Forward pass
        - `project`: Project the output of the adapter to the LLM input dimension
"""

from abc import ABC, abstractmethod
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Blip2QFormerConfig, Blip2QFormerModel

ADAPTER_REGISTRY = {}


def register_adapter(name):
    """
    Decorator to register adapter classes in the ADAPTER_REGISTRY dictionary.

    Args:
        name (str): The name of the adapter.
    """

    def wrapper(cls):
        ADAPTER_REGISTRY[name] = cls
        return cls

    return wrapper


def get_adapter_class(name):
    """Get adapter class by name from registry"""
    if name not in ADAPTER_REGISTRY:
        available_adapters = list(ADAPTER_REGISTRY.keys())
        raise ValueError(
            f"Unknown adapter class: {name}. Available options: {available_adapters}"
        )
    return ADAPTER_REGISTRY[name]


class Adapter(ABC, nn.Module):
    @abstractmethod
    def forward(self, *args, **kwargs):
        pass

    @staticmethod
    def downsample_speech_features(x, k):
        """
        Downsample speech features by factor k
        Input: [bs, L, speech_enc_dim]
        Output: [bs, L // k, speech_enc_dim * k]
        """
        batch_size, seq_len, dim = x.size()
        # print(f"Encoder output shape: {x.shape}")

        # Discard frames that don't fit evenly into downsampling
        num_frames_to_discard = seq_len % k
        # print(f"Num frames to discard: {num_frames_to_discard}")
        if num_frames_to_discard > 0:
            x = x[:, :-num_frames_to_discard, :]
        # print(f"Encoder output shape after discarding frames: {x.shape}")

        seq_len = x.size(1)
        x = x.contiguous()
        # print(f"Encoder output shape after contiguous: {x.shape}")

        # Reshape to downsample: combine k consecutive frames
        x = x.view(batch_size, seq_len // k, dim * k)
        # print(f"Encoder output shape after downsampling: {x.shape}")

        return x

    @abstractmethod
    def project(self, x):
        pass


@register_adapter("linear-projector")
class LinearProjector(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(2048, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("base-transformer-projector")
class BaseTransformer(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        num_layers=4,
        intermediate_size=3072,
        num_heads=12,
        hidden_size=768,
        dropout=0.1,
        path_to_adapter_weights=None,
    ):
        """Projection layer for the speech encoder output to the LLM input dimension.
        Reference: https://arxiv.org/abs/2409.17044
        NOTE: Code is most likely not same as the paper. Needed to project the speech encoder output to the intermediate size,
            apply the transformer encoder, and then project to the LLM input dimension.

        Args:
            speech_encoder_dim (int): Dimension of the speech encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                    the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            num_layers (int): Number of layers in the transformer encoder
            intermediate_size (int): Dimension of the intermediate size
            num_heads (int): Number of heads in the transformer encoder
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.k = downsampling_rate  # downsampling factor
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # Input projection: from speech encoder dim to transformer hidden size
        # After downsampling, input dim becomes speech_enc_dim * k
        self.input_projection = nn.Linear(speech_encoder_dim * self.k, hidden_size)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=intermediate_size,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        # Stack encoder layers
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer, num_layers=num_layers
        )

        # Output projection: from transformer hidden size to LLM embedding dim
        self.output_projection = nn.Linear(hidden_size, llm_dim)

        # Layer norms
        self.input_layer_norm = nn.LayerNorm(hidden_size)
        self.output_layer_norm = nn.LayerNorm(llm_dim)

        self.dropout = nn.Dropout(dropout)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        """
        Args:
            x: [bs, L, speech_enc_dim] - output from speech encoder

        Returns:
            output: [bs, L // k, llm_embed_dim] - ready for LLM embedding layer
        """
        # Downsample speech features
        x = self.downsample_speech_features(x, self.k)  # [bs, L//k, speech_enc_dim * k]

        # Project to transformer hidden size
        x = self.input_projection(x)  # [bs, L//k, hidden_size]
        x = self.input_layer_norm(x)
        x = self.dropout(x)

        # Pass through transformer encoder
        x = self.transformer_encoder(x)  # [bs, L//k, hidden_size]

        # Project to LLM embedding dimension
        output = self.output_projection(x)  # [bs, L//k, llm_embed_dim]
        output = self.output_layer_norm(output)

        return output

    def project(self, x):
        return self.forward(x)


@register_adapter("conv-based-transformer-projector")
class ConvBasedTransformer(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        num_layers=4,
        intermediate_size=3072,
        num_heads=12,
        hidden_size=768,
        dropout=0.1,
        path_to_adapter_weights=None,
    ):
        """Projection layer for the speech encoder output to the LLM input dimension.
        Uses a transformer encoder with 1D convolutional layers after the second layer for additional compression.
        Final compression factor is 4 (2 from initial downsampling, 2 from conv layers).

        Args:
            speech_encoder_dim (int): Dimension of the speech encoder output
            llm_dim (int): Dimension of the LLM's input dimension
            downsampling_rate (int): Initial downsampling rate of the encoder output
            num_layers (int): Number of layers in the transformer encoder
            intermediate_size (int): Dimension of the intermediate size
            num_heads (int): Number of heads in the transformer encoder
            hidden_size (int): Hidden size of the transformer
            dropout (float): Dropout rate
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.k = downsampling_rate  # initial downsampling factor
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # Input projection: from speech encoder dim to transformer hidden size
        self.input_projection = nn.Linear(speech_encoder_dim * self.k, hidden_size)

        # Split transformer layers to insert conv layers after second layer
        self.transformer_layers_before_conv = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=intermediate_size,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                for _ in range(2)
            ]
        )

        # 1D Convolutional layers with stride 2
        self.conv_layers = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=hidden_size,
                    out_channels=hidden_size,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                )
                for _ in range(2)
            ]
        )

        # Remaining transformer layers
        self.transformer_layers_after_conv = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=intermediate_size,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                for _ in range(num_layers - 2)
            ]
        )

        # Output projection: from transformer hidden size to LLM embedding dim
        self.output_projection = nn.Linear(hidden_size, llm_dim)

        # Layer norms
        self.input_layer_norm = nn.LayerNorm(hidden_size)
        self.output_layer_norm = nn.LayerNorm(llm_dim)

        self.dropout = nn.Dropout(dropout)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        """
        Args:
            x: [bs, L, speech_enc_dim] - output from speech encoder

        Returns:
            output: [bs, L // (k*4), llm_embed_dim] - ready for LLM embedding layer
                   where k is initial downsampling and 4 is final compression factor
        """
        # Initial downsampling
        x = self.downsample_speech_features(x, self.k)  # [bs, L//k, speech_enc_dim * k]

        # Project to transformer hidden size
        x = self.input_projection(x)  # [bs, L//k, hidden_size]
        x = self.input_layer_norm(x)
        x = self.dropout(x)

        # First two transformer layers
        for layer in self.transformer_layers_before_conv:
            x = layer(x)  # [bs, L//k, hidden_size]

        # Apply 1D convolutions with stride 2
        # Transpose for conv1d: [bs, L//k, hidden_size] -> [bs, hidden_size, L//k]
        x = x.transpose(1, 2)
        for conv in self.conv_layers:
            x = conv(x)  # Each conv reduces sequence length by factor of 2
        # Transpose back: [bs, hidden_size, L//(k*4)] -> [bs, L//(k*4), hidden_size]
        x = x.transpose(1, 2)

        # Remaining transformer layers
        for layer in self.transformer_layers_after_conv:
            x = layer(x)  # [bs, L//(k*4), hidden_size]

        # Project to LLM embedding dimension
        output = self.output_projection(x)  # [bs, L//(k*4), llm_embed_dim]
        output = self.output_layer_norm(output)

        return output

    def project(self, x):
        return self.forward(x)


@register_adapter("qformer-projector")
class QFormerProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        qformer_layers=6,
        query_len=64,
        path_to_adapter_weights=None,
    ):
        """Projection layer for the speech encoder output to the LLM input dimension using a Q-Former.

        Args:
            speech_encoder_dim (int): Dimension of the speech encoder output
            llm_dim (int): Dimension of the LLM's input dimension.
            downsampling_rate (int): Downsampling rate of the encoder output.
            qformer_layers (int): Number of layers in the Q-Former.
            query_len (int): Number of query tokens for the Q-Former.
            path_to_adapter_weights (str, optional): Path to pre-trained adapter weights.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query_len = query_len
        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: [bs, L, speech_enc_dim] - output from speech encoder
            attention_mask: [bs, L] - attention mask for the speech encoder output

        Returns:
            output: [bs, query_len, llm_dim] - ready for LLM input
        """
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))

        return query_proj

    def project(self, x):
        return self.forward(x)


@register_adapter("qformer-small-projector")
class QFormerSmallProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        qformer_layers=2,
        query_len=64,
        path_to_adapter_weights=None,
    ):
        """Projection layer for the speech encoder output to the LLM input dimension using a Q-Former.

        Args:
            speech_encoder_dim (int): Dimension of the speech encoder output
            llm_dim (int): Dimension of the LLM's input dimension.
            downsampling_rate (int): Downsampling rate of the encoder output.
            qformer_layers (int): Number of layers in the Q-Former.
            query_len (int): Number of query tokens for the Q-Former.
            path_to_adapter_weights (str, optional): Path to pre-trained adapter weights.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query_len = query_len
        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: [bs, L, speech_enc_dim] - output from speech encoder
            attention_mask: [bs, L] - attention mask for the speech encoder output

        Returns:
            output: [bs, query_len, llm_dim] - ready for LLM input
        """
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))

        return query_proj

    def project(self, x):
        return self.forward(x)


@register_adapter("qformer-xsmall-projector")
class QFormerXSmallProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        qformer_layers=2,
        query_len=32,
        path_to_adapter_weights=None,
    ):
        """Projection layer for the speech encoder output to the LLM input dimension using a Q-Former.

        Args:
            speech_encoder_dim (int): Dimension of the speech encoder output
            llm_dim (int): Dimension of the LLM's input dimension.
            downsampling_rate (int): Downsampling rate of the encoder output.
            qformer_layers (int): Number of layers in the Q-Former.
            query_len (int): Number of query tokens for the Q-Former.
            path_to_adapter_weights (str, optional): Path to pre-trained adapter weights.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers
        configuration.hidden_size = 384
        configuration.num_attention_heads = 8

        self.query_len = query_len
        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        """
        Args:
            x: [bs, L, speech_enc_dim] - output from speech encoder
            attention_mask: [bs, L] - attention mask for the speech encoder output

        Returns:
            output: [bs, query_len, llm_dim] - ready for LLM input
        """
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))

        return query_proj

    def project(self, x):
        return self.forward(x)



@register_adapter("linear-large-projector")
class LinearLargeProjector(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("linear-large-projector-ln")
class LinearLargeProjectorLN(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.ln2 = nn.LayerNorm(1024)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.ln3 = nn.LayerNorm(2048)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.ln2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.ln3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)
    
@register_adapter("linear-large-projector-ln-warm-from-mucs")
class LinearLargeProjectorLNWarmFromMucs(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.ln2 = nn.LayerNorm(1024)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.ln3 = nn.LayerNorm(2048)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        self.load_state_dict(torch.load("./checkpoints/mucs-openai-whisper-large-v3_sln-large_krutrim-2-12B-instruct__prompted/best_model_no_loss.pt")["model"])
        print("loaded adapter weights from: ./checkpoints/mucs-openai-whisper-large-v3_sln-large_krutrim-2-12B-instruct__prompted/best_model_no_loss.pt")

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.ln2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.ln3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("linear-small-projector-ln")
class LinearSmallProjectorLN(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 256)
        self.ln1 = nn.LayerNorm(256)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(256, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        return x

    def project(self, x):
        return self.forward(x)


# TODO: add a linear-base-projector-ln-2 layer
@register_adapter("linear-base-projector-ln")
class LinearBaseProjectorLN(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 768)
        self.ln1 = nn.LayerNorm(768)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(768, 256)
        self.ln2 = nn.LayerNorm(256)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(256, 768)
        self.ln3 = nn.LayerNorm(768)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(768, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.ln2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.ln3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)


# TODO: add a linear-xlarge-projector-ln layer
@register_adapter("linear-xlarge-projector-ln")
class LinearXLargeProjectorLN(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 3072)
        self.ln1 = nn.LayerNorm(3072)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(3072, 2048)
        self.ln2 = nn.LayerNorm(2048)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(2048, 3072)
        self.ln3 = nn.LayerNorm(3072)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(3072, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.ln1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.ln2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.ln3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("linear-large-projector-dual-ln")
class LinearLargeProjectorDualLN(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        self.pre_ln = nn.LayerNorm(speech_encoder_dim * downsampling_rate)
        self.linear1 = nn.Linear(speech_encoder_dim * downsampling_rate, 2048)
        self.silu1 = nn.SiLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.silu2 = nn.SiLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.silu3 = nn.SiLU()
        self.linear4 = nn.Linear(2048, llm_dim)
        self.post_ln = nn.LayerNorm(llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.pre_ln(x)

        x = self.linear1(x)
        x = self.silu1(x)
        x = self.linear2(x)
        x = self.silu2(x)
        x = self.linear3(x)
        x = self.silu3(x)
        x = self.linear4(x)

        x = self.post_ln(x)
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("convolutional-projector")
class ConvolutionalProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 1024, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(1024, 1024, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv1d(1024, llm_dim, kernel_size=3, stride=2, padding=1)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        x = self.conv1(x)  # [bs, 1024, L]
        x = self.conv2(x)  # [bs, 1024, L]
        x = self.conv3(x)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("resnet-projector")
class ResNetProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=5, stride=2, padding=2
        )
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=7, stride=2, padding=3
        )

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            64 * 3, llm_dim, kernel_size=3, stride=1, padding=1
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 64, L]
        conv2_out = self.conv2(x)  # [bs, 64, L]
        conv3_out = self.conv3(x)  # [bs, 64, L]
        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)
    
@register_adapter("resnet-projector-1024")
class ResNetProjector1024(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 1024, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 1024, kernel_size=5, stride=2, padding=2
        )
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 1024, kernel_size=7, stride=2, padding=3
        )

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            1024 * 3, llm_dim, kernel_size=3, stride=1, padding=1
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 1024, L]
        conv2_out = self.conv2(x)  # [bs, 1024, L]
        conv3_out = self.conv3(x)  # [bs, 1024, L]
        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out], dim=1
        )  # [bs, 3072, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("resnet-projector-large")
class ResNetProjectorLarge(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=5, stride=2, padding=2
        )
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=7, stride=2, padding=3
        )
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=9, stride=2, padding=4
        )

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            256 * 4, llm_dim, kernel_size=3, stride=1, padding=1
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 256, L]
        conv2_out = self.conv2(x)  # [bs, 256, L]
        conv3_out = self.conv3(x)  # [bs, 256, L]
        conv4_out = self.conv4(x)  # [bs, 256, L]
        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 1024, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)

@register_adapter("multi-res-conv-small-projector")
#best on pure hindi
class MultiResConvSmallProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 32, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(32)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 32, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(32)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 32, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(32)
        self.relu3 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            32 * 3, llm_dim, kernel_size=1, stride=1, padding=1
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)

@register_adapter("multi-res-conv-small-corr-projector")
class MultiResConvSmallCorrProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(64)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(64)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(64)
        self.relu3 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            64 * 3, llm_dim, kernel_size=1, stride=1, padding=1
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("multi-res-conv-large-projector")
class MultiResConvLargeProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            128 * 4, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        conv4_out = self.conv4(x)  # [bs, 32, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 32, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)
    


@register_adapter("multi-res-conv-xlarge-projector")
class MultiResConvXLargeProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(256)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(256)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(256)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(256)
        self.relu4 = nn.SiLU()

        self.conv5 = nn.Conv1d(
            speech_encoder_dim, 256, kernel_size=11, stride=2, padding=5
        )
        self.batch_norm5 = nn.BatchNorm1d(256)
        self.relu5 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            256 * 5, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 256, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 256, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 256, L]

        conv2_out = self.conv2(x)  # [bs, 256, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 256, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 256, L]

        conv3_out = self.conv3(x)  # [bs, 256, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 256, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 256, L]

        conv4_out = self.conv4(x)  # [bs, 256, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 256, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 256, L]

        conv5_out = self.conv5(x)  # [bs, 256, L]
        conv5_out = self.batch_norm5(conv5_out)  # [bs, 256, L]
        conv5_out = self.relu5(conv5_out)  # [bs, 256, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out, conv5_out], dim=1
        )  # [bs, 1280, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)



@register_adapter("multi-res-conv-xxlarge-projector")
class MultiResConvXXLargeProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(512)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(512)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(512)
        self.relu4 = nn.SiLU()

        self.conv5 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=11, stride=2, padding=5
        )
        self.batch_norm5 = nn.BatchNorm1d(512)
        self.relu5 = nn.SiLU()

        self.conv6 = nn.Conv1d(
            speech_encoder_dim, 512, kernel_size=13, stride=2, padding=6
        )
        self.batch_norm6 = nn.BatchNorm1d(512)
        self.relu6 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            512 * 6, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 512, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 512, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 512, L]

        conv2_out = self.conv2(x)  # [bs, 512, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 512, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 512, L]

        conv3_out = self.conv3(x)  # [bs, 512, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 512, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 512, L]

        conv4_out = self.conv4(x)  # [bs, 512, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 512, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 512, L]

        conv5_out = self.conv5(x)  # [bs, 512, L]
        conv5_out = self.batch_norm5(conv5_out)  # [bs, 512, L]
        conv5_out = self.relu5(conv5_out)  # [bs, 512, L]

        conv6_out = self.conv6(x)  # [bs, 512, L]
        conv6_out = self.batch_norm6(conv6_out)  # [bs, 512, L]
        conv6_out = self.relu6(conv6_out)  # [bs, 512, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out, conv5_out, conv6_out], dim=1
        )  # [bs, 3072, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("multi-res-dc1d-projector")
class MultiResDC1DProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
    ):
        from src.dc1d import PackedDeformConv1d
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.conv1 = PackedDeformConv1d(
            in_channels=speech_encoder_dim,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.batch_norm1 = nn.BatchNorm1d(256)
        self.relu1 = nn.SiLU()
        self.conv2 = PackedDeformConv1d(
            in_channels=speech_encoder_dim,
            out_channels=256,
            kernel_size=5,
            stride=1,
            padding=2,
        )
        self.batch_norm2 = nn.BatchNorm1d(256)
        self.relu2 = nn.SiLU()
        self.conv3 = PackedDeformConv1d(
            in_channels=speech_encoder_dim,
            out_channels=256,
            kernel_size=7,
            stride=1,
            padding=3,
        )
        self.batch_norm3 = nn.BatchNorm1d(256)
        self.relu3 = nn.SiLU()
        self.conv4 = PackedDeformConv1d(
            in_channels=speech_encoder_dim,
            out_channels=256,
            kernel_size=9,
            stride=1,
            padding=4,
        )
        self.batch_norm4 = nn.BatchNorm1d(256)
        self.relu4 = nn.SiLU()
        self.conv_final = PackedDeformConv1d(
            in_channels=256 * 4,
            out_channels=llm_dim,
            kernel_size=1,
            stride=1,
            padding=0,
        )
            
    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        x_1 = self.conv1(x)  # [bs, llm_dim, L]
        x_1 = self.batch_norm1(x_1)  # [bs, llm_dim, L]
        x_1 = self.relu1(x_1)  # [bs, llm_dim, L]
        x_2 = self.conv2(x)  # [bs, llm_dim, L]
        x_2 = self.batch_norm2(x_2)  # [bs, llm_dim, L]
        x_2 = self.relu2(x_2)  # [bs, llm_dim, L]
        x_3 = self.conv3(x)  # [bs, llm_dim, L]
        x_3 = self.batch_norm3(x_3)  # [bs, llm_dim, L]
        x_3 = self.relu3(x_3)  # [bs, llm_dim, L]
        x_4 = self.conv4(x)  # [bs, llm_dim, L]
        x_4 = self.batch_norm4(x_4)  # [bs, llm_dim, L]
        x_4 = self.relu4(x_4)  # [bs, llm_dim, L]
        x_cat = torch.cat([x_1, x_2, x_3, x_4], dim=1)  # [bs, 512 * 4, L]
        x = self.conv_final(x_cat)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x
    
    def project(self, x):
        return self.forward(x)


@register_adapter("input-conditioned-resnet-projector")
class InputConditionedResNetProjector(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=5,
        path_to_adapter_weights=None,
        num_blocks=33,
        num_mels=128,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # 3 convs at different resolutions
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=3, stride=2, padding=1
        )
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=5, stride=2, padding=2
        )
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 64, kernel_size=7, stride=2, padding=3
        )

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            64 * 3, llm_dim, kernel_size=3, stride=1, padding=1
        )

        # HOTFIX: ad hoc for auxiliary module
        self._add_auxilliary_input_conditioning_layers(num_blocks=33, num_mels=128)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, aux_input):
        # auxilliary input conditioning on aux_input [bs, num_mels, L_audio]
        aux_conv_out = self.aux_input(aux_input) # [bs, 64, L_audio]
        aux_pooled_out = self.aux_global_pooling(aux_conv_out) # [bs, 64, 1]
        aux_pooled_out = aux_pooled_out.squeeze(2) # [bs, 64]
        aux_linear_out = self.aux_linear(aux_pooled_out) # [bs, 33]
        aux_block_weights = self.aux_softmax(aux_linear_out) # [bs, 33]
        
        aux_block_weights = aux_block_weights.unsqueeze(-1).unsqueeze(-1) # [bs, 33, 1, 1]
        x = x * aux_block_weights # [bs, 33, L, D]

        x = x.sum(dim=1) # [bs, L, D]

        x = x.transpose(1, 2)  # [bs, D, L]
        conv1_out = self.conv1(x)  # [bs, 64, L]
        conv2_out = self.conv2(x)  # [bs, 64, L]
        conv3_out = self.conv3(x)  # [bs, 64, L]
        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x, aux_input):
        return self.forward(x, aux_input)
    
    def _add_auxilliary_input_conditioning_layers(self, num_blocks, num_mels):
        """this is a hack to add auxilliary input conditioning layers to the adapter

        this block will ingest the mel spec of shape [bs, mels, L] and output a tensor of shape [bs, num_blocks]
        """
        self.aux_input = nn.Conv1d(
            num_mels, 64, kernel_size=3, stride=2, padding=1
        )
        self.aux_global_pooling = nn.AdaptiveAvgPool1d(1)
        self.aux_linear = nn.Linear(64, num_blocks)
        self.aux_softmax = nn.Softmax(dim=1)


@register_adapter("input-conditioned-mlp-large-projector-ln-per-5-blocks")
class InputConditionedMLPLargeProjectorLNPer5Blocks(Adapter):
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=1024,
        llm_dim=2048,
        path_to_adapter_weights=None,
        num_blocks=33,
        num_mels=128,
    ):
        """Projection Layer for the encoder output to the LLM input dimension.

        Args:
            downsampling_rate (int): Downsampling rate of the encoder output as discussed in the paper
            speech_ (int): Dimension of the encoder output
            llm_dim (int): Dimension of the LLM's input dimension. NOTE: this is not the vocab size,
                 the embedding layer in the llm maps vocab_size -> llm_dim. so this is not a very large number.
        """
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.num_blocks = 5 # NOTE: this is a hack to create a module dict with keys as block_0, block_1, ...
        self.num_mels = num_mels
        self.block2layers = nn.ModuleDict({
            f"block_{i}": nn.Sequential(
                nn.Linear(self.speech_encoder_dim * self.k, 1024),
                nn.LayerNorm(1024),
                nn.SiLU(),
                nn.Linear(1024, self.llm_dim),
                nn.LayerNorm(self.llm_dim),
                nn.SiLU(),
            )
            for i in range(self.num_blocks)
        })

        self._add_auxilliary_input_conditioning_layers()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def _add_auxilliary_input_conditioning_layers(self):
        """this is a hack to add auxilliary input conditioning layers to the adapter

        this block will ingest the mel spec of shape [bs, mels, L_audio] and output a tensor of shape [bs, num_blocks]
        """
        self.aux_input = nn.Conv1d(
            self.num_mels, 64, kernel_size=3, stride=2, padding=1
        )
        self.aux_global_pooling = nn.AdaptiveAvgPool1d(1)
        self.aux_silu = nn.SiLU()
        self.aux_linear = nn.Linear(64, self.num_blocks)
        self.aux_softmax = nn.Softmax(dim=1)

    def forward(self, x, aux_input):
        # NOTE: we will only use the last 5 blocks of the speech encoder
        x = x[:, -self.num_blocks:, :, :] # [bs, num_blocks, L, D]

        # auxilliary input conditioning on aux_input [bs, num_mels, L_audio]
        aux_conv_out = self.aux_input(aux_input) # [bs, 64, L_audio]
        aux_pooled_out = self.aux_global_pooling(aux_conv_out) # [bs, 64, 1]
        aux_pooled_out = self.aux_silu(aux_pooled_out) # [bs, 64, 1]
        aux_pooled_out = aux_pooled_out.squeeze(2) # [bs, 64]
        aux_linear_out = self.aux_linear(aux_pooled_out) # [bs, num_blocks]
        aux_block_weights = self.aux_softmax(aux_linear_out) # [bs, num_blocks]
        
        list_of_per_block_outputs = []
        for block_idx in range(self.num_blocks):
            layers = self.block2layers[f"block_{block_idx}"]
            aux_weight_this_block = aux_block_weights[:, block_idx].unsqueeze(1).unsqueeze(1) # [bs, 1, 1]
            x_i = x[:, block_idx, :, :] # [bs, L, D]
            x_i = self.downsample_speech_features(x_i, self.k) # [bs, L', D]
            x_i = x_i.contiguous()
            x_i = layers(x_i) # [bs, L', D]
            x_i = x_i * aux_weight_this_block # [bs, L', D]
            list_of_per_block_outputs.append(x_i) # [bs, L', D]
        
        output_tensor = torch.stack(list_of_per_block_outputs, dim=1) # [bs, num_blocks, L', D]
        output_tensor = torch.sum(output_tensor, dim=1) # [bs, L', D]
        return output_tensor

    def project(self, x, aux_input):
        return self.forward(x, aux_input)


@register_adapter("titanet-projector")
class TitanetProjector(Adapter):
    """
    TitaNet projector with configurable input/output dimensions and length dimension.
    """
    def __init__(
        self,
        downsampling_rate=5,
        speech_encoder_dim=256,
        llm_dim=256,
        path_to_adapter_weights=None,
    ):
        super().__init__()
        from src.modules import TitanetMegaBlock

        # Set an intermediate dimension for hidden layers
        hidden_dim = 256

        # Block 1: speech_encoder_dim -> hidden_dim
        self.block1 = TitanetMegaBlock(
            input_size=speech_encoder_dim,
            output_size=hidden_dim,
            kernel_size=3,
            n_sub_blocks=1,
            se_reduction=16,
            dropout=0.1,
        )
        # Block 2: hidden_dim -> hidden_dim
        self.block2 = TitanetMegaBlock(
            input_size=hidden_dim,
            output_size=hidden_dim,
            kernel_size=7,
            n_sub_blocks=1,
            se_reduction=16,
            dropout=0.1,
        )
        # Block 3: hidden_dim -> llm_dim
        self.block3 = TitanetMegaBlock(
            input_size=hidden_dim,
            output_size=llm_dim,
            kernel_size=11,
            n_sub_blocks=1,
            se_reduction=16,
            dropout=0.1,
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        # x: [bs, L, speech_encoder_dim]
        x = x.transpose(1, 2)  # [bs, speech_encoder_dim, L]
        x = self.block1(x)      # [bs, hidden_dim, L]
        x = self.block2(x)      # [bs, hidden_dim, L]
        x = self.block3(x)      # [bs, llm_dim, L]
        x = x.transpose(1, 2)   # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)

# ─────────────────────────────────────────────────────────────────────────────
#  Shared helper: CTCBottleneck
# ─────────────────────────────────────────────────────────────────────────────

class CTCBottleneck(nn.Module):
    """
    Differentiable CTC bottleneck layer (LegoSLM-inspired).

    Forward pass:
        1. Project input to vocab logits          z  = W_ctc · x        [bs, L, V+1]
        2. Optionally suppress blank token        z[..., -1] -= log(blk_downscale)
        3. Softmax over vocab to get posteriors   o  = softmax(z / tau)  [bs, L, V+1]
        4. Reconstruct via embedding table        s  = o · E^T           [bs, L, output_dim]

    The embedding matrix E is the LLM's frozen embedding table (paper-faithful)
    or a learned projection matrix (standalone variant).

    Args:
        input_dim          (int):   Dimensionality of the input features.
        output_dim         (int):   Dimensionality of the output (typically llm_dim).
        llm_embedding_table(Tensor or None): Frozen LLM embedding matrix [V, llm_dim].
                                             If provided, vocab_size is ignored and the
                                             blank token embedding is randomly initialized.
                                             If None, learns a new embedding table.
        vocab_size         (int):   Number of vocabulary tokens (only used if
                                    llm_embedding_table is None). Default: 1024.
        blk_downscale      (float): Factor by which to suppress the blank token logit.
                                    1.0 = no suppression (standard LegoSLM).
                                    1e4 = strong suppression (LegoSLM* variant).
        tau                (float): Softmax temperature.  <1 → sharper (more AM influence).
                                    >1 → flatter (more LM influence).  Default: 1.0.
    """

    def __init__(self, input_dim: int, output_dim: int,
                 llm_embedding_table: torch.Tensor = None,
                 vocab_size: int = 1024,
                 blk_downscale: float = 1.0, tau: float = 1.0):
        super().__init__()
        self.blk_downscale = blk_downscale
        self.tau = tau

        if llm_embedding_table is not None:
            # Paper-faithful: use frozen LLM embeddings [V, llm_dim]
            self.vocab_size = llm_embedding_table.shape[0]
            self.output_dim = llm_embedding_table.shape[1]

            # CTC projects input_dim → V+1 (V tokens + blank)
            self.ctc_proj = nn.Linear(input_dim, self.vocab_size + 1)

            # Embedding table: [V+1, llm_dim] with frozen LLM embeddings + trainable blank
            embedding_matrix = torch.zeros(self.vocab_size + 1, self.output_dim)
            embedding_matrix[:self.vocab_size] = llm_embedding_table  # frozen LLM embeddings
            nn.init.normal_(embedding_matrix[-1], mean=0.0, std=0.02)  # blank token
            self.register_buffer('embedding_table', embedding_matrix)

            # If input_dim != output_dim, need a projection after reconstruction
            self.needs_projection = (output_dim != self.output_dim)
            if self.needs_projection:
                self.output_proj = nn.Linear(self.output_dim, output_dim, bias=False)
        else:
            # Standalone: learn new embedding codebook
            self.vocab_size = vocab_size
            self.output_dim = output_dim

            self.ctc_proj = nn.Linear(input_dim, vocab_size + 1)

            # Learnable embedding table [V+1, output_dim]
            self.embedding = nn.Linear(vocab_size + 1, output_dim, bias=False)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
            self.needs_projection = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., input_dim]
        Returns:
            reconstructed: [..., input_dim]  — same shape as input
        """
        z = self.ctc_proj(x)  # [..., V+1]

        # Cache logits for CTC loss computation
        self._cached_logits = z.detach()  # Detach to avoid double backprop

        # LegoSLM* blank suppression
        if self.blk_downscale != 1.0:
            z = z.clone()
            z[..., -1] = z[..., -1] - math.log(self.blk_downscale)

        o = torch.softmax(z / self.tau, dim=-1)  # [..., V+1]

        if hasattr(self, 'embedding_table'):
            # Paper-faithful: use frozen LLM embeddings
            s = o @ self.embedding_table  # [..., output_dim]
            if self.needs_projection:
                s = self.output_proj(s)  # [..., input_dim]
        else:
            # Standalone: use learned embeddings
            s = self.embedding(o)  # [..., output_dim]

        return s

    def get_ctc_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get raw CTC logits for CTC loss computation (used in validation/inference).

        Args:
            x: [..., input_dim]
        Returns:
            logits: [..., V+1]  — raw logits before softmax
        """
        return self.ctc_proj(x)

    def get_cached_logits(self) -> torch.Tensor:
        """
        Get logits from the most recent forward pass.
        Used during training to compute CTC loss.

        Returns:
            logits: [..., V+1]  — cached logits from last forward()
        """
        if hasattr(self, '_cached_logits'):
            return self._cached_logits
        else:
            raise RuntimeError("No cached logits. Call forward() first.")


# ─────────────────────────────────────────────────────────────────────────────
#  1a.  CTC-PRE  ×  linear-base-projector-ln
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-pre-linear-base-projector-ln")
class CTCPreLinearBaseProjectorLN(Adapter):
    """
    CTC bottleneck applied to the raw Whisper encoder output BEFORE the
    linear-base-projector-ln MLP.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  CTCBottleneck(1024 → V+1 → 1024)  ← stays in speech space
        ctc_out     [bs, L, 1024]
            ↓  downsample × k
        downsampled [bs, L//k, 1024*k]
            ↓  MLP  (768 → 256 → 768 → llm_dim) with LayerNorm + SiLU
        output      [bs, L//k, llm_dim]

    NOTE: For pre-variants, using a learned codebook (llm_embedding_table=None)
          is recommended since we're operating in speech encoder space, not LLM space.
          If you pass llm_embedding_table, it will project 2048→1024 which adds overhead.
    """

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table=None,  # NEW: pass LLM's embedding matrix
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate

        # ── CTC bottleneck (operates in speech-encoder space) ─────────────
        self.ctc = CTCBottleneck(
            input_dim=speech_encoder_dim,
            output_dim=speech_encoder_dim,  # Must stay in speech space for pre variant
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        # ── MLP projection (identical to LinearBaseProjectorLN) ───────────
        in_dim = speech_encoder_dim * downsampling_rate
        self.linear1 = nn.Linear(in_dim, 768)
        self.ln1 = nn.LayerNorm(768)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(768, 256)
        self.ln2 = nn.LayerNorm(256)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(256, 768)
        self.ln3 = nn.LayerNorm(768)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(768, llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ctc(x)  # CTC reconstruction (caches logits)
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.relu1(self.ln1(self.linear1(x)))
        x = self.relu2(self.ln2(self.linear2(x)))
        x = self.relu3(self.ln3(self.linear3(x)))
        x = self.linear4(x)
        return x

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()


# ─────────────────────────────────────────────────────────────────────────────
#  1b.  CTC-POST  ×  linear-base-projector-ln
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-post-linear-base-projector-ln")
class CTCPostLinearBaseProjectorLN(Adapter):
    """
    CTC bottleneck applied to the MLP output AFTER the linear-base-projector-ln,
    operating in llm_dim space.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  downsample × k  →  MLP  →  [bs, L//k, llm_dim]
            ↓  CTCBottleneck(llm_dim → V+1 → llm_dim)
        output      [bs, L//k, llm_dim]
    """

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table=None,
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate

        # ── MLP projection (identical to LinearBaseProjectorLN) ───────────
        in_dim = speech_encoder_dim * downsampling_rate
        self.linear1 = nn.Linear(in_dim, 768)
        self.ln1 = nn.LayerNorm(768)
        self.relu1 = nn.SiLU()
        self.linear2 = nn.Linear(768, 256)
        self.ln2 = nn.LayerNorm(256)
        self.relu2 = nn.SiLU()
        self.linear3 = nn.Linear(256, 768)
        self.ln3 = nn.LayerNorm(768)
        self.relu3 = nn.SiLU()
        self.linear4 = nn.Linear(768, llm_dim)

        # ── CTC bottleneck (operates in LLM space) ────────────────────────
        self.ctc = CTCBottleneck(
            input_dim=llm_dim,
            output_dim=llm_dim,
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.relu1(self.ln1(self.linear1(x)))
        x = self.relu2(self.ln2(self.linear2(x)))
        x = self.relu3(self.ln3(self.linear3(x)))
        x = self.linear4(x)
        x = self.ctc(x)  # CTC reconstruction
        return x

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()


# ─────────────────────────────────────────────────────────────────────────────
#  2a.  CTC-PRE  ×  multi-res-conv-large-projector
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-pre-multi-res-conv-large-projector")
class CTCPreMultiResConvLargeProjector(Adapter):
    """
    CTC bottleneck applied to the Whisper encoder output BEFORE the
    multi-resolution 1-D convolutional projection.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  CTCBottleneck(1024 → V+1 → 1024)
        ctc_out     [bs, L, 1024]
            ↓  transpose → 4 parallel Conv1d (k=3,5,7,9, stride=2) → BN + SiLU
            ↓  cat [bs, 512, L//2]  →  Conv1d(512, llm_dim, k=1) → BN + SiLU
            ↓  transpose
        output      [bs, L//2, llm_dim]
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table=None,
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate

        # ── CTC bottleneck ────────────────────────────────────────────────
        self.ctc = CTCBottleneck(
            input_dim=speech_encoder_dim,
            output_dim=speech_encoder_dim,  # Must stay in speech space for pre variant
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        # ── Multi-resolution conv (identical to MultiResConvLargeProjector) ─
        self.conv1 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()

        self.conv2 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2)
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()

        self.conv3 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3)
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()

        self.conv4 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4)
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        self.conv_final = nn.Conv1d(128 * 4, llm_dim, kernel_size=1, stride=1, padding=0)
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ctc(x)  # [bs, L, D]
        x = x.transpose(1, 2)  # [bs, D, L]

        o1 = self.relu1(self.batch_norm1(self.conv1(x)))
        o2 = self.relu2(self.batch_norm2(self.conv2(x)))
        o3 = self.relu3(self.batch_norm3(self.conv3(x)))
        o4 = self.relu4(self.batch_norm4(self.conv4(x)))

        x = torch.cat([o1, o2, o3, o4], dim=1)  # [bs, 512, L//2]
        x = self.relu_final(self.batch_norm_final(self.conv_final(x)))
        x = x.transpose(1, 2)  # [bs, L//2, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()


# ─────────────────────────────────────────────────────────────────────────────
#  2b.  CTC-POST  ×  multi-res-conv-large-projector
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-post-multi-res-conv-large-projector")
class CTCPostMultiResConvLargeProjector(Adapter):
    """
    CTC bottleneck applied to the conv output AFTER the multi-resolution
    1-D convolutional projection, operating in llm_dim space.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  4-branch Conv1d → [bs, L//2, llm_dim]
            ↓  CTCBottleneck(llm_dim → V+1 → llm_dim)
        output      [bs, L//2, llm_dim]
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table=None,
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate

        # ── Multi-resolution conv ─────────────────────────────────────────
        self.conv1 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()

        self.conv2 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2)
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()

        self.conv3 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3)
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()

        self.conv4 = nn.Conv1d(speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4)
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        self.conv_final = nn.Conv1d(128 * 4, llm_dim, kernel_size=1, stride=1, padding=0)
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        # ── CTC bottleneck (operates in LLM space) ────────────────────────
        self.ctc = CTCBottleneck(
            input_dim=llm_dim,
            output_dim=llm_dim,
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)  # [bs, D, L]

        o1 = self.relu1(self.batch_norm1(self.conv1(x)))
        o2 = self.relu2(self.batch_norm2(self.conv2(x)))
        o3 = self.relu3(self.batch_norm3(self.conv3(x)))
        o4 = self.relu4(self.batch_norm4(self.conv4(x)))

        x = torch.cat([o1, o2, o3, o4], dim=1)
        x = self.relu_final(self.batch_norm_final(self.conv_final(x)))
        x = x.transpose(1, 2)  # [bs, L//2, llm_dim]
        x = self.ctc(x)  # CTC reconstruction
        return x

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()


# ─────────────────────────────────────────────────────────────────────────────
#  3a.  CTC-PRE  ×  qformer-projector
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-pre-qformer-projector")
class CTCPreQFormerProjector(Adapter):
    """
    CTC bottleneck applied to the Whisper encoder output BEFORE the Q-Former
    cross-attention.  The CTC-reconstructed features act as "keys/values" for
    the learnable query tokens, encouraging them to attend to token-aligned
    representations rather than raw continuous features.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  CTCBottleneck(1024 → V+1 → 1024)
            ↓  downsample × k  →  [bs, L//k, 1024*k]   ← but CTC runs pre-downsample
        NOTE: CTC is applied before downsampling so every frame is individually
              token-aligned before compression.

        ctc_out     [bs, L, 1024]
            ↓  Q-Former (query_len=64 queries cross-attend to L//k frames)
        output      [bs, 64, llm_dim]
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table=None,
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.query_len = query_len

        # ── CTC bottleneck (speech-encoder space, pre-downsampling) ───────
        self.ctc = CTCBottleneck(
            input_dim=speech_encoder_dim,
            output_dim=speech_encoder_dim,  # Must stay in speech space for pre variant
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        # ── Q-Former (identical to QFormerProjector) ──────────────────────
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = speech_encoder_dim * downsampling_rate
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(torch.zeros(1, query_len, configuration.hidden_size))
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, llm_dim)
        self.norm = nn.LayerNorm(llm_dim, eps=1e-5)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        # 1. CTC reconstruction at full temporal resolution
        x = self.ctc(x)  # [bs, L, D]

        # 2. Downsample (mirrors QFormerProjector exactly)
        x = self.downsample_speech_features(x, self.k)  # [bs, L//k, D*k]

        if attention_mask is not None:
            num_discard = attention_mask.shape[1] % self.k
            if num_discard > 0:
                attention_mask = attention_mask[:, :-num_discard]
            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query = self.query.expand(x.shape[0], -1, -1)
        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )
        return self.norm(self.linear(query_output.last_hidden_state))

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()


# ─────────────────────────────────────────────────────────────────────────────
#  3b.  CTC-POST  ×  qformer-projector
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-post-qformer-projector")
class CTCPostQFormerProjector(Adapter):
    """
    CTC bottleneck applied AFTER the Q-Former, operating on the compressed
    query-token output in llm_dim space.

    The Q-Former already distils L//k frames into `query_len` fixed-size
    vectors; the CTC bottleneck then forces each query-token representation
    through a vocabulary-posterior reconstruction step, aligning it more
    tightly with the LLM's token embedding space.

    Pipeline:
        encoder_out [bs, L, 1024]
            ↓  downsample × k
            ↓  Q-Former cross-attention
            ↓  linear + LayerNorm  →  [bs, 64, llm_dim]
            ↓  CTCBottleneck(llm_dim → V+1 → llm_dim)
        output      [bs, 64, llm_dim]
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table=None,
            vocab_size: int = 68096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.query_len = query_len

        # ── Q-Former ──────────────────────────────────────────────────────
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = speech_encoder_dim * downsampling_rate
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(torch.zeros(1, query_len, configuration.hidden_size))
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, llm_dim)
        self.norm = nn.LayerNorm(llm_dim, eps=1e-5)

        # ── CTC bottleneck (LLM space, post Q-Former) ─────────────────────
        self.ctc = CTCBottleneck(
            input_dim=llm_dim,
            output_dim=llm_dim,
            llm_embedding_table=llm_embedding_table,
            vocab_size=vocab_size,
            blk_downscale=blk_downscale,
            tau=tau
        )

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x: torch.Tensor, attention_mask=None) -> torch.Tensor:
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            num_discard = attention_mask.shape[1] % self.k
            if num_discard > 0:
                attention_mask = attention_mask[:, :-num_discard]
            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query = self.query.expand(x.shape[0], -1, -1)
        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )
        out = self.norm(self.linear(query_output.last_hidden_state))  # [bs, 64, llm_dim]
        out = self.ctc(out)  # CTC reconstruction
        return out

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """Get CTC logits from the most recent forward pass."""
        return self.ctc.get_cached_logits()

# ═════════════════════════════════════════════════════════════════════════════
#  Vocab-Reduced CTC Base
# ═════════════════════════════════════════════════════════════════════════════

class ClusteredCTCBase(Adapter):
    """
    Reduce vocabulary from 68K to K using K-means clustering.

    Smart approach using semantic similarity:
        - Cluster 68K tokens into K clusters using K-means
        - Use cluster centroids as reduced embeddings [K, 2048]
        - Similar tokens (run/running/runs) map to same cluster

    This is MUCH better than random projection - groups semantically
    similar tokens together. 0 trainable parameters.
    """

    def __init__(
            self,
            speech_encoder_dim: int,
            llm_dim: int,
            llm_embedding_table: torch.Tensor,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
    ):
        super().__init__()

        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        if llm_embedding_table is None:
            raise ValueError("Clustered CTC requires llm_embedding_table")

        self.reduced_vocab_size = reduced_vocab_size
        self.blk_downscale = blk_downscale
        self.tau = tau

        full_vocab_size = llm_embedding_table.shape[0]  # 68K
        embed_dim = llm_embedding_table.shape[1]  # 2048

        print(f"Reducing vocab: {full_vocab_size} → {reduced_vocab_size}")

        # Use K-means clustering to group semantically similar tokens
        # This is SMART - similar words (run/running/runs) → same cluster
        print("Clustering vocabulary using K-means (this takes ~30 seconds, only done once)...")

        from sklearn.cluster import MiniBatchKMeans

        # Move embeddings to CPU for clustering (sklearn doesn't support CUDA)
        embeddings_np = llm_embedding_table.cpu().float().numpy()

        # K-means clustering
        kmeans = MiniBatchKMeans(
            n_clusters=reduced_vocab_size,
            batch_size=1000,
            max_iter=100,
            random_state=42,
            verbose=0,
        )

        print(f"  Fitting K-means on {full_vocab_size} tokens...")
        cluster_labels = kmeans.fit_predict(embeddings_np)
        cluster_centroids = torch.from_numpy(kmeans.cluster_centers_).float()

        print(f"  Clustering complete! Found {reduced_vocab_size} clusters")

        # Move centroids to same device/dtype as original embeddings
        device = llm_embedding_table.device
        dtype = llm_embedding_table.dtype
        reduced_embeddings = cluster_centroids.to(device=device, dtype=dtype)

        # Store token-to-cluster mapping (for CTC loss computation if needed)
        token_to_cluster = torch.from_numpy(cluster_labels).long()
        self.register_buffer('token_to_cluster', token_to_cluster)

        # Add blank token
        embedding_matrix = torch.zeros(reduced_vocab_size + 1, embed_dim)
        embedding_matrix[:reduced_vocab_size] = reduced_embeddings
        nn.init.normal_(embedding_matrix[-1], mean=0.0, std=0.02)

        self.register_buffer('reduced_embeddings', embedding_matrix)

        print(f"Reduced embeddings shape: {self.reduced_embeddings.shape}")
        print(f"Vocab reduction: K-means clustering (0 trainable params)")
        print(f"CTC will project to {reduced_vocab_size + 1} classes")

        # CTC projection and output projection (set by subclass)
        self.ctc_proj = None
        self.output_proj = None  # For PRE: project 2048 → speech_encoder_dim

    def apply_vocab_reduced_ctc(self, x):
        """
        Apply CTC in reduced vocabulary space.

        Args:
            x: [..., ctc_input_dim]
        Returns:
            [..., output_dim]  (speech_encoder_dim for PRE, llm_dim for POST)
        """
        z = self.ctc_proj(x)  # [..., K+1]
        self._cached_logits = z.detach()

        # Blank suppression
        if self.blk_downscale != 1.0:
            z = z.clone()
            z[..., -1] -= math.log(self.blk_downscale)

        # Softmax and reconstruction in 2048-D
        o = torch.softmax(z / self.tau, dim=-1)  # [..., K+1]
        s = o @ self.reduced_embeddings  # [..., 2048]

        # Project back if needed (PRE variant)
        if self.output_proj is not None:
            s = self.output_proj(s)

        return s

    def get_cached_ctc_logits(self):
        if hasattr(self, '_cached_logits'):
            return self._cached_logits
        raise RuntimeError("No cached logits")


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Linear Adapter (CTC before downsampling)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-pre-linear-base-projector-ln")
class ClusteredCTCLinearSLN(ClusteredCTCBase):

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        # MLP
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        # Downsample and MLP
        x = self.downsample_speech_features(x, self.k)  # [bs, 300, speech_encoder_dim*5]
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)  # [bs, 300, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  POST Linear Adapter
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-post-linear-base-projector-ln")
class LinearSLNClusteredCTC(ClusteredCTCBase):

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate

        # MLP
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        # CTC projects at llm_dim (already at target dimension)
        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)
        # No output_proj needed - already at llm_dim!

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = llm_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")
        print(f"Memory saved: {(full_params - num_params) / full_params * 100:.1f}%")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)  # [bs, 300, speech_encoder_dim*5]
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        x = self.apply_vocab_reduced_ctc(x)  # Output: [bs, 300, 2048]
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Conv Adapter (CTC before conv)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-pre-multi-res-conv-large-projector")
class ClusteredCTCConv(ClusteredCTCBase):

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        # Multi-res conv
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            128 * 4, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        conv4_out = self.conv4(x)  # [bs, 32, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 32, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  POST Conv Adapter
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-post-multi-res-conv-large-projector")
class ConvClusteredCTC(ClusteredCTCBase):

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )

        self.k = downsampling_rate

        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        # Multi-res conv
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            128 * 4, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        # CTC projection
        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        conv4_out = self.conv4(x)  # [bs, 32, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 32, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        x = self.apply_vocab_reduced_ctc(x)
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Q-Former Adapter (CTC before Q-Former)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-pre-qformer-projector")
class ClusteredCTCPreQFormer(ClusteredCTCBase):

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate
        self.query_len = query_len

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        # Q-Former
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        # Downsample
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))

        return query_proj

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  POST Q-Former Adapter
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("clustered-ctc-post-qformer-projector")
class QFormerClusteredCTC(ClusteredCTCBase):

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 4096,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate
        self.query_len = query_len

        # Q-Former
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        # CTC projection
        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))

        query_proj = self.apply_vocab_reduced_ctc(query_proj)
        return query_proj

    def project(self, x):
        return self.forward(x)


class SVDVocabReducedCTCBase(Adapter):
    """
    Reduce vocabulary from 68K to K using SVD (Singular Value Decomposition).

    Finds the K principal directions in vocab space that capture most variance:
        - SVD of embeddings.T: [2048, 68K] = U @ S @ Vh
        - Take top K rows of Vh as principal vocab directions
        - Project to get K representative embeddings

    This is deterministic (no randomness) and finds the optimal K-dimensional
    subspace. Similar to PCA but for vocab reduction. 0 trainable parameters.
    """

    def __init__(
            self,
            speech_encoder_dim: int,
            llm_dim: int,
            llm_embedding_table: torch.Tensor,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
    ):
        super().__init__()

        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        if llm_embedding_table is None:
            raise ValueError("SVD vocab reduction requires llm_embedding_table")

        self.reduced_vocab_size = reduced_vocab_size
        self.blk_downscale = blk_downscale
        self.tau = tau

        full_vocab_size = llm_embedding_table.shape[0]  # 68K
        embed_dim = llm_embedding_table.shape[1]  # 2048

        print(f"Reducing vocab: {full_vocab_size} → {reduced_vocab_size} using SVD")
        print("  Computing SVD (this takes ~10 seconds, only done once)...")

        # Move to CPU for SVD (more stable)
        embeddings_cpu = llm_embedding_table.cpu().float()

        U, S, Vh = torch.svd(embeddings_cpu)
        #U(68k, 2048) S(2048) Vh (2048, 2048)

        reduced_embeddings = U.T @ embeddings_cpu

        print(f"  SVD complete! Captured {S[:reduced_vocab_size].sum() / S.sum() * 100:.1f}% of variance")

        # Move to original device/dtype
        device = llm_embedding_table.device
        dtype = llm_embedding_table.dtype
        reduced_embeddings = reduced_embeddings.to(device=device, dtype=dtype)

        # ✓ NEW: Create token_to_cluster mapping
        print("  Creating token_to_cluster mapping via nearest neighbor...")
        token_to_cluster = torch.zeros(full_vocab_size, dtype=torch.long, device='cpu')

        # For each original token, find nearest reduced embedding
        reduced_cpu = reduced_embeddings[:reduced_vocab_size].cpu().float()

        # Batch process to avoid memory issues
        batch_size = 1000
        for i in range(0, full_vocab_size, batch_size):
            end_idx = min(i + batch_size, full_vocab_size)
            batch_embeddings = embeddings_cpu[i:end_idx]  # [batch, 2048]

            # Compute distances to all reduced embeddings
            # [batch, 1, 2048] - [1, K, 2048] = [batch, K, 2048]
            distances = torch.cdist(batch_embeddings, reduced_cpu)  # [batch, K]

            # Find nearest
            token_to_cluster[i:end_idx] = torch.argmin(distances, dim=1)

        token_to_cluster = token_to_cluster.to(device=device)
        self.register_buffer('token_to_cluster', token_to_cluster)
        print(f"  token_to_cluster mapping created: {token_to_cluster.shape}")

        # Add blank token
        embedding_matrix = torch.zeros(reduced_vocab_size + 1, embed_dim,
                                       device=device, dtype=dtype)
        embedding_matrix[:reduced_vocab_size] = reduced_embeddings
        nn.init.normal_(embedding_matrix[-1], mean=0.0, std=0.02)

        self.register_buffer('reduced_embeddings', embedding_matrix)

        print(f"Reduced embeddings shape: {self.reduced_embeddings.shape}")
        print(f"Vocab reduction: SVD (0 trainable params, deterministic)")
        print(f"CTC will project to {reduced_vocab_size + 1} classes")

        # CTC projection and output projection (set by subclass)
        self.ctc_proj = None
        self.output_proj = None  # For PRE: project 2048 → speech_encoder_dim

    def apply_vocab_reduced_ctc(self, x):
        """Apply CTC in reduced vocabulary space."""
        z = self.ctc_proj(x)  # [..., K+1]
        self._cached_logits = z.detach()

        # Blank suppression
        if self.blk_downscale != 1.0:
            z = z.clone()
            z[..., -1] -= math.log(self.blk_downscale)

        # Softmax and reconstruction in 2048-D
        o = torch.softmax(z / self.tau, dim=-1)  # [..., K+1]
        s = o @ self.reduced_embeddings.to(dtype=o.dtype)  # [..., 2048]

        # Project back if needed (PRE variant)
        if self.output_proj is not None:
            s = self.output_proj(s)

        return s

    def get_cached_ctc_logits(self):
        if hasattr(self, '_cached_logits'):
            return self._cached_logits
        raise RuntimeError("No cached logits")


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Linear Adapter (CTC before downsampling)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("svd-ctc-pre-linear-base-projector-ln")
class SVDVocabReducedCTCPreLinearSLN(SVDVocabReducedCTCBase):
    """PRE: CTC (at speech_encoder_dim) → Project back → Downsample → MLP → Output"""

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        # MLP
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        # Downsample and MLP
        x = self.downsample_speech_features(x, self.k)  # [bs, 300, speech_encoder_dim*5]
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)  # [bs, 300, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  POST Linear Adapter (Recommended)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("svd-ctc-post-linear-base-projector-ln")
class SVDVocabReducedCTCPostLinearSLN(SVDVocabReducedCTCBase):
    """POST: Downsample → MLP → SVD-Reduced CTC → Output"""

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate

        # MLP
        self.linear1 = nn.Linear(self.speech_encoder_dim * self.k, 2048)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(1024, 2048)
        self.relu3 = nn.ReLU()
        self.linear4 = nn.Linear(2048, llm_dim)

        # CTC projects at llm_dim
        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = llm_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = x.contiguous()
        x = self.linear1(x)
        x = self.relu1(x)
        x = self.linear2(x)
        x = self.relu2(x)
        x = self.linear3(x)
        x = self.relu3(x)
        x = self.linear4(x)
        x = self.apply_vocab_reduced_ctc(x)
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Conv Adapter (CTC before conv)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("svd-ctc-pre-multi-res-conv-large-projector")
class SVDVocabReducedCTCPreConv(SVDVocabReducedCTCBase):
    """PRE: CTC (at speech_encoder_dim) → Project back → Conv → Output"""

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        self.k = downsampling_rate

        # Multi-res conv
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            128 * 4, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        # Conv
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        conv4_out = self.conv4(x)  # [bs, 32, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 32, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        return x

    def project(self, x):
        return self.forward(x)


@register_adapter("svd-ctc-post-multi-res-conv-large-projector")
class SVDVocabReducedCTCPostConv(SVDVocabReducedCTCBase):
    """POST: Conv → SVD-Reduced CTC → Output"""

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )

        self.k = downsampling_rate

        # Multi-res conv
        self.conv1 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=3, stride=2, padding=1
        )
        self.batch_norm1 = nn.BatchNorm1d(128)
        self.relu1 = nn.SiLU()
        self.conv2 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=5, stride=2, padding=2
        )
        self.batch_norm2 = nn.BatchNorm1d(128)
        self.relu2 = nn.SiLU()
        self.conv3 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=7, stride=2, padding=3
        )
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.relu3 = nn.SiLU()
        self.conv4 = nn.Conv1d(
            speech_encoder_dim, 128, kernel_size=9, stride=2, padding=4
        )
        self.batch_norm4 = nn.BatchNorm1d(128)
        self.relu4 = nn.SiLU()

        # final conv to project to llm_dim
        self.conv_final = nn.Conv1d(
            128 * 4, llm_dim, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm_final = nn.BatchNorm1d(llm_dim)
        self.relu_final = nn.SiLU()

        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = x.transpose(1, 2)  # [bs, speech_enc_dim * k, L]
        conv1_out = self.conv1(x)  # [bs, 32, L]
        conv1_out = self.batch_norm1(conv1_out)  # [bs, 32, L]
        conv1_out = self.relu1(conv1_out)  # [bs, 32, L]

        conv2_out = self.conv2(x)  # [bs, 32, L]
        conv2_out = self.batch_norm2(conv2_out)  # [bs, 32, L]
        conv2_out = self.relu2(conv2_out)  # [bs, 32, L]

        conv3_out = self.conv3(x)  # [bs, 32, L]
        conv3_out = self.batch_norm3(conv3_out)  # [bs, 32, L]
        conv3_out = self.relu3(conv3_out)  # [bs, 32, L]

        conv4_out = self.conv4(x)  # [bs, 32, L]
        conv4_out = self.batch_norm4(conv4_out)  # [bs, 32, L]
        conv4_out = self.relu4(conv4_out)  # [bs, 32, L]

        all_conv_out = torch.cat(
            [conv1_out, conv2_out, conv3_out, conv4_out], dim=1
        )  # [bs, 192, L]
        x = self.conv_final(all_conv_out)  # [bs, llm_dim, L]
        x = self.batch_norm_final(x)  # [bs, llm_dim, L]
        x = self.relu_final(x)  # [bs, llm_dim, L]

        x = x.transpose(1, 2)  # [bs, L, llm_dim]
        x = self.apply_vocab_reduced_ctc(x)
        return x

    def project(self, x):
        return self.forward(x)


# ═════════════════════════════════════════════════════════════════════════════
#  PRE Q-Former Adapter (CTC before Q-Former)
# ═════════════════════════════════════════════════════════════════════════════

@register_adapter("svd-ctc-pre-qformer-projector")
class SVDVocabReducedCTCPreQFormer(SVDVocabReducedCTCBase):
    """PRE: CTC (at speech_encoder_dim) → Project back → Downsample → Q-Former → Output"""

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate
        self.query_len = query_len

        # CTC projects at speech_encoder_dim
        self.ctc_proj = nn.Linear(speech_encoder_dim, reduced_vocab_size + 1)

        # Project CTC output (2048) back to speech_encoder_dim
        self.output_proj = nn.Linear(2048, speech_encoder_dim, bias=False)

        # Q-Former
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        num_params = self.ctc_proj.weight.numel() / 1e6
        full_params = speech_encoder_dim * 68097 / 1e6
        print(f"CTC projection: {num_params:.1f}M params (vs {full_params:.1f}M for full vocab)")

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        # CTC first (at 1500 frames, speech_encoder_dim)
        x = self.apply_vocab_reduced_ctc(x)  # [bs, 1500, speech_encoder_dim]

        # Downsample
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))
        return query_proj

    def project(self, x):
        return self.forward(x)


@register_adapter("svd-ctc-post-qformer-projector")
class SVDVocabReducedCTCPostQFormer(SVDVocabReducedCTCBase):
    """POST: Downsample → Q-Former → SVD-Reduced CTC → Output"""

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            qformer_layers: int = 6,
            query_len: int = 64,
            llm_embedding_table: torch.Tensor = None,
            reduced_vocab_size: int = 2048,
            blk_downscale: float = 1.0,
            tau: float = 1.0,
            path_to_adapter_weights=None,
    ):
        super().__init__(
            speech_encoder_dim, llm_dim, llm_embedding_table,
            reduced_vocab_size, blk_downscale, tau
        )
        self.k = downsampling_rate
        self.query_len = query_len

        # Q-Former
        configuration = Blip2QFormerConfig()
        configuration.encoder_hidden_size = self.speech_encoder_dim * self.k
        configuration.num_hidden_layers = qformer_layers

        self.query = nn.Parameter(
            torch.zeros(1, self.query_len, configuration.hidden_size)
        )
        self.query.data.normal_(mean=0.0, std=1.0)
        self.qformer = Blip2QFormerModel(configuration)

        self.linear = nn.Linear(configuration.hidden_size, self.llm_dim)
        self.norm = nn.LayerNorm(self.llm_dim, eps=1e-5)

        self.ctc_proj = nn.Linear(llm_dim, reduced_vocab_size + 1)

        if path_to_adapter_weights:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x, attention_mask=None):
        # Downsample
        x = self.downsample_speech_features(x, self.k)

        if attention_mask is not None:
            # downsample attention mask
            num_frames_to_discard = attention_mask.shape[1] % self.k
            if num_frames_to_discard > 0:
                attention_mask = attention_mask[:, :-num_frames_to_discard]

            attention_mask = attention_mask.view(
                attention_mask.shape[0], attention_mask.shape[1] // self.k, self.k
            )
            attention_mask = torch.any(attention_mask, dim=2)

        query = self.query.expand(x.shape[0], -1, -1)

        if attention_mask is None:
            attention_mask = torch.ones(x.shape[0], x.shape[1], device=x.device).long()

        query_output = self.qformer(
            query_embeds=query,
            encoder_hidden_states=x,
            encoder_attention_mask=attention_mask,
            return_dict=True,
        )

        query_proj = self.norm(self.linear(query_output.last_hidden_state))
        query_proj = self.apply_vocab_reduced_ctc(query_proj)
        return query_proj

    def project(self, x):
        return self.forward(x)

@register_adapter("speechmapper-projector")
class SpeechMapperProjector(Adapter):
    """
    SpeechMapper: Speech-to-text Embedding Projector for LLMs
    Mohapatra et al., Jan 2026 (arXiv:2601.20417)

    Two sequential blocks, each: Conv1d(kernel=6, stride=2) -> 6x Transformer -> Linear
    Total sequence compression: 4x via the two strided convolutions.

    Args:
        speech_encoder_dim (int): Dimension of the speech encoder output
        llm_dim (int): Dimension of the LLM input embeddings
        hidden_dim_1 (int): Transformer d_model for block 1 (paper: 1024)
        hidden_dim_2 (int): Transformer d_model for block 2, and block 1 output (paper: 2048)
        num_transformer_layers (int): Layers per block (paper: 6)
        dropout (float): Dropout rate
    """

    class _Block(nn.Module):
        def __init__(self, in_channels, transformer_dim, out_dim,
                     num_layers, num_heads, dropout):
            super().__init__()
            self.cnn = nn.Conv1d(in_channels, transformer_dim,
                                 kernel_size=6, stride=2, padding=2)
            self.cnn_norm = nn.LayerNorm(transformer_dim)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=transformer_dim,
                    nhead=num_heads,
                    dim_feedforward=transformer_dim * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=num_layers,
            )
            self.fc = nn.Linear(transformer_dim, out_dim)
            self.fc_norm = nn.LayerNorm(out_dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
            x = self.drop(self.cnn_norm(x))
            x = self.transformer(x)
            return self.fc_norm(self.fc(x))

    def __init__(
            self,
            speech_encoder_dim=1024,
            llm_dim=2048,
            downsampling_rate=5,
            hidden_dim_1=1024,
            hidden_dim_2=2048,
            num_transformer_layers=6,
            dropout=0.1,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        # num_heads chosen so that transformer_dim is divisible
        self.block1 = self._Block(speech_encoder_dim * self.k, hidden_dim_1, hidden_dim_2,
                                  num_transformer_layers, num_heads=8, dropout=dropout)
        self.block2 = self._Block(hidden_dim_2, hidden_dim_2, llm_dim,
                                  num_transformer_layers, num_heads=16, dropout=dropout)
        self.final_fc = nn.Linear(llm_dim, llm_dim)
        self.final_norm = nn.LayerNorm(llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = self.block1(x)
        x = self.block2(x)
        return self.final_norm(self.final_fc(x))

    def project(self, x):
        return self.forward(x)


@register_adapter("speechmapper-small-projector")
class SpeechMapperSmallProjector(Adapter):
    """
    Lighter SpeechMapper (~55 M params) for faster iteration.
    Same architecture, smaller hidden dims: 512 / 1024.
    """

    class _Block(nn.Module):
        def __init__(self, in_channels, transformer_dim, out_dim,
                     num_layers, num_heads, dropout):
            super().__init__()
            self.cnn = nn.Conv1d(in_channels, transformer_dim,
                                 kernel_size=6, stride=2, padding=2)
            self.cnn_norm = nn.LayerNorm(transformer_dim)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=transformer_dim,
                    nhead=num_heads,
                    dim_feedforward=transformer_dim * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=num_layers,
            )
            self.fc = nn.Linear(transformer_dim, out_dim)
            self.fc_norm = nn.LayerNorm(out_dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, x):
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
            x = self.drop(self.cnn_norm(x))
            x = self.transformer(x)
            return self.fc_norm(self.fc(x))

    def __init__(
            self,
            speech_encoder_dim=1024,
            llm_dim=2048,
            downsampling_rate=5,
            dropout=0.1,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim

        self.block1 = self._Block(speech_encoder_dim * self.k, 512, 1024,
                                  num_layers=6, num_heads=8, dropout=dropout)
        self.block2 = self._Block(1024, 1024, llm_dim,
                                  num_layers=6, num_heads=8, dropout=dropout)
        self.final_fc = nn.Linear(llm_dim, llm_dim)
        self.final_norm = nn.LayerNorm(llm_dim)

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        x = self.downsample_speech_features(x, self.k)
        x = self.block1(x)
        x = self.block2(x)
        return self.final_norm(self.final_fc(x))

    def project(self, x):
        return self.forward(x)

'''
@register_adapter("ctc-guided-modality-adapter")
class CTCGuidedPaperAdapter(Adapter):
    def __init__(
        self,
        speech_encoder_dim=1024,
        llm_dim=2048,
        downsampling_rate=1,
        llm_embedding_table=None,
        tau=0.05,
        path_to_adapter_weights=None,
    ):
        super().__init__()

        self.k = downsampling_rate

        assert llm_embedding_table is not None, "LLM embedding table required"

        self.llm_dim = llm_dim
        self.tau = tau

        # Freeze embedding table (already detached in model.py)
        self.register_buffer("W_emb", llm_embedding_table)  # [V, D]
        self.vocab_size = llm_embedding_table.shape[0]

        # --- CTC head ---
        self.ctc_head = nn.Linear(speech_encoder_dim * self.k, self.vocab_size + 1)

        # --- Residual + gate ---
        self.res_proj = nn.Linear(speech_encoder_dim * self.k, llm_dim + 1)

        # cache for CTC loss
        self._cached_ctc_logits = None

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    def forward(self, x):
        """
        x: [B, T, speech_encoder_dim]
        returns: [B, T, llm_dim]
        """

        x = self.downsample_speech_features(x, self.k)

        # --- CTC logits ---
        z = self.ctc_head(x)  # [B, T, V+1]

        # cache for CTC loss
        self._cached_ctc_logits = z

        z_blank = z[..., -1]      # [B, T]
        z_nb = z[..., :-1]        # [B, T, V]

        # --- probabilities ---
        p_b = torch.sigmoid(z_blank)             # [B, T]
        p_nb = torch.softmax(z_nb, dim=-1)       # [B, T, V]

        # scale non-blank mass
        p_nb = (1 - p_b).unsqueeze(-1) * p_nb

        # --- threshold ---
        if self.tau > 0:
            p_nb = torch.where(p_nb > self.tau, p_nb, 0.0)

        # --- weighted embedding projection ---
        # [B, T, V] @ [V, D] → [B, T, D]
        #u = torch.matmul(p_nb, self.W_emb)
        top_k = 64  # or 16 / 64 depending on GPU

        values, indices = torch.topk(p_nb, top_k, dim=-1)  # [B, T, K]

        # gather embeddings
        selected_emb = self.W_emb[indices]  # [B, T, K, D]

        # weighted sum
        u = (values.unsqueeze(-1) * selected_emb).sum(dim=-2)  # [B, T, D]

        # --- residual branch ---
        res_gate = self.res_proj(x)              # [B, T, D+1]
        res = res_gate[..., :-1]
        gate = res_gate[..., -1:]

        g = torch.sigmoid(gate)

        a = u + g * res

        a = a[:, ::8, :]

        return a

    def project(self, x):
        return self.forward(x)

    def get_cached_ctc_logits(self):
        return self._cached_ctc_logits
'''


# ─────────────────────────────────────────────────────────────────────────────
#  CTC-guided Modality Adapter
#  "Speech LLMs are Contextual Reasoning Transcribers", Deng et al. 2026
#  https://arxiv.org/abs/2604.00610  — Section 3.4
# ─────────────────────────────────────────────────────────────────────────────

@register_adapter("ctc-guided-modality-adapter")
class CTCGuidedModalityAdapter(Adapter):
    """
    CTC-guided Modality Adapter (paper §3.4).

    Design:
      1. Two-layer FF with GELU projects encoder frames → CTC logits [V+1].
         blank is the final logit (index V); non-blank = indices 0..V-1.

      2. Blank / non-blank split (Eqs. 4–6):
           p_b   = Sigmoid(z_blank)               scalar gate per frame
           p_nb  = Softmax(z_non_blank)            distribution over V tokens
           p̃_nb  = (1 – p_b) · p_nb               properly normalized for CTC

      3. Low-confidence suppression: entries of p_nb below threshold τ → 0.

      4. Modality alignment (Eq. 7):
           u_t = p_nb_t  @  W_emb                 [B, L, D_llm]
         W_emb is the LLM's frozen token embedding matrix.

      5. Gated residual (Eq. 8):
           [res | g_logit] = Linear(e_t, D_llm + 1)
           a_t = u_t + sigmoid(g_logit) · res

    Temporal length is preserved (downsampling_rate=1 default, matching paper).

    Integration with model.py:
      • Name contains 'ctc' → model.py passes llm_embedding_table automatically.
      • get_cached_ctc_logits() exposes raw logits; model.py's CTC-loss block
        picks them up and computes nn.CTCLoss (weighted by 0.3 in train.py).

    Args:
        speech_encoder_dim (int): Whisper encoder output dim (1024 for large-v3).
        llm_dim (int): LLM embedding dim (2048 for Sarvam-1).
        llm_embedding_table (Tensor): Frozen LLM embed matrix [vocab_size, llm_dim],
            passed automatically by model.py when 'ctc' in adapter_name.
        downsampling_rate (int): Keep at 1 — paper does not compress the sequence.
        intermediate_size (int): Hidden dim of the two-layer CTC projection FF.
            Paper uses same arch as Phi4MM adapter: two FF + GELU. Default 2048.
        ctc_threshold (float): τ — zero out p_nb entries below this value (paper: 0.05).
        path_to_adapter_weights (str): Optional checkpoint path.
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            llm_embedding_table: torch.Tensor = None,
            downsampling_rate: int = 4,
            intermediate_size: int = 2048,
            ctc_threshold: float = 0.05,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.k = downsampling_rate
        self.ctc_threshold = ctc_threshold

        if llm_embedding_table is not None:
            vocab_size = llm_embedding_table.shape[0]  # e.g. 68000 for Sarvam-1
        else:
            # Fallback: will be replaced by a real matrix before any forward pass
            # if the user later calls set_llm_embedding_table().
            vocab_size = 32000

        self.vocab_size = vocab_size  # non-blank tokens
        self.blank_idx = vocab_size  # blank = last logit

        # Input dim to CTC projection accounts for optional downsampling
        enc_dim = speech_encoder_dim * downsampling_rate

        # ── CTC projection: 2-layer FF + GELU (paper §4.2) ─────────────────
        self.ctc_proj = nn.Sequential(
            nn.Linear(enc_dim, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, vocab_size + 1),  # V non-blank + 1 blank
        )

        # ── Gated residual: encoder frame → [llm_dim residual | 1 gate logit]
        self.residual_proj = nn.Linear(enc_dim, llm_dim + 1)

        # ── LLM embedding matrix (frozen buffer) ────────────────────────────
        if llm_embedding_table is not None:
            # Store only the non-blank rows [V, D]; detach to stop gradients
            W = llm_embedding_table.detach().float()[:vocab_size]
            self.register_buffer("W_emb", W)
            print(
                f"[CTCGuidedModalityAdapter] W_emb registered: {W.shape}  "
                f"(vocab={vocab_size}, llm_dim={llm_dim})"
            )
        else:
            self.register_buffer("W_emb", None)
            print("[CTCGuidedModalityAdapter] Warning: no llm_embedding_table supplied.")

        # ── CTC logit cache (populated during forward, read by model.py) ────
        self._ctc_logits_cache: torch.Tensor = None

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

    # ── Public hook expected by model.py ─────────────────────────────────────

    def get_cached_ctc_logits(self) -> torch.Tensor:
        """
        Return raw CTC logits [B, L, V+1] from the most recent forward().
        model.py's training loop calls this to compute nn.CTCLoss.
        Logit layout: indices 0..V-1 = non-blank, index V = blank.
        """
        if self._ctc_logits_cache is None:
            raise RuntimeError(
                "CTCGuidedModalityAdapter: no cached logits — call forward() first."
            )
        return self._ctc_logits_cache

    # ── Core forward ─────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, speech_encoder_dim]
        Returns:
            a: [B, L (or L//k), llm_dim]  — modality-aligned speech prompt
        """
        # Optional downsampling (default k=1, so this is a no-op)
        x = self.downsample_speech_features(x, self.k)  # [B, L//k, D*k]

        # ── 1. CTC logits (cache for loss) ──────────────────────────────────
        ctc_logits = self.ctc_proj(x)  # [B, L, V+1]
        self._ctc_logits_cache = ctc_logits  # saved for model.py

        # ── 2. Blank / non-blank split ───────────────────────────────────────
        #   blank logit is the last channel (index V)
        z_blank = ctc_logits[..., self.blank_idx]  # [B, L]
        z_nb = ctc_logits[..., :self.vocab_size]  # [B, L, V]

        p_b = torch.sigmoid(z_blank).unsqueeze(-1)  # [B, L, 1]   Eq. 4
        p_nb = torch.softmax(z_nb, dim=-1)  # [B, L, V]   Eq. 5
        p_nb = (1.0 - p_b) * p_nb  # [B, L, V]   Eq. 6  (normalised)

        # ── 3. Threshold τ (suppress low-confidence activations) ────────────
        p_nb = p_nb * (p_nb >= self.ctc_threshold)

        # ── 4. Modality alignment: u_t = p_nb_t @ W_emb  (Eq. 7) ───────────
        if self.W_emb is not None:
            W = self.W_emb.to(dtype=p_nb.dtype)  # [V, D]
            u = torch.matmul(p_nb, W)  # [B, L, D]
        else:
            # Degenerate fallback (W_emb not supplied); produces zeros
            u = torch.zeros(
                x.shape[0], x.shape[1], self.llm_dim,
                device=x.device, dtype=x.dtype,
            )

        # ── 5. Gated residual (Eq. 8) ────────────────────────────────────────
        rg = self.residual_proj(x)  # [B, L, D+1]
        residual = rg[..., :self.llm_dim]  # [B, L, D]
        gate = torch.sigmoid(rg[..., self.llm_dim:])  # [B, L, 1]
        a = u + gate * residual  # [B, L, D]

        return a

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


@register_adapter("moe-linear-large-projector-ln")
class MoELinearLargeProjectorLN(Adapter):
    """
    Mixture-of-Experts adapter with 2 experts (default), each identical in
    architecture to linear-large-projector-ln.

    Motivation for code-switched Hindi:
        Hindi acoustic frames and English acoustic frames occupy different
        parts of the Whisper feature space. Two experts can specialize
        naturally — one for each language — without being told the language
        label. The router learns language identity implicitly.

    Design:
        - Downsampling (k=5 default) → [bs, L//k, in_dim]
        - Lightweight router: Linear(in_dim, num_experts, bias=False)
        - Hard top-1 routing per frame
        - Straight-through estimator: multiply selected expert output by its
          router probability so gradients flow back to the router
        - Load balancing auxiliary loss (Switch Transformer, Fedus et al. 2021)
          cached after each forward(); retrieve via get_load_balancing_loss()

    Args:
        downsampling_rate  (int):   Downsampling factor k. Default 5.
        speech_encoder_dim (int):   Whisper encoder output dim. Default 1024.
        llm_dim            (int):   Sarvam-1 embedding dim. Default 2048.
        num_experts        (int):   Number of MLP experts. Default 2.
        path_to_adapter_weights (str | None): Path to saved checkpoint.
    """

    def __init__(
            self,
            downsampling_rate: int = 5,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            num_experts: int = 2,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.num_experts = num_experts

        in_dim = speech_encoder_dim * downsampling_rate

        # ── Router ────────────────────────────────────────────────────────
        # Lightweight: no bias, no activation — just a learned linear probe
        # on the downsampled acoustic features.
        self.router = nn.Linear(in_dim, num_experts, bias=False)

        # ── Experts ───────────────────────────────────────────────────────
        # Each expert is a full copy of linear-large-projector-ln:
        #   in_dim → 2048 → SiLU → 1024 → LN → SiLU → 2048 → LN → SiLU → llm_dim
        # We do NOT share weights between experts — the whole point is
        # specialization.
        self.experts = nn.ModuleList([
            self._build_expert(in_dim, llm_dim)
            for _ in range(num_experts)
        ])

        # Cache populated in forward(), consumed by get_load_balancing_loss()
        self._router_probs: torch.Tensor = None
        self._top1_indices: torch.Tensor = None

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

        # Print parameter breakdown for transparency
        router_params = sum(p.numel() for p in self.router.parameters())
        expert_params = sum(p.numel() for p in self.experts.parameters())
        print(
            f"[MoELinearLargeProjectorLN] "
            f"num_experts={num_experts} | "
            f"router={router_params / 1e6:.3f}M | "
            f"experts={expert_params / 1e6:.3f}M | "
            f"total={(router_params + expert_params) / 1e6:.3f}M"
        )

    # ── Expert factory ────────────────────────────────────────────────────────

    @staticmethod
    def _build_expert(in_dim: int, llm_dim: int) -> nn.Sequential:
        """Build one MLP expert (identical to linear-large-projector-ln)."""
        return nn.Sequential(
            nn.Linear(in_dim, 2048),
            nn.SiLU(),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Linear(1024, 2048),
            nn.LayerNorm(2048),
            nn.SiLU(),
            nn.Linear(2048, llm_dim),
        )

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [bs, L, speech_encoder_dim]  — Whisper encoder output

        Returns:
            output: [bs, L//k, llm_dim]
        """
        # 1. Downsample (same as all other adapters)
        x = self.downsample_speech_features(x, self.k)  # [bs, T, in_dim]
        x = x.contiguous()
        bs, T, in_dim = x.shape

        # 2. Route: one decision per frame
        router_logits = self.router(x)  # [bs, T, E]
        router_probs = F.softmax(router_logits, dim=-1)  # [bs, T, E]

        # 3. Hard top-1 selection
        top1_indices = router_probs.argmax(dim=-1)  # [bs, T]

        # 4. Cache for load balancing loss (detached — we don't want the lb
        #    loss to double-count gradients through the main forward path)
        self._router_probs = router_probs  # kept attached for lb loss
        self._top1_indices = top1_indices.detach()

        # 5. Straight-through estimator
        #    Forward pass:  one-hot  (hard, zero-gradient)
        #    Backward pass: soft probs (smooth, passes gradient to router)
        #
        #    routing_weights[b, t, e] = router_probs[b,t,e] for the chosen e,
        #                               0 for the rest  (in practice)
        #    The STE trick: replace hard one-hot in forward but use soft
        #    probs in backward via  probs + (onehot - probs).detach()
        top1_onehot = F.one_hot(top1_indices, num_classes=self.num_experts).float()
        routing_weights = router_probs + (top1_onehot - router_probs).detach()
        # Shape: [bs, T, E]  — effectively one-hot in forward, soft in backward

        # 6. Run all experts (only 2, so this is cheap)
        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts], dim=2
        )  # [bs, T, E, llm_dim]

        # 7. Weighted combination
        #    routing_weights[:, :, :, None] → [bs, T, E, 1]
        #    Due to STE, only the selected expert contributes in the forward
        #    pass, but the router's gradient is non-zero for all experts.
        output = (expert_outputs * routing_weights.unsqueeze(-1)).sum(dim=2)
        # [bs, T, llm_dim]

        return output

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    # ── Load Balancing Loss ───────────────────────────────────────────────────

    def get_load_balancing_loss(self) -> torch.Tensor:
        """
        Switch Transformer auxiliary load balancing loss.

        Prevents router collapse (all frames going to one expert) by
        encouraging a uniform distribution of tokens across experts.

        L_lb = num_experts * sum_e( f_e * P_e )

        where:
            f_e = fraction of frames dispatched to expert e  (hard, detached)
            P_e = mean router probability for expert e       (soft, differentiable)

        The product f_e * P_e is minimised when both are 1/E uniformly.
        Multiplying by num_experts keeps the loss scale ~O(1) regardless of E.

        Returns:
            Scalar tensor. Add to combined_loss with weight 0.01.

        Raises:
            RuntimeError: if called before forward().
        """
        if self._router_probs is None or self._top1_indices is None:
            raise RuntimeError(
                "No cached routing state. Call forward() before get_load_balancing_loss()."
            )

        # f_e: fraction of frames dispatched to each expert [E]
        # Computed from hard top-1 indices — detached so no double-gradient
        dispatch_fraction = torch.zeros(
            self.num_experts, device=self._router_probs.device
        )
        for e in range(self.num_experts):
            dispatch_fraction[e] = (self._top1_indices == e).float().mean()

        # P_e: mean router probability for each expert [E]
        # This IS differentiable — gradient flows to router via this term
        mean_router_prob = self._router_probs.mean(dim=[0, 1])  # [E]

        lb_loss = self.num_experts * (dispatch_fraction * mean_router_prob).sum()
        return lb_loss


@register_adapter("mor-expert-routing-recursion-wise-kv-caching")
class MoRExpertRoutedRecWiseCached(Adapter):
    """
    Mixture-of-Recursions adapter.
    Paper: arXiv 2507.10524 (Bae et al., NeurIPS 2025)

    Routing:  Expert-choice — at each recursion step the router selects the
              top-k CURRENTLY ACTIVE tokens to continue. Tokens not selected
              drop out permanently. The active set narrows progressively
              with depth (Figure 2a of paper).

    KV cache: Recursion-wise — at each step the shared block receives ONLY
              the currently active tokens. Self-attention is therefore
              restricted to active tokens' K/V pairs (Figure 2c top of paper).
              This is not a special caching implementation — it falls out
              naturally from only passing active tokens to the block. Dropped
              tokens simply do not appear in the attention context.

    Pipeline (max_recursions=3 example, capacity_factor=0.5, T=300):

        [bs, L, speech_enc_dim]
            ↓  downsample(k)
        [bs, 300, in_dim]
            ↓  input_proj + LayerNorm
        [bs, 300, hidden_dim]

        Step 0  (no router):  300 tokens → SharedBlock → 300 updated
        Step 1  (router_0):   top-150 selected → SharedBlock → 150 updated
                              (150 tokens dropped, kept at step-0 repr)
        Step 2  (router_1):   top-75 selected → SharedBlock → 75 updated
                              (75 more dropped, kept at step-1 repr)

        x_full: all 300 positions, each frozen at their exit-step repr
            ↓  output_proj + LayerNorm
        [bs, 300, llm_dim]

    Key gradient details:
        - Router selection (topk) is non-differentiable.
        - Router is trained ONLY via get_load_balancing_loss().
        - Main task loss gradients flow through x_selected_new (active tokens)
          and x_full (frozen positions via the mask blend).
        - x_full update uses a mask blend (not in-place scatter) to preserve
          autograd compatibility.

    Args:
        speech_encoder_dim (int):   Whisper output dim. Default 1024.
        llm_dim            (int):   Sarvam-1 embedding dim. Default 2048.
        downsampling_rate  (int):   Downsampling factor k. Default 5.
        hidden_dim         (int):   Shared transformer d_model. Default 512.
        num_heads          (int):   Attention heads in shared block. Default 8.
        ffn_dim            (int):   FFN inner dim in shared block. Default 2048.
        max_recursions     (int):   Total times shared block is applied.
                                    Number of routers = max_recursions - 1.
                                    Default 3.
        capacity_factor    (float): Fraction of CURRENT active tokens kept at
                                    each step. Applied progressively:
                                    step1: int(cf * T), step2: int(cf * step1_k)
                                    Default 0.5.
        dropout            (float): Dropout inside shared block. Default 0.1.
        path_to_adapter_weights (str | None): Checkpoint path.
    """

    def __init__(
            self,
            speech_encoder_dim: int = 1024,
            llm_dim: int = 2048,
            downsampling_rate: int = 5,
            hidden_dim: int = 512,
            num_heads: int = 8,
            ffn_dim: int = 2048,
            max_recursions: int = 3,
            capacity_factor: float = 0.5,
            dropout: float = 0.1,
            path_to_adapter_weights=None,
    ):
        super().__init__()
        self.k = downsampling_rate
        self.speech_encoder_dim = speech_encoder_dim
        self.llm_dim = llm_dim
        self.hidden_dim = hidden_dim
        self.max_recursions = max_recursions
        self.capacity_factor = capacity_factor

        in_dim = speech_encoder_dim * downsampling_rate

        # ── Input projection ──────────────────────────────────────────────
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # ── Shared block ──────────────────────────────────────────────────
        # Applied max_recursions times — same weights each time.
        # norm_first=True (pre-LN) for training stability.
        # batch_first=True: expects [bs, T, hidden_dim].
        # Recursion-wise KV caching is implicit: we only ever pass the
        # currently active tokens to this block. Self-attention therefore
        # only attends to active tokens' K/V — exactly Figure 2c (top).
        self.shared_block = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        # ── Routers ───────────────────────────────────────────────────────
        # One per step AFTER step 0 (step 0 processes all tokens, no routing).
        # Router r scores CURRENTLY ACTIVE tokens to decide who continues.
        # No bias: avoids systematic preference before any learning.
        self.routers = nn.ModuleList([
            nn.Linear(hidden_dim, 1, bias=False)
            for _ in range(max_recursions - 1)
        ])

        # ── Output projection ─────────────────────────────────────────────
        self.output_proj = nn.Linear(hidden_dim, llm_dim)
        self.output_norm = nn.LayerNorm(llm_dim)

        # Cache populated in forward(), consumed by get_load_balancing_loss()
        # Each entry: router scores [bs, num_active] for that step
        self._router_scores_cache: list = []

        if path_to_adapter_weights is not None:
            self.load_state_dict(torch.load(path_to_adapter_weights)["model"])

        # Parameter breakdown
        block_p = sum(p.numel() for p in self.shared_block.parameters())
        router_p = sum(p.numel() for p in self.routers.parameters())
        in_p = sum(p.numel() for p in self.input_proj.parameters()) + \
               sum(p.numel() for p in self.input_norm.parameters())
        out_p = sum(p.numel() for p in self.output_proj.parameters()) + \
                sum(p.numel() for p in self.output_norm.parameters())
        total_p = block_p + router_p + in_p + out_p
        print(
            f"[MoRTransformerProjector] "
            f"max_recursions={max_recursions} | capacity_factor={capacity_factor} | "
            f"hidden={hidden_dim} | "
            f"shared_block={block_p / 1e6:.2f}M | routers={router_p} params | "
            f"total={total_p / 1e6:.2f}M"
        )

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [bs, L, speech_encoder_dim]

        Returns:
            output: [bs, L//k, llm_dim]
        """
        # 1. Downsample
        x = self.downsample_speech_features(x, self.k)  # [bs, T, in_dim]
        x = x.contiguous()
        bs, T, _ = x.shape

        # 2. Input projection
        x_full = self.input_norm(self.input_proj(x))  # [bs, T, hidden_dim]

        # 3. Step 0: all tokens active, standard self-attention
        #    Recursion-wise KV caching: all T tokens in context (trivially correct
        #    since all are active at step 0)
        x_active = self.shared_block(x_full)  # [bs, T, hidden_dim]

        # x_full holds the most recent representation of every position.
        # At step 0 all positions are updated.
        x_full = x_active

        # active_global_idx[b]: global indices (in [0, T-1]) of tokens still
        # active for batch item b. Starts as all T indices.
        active_global_idx = (
            torch.arange(T, device=x.device)
            .unsqueeze(0)
            .expand(bs, T)
            .clone()
        )  # [bs, T]

        # Clear router score cache
        self._router_scores_cache = []

        # 4. Steps 1 .. max_recursions-1: expert-choice + recursion-wise KV
        for r in range(self.max_recursions - 1):
            num_active = active_global_idx.shape[1]
            k_r = max(1, int(self.capacity_factor * num_active))

            # Router scores on CURRENT active token representations
            scores = self.routers[r](x_active).squeeze(-1)  # [bs, num_active]
            self._router_scores_cache.append(scores)

            # Expert-choice: top-k_r from the CURRENT active set
            # (progressive narrowing — selecting from active set, not all T)
            _, topk_local = scores.topk(k_r, dim=1)  # [bs, k_r]

            # Map local indices → global indices in [0, T-1]
            topk_global = active_global_idx.gather(1, topk_local)  # [bs, k_r]

            # Gather selected tokens from x_full
            # Different tokens may be selected per batch item — gather handles this
            idx_exp = topk_global.unsqueeze(-1).expand(bs, k_r, self.hidden_dim)
            x_selected = x_full.gather(1, idx_exp)  # [bs, k_r, hidden_dim]

            # Apply shared block to selected tokens ONLY
            # Self-attention is within these k_r tokens — their K/V pairs are the
            # only ones in the attention context. This IS recursion-wise KV caching:
            # dropped tokens contribute no K/V to this or any future step.
            x_selected_new = self.shared_block(x_selected)  # [bs, k_r, hidden_dim]

            # ── Scatter back via mask blend (autograd-safe) ───────────────
            # Build a float mask: 1.0 at selected positions, 0.0 elsewhere.
            # topk_global has no gradient (comes from non-diff topk), so
            # sel_mask is treated as a constant by autograd — correct.
            sel_mask = torch.zeros(
                bs, T, 1, dtype=x_full.dtype, device=x_full.device
            )
            sel_mask.scatter_(1, topk_global.unsqueeze(-1), 1.0)  # [bs, T, 1]

            # Build an update tensor with x_selected_new at selected positions,
            # zeros elsewhere. scatter_ on a fresh tensor is autograd-safe.
            update = torch.zeros_like(x_full)
            update.scatter_(1, idx_exp, x_selected_new)

            # Blend: selected positions ← x_selected_new
            #        unselected positions ← x_full (frozen at their exit repr)
            # Gradient through x_selected_new flows via update * sel_mask.
            # Gradient through x_full frozen positions flows via x_full * (1-sel_mask).
            x_full = x_full * (1.0 - sel_mask) + update * sel_mask

            # Update for next iteration
            x_active = x_selected_new  # [bs, k_r, hidden_dim]
            active_global_idx = topk_global  # [bs, k_r]

        # 5. Output projection applied to ALL positions in x_full.
        #    Positions that exited early carry their exit-step representation.
        #    Positions that went deepest carry the most refined representation.
        out = self.output_norm(self.output_proj(x_full))  # [bs, T, llm_dim]
        return out

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    # ── Load Balancing Loss ───────────────────────────────────────────────────

    def get_load_balancing_loss(self) -> torch.Tensor:
        """
        Expert-choice load balancing loss adapted from Switch Transformer.

        In expert-choice routing, the number of tokens processed per step is
        fixed (k_r = capacity_factor * num_active), so token-count imbalance
        between "experts" cannot happen. The collapse risk instead is:
        the router always selecting the SAME k_r tokens regardless of content
        — making routing trivial and providing no adaptive benefit.

        This loss prevents that by encouraging the router to assign uniform
        mean probability across all active positions:

            L_r = N_r * Σ_i (mean_prob_i)²

        where:
            N_r       = number of currently active tokens at step r
            mean_prob = softmax(scores).mean(dim=0)  [N_r]   averaged across batch
            (softmax is over the N_r active-token dimension)

        L_r is minimised when mean_prob is uniform (= 1/N_r for each position),
        meaning the router assigns equal average attention to every active token
        across the batch. Multiplying by N_r keeps the loss scale ~O(1).

        The ONLY gradient reaching the router weights comes from this loss —
        the main task loss has no path to the router since topk is non-diff.

        Returns:
            Scalar tensor. Consumed by model.py:
                combined_loss += 0.01 * adapter.get_load_balancing_loss()

        Raises:
            RuntimeError: if called before forward().
        """
        if not self._router_scores_cache:
            raise RuntimeError(
                "No cached router scores. Call forward() before get_load_balancing_loss()."
            )

        total = torch.tensor(0.0, device=self._router_scores_cache[0].device)
        for scores in self._router_scores_cache:
            # scores: [bs, num_active]
            num_active = scores.shape[1]

            # Softmax over active-token dimension → selection probability per token
            prob = F.softmax(scores, dim=-1)  # [bs, num_active]

            # Mean across batch → expected selection probability per position
            mean_prob = prob.mean(dim=0)  # [num_active]

            # Switch Transformer load balancing: N * Σ p_i²
            # Minimised at uniform (= N * N * (1/N)² = 1.0)
            lb = num_active * (mean_prob * mean_prob).sum()
            total = total + lb

        return total / len(self._router_scores_cache)

    # ── Routing Inspector ─────────────────────────────────────────────────────

    def get_routing_stats(self) -> dict:
        """
        Per-step routing statistics for wandb logging.

        Healthy pattern:
            active_frac_r1 ≈ capacity_factor       (e.g. 0.5)
            active_frac_r2 ≈ capacity_factor²      (e.g. 0.25)
            score_std_r* > 0.1  (router is making distinct decisions per frame)
            score_std_r* not collapsing to 0  (all frames getting same score)

        Usage in train.py (add inside training step, optional):
            if hasattr(model.adapter, 'get_routing_stats'):
                wandb.log(model.adapter.get_routing_stats(), step=global_step)
        """
        stats = {}
        T_approx = None
        for r, scores in enumerate(self._router_scores_cache):
            # scores: [bs, num_active_at_this_step]
            num_active = scores.shape[1]
            step = r + 1  # step 0 has no router; router_0 is for step 1

            stats[f"mor/num_active_step{step}"] = num_active
            stats[f"mor/score_mean_step{step}"] = scores.mean().item()
            stats[f"mor/score_std_step{step}"] = scores.std().item()

            # fraction of original T still active (need T from step 0)
            # stored on first iteration
            if r == 0:
                # scores at step 1 came from all-T step 0, so num_active here
                # = k_1 = int(capacity_factor * T); we can recover T approximately
                pass

        return stats