"""
Alignment Module

To Extend:
    1. Make a new class subclassing `Aligner` with the following methods:
        - `__init__`: Initialize the aligner
        - `forward`: Forward pass for alignment
        - `align`: Align speech features with text tokens
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

ALIGNER_REGISTRY = {}


def register_aligner(name):
    """
    Decorator to register aligner classes in the ALIGNER_REGISTRY dictionary.

    Args:
        name (str): The name of the aligner.
    """

    def wrapper(cls):
        ALIGNER_REGISTRY[name] = cls
        return cls

    return wrapper


def get_aligner_class(name):
    """Get aligner class by name from registry"""
    if name not in ALIGNER_REGISTRY:
        available_aligners = list(ALIGNER_REGISTRY.keys())
        raise ValueError(
            f"Unknown aligner class: {name}. Available options: {available_aligners}"
        )
    return ALIGNER_REGISTRY[name]


class Aligner(ABC, nn.Module):
    """
    Base class for speech-text alignment modules.
    
    This class provides the interface for aligning speech features with text tokens.
    Subclasses should implement the forward and align methods.
    """
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        """
        Forward pass for the alignment module.
        
        Args:
            *args: Variable length argument list
            **kwargs: Arbitrary keyword arguments
            
        Returns:
            Aligned features or alignment scores
        """
        pass
    
    @abstractmethod
    def align(self, adapter_1_outputs, adapter_2_outputs, adapter_1_attention_mask, adapter_2_attention_mask):
        """
        Align speech features with text tokens.
        
        Args:
            adapter_1_outputs (torch.Tensor): Adapter 1 outputs [batch_size, seq_len_1, adapter_out_dim]
            adapter_2_outputs (torch.Tensor): Adapter 2 outputs [batch_size, seq_len_2, adapter_out_dim]
            adapter_1_attention_mask (torch.Tensor, optional): Attention mask for adapter 1 outputs [batch_size, seq_len_1]
            adapter_2_attention_mask (torch.Tensor, optional): Attention mask for adapter 2 outputs [batch_size, seq_len_2]
            
        Returns:
            torch.Tensor: Aligned tensor of shape [batch_size, aligned_seq_len, adapter_out_dim]
        """
        pass

@register_aligner("naive-pad-concat-aligner")
class NaivePadConcatAligner(Aligner):
    """Most naive aligner that pads the shorter adapter output (len of which depends on the speech encoder's output) and then 
        concatenates the padded adapter outputs into a single tensor across the feature dimension.

    Args:
        Aligner: Base class for 'bi-speech encoder adapter output alignment' modules.
    """
    def __init__(self, adapter_out_dim, llm_dim, path_to_aligner_weights=None):
        super().__init__()
        self.linear = nn.Linear(adapter_out_dim * 2, llm_dim)

        if path_to_aligner_weights is not None:
            self.load_state_dict(torch.load(path_to_aligner_weights)["aligner"])
        self.pad_token_id = 0

    def forward(self, adapter_1_outputs, adapter_2_outputs, pad_token_id=0):
        batch_size, seq_len_1, adapter_out_dim = adapter_1_outputs.size()
        _, seq_len_2, _ = adapter_2_outputs.size()
        max_seq_len = max(seq_len_1, seq_len_2)
        
        # NOTE: maybe use torch.nn.functional.pad? but i dont understand it well enough
        padded_1 = torch.full((batch_size, max_seq_len, adapter_out_dim), pad_token_id, 
                              dtype=adapter_1_outputs.dtype, device=adapter_1_outputs.device)
        padded_1[:, :seq_len_1, :] = adapter_1_outputs

        padded_2 = torch.full((batch_size, max_seq_len, adapter_out_dim), pad_token_id, 
                              dtype=adapter_2_outputs.dtype, device=adapter_2_outputs.device)
        padded_2[:, :seq_len_2, :] = adapter_2_outputs
        
        aligned_output = torch.cat([padded_1, padded_2], dim=2) # [batch_size, max_seq_len, adapter_out_dim * 2]
        aligned_output = self.linear(aligned_output) # [batch_size, max_seq_len, llm_dim]
        
        return aligned_output # [batch_size, max_seq_len, llm_dim]
    
    def align(self, adapter_1_outputs, adapter_2_outputs):
        return self.forward(adapter_1_outputs, adapter_2_outputs)