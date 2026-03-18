"""
Frozen pretrained LLM backbone.

Design notes
------------
* All parameters are frozen by default (requires_grad = False).
* We do NOT wrap forward() in torch.no_grad() so that gradients can flow
  through if the user partially unfreezes the backbone later.
* The backbone is used for token-level encoding only; its own positional
  encoding (RoPE or ALiBi) is left completely untouched.
* Hooks for two extension paths are provided:
    - enable_lora(): wraps the backbone with PEFT LoRA adapters.
    - unfreeze_layers(n): unfreezes the top-n transformer layers.
"""

import torch
import torch.nn as nn
from typing import Optional

from transformers import AutoModel


class FrozenBackbone(nn.Module):
    """
    Wraps a pretrained causal LLM and exposes its hidden states.

    Args:
        model_name:  HuggingFace model identifier (e.g. "meta-llama/Llama-3.2-1B")
        layer_idx:   Which layer's hidden states to return.
                     -1  → last_hidden_state (after the model's own final norm).
                     0   → embedding output.
                     1..N → output of transformer block N (before final norm).
    """

    def __init__(self, model_name: str, layer_idx: int = -1):
        super().__init__()
        self.layer_idx = layer_idx

        # Always request all hidden states so we can pick any layer.
        self.model = AutoModel.from_pretrained(
            model_name,
            output_hidden_states=True,
        )
        self.hidden_size: int = self.model.config.hidden_size

        # Freeze everything by default.
        self._set_frozen(True)

    # ── Internal helpers ────────────────────────────────────────────────────

    def _set_frozen(self, frozen: bool) -> None:
        for param in self.model.parameters():
            param.requires_grad = not frozen

    def _get_transformer_layers(self) -> nn.ModuleList:
        """Return the list of transformer blocks (model-agnostic heuristic)."""
        # LLaMA / Mistral / Gemma: model.model.layers or model.layers
        candidate_paths = [
            lambda m: m.model.layers,   # LlamaModel wrapped in LlamaForCausalLM
            lambda m: m.layers,          # LlamaModel directly
        ]
        for path in candidate_paths:
            try:
                layers = path(self.model)
                if isinstance(layers, nn.ModuleList):
                    return layers
            except AttributeError:
                continue
        raise AttributeError(
            "Cannot locate transformer layers. "
            "Override _get_transformer_layers() for your backbone."
        )

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode tokens and return hidden states from the configured layer.

        Args:
            input_ids:      [B, T]  token IDs
            attention_mask: [B, T]  1 = real token, 0 = padding

        Returns:
            hidden_states: [B, T, D]
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        if self.layer_idx == -1:
            # last_hidden_state is after the backbone's own final LayerNorm.
            return outputs.last_hidden_state  # [B, T, D]
        else:
            # outputs.hidden_states: tuple of (embed, layer_1, ..., layer_N)
            return outputs.hidden_states[self.layer_idx]  # [B, T, D]

    # ── Extension hooks ─────────────────────────────────────────────────────

    def enable_lora(self, **lora_kwargs) -> None:
        """
        Wrap the backbone with PEFT LoRA adapters and unfreeze only the adapters.

        Example::

            backbone.enable_lora(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="FEATURE_EXTRACTION",
            )

        Requires: ``pip install peft``
        """
        try:
            from peft import get_peft_model, LoraConfig
        except ImportError as e:
            raise ImportError("Install peft: pip install peft") from e

        lora_config = LoraConfig(**lora_kwargs)
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    def unfreeze_layers(self, num_layers: int) -> None:
        """
        Unfreeze the top-N transformer blocks (and re-freeze everything else).

        Args:
            num_layers: number of layers to unfreeze, counted from the top.
        """
        # Start fully frozen.
        self._set_frozen(True)

        layers = self._get_transformer_layers()
        for layer in layers[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[backbone] Unfroze top {num_layers} layers — {n_trainable:,} trainable params")

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
