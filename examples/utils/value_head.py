# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Helpers for loading lightweight value heads stored in safetensors files.

The Skywork reward model ships the scalar value head separately in
``value_head.safetensors``.  The helpers in this module load the linear
projection so that callers can combine vLLM hidden states with the reward
head weights without instantiating the full Hugging Face `AutoModel`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.utils import cached_file

__all__ = ["LinearValueHead", "ValueHeadWeights", "load_linear_value_head"]


@dataclass(frozen=True)
class ValueHeadWeights:
    """Container for the raw tensors inside a value head safetensors file."""

    weights: list[torch.Tensor]
    biases: list[torch.Tensor | None]

    @property
    def num_layers(self) -> int:
        return len(self.weights)


class LinearValueHead(nn.Module):
    """Minimal linear value head consisting of one affine projection."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(
                f"Expected a 2D weight for the value head, got {weight.shape}."
            )

        out_features, in_features = weight.shape
        layer = nn.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        layer.weight.detach().copy_(weight)
        if bias is not None:
            layer.bias.detach().copy_(bias)

        self.projection = layer

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # pragma: no cover - simple wrapper
        return self.projection(hidden_states)


def _load_value_head_state_dict(
    repo_id: str,
    *,
    filename: str = "value_head.safetensors",
    revision: str | None = None,
) -> ValueHeadWeights:
    """Fetch and parse the value head safetensors file."""

    weight_file = cached_file(
        path_or_repo_id=repo_id,
        filename=filename,
        revision=revision,
    )
    if weight_file is None:
        raise FileNotFoundError(
            f"Could not find {filename!r} for repository {repo_id!r}."
        )

    weight_tensors: list[torch.Tensor] = []
    bias_tensors: list[torch.Tensor | None] = []

    with safe_open(weight_file, framework="pt", device="cpu") as handle:
        # Preserve the ordering inside the safetensors file so that the weight
        # and bias pairs line up correctly.
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            if tensor.ndim == 2:
                weight_tensors.append(tensor)
            elif tensor.ndim == 1:
                bias_tensors.append(tensor)
            else:
                raise ValueError(
                    f"Unsupported tensor shape {tensor.shape} for key {key!r} "
                    "inside the value head file."
                )

    if not weight_tensors:
        raise ValueError(
            f"No 2D tensors were found in {filename!r}; cannot construct a "
            "linear value head."
        )

    # Align number of biases to the number of weights; pad with None if the
    # file only contains weights.
    if len(bias_tensors) < len(weight_tensors):
        bias_tensors.extend([None] * (len(weight_tensors) - len(bias_tensors)))
    elif len(bias_tensors) > len(weight_tensors):
        # Extra bias tensors indicate the file layout is not the simple linear
        # head currently supported.
        raise ValueError(
            "Encountered more bias tensors than weight tensors when parsing "
            "the value head file. This loader only supports plain linear "
            "value heads."
        )

    return ValueHeadWeights(weight_tensors, bias_tensors)


def _as_linear_value_head(
    layers: ValueHeadWeights,
    *,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> LinearValueHead:
    """
    Convert the parsed tensors into a :class:`LinearValueHead`.

    Currently only a single affine layer is supported; this matches the value
    head distributed with Skywork/Skywork-VL-Reward-7B.
    """

    if layers.num_layers != 1:
        raise ValueError(
            "Only single-layer value heads are supported. "
            f"Loaded {layers.num_layers} layers."
        )

    weight = layers.weights[0].to(dtype=dtype, device=device)
    bias = (
        None
        if layers.biases[0] is None
        else layers.biases[0].to(dtype=dtype, device=device)
    )
    return LinearValueHead(weight=weight, bias=bias)


def load_linear_value_head(
    repo_id: str,
    *,
    filename: str = "value_head.safetensors",
    revision: str | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> LinearValueHead:
    """
    Load the linear value head shipped alongside a Hugging Face repository.

    Args:
        repo_id: Hugging Face repository containing ``value_head.safetensors``.
        filename: Override the filename if the repository uses a custom name.
        revision: Optional revision for fetching the safetensors file.
        dtype: Destination dtype for the loaded parameters.
        device: Destination device for the resulting module.  If ``None``,
            the weights remain on CPU.

    Returns:
        An :class:`nn.Module` ready to consume hidden states produced by vLLM.
    """

    state = _load_value_head_state_dict(
        repo_id,
        filename=filename,
        revision=revision,
    )
    head = _as_linear_value_head(state, dtype=dtype, device=device)
    return head
