# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Compute Skywork reward scores with vLLM hidden states and a manually loaded
value head.

The original Hugging Face example for ``Skywork/Skywork-VL-Reward-7B`` loads
``AutoModelForCausalLMWithValueHead`` directly.  This script demonstrates how
to obtain the same reward signal while delegating the forward pass to vLLM,
which allows sharing the base model across multiple requests and avoiding
duplicated GPU memory use.  The last hidden state is extracted from the vLLM
pooling runner and multiplied by the lightweight value head stored in
``value_head.safetensors``.

Example:

.. code-block:: bash

   python examples/offline_inference/skywork_vl_reward_manual.py \\
       --image demo.jpg \\
       --question "Hint: Please answer the question..." \\
       --answer "The answer is: B"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

from examples.utils import load_linear_value_head
from vllm import LLM, PoolingParams

PromptDict = dict[str, Any]


def build_messages(image_path: str, question: str, answer: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question},
            ],
        },
        {
            "role": "assistant",
            "content": answer,
        },
    ]


def to_prompt(
    processor: AutoProcessor, messages: list[dict[str, Any]]
) -> tuple[str, list[Image.Image]]:
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )

    images: list[Image.Image] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") == "image":
                image_path = Path(item["image"]).expanduser()
                images.append(Image.open(image_path).convert("RGB"))

    return prompt, images


def create_llm(
    model_id: str,
    *,
    dtype: str,
    tp_size: int,
    max_model_len: int | None,
    limit_images: int,
) -> LLM:
    return LLM(
        model=model_id,
        runner="pooling",
        convert="reward",
        dtype=dtype,
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        max_model_len=max_model_len,
        limit_mm_per_prompt={"image": limit_images},
    )


def compute_reward(
    llm: LLM,
    prompt: PromptDict,
    model_config,
    *,
    value_head: torch.nn.Module,
) -> tuple[float, torch.Tensor]:
    pooling_params = PoolingParams(activation=False)
    pooling_params.task = "token_classify"
    pooling_params.verify("token_classify", model_config)

    outputs = llm.reward(prompt, pooling_params=pooling_params)
    if not outputs:
        raise RuntimeError("The vLLM engine returned no pooling outputs.")

    hidden_states = outputs[0].outputs.data
    if hidden_states.ndim == 1:
        hidden_states = hidden_states.unsqueeze(0)
    projection = value_head.projection
    last_hidden = hidden_states[-1:].to(device=projection.weight.device)
    last_hidden = last_hidden.to(projection.weight.dtype)

    with torch.no_grad():
        reward_tensor = value_head(last_hidden)

    score = float(reward_tensor.squeeze().float().item())
    return score, last_hidden.squeeze(0).detach().cpu()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Skywork reward scoring with vLLM hidden states."
    )
    parser.add_argument(
        "--model",
        default="Skywork/Skywork-VL-Reward-7B",
        help="Hugging Face identifier for the Skywork reward checkpoint.",
    )
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument("--question", required=True, help="User question to score.")
    parser.add_argument(
        "--answer", required=True, help="Assistant answer paired with the question."
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="Model dtype for vLLM weights (default: bfloat16).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel degree for the vLLM engine.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Override the model context window if desired.",
    )
    parser.add_argument(
        "--value-head-device",
        default=None,
        help="Device for the value head (defaults to CUDA if available).",
    )
    parser.add_argument(
        "--value-head-revision",
        default=None,
        help="Optional Hugging Face revision for the value head file.",
    )
    parser.add_argument(
        "--print-hidden-state",
        action="store_true",
        help="Include the last hidden state in the JSON output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_id: str = args.model

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    messages = build_messages(args.image, args.question, args.answer)
    prompt_text, images = to_prompt(processor, messages)

    llm = create_llm(
        model_id,
        dtype=args.dtype,
        tp_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        limit_images=len(images) or 1,
    )

    value_head_device = (
        args.value_head_device
        if args.value_head_device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    value_head = load_linear_value_head(
        model_id,
        revision=args.value_head_revision,
        dtype=torch.float32,
        device=value_head_device,
    )
    value_head.eval()

    prompt: PromptDict = {
        "prompt": prompt_text,
        "multi_modal_data": {"image": images},
    }

    score, last_hidden = compute_reward(
        llm,
        prompt,
        llm.model_config,
        value_head=value_head,
    )

    output: dict[str, Any] = {"score": score}
    if args.print_hidden_state:
        output["last_hidden_state"] = last_hidden.to(torch.float32).tolist()

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
