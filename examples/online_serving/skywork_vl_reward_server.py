# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Asynchronous FastAPI server for Skywork reward scoring with vLLM.

The server streams prompts through :class:`AsyncLLMEngine` configured in
pooling/reward mode.  For each request we extract the final hidden state and
apply the lightweight value head from ``value_head.safetensors`` to compute a
scalar reward.  The endpoint mirrors the message format used by the Hugging
Face example so clients can migrate without changing their payloads.

Start the server:

.. code-block:: bash

   python examples/online_serving/skywork_vl_reward_server.py \\
       --host 0.0.0.0 --port 8000

Send a request:

.. code-block:: bash

   curl -X POST http://localhost:8000/reward \\
        -H 'Content-Type: application/json' \\
        -d @payload.json
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any, Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from transformers import AutoProcessor

from examples.utils import load_linear_value_head
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.pooling_params import PoolingParams

app = FastAPI(title="Skywork Reward Service")


class ImageContent(BaseModel):
    type: Literal["image"]
    image: str


class TextContent(BaseModel):
    type: Literal["text"]
    text: str


ContentItem = ImageContent | TextContent


class Message(BaseModel):
    role: str
    content: list[ContentItem] | str

    @model_validator(mode="after")
    def _validate_content(self) -> "Message":
        if isinstance(self.content, list) and not self.content:
            raise ValueError("Content list cannot be empty.")
        if isinstance(self.content, str) and not self.content:
            raise ValueError("Message content cannot be empty.")
        return self


class RewardRequest(BaseModel):
    messages: list[Message]
    return_hidden_state: bool = Field(
        default=False,
        description="Include the last hidden state vector in the response.",
    )

    @model_validator(mode="after")
    def _validate_messages(self) -> "RewardRequest":
        if not self.messages:
            raise ValueError("At least one message is required.")
        return self


def _messages_to_dict(messages: list[Message]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message.content, list):
            content = []
            for item in message.content:
                if isinstance(item, TextContent):
                    content.append({"type": item.type, "text": item.text})
                else:
                    content.append({"type": item.type, "image": item.image})
        else:
            content = message.content
        serialized.append({"role": message.role, "content": content})
    return serialized


def _extract_images(messages: list[dict[str, Any]]) -> list[Any]:
    from PIL import Image

    images: list[Any] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if item.get("type") != "image":
                continue
            image_path = Path(item["image"]).expanduser()
            if not image_path.exists():
                raise FileNotFoundError(f"Image {image_path} not found.")
            images.append(Image.open(image_path).convert("RGB"))
    return images


def _make_pooling_params(model_config) -> PoolingParams:
    params = PoolingParams(activation=False)
    params.task = "token_classify"
    params.verify("token_classify", model_config)
    return params


async def _consume_pooling_output(
    engine: AsyncLLMEngine,
    prompt: dict[str, Any],
    pooling_params: PoolingParams,
) -> torch.Tensor:
    request_id = str(uuid.uuid4())
    final_output = None
    async for output in engine.encode(
        prompt=prompt,
        pooling_params=pooling_params,
        request_id=request_id,
    ):
        final_output = output
    if final_output is None:
        raise RuntimeError("Async engine returned no outputs.")
    hidden_states = final_output.outputs.data
    if hidden_states.ndim == 1:
        hidden_states = hidden_states.unsqueeze(0)
    return hidden_states


async def score_request(request: RewardRequest) -> dict[str, Any]:
    app_state = app.state
    engine: AsyncLLMEngine = app_state.engine
    processor: AutoProcessor = app_state.processor
    value_head: torch.nn.Module = app_state.value_head

    messages = _messages_to_dict(request.messages)
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    try:
        images = _extract_images(messages)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pooling_params = _make_pooling_params(engine.model_config)
    prompt = {"prompt": prompt_text, "multi_modal_data": {"image": images}}

    hidden_states = await _consume_pooling_output(engine, prompt, pooling_params)
    projection = value_head.projection
    last_hidden = hidden_states[-1:].to(projection.weight.device)
    last_hidden = last_hidden.to(projection.weight.dtype)

    with torch.no_grad():
        reward_tensor = value_head(last_hidden)

    score = float(reward_tensor.squeeze().float().item())
    response: dict[str, Any] = {"score": score}

    if request.return_hidden_state:
        response["last_hidden_state"] = (
            last_hidden.squeeze(0).to(torch.float32).cpu().tolist()
        )

    return response


@app.post("/reward")
async def reward_endpoint(payload: RewardRequest) -> dict[str, Any]:
    try:
        return await score_request(payload)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.on_event("startup")
async def _startup_event() -> None:
    cfg = app.state.config
    engine_args = AsyncEngineArgs(
        model=cfg.model,
        runner="pooling",
        convert="reward",
        dtype=cfg.dtype,
        tensor_parallel_size=cfg.tensor_parallel_size,
        trust_remote_code=cfg.trust_remote_code,
        max_model_len=cfg.max_model_len,
        limit_mm_per_prompt={"image": cfg.limit_mm_per_prompt},
    )
    app.state.engine = AsyncLLMEngine.from_engine_args(engine_args)
    # Skywork inherits Qwen2.5-VL internals which rely on custom code.
    app.state.processor = AutoProcessor.from_pretrained(
        cfg.model,
        trust_remote_code=cfg.trust_remote_code,
    )
    device = (
        cfg.value_head_device
        if cfg.value_head_device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    app.state.value_head = load_linear_value_head(
        cfg.model,
        revision=cfg.value_head_revision,
        dtype=torch.float32,
        device=device,
    ).eval()


@app.on_event("shutdown")
async def _shutdown_event() -> None:
    engine: AsyncLLMEngine | None = getattr(app.state, "engine", None)
    if engine is not None:
        engine.shutdown()
    processor: AutoProcessor | None = getattr(app.state, "processor", None)
    if processor is not None and hasattr(processor, "close"):
        processor.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skywork reward HTTP server.")
    parser.add_argument(
        "--model",
        default="Skywork/Skywork-VL-Reward-7B",
        help="Hugging Face identifier for the reward checkpoint.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8000, help="Server port.")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="Model dtype for vLLM weights (default: bfloat16).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel degree for the async engine.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Override the model context window if desired.",
    )
    parser.add_argument(
        "--limit-mm-per-prompt",
        type=int,
        default=4,
        help="Maximum number of images per prompt.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=True,
        help="Enable remote code when loading the processor.",
    )
    parser.add_argument(
        "--value-head-device",
        default=None,
        help="Device used by the value head (defaults to cuda if available).",
    )
    parser.add_argument(
        "--value-head-revision",
        default=None,
        help="Optional Hugging Face revision for the value head file.",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="Uvicorn log level.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app.state.config = args
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
