from __future__ import annotations
import dataclasses

import numpy as np
import torch
import torch.nn as nn

from core.contracts.model_source_adapter import ModelSourceRef
from core.contracts.training_bridge import (
    ParameterGroup,
    TrainStepOutput,
)
from core.contracts.algorithm_plugin import LossParts
from adapters.models.openpi.checkpoint_codec import OpenPITrainableHandle
from adapters.models.openpi.model.config import Pi0AdapterConfig
from adapters.models.openpi.model.pi0_model import build_pi0_torch


@dataclasses.dataclass
class _Observation:
    """Minimal observation container accepted by PI0Pytorch.forward/sample_actions."""
    images: dict        # key -> (B, H, W, C) float32 [-1, 1]
    image_masks: dict   # key -> (B,) bool
    state: torch.Tensor                    # (B, S)
    tokenized_prompt: torch.Tensor         # (B, L) int64
    tokenized_prompt_mask: torch.Tensor    # (B, L) bool
    token_ar_mask: torch.Tensor | None = None
    token_loss_mask: torch.Tensor | None = None


class OpenPITrainingBridge:
    """TrainingBridge that trains PI0Pytorch with PyTorch native stack.

    Tokenizer is loaded lazily on first call to forward_for_supervised_loss.
    """

    TOKENIZER_ID = "google/paligemma-3b-pt-224"

    def __init__(self):
        self._tokenizer = None

    def build_trainable_model(
        self, source: ModelSourceRef, cfg: dict
    ) -> OpenPITrainableHandle:
        model_cfg_dict = cfg.get("model_config", {})
        adapter_cfg = Pi0AdapterConfig(**model_cfg_dict) if model_cfg_dict else Pi0AdapterConfig()
        model = build_pi0_torch(adapter_cfg)

        lr = float(cfg.get("lr", 1e-4))
        weight_decay = float(cfg.get("weight_decay", 1e-5))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_str)
        model = model.to(device)

        return OpenPITrainableHandle(model=model, optimizer=optimizer)

    def forward_for_supervised_loss(
        self, model: OpenPITrainableHandle, batch: dict
    ) -> LossParts:
        device = next(model.model.parameters()).device

        obs = self._batch_to_observation(batch, device)
        actions = torch.as_tensor(
            np.asarray(batch["action"]), device=device, dtype=torch.float32
        )

        model.model.train()
        loss_tensor = model.model(obs, actions)
        loss_scalar = loss_tensor.mean()

        return LossParts(
            total=loss_scalar.item(),
            by_task={},
            extras={"tensor": loss_scalar},
        )

    def optimizer_step(
        self, model: OpenPITrainableHandle, loss: LossParts
    ) -> TrainStepOutput:
        tensor_loss: torch.Tensor = loss.extras["tensor"]
        model.optimizer.zero_grad()
        tensor_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.parameters(), max_norm=1.0)
        model.optimizer.step()
        model.global_step += 1
        return TrainStepOutput(
            loss_total=loss.total,
            loss_by_task=loss.by_task,
            loss_by_source={},
            global_step=model.global_step,
        )

    def trainable_parameter_groups(self, cfg: dict) -> list[ParameterGroup]:
        return []

    def _batch_to_observation(self, batch: dict, device: torch.device) -> _Observation:
        B = batch["observation/state"].shape[0]

        base_img = self._img_to_tensor(batch["observation/image"], device)
        wrist_img = self._img_to_tensor(batch["observation/wrist_image"], device)
        zero_img = torch.zeros_like(base_img)

        images = {
            "base_0_rgb": base_img,
            "left_wrist_0_rgb": wrist_img,
            "right_wrist_0_rgb": zero_img,
        }
        image_masks = {
            "base_0_rgb": torch.ones(B, dtype=torch.bool, device=device),
            "left_wrist_0_rgb": torch.ones(B, dtype=torch.bool, device=device),
            "right_wrist_0_rgb": torch.zeros(B, dtype=torch.bool, device=device),
        }

        state = torch.as_tensor(
            np.asarray(batch["observation/state"]), device=device, dtype=torch.float32
        )
        tok_ids, tok_mask = self._tokenize(batch["prompt"], device)

        return _Observation(
            images=images,
            image_masks=image_masks,
            state=state,
            tokenized_prompt=tok_ids,
            tokenized_prompt_mask=tok_mask,
        )

    def _img_to_tensor(self, arr, device: torch.device) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(arr), device=device)
        if t.dtype == torch.uint8:
            t = t.to(torch.float32) / 255.0 * 2.0 - 1.0
        return t

    def _tokenize(
        self, prompts: list[str], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.TOKENIZER_ID)

        enc = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding="max_length",
            max_length=48,
            truncation=True,
        )
        return (
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device, dtype=torch.bool),
        )
