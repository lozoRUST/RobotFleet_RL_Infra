from __future__ import annotations
import dataclasses
import numpy as np
import torch
import torch.nn as nn


@dataclasses.dataclass
class _LocalObservation:
    """Minimal observation for PI0Pytorch.sample_actions."""
    images: dict
    image_masks: dict
    state: torch.Tensor
    tokenized_prompt: torch.Tensor
    tokenized_prompt_mask: torch.Tensor
    token_ar_mask = None
    token_loss_mask = None


class OpenPIRuntimeBridge:
    """PolicyRuntime bridge for OpenPI (pi0).

    Two modes:
      local_torch — model is a PI0Pytorch nn.Module; inference runs on device.
      websocket   — client is a WebsocketClientPolicy; inference is remote.

    Priority: if `model` is set, local_torch is used; else websocket via `client`.
    """

    _PAD_TOKEN_ID = 0
    _MAX_TOKEN_LEN = 48

    def __init__(self, observation_codec, model: nn.Module | None = None, client=None):
        self._observation_codec = observation_codec
        self._model = model
        self._client = client

    def infer(self, obs: dict) -> np.ndarray:
        """Encode observation, run inference, return (horizon, dim) array."""
        if not self.is_ready():
            raise RuntimeError("OpenPIRuntimeBridge is not ready: no model or client")

        encoded = self._observation_codec.encode_for_inference(obs)

        if self._model is not None:
            return self._local_infer(encoded)
        return self._remote_infer(encoded)

    def load_checkpoint(self, artifact_uri: str, checksum: str) -> None:
        """No-op: local model weights loaded at build time; server manages own ckpt."""
        pass

    def is_ready(self) -> bool:
        return self._model is not None or self._client is not None

    def _local_infer(self, encoded: dict) -> np.ndarray:
        device = next(self._model.parameters()).device
        B = 1

        base = torch.as_tensor(encoded["image"]["base_0_rgb"], dtype=torch.float32, device=device)
        wrist = torch.as_tensor(encoded["image"]["left_wrist_0_rgb"], dtype=torch.float32, device=device)
        zero = torch.zeros_like(base)
        if base.ndim == 3:
            base = base.unsqueeze(0)
            wrist = wrist.unsqueeze(0)
            zero = zero.unsqueeze(0)
        if base.dtype == torch.uint8:
            base = base.float() / 255.0 * 2.0 - 1.0
            wrist = wrist.float() / 255.0 * 2.0 - 1.0

        state = torch.as_tensor(encoded["state"], dtype=torch.float32, device=device)
        if state.ndim == 1:
            state = state.unsqueeze(0)

        tok_ids = torch.zeros(B, self._MAX_TOKEN_LEN, dtype=torch.long, device=device)
        tok_mask = torch.zeros(B, self._MAX_TOKEN_LEN, dtype=torch.bool, device=device)

        observation = _LocalObservation(
            images={
                "base_0_rgb": base,
                "left_wrist_0_rgb": wrist,
                "right_wrist_0_rgb": zero,
            },
            image_masks={
                "base_0_rgb": torch.ones(B, dtype=torch.bool, device=device),
                "left_wrist_0_rgb": torch.ones(B, dtype=torch.bool, device=device),
                "right_wrist_0_rgb": torch.zeros(B, dtype=torch.bool, device=device),
            },
            state=state,
            tokenized_prompt=tok_ids,
            tokenized_prompt_mask=tok_mask,
        )

        self._model.eval()
        with torch.no_grad():
            actions = self._model.sample_actions(device, observation)

        return actions.squeeze(0).cpu().numpy()

    def _remote_infer(self, encoded: dict) -> np.ndarray:
        response = self._client.infer(encoded)
        return np.asarray(response["actions"], dtype=np.float32)
