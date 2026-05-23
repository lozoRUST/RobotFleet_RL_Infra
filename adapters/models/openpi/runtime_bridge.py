from __future__ import annotations
import dataclasses
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Default search paths for the PaliGemma SentencePiece tokenizer model.
_TOKENIZER_SEARCH_PATHS = [
    Path(os.environ.get("OPENPI_TOKENIZER_PATH", "")),
    Path.home() / ".cache" / "openpi" / "big_vision" / "paligemma_tokenizer.model",
    Path("/mnt/datasets/w77pc9/workspace/.cache/openpi/big_vision/paligemma_tokenizer.model"),
]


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
        self._tokenizer = None

    def infer(self, obs: dict) -> np.ndarray:
        """Encode observation, run inference, return (horizon, dim) array."""
        if not self.is_ready():
            raise RuntimeError("OpenPIRuntimeBridge is not ready: no model or client")

        encoded = self._observation_codec.encode_for_inference(obs)

        if self._model is not None:
            return self._local_infer(encoded)
        return self._remote_infer(encoded)

    def load_checkpoint(self, artifact_uri: str, checksum: str) -> None:
        """Load model weights from a checkpoint file.

        If no local model is set, this is a no-op (server manages own ckpt).
        """
        if self._model is not None:
            state_dict = torch.load(artifact_uri, map_location="cpu", weights_only=True)
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            self._model.load_state_dict(state_dict)

    def is_ready(self) -> bool:
        return self._model is not None or self._client is not None

    def _tokenize(self, prompt: str, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a text prompt using PaliGemma SentencePiece tokenizer.

        Matches the official OpenPI PaligemmaTokenizer for Pi0:
        - clean text (strip, replace _ with space)
        - encode with BOS, append encoded "\\n"
        - pad/truncate to _MAX_TOKEN_LEN (48)
        - padding token is 0 (False), mask is False for padding
        """
        if self._tokenizer is None:
            self._tokenizer = self._load_sentencepiece_tokenizer()

        text = prompt.strip().replace("_", " ")
        # Pi0 format: BOS + text tokens + "\n" tokens
        tokens = self._tokenizer.encode(text, add_bos=True) + self._tokenizer.encode("\n")

        # Truncate and pad to max length
        tokens_len = len(tokens)
        if tokens_len < self._MAX_TOKEN_LEN:
            mask = [True] * tokens_len + [False] * (self._MAX_TOKEN_LEN - tokens_len)
            tokens = tokens + [False] * (self._MAX_TOKEN_LEN - tokens_len)
        else:
            if tokens_len > self._MAX_TOKEN_LEN:
                logger.warning(
                    "Token length (%d) exceeds max length (%d), truncating.",
                    tokens_len,
                    self._MAX_TOKEN_LEN,
                )
            tokens = tokens[: self._MAX_TOKEN_LEN]
            mask = [True] * self._MAX_TOKEN_LEN

        tok_ids = torch.tensor([tokens], dtype=torch.long, device=device)
        tok_mask = torch.tensor([mask], dtype=torch.bool, device=device)
        return tok_ids, tok_mask

    @staticmethod
    def _load_sentencepiece_tokenizer():
        """Load PaliGemma SentencePiece tokenizer from known paths."""
        import sentencepiece

        for path in _TOKENIZER_SEARCH_PATHS:
            if path and path.is_file():
                with open(path, "rb") as f:
                    return sentencepiece.SentencePieceProcessor(model_proto=f.read())
        raise FileNotFoundError(
            "PaliGemma tokenizer model not found. Set OPENPI_TOKENIZER_PATH or place "
            "paligemma_tokenizer.model in ~/.cache/openpi/big_vision/"
        )

    def _local_infer(self, encoded: dict) -> np.ndarray:
        device = next(self._model.parameters()).device
        B = 1

        # Preserve original dtype so uint8 check works
        base = torch.as_tensor(encoded["image"]["base_0_rgb"], device=device)
        wrist = torch.as_tensor(encoded["image"]["left_wrist_0_rgb"], device=device)

        if base.ndim == 3:
            base = base.unsqueeze(0)
            wrist = wrist.unsqueeze(0)

        # Normalize uint8 [0,255] -> float32 [-1,1]
        if base.dtype == torch.uint8:
            base = base.float() / 255.0 * 2.0 - 1.0
            wrist = wrist.float() / 255.0 * 2.0 - 1.0
        else:
            # Already float, keep as-is
            base = base.float()
            wrist = wrist.float()

        zero = torch.zeros_like(base)

        # Zero-pad state to action_dim (matching OpenPI PadStatesAndActions)
        state = torch.as_tensor(encoded["state"], dtype=torch.float32, device=device)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        action_dim = 32  # TODO: get from config
        if state.shape[-1] < action_dim:
            state = F.pad(state, (0, action_dim - state.shape[-1]))

        # Tokenize prompt
        prompt = encoded.get("prompt", "")
        tok_ids, tok_mask = self._tokenize(prompt, device)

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
