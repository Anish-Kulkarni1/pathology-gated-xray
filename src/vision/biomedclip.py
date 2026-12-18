"""Frozen BiomedCLIP image/text encoders (loaded with open_clip from the Hugging Face Hub).

The model is put in eval mode with ``requires_grad_(False)`` and all encoding runs under
``torch.no_grad()``. It is never fine-tuned. Weights are cached by the HF hub client, never committed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class FrozenBiomedCLIP:
    model: Any
    preprocess: Any
    tokenizer: Any
    device: str
    context_length: int

    @classmethod
    def load(cls, model_id: str, device: str = "auto", context_length: int = 256) -> FrozenBiomedCLIP:
        import open_clip
        import torch

        from src.utils.seed import seed_torch

        seed_torch(0)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading frozen BiomedCLIP %s on %s", model_id, device)
        model, preprocess = open_clip.create_model_from_pretrained(model_id)
        tokenizer = open_clip.get_tokenizer(model_id)
        model = freeze(model).to(device)
        return cls(model=model, preprocess=preprocess, tokenizer=tokenizer, device=device, context_length=context_length)

    def encode_images(self, pil_images: list) -> Any:
        import torch

        batch = torch.stack([self.preprocess(im) for im in pil_images]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(batch)
        return feats.float().cpu().numpy()

    def encode_texts(self, texts: list[str]) -> Any:
        import torch

        tokens = self.tokenizer(texts, context_length=self.context_length).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
        return feats.float().cpu().numpy()

    def token_lengths(self, texts: list[str]) -> list[int] | None:
        """Untruncated token counts (for the truncation-rate log), if the tokenizer exposes them."""
        hf = getattr(self.tokenizer, "tokenizer", None)
        if hf is None:
            return None
        try:
            return [len(ids) for ids in hf(texts, add_special_tokens=True)["input_ids"]]
        except Exception:  # pragma: no cover - tokenizer API differences
            return None


def freeze(model: Any) -> Any:
    """Eval mode + no gradients. Returned model must satisfy ``assert_frozen``."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def assert_frozen(model: Any) -> None:
    if model.training:
        raise AssertionError("encoder is in training mode")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if trainable:
        raise AssertionError(f"encoder has {len(trainable)} trainable parameters, e.g. {trainable[:3]}")
