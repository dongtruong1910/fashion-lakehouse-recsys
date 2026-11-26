"""Stage 2 CV: Multimodal Image & Text Embedder (CLIP, SigLIP-2, FashionSigLIP, FashionCLIP) with L2 Normalization.

Supports both Hugging Face `transformers` checkpoints and `open_clip` checkpoints
(e.g. `hf-hub:Marqo/marqo-fashionSigLIP`).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.utils.config import get_model_config


def build_hm_article_caption(row: dict[str, str]) -> str:
    """Construct concise English product description for H&M articles (Section 5.1.5).

    Kept concise to fit within the 64-token context window of SigLIP/CLIP text encoders.
    """
    colour = str(row.get("colour_group_name", "")).strip()
    appearance = str(row.get("graphical_appearance_name", "")).strip()
    ptype = str(row.get("product_type_name", "")).strip()
    idx_group = str(row.get("index_group_name", "")).strip()
    desc = str(row.get("detail_desc", "")).strip()
    if len(desc) > 140:
        desc = desc[:140].rsplit(" ", 1)[0]
    return f"{colour} {appearance} {ptype}, {idx_group}. {desc}".strip()


def compose_image_text_vector(
    image_vec: np.ndarray,
    text_vec: np.ndarray | None = None,
    alpha: float = 0.75,
) -> np.ndarray:
    """Blend L2-normalized image and text vectors for Composed Image Retrieval:
    $$\\mathbf{v}_{\\text{query}} = \\text{normalize}(\\alpha \\mathbf{v}_{\\text{img}} + (1 - \\alpha) \\mathbf{v}_{\\text{text}})$$
    """
    img_norm = image_vec / (np.linalg.norm(image_vec, axis=-1, keepdims=True) + 1e-12)
    if text_vec is None:
        return img_norm.astype(np.float32)
    txt_norm = text_vec / (np.linalg.norm(text_vec, axis=-1, keepdims=True) + 1e-12)
    blended = alpha * img_norm + (1.0 - alpha) * txt_norm
    blended = blended / (np.linalg.norm(blended, axis=-1, keepdims=True) + 1e-12)
    return blended.astype(np.float32)


def get_text_tokenizer_kwargs(model_id: str, spec: dict[str, object] | None = None) -> dict[str, object]:
    """Return checkpoint-appropriate text tokenization arguments (Finding A17).

    SigLIP / SigLIP-2 models were pretrained with fixed `padding="max_length"` (64 tokens),
    whereas CLIP models use `padding=True` (or longest in batch, up to 77 tokens).
    """
    is_siglip = "siglip" in model_id.lower()
    default_padding: str | bool = "max_length" if is_siglip else True
    default_max_len = 64 if is_siglip else 77

    if spec:
        cfg_pad = spec.get("text_padding")
        if cfg_pad == "max_length":
            default_padding = "max_length"
        elif cfg_pad == "longest":
            default_padding = True
        if "max_text_length" in spec:
            default_max_len = int(spec["max_text_length"])  # type: ignore[arg-type]

    return {
        "padding": default_padding,
        "truncation": True,
        "max_length": default_max_len,
        "return_tensors": "pt",
    }


def _extract_feature_tensor(output: object) -> object:
    """Unwrap either a plain Tensor or Hugging Face model output object into a feature Tensor."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            if attr == "last_hidden_state" and val.ndim == 3:
                return val[:, 0, :]
            return val
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported encoder feature output type: {type(output)!r}")


class MultimodalEmbedder:
    """Unified wrapper for extracting L2-normalized image and text embeddings (FP16 on CUDA)."""

    def __init__(self, candidate_key: str | None = None, device: str = "cuda") -> None:
        cv_cfg = get_model_config()["cv"]
        self.candidate_key = candidate_key or cv_cfg["active_encoder"]
        self.spec = cv_cfg["zeroshot_candidates"][self.candidate_key]
        self.provider: str = str(self.spec.get("provider", "transformers"))
        self.model_id: str = str(self.spec["model_id"])
        self.open_clip_id: str = str(self.spec.get("open_clip_id") or f"hf-hub:{self.model_id}")
        self.embed_dim: int = int(self.spec["embed_dim"])
        self.use_fp16_cfg: bool = bool(cv_cfg.get("use_fp16", True))
        self.device = device
        self._dtype = None
        self.dtype_name: str = "float32"
        self._model = None
        self._processor = None
        self._preprocess = None
        self._tokenizer = None

    def load(self) -> None:
        """Load either `transformers` or `open_clip` model in eval + FP16/FP32 mode."""
        import torch

        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        resolved_device = self.device if use_cuda else "cpu"
        self.device = resolved_device
        use_fp16 = self.use_fp16_cfg and use_cuda
        self._dtype = torch.float16 if use_fp16 else torch.float32
        self.dtype_name = "float16" if use_fp16 else "float32"

        if self.provider == "open_clip":
            import open_clip

            precision = "fp16" if use_fp16 else "fp32"
            model, preprocess = open_clip.create_model_from_pretrained(
                self.open_clip_id,
                precision=precision,
                device=self.device,
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.open_clip_id)
            return

        from transformers import AutoModel, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        try:
            self._model = AutoModel.from_pretrained(self.model_id, dtype=self._dtype).to(self.device)
        except TypeError:
            self._model = AutoModel.from_pretrained(self.model_id, torch_dtype=self._dtype).to(
                self.device
            )
        self._model.eval()

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        """Encode a batch of PIL images into L2-normalized float32 vectors of shape (N, D)."""
        import torch

        if self._model is None:
            self.load()

        with torch.inference_mode():
            if self.provider == "open_clip":
                assert self._preprocess is not None
                pixel_tensor = torch.stack([self._preprocess(img) for img in images]).to(
                    device=self.device, dtype=self._dtype
                )
                feats = self._model.encode_image(pixel_tensor)
            else:
                assert self._processor is not None
                inputs = self._processor(images=images, return_tensors="pt")
                moved: dict[str, object] = {}
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor):
                        if v.is_floating_point():
                            moved[k] = v.to(device=self.device, dtype=self._dtype)
                        else:
                            moved[k] = v.to(device=self.device)
                    else:
                        moved[k] = v
                raw_feats = self._model.get_image_features(**moved)
                feats = _extract_feature_tensor(raw_feats)

            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.detach().cpu().to(torch.float32).numpy()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of text queries into L2-normalized float32 vectors of shape (N, D)."""
        import torch

        if self._model is None:
            self.load()

        with torch.inference_mode():
            if self.provider == "open_clip":
                assert self._tokenizer is not None
                tok_ids = self._tokenizer(texts).to(self.device)
                feats = self._model.encode_text(tok_ids)
            else:
                assert self._processor is not None
                tok_kwargs = get_text_tokenizer_kwargs(self.model_id, self.spec)
                inputs = self._processor(text=texts, **tok_kwargs).to(self.device)
                raw_feats = self._model.get_text_features(**inputs)
                feats = _extract_feature_tensor(raw_feats)

            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.detach().cpu().to(torch.float32).numpy()

    def unload(self) -> None:
        """Release model references and clear CUDA cache between benchmark runs."""
        import gc

        self._model = None
        self._processor = None
        self._preprocess = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
