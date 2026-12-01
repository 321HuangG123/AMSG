"""Hugging Face BLIP image-grounded text encoding for AMSG."""

from pathlib import Path

import torch
from torch import nn
from transformers import BertTokenizer, BlipForImageTextRetrieval


DEFAULT_BLIP_MODEL = "Salesforce/blip-itm-base-coco"


class BlipMultimodalEncoder(nn.Module):
    """Return frozen, image-conditioned text states with shape [B, L_text, D].

    Images must already be resized and normalized by the existing data pipeline.
    This adapter neither normalizes images again nor pools the output sequence.
    """

    def __init__(
        self,
        model_name_or_path=DEFAULT_BLIP_MODEL,
        image_size=384,
        max_length=512,
        local_files_only=False,
        revision=None,
    ):
        super().__init__()
        model_name_or_path = str(model_name_or_path)
        if Path(model_name_or_path).suffix.lower() in (
            ".pth", ".pt", ".bin", ".safetensors"
        ):
            raise ValueError(
                "BLIP requires a Hugging Face model ID or save_pretrained directory, "
                "not a standalone weight file. Replace --blip_local_path with "
                "'Salesforce/blip-itm-base-coco' or its downloaded directory."
            )
        if (
            not isinstance(max_length, int)
            or isinstance(max_length, bool)
            or max_length < 1
        ):
            raise ValueError("BLIP max_length must be a positive integer.")

        loading_options = {"local_files_only": local_files_only}
        if revision is not None:
            loading_options["revision"] = revision
        backbone, loading_info = BlipForImageTextRetrieval.from_pretrained(
            model_name_or_path, output_loading_info=True, **loading_options
        )
        encoder_prefixes = ("vision_model.", "text_encoder.")
        missing = [
            key
            for key in loading_info.get("missing_keys", [])
            if key.startswith(encoder_prefixes)
        ]
        if (
            missing
            or loading_info.get("mismatched_keys")
            or loading_info.get("error_msgs")
        ):
            raise ValueError(
                "BLIP must provide pretrained vision_model and text_encoder weights. "
                "Captioning/text_decoder checkpoints cannot replace this encoder. "
                "Missing encoder keys: {}".format(missing[:5])
            )

        vision_config = backbone.config.vision_config
        text_config = backbone.config.text_config
        if image_size != vision_config.image_size:
            raise ValueError(
                "BLIP checkpoint expects image_size={}, got {}. Keep the existing "
                "data transform consistent with the checkpoint.".format(
                    vision_config.image_size, image_size
                )
            )
        if max_length > text_config.max_position_embeddings:
            raise ValueError(
                "BLIP max_length exceeds the text position limit ({}).".format(
                    text_config.max_position_embeddings
                )
            )

        self.tokenizer = BertTokenizer.from_pretrained(
            model_name_or_path, **loading_options
        )
        self.tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        self.tokenizer.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
        self.tokenizer.padding_side = "right"
        self.tokenizer.truncation_side = "right"
        self.encoder_token_id = self.tokenizer.convert_tokens_to_ids("[ENC]")
        if len(self.tokenizer) > text_config.vocab_size:
            raise ValueError("BLIP tokenizer vocabulary exceeds the text embedding size.")

        # Keep only the encoders; the pretrained retrieval heads are not used by AMSG.
        self.vision_model = backbone.vision_model
        self.text_encoder = backbone.text_encoder
        self.output_dim = text_config.hidden_size
        self.image_size = image_size
        self.max_length = max_length
        self.model_name_or_path = model_name_or_path
        self.resolved_revision = getattr(backbone.config, "_commit_hash", None)
        self.requires_grad_(False)
        # Preserve the old behavior: frozen parameters, parent-controlled dropout mode.
        self.train()

    @classmethod
    def from_args(cls, args):
        """Support the existing launcher without requiring new CLI arguments."""
        source = (
            getattr(args, "blip_model_name_or_path", None)
            or getattr(args, "blip_local_path", None)
            or DEFAULT_BLIP_MODEL
        )
        return cls(
            model_name_or_path=source,
            image_size=getattr(args, "img_size", 384),
            max_length=getattr(args, "blip_max_length", 512),
            local_files_only=getattr(args, "offline", False),
            revision=getattr(args, "blip_revision", None),
        )

    @torch.no_grad()
    def forward(self, images, sentences):
        """Use text queries and image keys/values; return text-indexed states."""
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("BLIP images must be a tensor with shape [B, 3, H, W].")
        if tuple(images.shape[1:]) != (3, self.image_size, self.image_size):
            raise ValueError(
                "BLIP images must have shape [B, 3, {}, {}].".format(
                    self.image_size, self.image_size
                )
            )
        if not images.is_floating_point():
            raise ValueError("BLIP expects preprocessed floating-point image tensors.")
        if (
            not isinstance(sentences, (list, tuple))
            or not sentences
            or len(sentences) != images.size(0)
            or not all(isinstance(sentence, str) for sentence in sentences)
        ):
            raise ValueError(
                "BLIP requires one sentence string per image in a nonempty batch."
            )

        tokens = self.tokenizer(
            list(sentences),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(images.device)
        tokens.input_ids[:, 0] = self.encoder_token_id
        image_states = self.vision_model(
            pixel_values=images, return_dict=True
        ).last_hidden_state
        image_mask = torch.ones(
            image_states.shape[:-1], dtype=torch.long, device=images.device
        )
        # Explicit False preserves bidirectional text attention from the original path.
        return self.text_encoder(
            input_ids=tokens.input_ids,
            attention_mask=tokens.attention_mask,
            encoder_hidden_states=image_states,
            encoder_attention_mask=image_mask,
            is_decoder=False,
            return_dict=True,
        ).last_hidden_state



