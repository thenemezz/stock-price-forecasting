from pathlib import Path
from threading import Lock

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast


class LayaEncoder:
    def __init__(self, path: Path) -> None:
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(path / "tokenizer/tokenizer.json"), pad_token="<pad>"
        )
        config = ModernBertConfig.from_json_file(path / "encoder/config.json")
        # Laya хранит RoPE в формате Transformers 5, а сервис использует версию 4.
        config.local_rope_theta = config.rope_parameters["sliding_attention"]["rope_theta"]
        config.global_rope_theta = config.rope_parameters["full_attention"]["rope_theta"]
        config.reference_compile = False

        weights = load_file(path / "model.safetensors")
        encoder_weights = {
            key.removeprefix("encoder."): tensor
            for key, tensor in weights.items()
            if key.startswith("encoder.")
        }
        self.encoder = ModernBertModel.from_pretrained(
            None, config=config, state_dict=encoder_weights
        )
        self.encoder.requires_grad_(False).eval()
        # Тип «choice» (id 0) нужен для совместимости с признаками обучающей выборки.
        self.type_embedding = weights["type_emb.weight"][0].float()
        self.lock = Lock()

    @torch.inference_mode()
    def encode(self, headlines: list[str]) -> np.ndarray:
        batches = []
        # Параллельные вызовы энкодера увеличивают пиковый расход памяти.
        with self.lock:
            for start in range(0, len(headlines), 16):
                inputs = self.tokenizer(
                    headlines[start : start + 16],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_token_type_ids=False,
                    return_tensors="pt",
                )
                states = self.encoder(**inputs).last_hidden_state + self.type_embedding
                mask = inputs["attention_mask"].unsqueeze(-1)
                titles = (states * mask).sum(dim=1) / mask.sum(dim=1)
                batches.append(titles.numpy())
        session = np.concatenate(batches).mean(axis=0, keepdims=True, dtype=np.float64)
        return session.astype(np.float32)
