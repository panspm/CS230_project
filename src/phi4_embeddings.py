"""Extract masked-mean or last-nonpadding-token Phi-4 hidden-state vectors.

Frozen-model feature extraction only. This module does not modify model weights,
insert SOS markers, or truncate inputs when max_length is sufficient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_phi4(model_path, device="cuda:0"):
    """Load local Phi-4 in BF16 and freeze all pretrained parameters."""
    print(f"Loading Phi-4 from {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="eager",
        local_files_only=True,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    print("Model loaded successfully.", flush=True)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Hidden size: {model.config.hidden_size}")
    return model, tokenizer


@torch.inference_mode()
def extract_embeddings(
    texts,
    model,
    tokenizer,
    max_length=16384,
    normalize=True,
    pooling="mean",
    append_eos=False,
):
    """Return float32 CPU embeddings of shape (len(texts), hidden_size).

    pooling="mean": masked mean over all nonpadding final-layer hidden states.
    pooling="last_token": select final nonpadding token's hidden state.

    append_eos=True: tokenize without automatic special-token insertion, then
    append exactly one native tokenizer.eos_token_id per sequence before padding.
    This avoids ambiguous/double EOS insertion and pools the EOS hidden state
    with pooling="last_token". The final EOS counts toward max_length.

    Tokens longer than max_length raise ValueError rather than truncating.
    """
    if pooling not in ("mean", "last_token"):
        raise ValueError("pooling must be 'mean' or 'last_token'")
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("texts must be a nonempty list of nonempty strings")

    if append_eos:
        if pooling != "last_token":
            raise ValueError("append_eos=True requires pooling='last_token'")
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no native eos_token_id")
        tokenized = tokenizer(
            texts, add_special_tokens=False, truncation=False
        )["input_ids"]
        eos_id = int(tokenizer.eos_token_id)
        # A genuine EOS belongs at the end of EACH example, before padding.
        # Do not treat EOS as padding even if pad_token_id == eos_token_id.
        sequences = [list(ids) + [eos_id] for ids in tokenized]
        longest = max(map(len, sequences))
        if longest > max_length:
            raise ValueError(
                f"Input including EOS has {longest} tokens, "
                f"exceeding max_length={max_length}; no truncation performed"
            )
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Tokenizer needs pad_token_id for batching")
        input_ids = torch.full((len(sequences), longest), pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(sequences):
            # This experiment uses right-padding irrespective of tokenizer settings.
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :len(ids)] = 1
        encoded = {"input_ids": input_ids, "attention_mask": attention_mask}
    else:
        # Original extraction path deliberately unchanged for E1/E2.
        encoded = tokenizer(
            texts, padding=True, truncation=False,
            return_tensors="pt", return_attention_mask=True,
        )
    if encoded["input_ids"].shape[1] > max_length:
        raise ValueError(
            f"Input has {encoded['input_ids'].shape[1]} tokens, "
            f"exceeding max_length={max_length}; no truncation performed"
        )
    device = model.get_input_embeddings().weight.device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    outputs = model.model(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state.float()  # [batch, seq, hidden]
    mask = encoded["attention_mask"]

    if pooling == "mean":
        weighted_sum = (hidden * mask.unsqueeze(-1)).sum(dim=1)
        vectors = weighted_sum / mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
    else:
        # Works with left or right padding. Use the largest index having mask=1.
        positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        final_indices = (positions * mask).max(dim=1).values
        vectors = hidden[torch.arange(hidden.shape[0], device=hidden.device), final_indices]

    if normalize:
        vectors = F.normalize(vectors, p=2, dim=-1)
    return vectors.cpu()
