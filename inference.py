import torch
import json

def encode_masked_word(masked_word: str, input_dict: dict, maxlen: int = 28, pad_id: int = 0):
    masked_word = masked_word.lower().strip()

    ids = []
    for ch in masked_word:
        if ch in input_dict:
            ids.append(input_dict[ch])
        else:
            # unknown chars -> treat as PAD
            ids.append(pad_id)

    ids = ids[:maxlen]
    ids += [pad_id] * (maxlen - len(ids))

    return torch.tensor([ids], dtype=torch.int32)  # (1, T)

def predict_topk(model, x, k=5, banned_ids=None):
    """
    model: pytorch model
    x: (1,T) int tensor
    banned_ids: set of token ids to suppress (already guessed, PAD, '_', etc.)
    """
    model.eval()
    with torch.inference_mode():
        logits = model(x)  # (1, output_vocab)
        logits = logits.squeeze(0)

        if banned_ids:
            for idx in banned_ids:
                if 0 <= idx < logits.shape[0]:
                    logits[idx] = -1e9

        topk = torch.topk(logits, k=k).indices.tolist()
        return topk