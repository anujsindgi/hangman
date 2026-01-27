import torch
import torch.nn as nn
import torch.nn.functional as F

# both x_wrong and x_correct are 26-dim each
GUESSED_VEC_SIZE = 26


# ------------------------------------------------------------
# Model 1: LSTM Base (now conditioned on wrong/correct vectors)
# ------------------------------------------------------------
class HangmanLSTM(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, embed_dim, hidden_dim, num_layers, dropout, **kwargs):
        super().__init__()

        self.embedding = nn.Embedding(input_vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)

        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

        # combine LSTM context + wrong + correct
        self.fc1 = nn.Linear(hidden_dim * 2 + 2 * GUESSED_VEC_SIZE, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, output_vocab_size)

    def forward(self, x_word, x_wrong, x_correct):
        """
        x_word:    (B, T) int
        x_wrong:   (B, 26) float
        x_correct: (B, 26) float
        """
        emb = self.embedding(x_word)              # (B, T, E)
        out, _ = self.lstm(emb)                   # (B, T, 2H)

        # masked mean pooling
        mask = (x_word != 0).float().unsqueeze(-1)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, 2H)

        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)

        combined = torch.cat([pooled, x_wrong, x_correct], dim=1)          # (B, 2H+52)

        h = F.relu(self.fc1(combined))
        h = self.dropout(h)

        logits = self.fc2(h)                                              # (B, output_vocab_size)
        return logits


# ------------------------------------------------------------
# Model 2: Transformer Encoder
# ------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, embed_dim, 2) * (-torch.log(torch.tensor(10000.0)) / embed_dim)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, embed_dim)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class HangmanTransformer(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, embed_dim, hidden_dim, num_layers, dropout, **kwargs):
        super().__init__()

        self.max_len = kwargs.get("max_len", 28)
        nhead = kwargs.get("nhead", 4)
        dim_ff = kwargs.get("dim_ff", 4 * embed_dim)

        self.embedding = nn.Embedding(input_vocab_size, embed_dim, padding_idx=0)
        self.posenc = PositionalEncoding(embed_dim, max_len=self.max_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        # combine pooled context + wrong + correct
        self.fc1 = nn.Linear(embed_dim + 2 * GUESSED_VEC_SIZE, embed_dim)
        self.fc2 = nn.Linear(embed_dim, output_vocab_size)

    def forward(self, x_word, x_wrong, x_correct):
        emb = self.embedding(x_word)                       # (B, T, E)
        emb = self.posenc(emb)

        pad_mask = (x_word == 0)                           # True where PAD
        out = self.encoder(emb, src_key_padding_mask=pad_mask)  # (B, T, E)

        # masked mean pooling
        mask = (x_word != 0).float().unsqueeze(-1)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B, E)

        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)

        combined = torch.cat([pooled, x_wrong, x_correct], dim=1)          # (B, E+52)

        h = F.gelu(self.fc1(combined))
        h = self.dropout(h)

        logits = self.fc2(h)
        return logits


# ------------------------------------------------------------
# Model 3: CNN + GRU + Attention pooling
# ------------------------------------------------------------
class HangmanCNN_GRU_Attn(nn.Module):
    def __init__(self, input_vocab_size, output_vocab_size, embed_dim, hidden_dim, num_layers, dropout, **kwargs):
        super().__init__()

        self.embedding = nn.Embedding(input_vocab_size, embed_dim, padding_idx=0)

        self.conv3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2)

        self.gru = nn.GRU(
            input_size=embed_dim * 2,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.attn = nn.Linear(hidden_dim * 2, 1)

        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

        # combine attention context + wrong + correct
        self.fc1 = nn.Linear(hidden_dim * 2 + 2 * GUESSED_VEC_SIZE, hidden_dim * 2)
        self.fc2 = nn.Linear(hidden_dim * 2, output_vocab_size)

    def forward(self, x_word, x_wrong, x_correct):
        emb = self.embedding(x_word)                       # (B, T, E)

        z = emb.transpose(1, 2)                            # (B, E, T)
        c3 = F.relu(self.conv3(z)).transpose(1, 2)         # (B, T, E)
        c5 = F.relu(self.conv5(z)).transpose(1, 2)         # (B, T, E)

        feats = torch.cat([c3, c5], dim=-1)                # (B, T, 2E)
        out, _ = self.gru(feats)                           # (B, T, 2H)

        scores = self.attn(out).squeeze(-1)                # (B, T)
        mask = (x_word != 0)
        scores = scores.masked_fill(~mask, -1e9)

        w = torch.softmax(scores, dim=1)                   # (B, T)
        context = (out * w.unsqueeze(-1)).sum(dim=1)       # (B, 2H)

        context = self.norm(context)
        context = self.dropout(context)

        combined = torch.cat([context, x_wrong, x_correct], dim=1)  # (B, 2H+52)

        h = F.relu(self.fc1(combined))
        h = self.dropout(h)

        logits = self.fc2(h)
        return logits


# ------------------------------------------------------------
# Model Registry + Builder
# ------------------------------------------------------------
MODEL_REGISTRY = {
    "lstm": HangmanLSTM,
    "transformer": HangmanTransformer,
    "cnn_gru_attn": HangmanCNN_GRU_Attn,
}

def build_model(model_name: str, **kwargs):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](**kwargs)
