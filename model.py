import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoldEncoderMLP(nn.Module):
    """
    Per-TR encoder: PCA BOLD (K) -> d_model.
    """

    def __init__(self, input_dim, output_seq_len, d_model, d_hidden=1024, dropout=0.1):
        super().__init__()
        self.output_seq_len = output_seq_len
        self.d_model = d_model

        self.fc1 = nn.Linear(input_dim, d_hidden)
        self.fc2 = nn.Linear(d_hidden, output_seq_len * d_model)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(output_seq_len * d_model)

    def forward(self, x):
        """
        x: (B, L, d_data)
        returns: (B, output_seq_len * L, d_model)
        """
        h = self.fc1(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.ln(h)

        # reshape from (B, L, output_seq_len * d_model) to (B, L * output_seq_len, d_model)
        B, L, _ = h.shape
        h = h.view(B, L * self.output_seq_len, self.d_model)

        return h


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x, offset=0):
        """
        x: (B, L, d_model)
        offset: index offset
        """
        L = x.size(1)
        return x + self.pe[:, offset : offset + L]


class TemporalTransformer(nn.Module):
    """
    Transformer encoder over time.
    """

    def __init__(
        self,
        d_model,
        n_heads=8,
        num_layers=4,
        dim_feedforward=2048,
        dropout=0.1,
        max_len=512,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # (B, L, d_model)
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len + 1)  # +1 for CLS
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

    def forward(self, x):
        """
        x: (B, L, d_model)

        returns:
            cls_out: (B, d_model)
            all_tokens: (B, L+1, d_model)
        """
        B, L, D = x.shape

        # prepend CLS token
        cls = self.cls_token.expand(B, 1, D)  # (B, 1, D)
        x = torch.cat([cls, x], dim=1)        # (B, L+1, D)

        # add positional encodings (CLS at position 0)
        assert x.size(1) <= self.pos_encoding.pe.size(1), "Increase max_len for positional encoding!"
        x = self.pos_encoding(x, offset=0)

        # run transformer
        x = self.transformer(x) # (B, L+1, d_model)
        cls_out = x[:, 0, :]      # (B, d_model)
        return cls_out, x


class BrainToClipModel(nn.Module):
    """
    Full brain -> CLIP model.

    Input: PCA BOLD segments, shape (B, L, K)
    Output: unit-normalized CLIP embeddings, shape (B, pred_seq_len, d_clip)
    """

    def __init__(
        self,
        pca_dim,
        d_model=512,
        encoder_seq_len=2,
        pred_seq_len=10,
        d_clip=768,
        d_hidden_enc=1024,
        n_heads=8,
        num_layers=4,
        dim_feedforward=2048,
        dropout=0.1,
        max_len=512,
    ):
        super().__init__()
        self.encoder = BoldEncoderMLP(
            input_dim=pca_dim,
            output_seq_len=encoder_seq_len,
            d_model=d_model,
            d_hidden=d_hidden_enc,
            dropout=dropout,
        )
        self.temporal = TemporalTransformer(
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        
        self.pred_seq_len = pred_seq_len # store predicted sequence length (i.e. 10 or 77)
        self.d_clip = d_clip  # store clip embedding length (i.e. 768)

        # MLP head to produce CLIP embedding predictions (B, L, d_clip)
        self.to_clip = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_clip),
        )
        # Add a temporal pooling layer to map L -> pred_seq_len
        self.time_pool = nn.AdaptiveAvgPool1d(pred_seq_len)
        

    def forward(self, bold):
        """
        bold: (B, L, K)

        returns:
            \hat{Z}: (B, pred_seq_len, d_clip), unit-norm embeddings (normalized per-token)
        """
        
        h = self.encoder(bold) # (B, L * encoder_seq_len, d_model)
        _, all_tokens = self.temporal(h) # (B, L+1, d_model)
        tokens = all_tokens[:, 1:, :] # (B, L, d_model)
        z = self.to_clip(tokens)  # (B, L, d_clip)
        z = z.permute(0, 2, 1)    # (B, d_clip, L)
        z = self.time_pool(z)     # (B, d_clip, pred_seq_len)
        z = z.permute(0, 2, 1)    # (B, pred_seq_len, d_clip)

        # Note we don't normalize our predictions because the CLIP embeddings
        # we are predicting are not normalized (we compute loss on raw embeddings).

        return z
