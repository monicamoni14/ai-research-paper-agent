import math

import torch
import torch.nn as nn


# ============================================================
# 1. POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_seq_len=5000, dropout=0.1):

        super().__init__()

        self.dropout = nn.Dropout(dropout)

        position = torch.arange(
            max_seq_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_seq_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)

        # Handle both even and odd d_model values.
        odd_dimensions = pe[:, 1::2].shape[1]

        pe[:, 1::2] = torch.cos(
            position * div_term[:odd_dimensions]
        )

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        seq_len = x.size(1)

        if seq_len > self.pe.size(1):

            raise ValueError(
                "Input sequence exceeds maximum positional encoding length."
            )

        x = x + self.pe[:, :seq_len, :].to(dtype=x.dtype)

        return self.dropout(x)


# ============================================================
# 2. MULTI-HEAD ATTENTION
# ============================================================

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        dropout=0.1
    ):

        super().__init__()

        if d_model % num_heads != 0:

            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)

        self.key = nn.Linear(d_model, d_model)

        self.value = nn.Linear(d_model, d_model)

        self.output = nn.Linear(d_model, d_model)

        self.attention_dropout = nn.Dropout(dropout)

    # --------------------------------------------------------
    # Split embedding dimensions into multiple attention heads
    # --------------------------------------------------------

    def split_heads(self, x):

        batch_size, seq_len, _ = x.shape

        x = x.reshape(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_size
        )

        return x.transpose(1, 2)

    # --------------------------------------------------------
    # Combine multiple attention heads
    # --------------------------------------------------------

    def combine_heads(self, x):

        batch_size, _, seq_len, _ = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.reshape(
            batch_size,
            seq_len,
            self.d_model
        )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    def forward(self, x, mask=None):

        # Input shape:
        # (batch_size, seq_len, d_model)

        q = self.query(x)

        k = self.key(x)

        v = self.value(x)

        # Split into attention heads

        q = self.split_heads(q)

        k = self.split_heads(k)

        v = self.split_heads(v)

        # Scaled dot-product attention

        attention_scores = torch.matmul(
            q,
            k.transpose(-2, -1)
        )

        # Correct scaling: sqrt(head_size), not sqrt(d_model)

        attention_scores = attention_scores / math.sqrt(
            self.head_size
        )

        # Apply attention mask.
        # True or 1 means attention is allowed.
        # False or 0 means attention is blocked.

        if mask is not None:

            if mask.dtype != torch.bool:

                mask = mask != 0

            if mask.dim() == 2:

                # (seq_len, seq_len)
                mask = mask.unsqueeze(0).unsqueeze(0)

            elif mask.dim() == 3:

                # (batch_size, seq_len, seq_len)
                mask = mask.unsqueeze(1)

            elif mask.dim() != 4:

                raise ValueError(
                    "Mask must have 2, 3 or 4 dimensions."
                )

            mask = mask.to(
                device=attention_scores.device
            )

            attention_scores = attention_scores.masked_fill(
                ~mask,
                float("-inf")
            )

        # Calculate attention probabilities

        attention_weights = torch.softmax(
            attention_scores,
            dim=-1
        )

        # Avoid NaNs when an entire query row is masked.

        attention_weights = torch.nan_to_num(
            attention_weights,
            nan=0.0
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # Apply attention weights to values

        attention_output = torch.matmul(
            attention_weights,
            v
        )

        # Combine attention heads

        attention_output = self.combine_heads(
            attention_output
        )

        # Final linear projection

        attention_output = self.output(
            attention_output
        )

        return attention_output


# ============================================================
# 3. POSITION-WISE FEED-FORWARD NETWORK
# ============================================================

class FeedForward(nn.Module):

    def __init__(
        self,
        d_model,
        d_ff=None,
        dropout=0.1
    ):

        super().__init__()

        if d_ff is None:

            d_ff = 4 * d_model

        self.network = nn.Sequential(

            nn.Linear(d_model, d_ff),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(d_ff, d_model)

        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# 4. TRANSFORMER ENCODER LAYER
# ============================================================

class TransformerLayer(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff=None,
        dropout=0.1
    ):

        super().__init__()

        self.attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        self.norm1 = nn.LayerNorm(d_model)

        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)

        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        # Multi-head self-attention

        attention_output = self.attention(
            x,
            mask
        )

        # First residual connection and normalization

        x = self.norm1(
            x + self.dropout1(attention_output)
        )

        # Feed-forward network

        ff_output = self.feed_forward(x)

        # Second residual connection and normalization

        x = self.norm2(
            x + self.dropout2(ff_output)
        )

        return x


# ============================================================
# 5. TRANSFORMER ENCODER
# ============================================================

class Transformer(nn.Module):

    def __init__(
        self,
        d_model,
        num_layers,
        num_heads,
        d_ff=None,
        dropout=0.1,
        max_seq_len=5000
    ):

        super().__init__()

        if num_layers <= 0:

            raise ValueError(
                "num_layers must be greater than zero."
            )

        self.d_model = d_model

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout
        )

        self.layers = nn.ModuleList([

            TransformerLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            )

            for _ in range(num_layers)

        ])

    def forward(self, x, mask=None):

        # Add positional information

        output = self.positional_encoding(x)

        # Pass through encoder layers

        for layer in self.layers:

            output = layer(
                output,
                mask
            )

        return output


# ============================================================
# 6. TESTING THE TRANSFORMER
# ============================================================

def main():

    print("Starting Transformer Encoder Test...")

    # Model configuration

    batch_size = 2

    seq_len = 8

    d_model = 128

    num_heads = 8

    num_layers = 6

    d_ff = 512

    # Create dummy input

    dummy_input = torch.randn(
        batch_size,
        seq_len,
        d_model
    )

    # Initialize Transformer

    transformer = Transformer(
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        dropout=0.1
    )

    # Evaluation mode disables dropout

    transformer.eval()

    # Forward pass without gradient calculation

    with torch.no_grad():

        output = transformer(dummy_input)

    # Check output dimensions

    expected_shape = (
        batch_size,
        seq_len,
        d_model
    )

    assert output.shape == expected_shape, (
        f"Expected {expected_shape}, got {output.shape}"
    )

    # Check numerical stability

    assert torch.isfinite(output).all(), (
        "Output contains NaN or infinite values."
    )

    print("\nBasic Transformer test passed!")

    print("Input shape:", dummy_input.shape)

    print("Output shape:", output.shape)

    # --------------------------------------------------------
    # Test attention masking
    # --------------------------------------------------------

    mask = torch.ones(
        batch_size,
        seq_len,
        seq_len,
        dtype=torch.bool
    )

    # Block attention to the final key position

    mask[:, :, -1] = False

    with torch.no_grad():

        masked_output = transformer(
            dummy_input,
            mask
        )

    assert masked_output.shape == expected_shape

    assert torch.isfinite(masked_output).all()

    print("\nAttention mask test passed!")

    # --------------------------------------------------------
    # Test invalid model configuration
    # --------------------------------------------------------

    try:

        MultiHeadAttention(
            d_model=128,
            num_heads=7
        )

    except ValueError:

        print("\nInvalid head configuration test passed!")

    else:

        raise AssertionError(
            "Invalid attention configuration was accepted."
        )

    print("\nAll basic tests passed!")


# ============================================================
# 7. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()