"""
Sequence model architectures and temperature calibration for Sign2Voice.
"""

from __future__ import annotations

import keras
from keras import layers, regularizers


def build_bigru_baseline(
    seq_len: int,
    num_features: int,
    num_classes: int,
    l2_weight: float = 1e-4,
) -> keras.Model:
    """Model A: Clean Bidirectional GRU baseline with LayerNorm and dropout."""
    reg = regularizers.l2(l2_weight)
    inp = layers.Input(shape=(seq_len, num_features), name="sequence_input")
    x = layers.LayerNormalization()(inp)
    x = layers.SpatialDropout1D(0.15)(x)
    x = layers.Bidirectional(layers.GRU(96, return_sequences=True, kernel_regularizer=reg))(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Bidirectional(layers.GRU(96, return_sequences=False, kernel_regularizer=reg))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.30)(x)
    logits = layers.Dense(num_classes, name="logits")(x)
    return keras.Model(inp, logits, name="sign2voice_bigru_baseline")


def build_conv_bigru_attention(
    seq_len: int,
    num_features: int,
    num_classes: int,
    l2_weight: float = 1e-4,
) -> keras.Model:
    """
    Model B (Recommended): 1D-Conv temporal motif extractor + Bidirectional GRU +
    Temporal Attention Pooling. Outputs raw logits so temperature scaling can be applied
    cleanly on validation data.
    """
    reg = regularizers.l2(l2_weight)
    inp = layers.Input(shape=(seq_len, num_features), name="sequence_input")

    x = layers.LayerNormalization()(inp)
    x = layers.SpatialDropout1D(0.15)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="gelu", kernel_regularizer=reg)(x)
    x = layers.LayerNormalization()(x)
    x = layers.SpatialDropout1D(0.20)(x)

    x = layers.Conv1D(128, kernel_size=5, padding="same", activation="gelu", kernel_regularizer=reg)(x)
    x = layers.LayerNormalization()(x)

    x = layers.Bidirectional(layers.GRU(112, return_sequences=True, kernel_regularizer=reg))(x)
    x = layers.Dropout(0.30)(x)

    attn_scores = layers.Dense(1, name="attn_score")(x)
    attn_scores = layers.Reshape((-1,), name="attn_reshape")(attn_scores)
    attn_weights = layers.Softmax(axis=-1, name="attn_weights")(attn_scores)
    attn_pool = layers.Dot(axes=(1, 1), name="temporal_attention")([attn_weights, x])
    max_pool = layers.GlobalMaxPooling1D()(x)
    merged = layers.Concatenate()([attn_pool, max_pool])

    merged = layers.Dropout(0.35)(merged)
    merged = layers.Dense(160, activation="gelu", kernel_regularizer=reg)(merged)
    merged = layers.Dropout(0.30)(merged)
    logits = layers.Dense(num_classes, name="logits")(merged)
    return keras.Model(inp, logits, name="sign2voice_conv_bigru_attention")


def _conv1d_eca_block(
    x,
    dim: int,
    kernel_size: int,
    expand_ratio: int,
    drop_rate: float,
    reg,
    prefix: str,
    dilation_rate: int = 1,
):
    """Causal depthwise Conv1D + BatchNorm + Efficient Channel Attention (ECA) + residual."""
    skip = x
    expand_ch = dim * expand_ratio
    h = layers.Dense(expand_ch, activation="swish", kernel_regularizer=reg, name=f"{prefix}_expand")(x)
    h = layers.ZeroPadding1D(padding=(dilation_rate * (kernel_size - 1), 0), name=f"{prefix}_pad")(h)
    h = layers.DepthwiseConv1D(
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding="valid",
        use_bias=False,
        depthwise_regularizer=reg,
        name=f"{prefix}_dwconv",
    )(h)
    h = layers.BatchNormalization(momentum=0.95, name=f"{prefix}_bn")(h)

    # Pure built-in 1D Efficient Channel Attention (serializes without custom layers)
    eca = layers.GlobalAveragePooling1D(name=f"{prefix}_eca_gap")(h)
    eca = layers.Reshape((expand_ch, 1), name=f"{prefix}_eca_r1")(eca)
    eca = layers.Conv1D(
        1,
        kernel_size=5,
        padding="same",
        use_bias=False,
        activation="sigmoid",
        name=f"{prefix}_eca_conv",
    )(eca)
    eca = layers.Reshape((1, expand_ch), name=f"{prefix}_eca_r2")(eca)
    h = layers.Multiply(name=f"{prefix}_eca_mul")([h, eca])

    h = layers.Dense(dim, use_bias=True, kernel_regularizer=reg, name=f"{prefix}_proj")(h)
    if drop_rate > 0:
        h = layers.SpatialDropout1D(drop_rate, name=f"{prefix}_drop")(h)
    return layers.Add(name=f"{prefix}_add")([skip, h])


def _transformer_block(
    x,
    dim: int,
    num_heads: int,
    expand_ratio: int,
    drop_rate: float,
    reg,
    prefix: str,
):
    """Pre-norm Multi-Head Self-Attention + Swish FFN residual block."""
    h = layers.LayerNormalization(name=f"{prefix}_ln1")(x)
    h = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=dim // num_heads,
        dropout=drop_rate,
        kernel_regularizer=reg,
        name=f"{prefix}_mha",
    )(h, h)
    h = layers.Dropout(drop_rate, name=f"{prefix}_drop1")(h)
    x = layers.Add(name=f"{prefix}_add1")([x, h])

    f = layers.LayerNormalization(name=f"{prefix}_ln2")(x)
    f = layers.Dense(dim * expand_ratio, activation="swish", kernel_regularizer=reg, name=f"{prefix}_ffn1")(f)
    f = layers.Dense(dim, kernel_regularizer=reg, name=f"{prefix}_ffn2")(f)
    f = layers.Dropout(drop_rate, name=f"{prefix}_drop2")(f)
    return layers.Add(name=f"{prefix}_add2")([x, f])


def build_convformer(
    seq_len: int,
    num_features: int,
    num_classes: int,
    dim: int = 128,
    l2_weight: float = 1e-4,
) -> keras.Model:
    """
    Model C (hoyso48-inspired ConvFormer): Causal Depthwise Conv1D + Efficient Channel
    Attention (ECA) macro blocks interleaved with Multi-Head Self-Attention and dual
    Avg+Max pooling. Built purely from standard Keras layers for clean .keras reload.
    """
    reg = regularizers.l2(l2_weight)
    inp = layers.Input(shape=(seq_len, num_features), name="sequence_input")

    x = layers.LayerNormalization(name="stem_ln")(inp)
    x = layers.SpatialDropout1D(0.15, name="stem_drop")(x)
    x = layers.Dense(dim, use_bias=False, kernel_regularizer=reg, name="stem_proj")(x)
    x = layers.BatchNormalization(momentum=0.95, name="stem_bn")(x)

    x = _conv1d_eca_block(x, dim=dim, kernel_size=9, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b1_c1", dilation_rate=1)
    x = _conv1d_eca_block(x, dim=dim, kernel_size=9, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b1_c2", dilation_rate=1)
    x = _transformer_block(x, dim=dim, num_heads=4, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b1_tr")

    x = _conv1d_eca_block(x, dim=dim, kernel_size=9, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b2_c1", dilation_rate=2)
    x = _conv1d_eca_block(x, dim=dim, kernel_size=9, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b2_c2", dilation_rate=2)
    x = _transformer_block(x, dim=dim, num_heads=4, expand_ratio=2, drop_rate=0.20, reg=reg, prefix="b2_tr")

    avg_pool = layers.GlobalAveragePooling1D(name="head_gap")(x)
    max_pool = layers.GlobalMaxPooling1D(name="head_gmp")(x)
    merged = layers.Concatenate(name="head_concat")([avg_pool, max_pool])
    merged = layers.Dropout(0.45, name="head_drop1")(merged)
    merged = layers.Dense(160, activation="swish", kernel_regularizer=reg, name="head_dense")(merged)
    merged = layers.Dropout(0.35, name="head_drop2")(merged)
    logits = layers.Dense(num_classes, name="logits")(merged)
    return keras.Model(inp, logits, name="sign2voice_convformer")
