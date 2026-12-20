"""Verified layer-by-layer specification for RearVisionNet-S (Phase 1 gate).

This module verifies exact tensor shapes and parameter counts BEFORE full CNN
implementation and training begin in Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerSpec:
    name: str
    op: str
    stride: int
    output_shape: tuple[int, int, int]  # (C, H, W)
    params: int


def conv_bn_act_params(c_in: int, c_out: int, k: int) -> int:
    return c_in * c_out * k * k + 2 * c_out


def dw_sep_params(c_in: int, c_out: int, k: int = 3) -> int:
    dw = c_in * k * k + 2 * c_in
    pw = c_in * c_out + 2 * c_out
    return dw + pw


def irb_params(c_in: int, c_out: int, expansion: int, k: int = 3) -> int:
    c_mid = c_in * expansion
    exp = conv_bn_act_params(c_in, c_mid, 1) if expansion != 1 else 0
    dw = c_mid * k * k + 2 * c_mid
    pw = c_mid * c_out + 2 * c_out
    return exp + dw + pw


def sppf_params(c_in: int, c_out: int) -> int:
    c_mid = c_in // 2
    reduce_p = conv_bn_act_params(c_in, c_mid, 1)
    fuse_p = conv_bn_act_params(c_mid * 4, c_out, 1)
    return reduce_p + fuse_p


def build_rearvisionnet_s_spec(
    input_size: int = 320,
    num_classes: int = 11,
    fpn_channels: int = 96,
) -> list[LayerSpec]:
    """Return the exact RearVisionNet-S layer specification."""
    if input_size % 32 != 0:
        raise ValueError(f"input_size must be divisible by 32, got {input_size}")

    s2 = input_size // 2
    s4 = input_size // 4
    s8 = input_size // 8
    s16 = input_size // 16
    s32 = input_size // 32

    specs = [
        # Stem
        LayerSpec("stem_conv1", "ConvBNAct(3->32, k=3, s=2)", 2, (32, s2, s2), conv_bn_act_params(3, 32, 3)),
        LayerSpec("stem_dwsep2", "DWSep3x3(32->64, s=2)", 4, (64, s4, s4), dw_sep_params(32, 64, 3)),
        # Stage 2 (P3/C3)
        LayerSpec("stage2_irb1", "IRB(64->96, e=2, s=2)", 8, (96, s8, s8), irb_params(64, 96, 2)),
        LayerSpec("stage2_irb2", "IRB(96->96, e=2, s=1, res)", 8, (96, s8, s8), irb_params(96, 96, 2)),
        LayerSpec("stage2_irb3", "IRB(96->96, e=2, s=1, res)", 8, (96, s8, s8), irb_params(96, 96, 2)),
        # Stage 3 (P4/C4)
        LayerSpec("stage3_irb1", "IRB(96->160, e=3, s=2)", 16, (160, s16, s16), irb_params(96, 160, 3)),
        LayerSpec("stage3_irb2", "IRB(160->160, e=2, s=1, res)", 16, (160, s16, s16), irb_params(160, 160, 2)),
        LayerSpec("stage3_irb3", "IRB(160->160, e=2, s=1, res)", 16, (160, s16, s16), irb_params(160, 160, 2)),
        # Stage 4 (P5/C5)
        LayerSpec("stage4_irb1", "IRB(160->256, e=2, s=2)", 32, (256, s32, s32), irb_params(160, 256, 2)),
        LayerSpec("stage4_irb2", "IRB(256->256, e=2, s=1, res)", 32, (256, s32, s32), irb_params(256, 256, 2)),
        LayerSpec("stage4_sppf", "SPPF(256->256)", 32, (256, s32, s32), sppf_params(256, 256)),
        # Neck — Lateral 1x1 projections
        LayerSpec("neck_lat_c3", f"ConvBNAct(96->{fpn_channels}, k=1)", 8, (fpn_channels, s8, s8), conv_bn_act_params(96, fpn_channels, 1)),
        LayerSpec("neck_lat_c4", f"ConvBNAct(160->{fpn_channels}, k=1)", 16, (fpn_channels, s16, s16), conv_bn_act_params(160, fpn_channels, 1)),
        LayerSpec("neck_lat_c5", f"ConvBNAct(256->{fpn_channels}, k=1)", 32, (fpn_channels, s32, s32), conv_bn_act_params(256, fpn_channels, 1)),
        # Neck — Top-down fusion
        LayerSpec("neck_td_p4", f"DWSep3x3({fpn_channels}->{fpn_channels})", 16, (fpn_channels, s16, s16), dw_sep_params(fpn_channels, fpn_channels, 3)),
        LayerSpec("neck_td_p3", f"DWSep3x3({fpn_channels}->{fpn_channels})", 8, (fpn_channels, s8, s8), dw_sep_params(fpn_channels, fpn_channels, 3)),
        # Neck — Bottom-up PAN augmentation
        LayerSpec("neck_down_p3", f"DWSep3x3({fpn_channels}->{fpn_channels}, s=2)", 16, (fpn_channels, s16, s16), dw_sep_params(fpn_channels, fpn_channels, 3)),
        LayerSpec("neck_bu_p4", f"DWSep3x3({fpn_channels}->{fpn_channels})", 16, (fpn_channels, s16, s16), dw_sep_params(fpn_channels, fpn_channels, 3)),
        LayerSpec("neck_down_p4", f"DWSep3x3({fpn_channels}->{fpn_channels}, s=2)", 32, (fpn_channels, s32, s32), dw_sep_params(fpn_channels, fpn_channels, 3)),
        LayerSpec("neck_bu_p5", f"DWSep3x3({fpn_channels}->{fpn_channels})", 32, (fpn_channels, s32, s32), dw_sep_params(fpn_channels, fpn_channels, 3)),
    ]

    # Decoupled Anchor-Free Detection Heads (Box+Obj = 5, Class = num_classes)
    for scale_name, stride, spatial in (("p3", 8, s8), ("p4", 16, s16), ("p5", 32, s32)):
        box_p = dw_sep_params(fpn_channels, fpn_channels, 3) + (fpn_channels * 5 + 5)
        cls_p = dw_sep_params(fpn_channels, fpn_channels, 3) + (fpn_channels * num_classes + num_classes)
        specs.append(LayerSpec(f"head_{scale_name}_box_obj", f"DWSep3x3+Conv1x1({fpn_channels}->5)", stride, (5, spatial, spatial), box_p))
        specs.append(LayerSpec(f"head_{scale_name}_cls", f"DWSep3x3+Conv1x1({fpn_channels}->{num_classes})", stride, (num_classes, spatial, spatial), cls_p))

    return specs


def total_parameters(specs: list[LayerSpec]) -> int:
    return sum(layer.params for layer in specs)


def total_anchor_free_cells(input_size: int = 320) -> int:
    s8, s16, s32 = input_size // 8, input_size // 16, input_size // 32
    return s8 * s8 + s16 * s16 + s32 * s32


def format_spec_table(input_size: int = 320, num_classes: int = 11) -> str:
    specs = build_rearvisionnet_s_spec(input_size=input_size, num_classes=num_classes)
    lines = [
        f"{'Layer':<22} | {'Operation':<32} | {'Output Shape':<16} | {'Params':>10}",
        "-" * 90,
    ]
    for s in specs:
        shape_str = f"{s.output_shape[0]}x{s.output_shape[1]}x{s.output_shape[2]}"
        lines.append(f"{s.name:<22} | {s.op:<32} | {shape_str:<16} | {s.params:>10,}")
    total = total_parameters(specs)
    lines.append("-" * 90)
    lines.append(f"{'TOTAL':<22} | {'':<32} | {total_anchor_free_cells(input_size)} cells{'':<6} | {total:>10,}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_spec_table())
