"""Conditional iterative masked generation of drum grids (MaskGIT / masked discrete diffusion family).

data.py    grid shards (docs/grid_format.md): lazy npz loader, tag encoding, synthetic shard generator
model.py   bidirectional Transformer over 192 steps with field-specific tag prefix tokens
loss.py    training corruption (masking, tag dropout) and the masked loss
sample.py  one_pass / random / confidence / balanced samplers with inpainting and classifier-free guidance
export.py  grid -> MIDI / AMT kit events (what metrics.py scores)
"""
