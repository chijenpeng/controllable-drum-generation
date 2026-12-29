"""drumgen: tag-conditioned drum generation for multitrack MIDI.

data/       shared data pipeline: MIDI reading, windowing, drum tag labeller, prompts, dataset builders
ar/         autoregressive core shared by MIDI-LLM and AMT-Tag: vocabulary, backbone registry, sampler, trainer
midillm/    MIDI-LLM (Llama-3.2-1B MIDI model + LoRA)
amt/        AMT-Tag and AMT-CLaMP (Anticipatory Music Transformer + LoRA + tag prefix)
diffusion/  masked diffusion over a drum grid
parser.py   text request -> drum tags (Qwen3)
eval/       metrics and the evaluation protocols shared by the systems
paths.py    repository locations and their environment overrides
"""

__version__ = "0.1.0"
