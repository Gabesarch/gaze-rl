This project is a cleaned fork of the original veRL project to study reasoning in vision-language models.

## Requirements

* Python >= 3.9
* transformers >= 4.51.0
* flash-attn >= 2.4.3
* vllm >= 0.8.3

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Gabesarch/reason-vlm.git
cd reason-vlm
```

### Environment Setup

```bash
conda create -n reason-vlm python=3.10
conda activate reason-vlm
pip install uv
uv pip install -e .
pip3 install vllm==0.8.3
uv pip install flash-attn --no-build-isolation
uv pip install deepspeed
uv pip install qwen-vl-utils
```

---

## Data Setup

---

## FAQ

### Q: I’m getting the error `KeyError: 'visual.patch_embed.proj.weight'`. What should I do?

This error typically indicates a version mismatch between the model and the installed `transformers` library. To resolve it, downgrade your `transformers` version to:

```bash
pip install transformers==4.51.0
```

### Q: I'm getting the error `ImportError: .../flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so: undefined symbol: ...`. What should I do?

This indicates a problem with flash attention version compilation. To resolve, compile with an alternate flash attention version:

```bash
pip install flash-attn==2.5.1.post1 --no-build-isolation
```


