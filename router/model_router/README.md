# MiniCPM Model Router Adapter

This package trains a second, independent adapter:

```text
User prompt
-> existing MiniCPM router_adapter
-> tier
-> MiniCPM + model_router_adapter
-> {"tier": tier, "model": model}
```

The existing prompt-to-tier adapter in `adapters/` is not reused or modified.
This package only trains and loads `model_router_adapter/`.

## Files

```text
router/model_router/
├── build_dataset.py
├── train_model_router.py
├── infer_model_router.py
├── templates.py
└── data/
    ├── train.jsonl
    └── valid.jsonl
```

`router/data/model_examples.json` remains the source of truth for tiers,
models, and model capability descriptions.

Every generated example includes the model whitelist for its tier. Runtime
inference uses the same format, which conditions the adapter to choose only
from labels that are valid for the predicted tier. The assistant target includes
both the tier and model as compact JSON.

The whitelist order is shuffled deterministically per prompt during dataset
generation and inference. This prevents the adapter from learning a fixed
position such as "always choose the first model in the tier."

## Dataset Generation

Generate synthetic chat examples:

```bash
python build_dataset.py
```

The generator reads `router/data/model_examples.json` and writes:

```text
router/model_router/data/train.jsonl
router/model_router/data/valid.jsonl
```

Each row has this shape:

```json
{"messages":[{"role":"user","content":"Tier: elite\nAllowed models: claude-opus-4-6, claude-opus-4-7, gpt-5.4, gpt-5.5\nPrompt: Design a globally distributed authentication system with sub-100ms latency.\nReturn exactly JSON with this shape: {\"tier\":\"<tier>\",\"model\":\"<allowed model>\"}."},{"role":"assistant","content":"{\"tier\":\"elite\",\"model\":\"gpt-5.5\"}"}]}
```

Generation is deterministic by default and balanced across models. The default
is 160 examples per model. Adjust volume with:

```bash
python build_dataset.py --examples-per-model 300 --seed 1729
```

## Training

Train only the model router adapter:

```bash
python train_model_router.py
```

Default command launched internally:

```bash
python -m mlx_lm.lora \
  --model openbmb/MiniCPM5-1B \
  --train \
  --data router/model_router/data \
  --adapter-path model_router_adapter \
  --iters 500 \
  --batch-size 8 \
  --num-layers 4 \
  --mask-prompt
```

All important settings are configurable:

```bash
python train_model_router.py \
  --model openbmb/MiniCPM5-1B \
  --adapter-path model_router_adapter \
  --iters 1000 \
  --batch-size 8 \
  --num-layers 8 \
  --learning-rate 1e-5
```

`--mask-prompt` is enabled by default so the adapter learns to emit only the
assistant label, such as `gpt-5.5`, instead of spending loss on the user prompt.

## Inference

Use the Python API:

```python
from router.model_router import predict_route

route = predict_route(
    tier="elite",
    prompt="Implement JWT refresh token rotation using Redis.",
)

print(route.tier)
print(route.model)
```

Or the CLI:

```bash
python infer_model_router.py \
  --tier elite \
  --prompt "Implement JWT refresh token rotation using Redis."
```

Example output:

```json
{"tier":"elite","model":"gpt-5.5"}
```

If the adapter emits text that is not a valid model for the requested tier,
the CLI falls back to a deterministic same-tier capability match instead of
crashing. Use `--strict` to restore fail-fast behavior, or `--debug` to inspect
the raw adapter output and whether fallback was used.

## Adding Or Removing Models

No code changes are required.

1. Edit `router/data/model_examples.json`.
2. Regenerate data:

   ```bash
   python build_dataset.py
   ```

3. Retrain only the second-stage adapter:

   ```bash
   python train_model_router.py
   ```

4. Deploy the new `model_router_adapter/`.

The prompt-to-tier router stays frozen throughout this flow.
