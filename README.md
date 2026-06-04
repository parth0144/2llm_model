# MiniCPM Two-Adapter Router

This project routes one user prompt through two independent MiniCPM LoRA
adapters:

```text
User prompt
-> MiniCPM5-1B-4bit + adapters/
-> tier
-> MiniCPM5-1B-4bit + model_router_adapter/
-> {"tier": tier, "model": model}
```

The first adapter predicts the tier. The second adapter receives the predicted
tier, the original prompt, and the allowed model pool for that tier, then emits
the final tier/model JSON.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Full Automated Routing

Run the complete prompt -> tier -> model pipeline:

```bash
python3 route_prompt.py \
  --prompt "Implement JWT refresh token rotation using Redis."
```

Example output:

```json
{
  "prompt": "Implement JWT refresh token rotation using Redis.",
  "tier": "elite",
  "model": "gpt-5.5"
}
```

That command uses:

```text
--tier-adapter-path adapters
--model-router-adapter-path model_router_adapter
```

Debug the second stage with:

```bash
python3 route_prompt.py \
  --prompt "Implement JWT refresh token rotation using Redis." \
  --debug
```

## Model Router Adapter

The second adapter is trained from `router/data/model_examples.json`.

Regenerate its dataset:

```bash
python3 build_dataset.py
```

Retrain only the second adapter:

```bash
python3 train_model_router.py
```

This writes to `model_router_adapter/` and does not modify the existing
prompt-to-tier adapter in `adapters/`.

## Known-Tier Inference

If you already have a tier and only want to run the second adapter:

```bash
python3 infer_model_router.py \
  --tier elite \
  --prompt "Implement JWT refresh token rotation using Redis."
```

Output:

```json
{"tier":"elite","model":"gpt-5.5"}
```

## Legacy Semantic Router

The older embedding-based model selector is still available:

```bash
python3 build_index.py
python3 router_run.py \
  --tier elite \
  --prompt "Implement JWT refresh token rotation using Redis."
```

The default full pipeline in `route_prompt.py` now uses the two LoRA adapters,
not the embedding selector.
