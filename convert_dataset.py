import json

input_file = "data/eval.jsonl"
output_file = "data/eval_mlx.jsonl"

with open(input_file, "r", encoding="utf-8") as fin, \
     open(output_file, "w", encoding="utf-8") as fout:

    for line in fin:
        row = json.loads(line)

        converted = {
            "messages": [
                {
                    "role": "user",
                    "content": row["prompt"]
                },
                {
                    "role": "assistant",
                    "content": row["tier"]
                }
            ]
        }

        fout.write(json.dumps(converted) + "\n")

print(f"Converted dataset written to {output_file}")