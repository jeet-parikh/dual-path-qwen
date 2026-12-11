"""Save a copy of a Hugging Face Qwen model that keeps only its first k decoder layers (for the vLLM
executor in serve_bench.py: vLLM refuses checkpoints with weights for layers it did not build).

Keeps embeddings, layers 0..k-1 and the final norm (so the output is the normed layer-k hidden state,
our feature definition); sets num_hidden_layers=k. Tokenizer files are copied unchanged.
Usage: python src/truncate_model.py --model Qwen/Qwen3-1.7B --k 16 [--out outputs/truncated/Qwen3-1.7B-k16]
No GPU needed.
"""

import argparse
import json
import os
import re
import shutil

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", default=None, help="default: outputs/truncated/<model>-k<k>")
    args = parser.parse_args()
    out = args.out or os.path.join("outputs/truncated", f"{args.model.split('/')[-1]}-k{args.k}")
    src = snapshot_download(args.model, local_files_only=True)
    os.makedirs(out, exist_ok=True)

    tensors = {}
    for f in sorted(os.listdir(src)):
        if f.endswith(".safetensors"):
            for name, t in load_file(os.path.join(src, f)).items():
                m = re.match(r"model\.layers\.(\d+)\.", name)
                if m is None or int(m.group(1)) < args.k:
                    tensors[name] = t
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})

    config = json.load(open(os.path.join(src, "config.json")))
    config["num_hidden_layers"] = args.k
    if config.get("max_window_layers", 0) > args.k:
        config["max_window_layers"] = args.k
    if isinstance(config.get("layer_types"), list):
        config["layer_types"] = config["layer_types"][:args.k]
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    for f in os.listdir(src):
        if f.startswith(("tokenizer", "vocab", "merges", "generation_config")):
            shutil.copy(os.path.join(src, f), out)
    layers = {int(m.group(1)) for n in tensors if (m := re.match(r"model\.layers\.(\d+)\.", n))}
    print(f"Saved {out}: {len(tensors)} tensors, layers {min(layers)}-{max(layers)}, "
          f"{sum(t.numel() for t in tensors.values()) / 1e6:.0f}M parameters")


if __name__ == "__main__":
    main()
