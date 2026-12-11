"""Serving benchmark: one shared Qwen3-1.7B (fast path = its first k layers) vs. two separate models,
with Hugging Face (current code) and with vLLM. Measures real inference stats, not FLOP estimates.

Setups (--setup):
  hf_shared   A. today's system: one Qwen3-1.7B in one process; layers 1-k + head act, the full model plans.
              One model = one lock: a planner call blocks every robot's next move.
  hf_split    B. Qwen3-1.7B planner + a separate executor model (default Qwen3-0.6B, first k layers), both
              loaded in this process, one lock each (they can overlap on the GPU).
  vllm_dup    C. two vLLM servers on the same GPU: planner Qwen3-1.7B + a second copy of Qwen3-1.7B cut to
              k layers as executor. (vLLM cannot serve an early exit and full generation from one copy of
              the weights without a custom model, so the shared design costs a duplicate here.)
  vllm_split  D. two vLLM servers: planner Qwen3-1.7B + Qwen3-0.6B cut to k layers as executor.

Workload (replay, no simulator; success rates are already measured): multi-step instructions from the
chain test set. Each robot works through its instructions: for every instruction step, one reasoning
planner call (thinking mode, same prompt as chain_planner.py), then --steps-per-segment fast-path steps
(default 37 = 93 env steps / 2.5 planner calls per instruction, the measured averages) with the hand
moving toward the place. --robots robots run at once (threads), each a closed loop: an action is only
requested after the previous one returned, like a real robot.

Executor on vLLM: the model is loaded with only its first k layers (hf_overrides num_hidden_layers=k),
run as a pooling model returning the last token's hidden state without L2-normalisation. Qwen3's final
RMSNorm is still applied, which matches our feature definition (qwen.py). --check-features compares these
features with the Hugging Face fast path on 16 prompts and aborts if the cosine similarity is below 0.99.

Metrics per run: executor latency (median, p95), longest wait between two consecutive actions of one
robot within an instruction step ("reflex stall"), planner seconds and tokens per call, seconds per
instruction, instructions per minute, peak GPU memory (nvidia-smi).

Usage:
  python src/serve_bench.py --setup hf_shared --robots 1 --instructions 8
  python src/serve_bench.py --setup vllm_split --robots 16 --instructions 16 --check-features
  python src/serve_bench.py --summarize          table of every result in --out-dir
Needs a GPU. The vLLM setups launch two `vllm serve` processes (from --vllm, ideally a separate conda
env so installing vLLM cannot break dpq's torch); flag names differ between vLLM versions, see --exec-flags.
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
import warnings

import numpy as np

from chain import TASK, place_xyz, with_target
from chain_planner import START, chain_messages, hand_before, load_chains
from common import obs_to_prompt

warnings.filterwarnings("ignore")
PLANNER_MAX_TOKENS = 3072  # same budget as chain_planner.py / compute_cost.py


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------

def executor_prompts(chain, seg, n_steps):
    """Fast-path prompts for one instruction step: the hand moves in a straight line toward the place."""
    start = hand_before(chain, seg)
    target = place_xyz(chain["places"][seg], chain["markers"], START)
    obs = np.zeros(39)
    obs[3] = 1.0
    prompts = []
    for t in range(n_steps):
        obs[0:3] = start + (target - start) * (t / max(n_steps - 1, 1))
        prompts.append(obs_to_prompt(with_target(obs, target), TASK))
    return prompts


def planner_prompt(tok, chain, seg):
    return tok.apply_chat_template(chain_messages(chain, seg, hand_before(chain, seg)), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)


def run_robot(backend, tok, chains, steps_per_segment, rec):
    """One robot: instructions one after another; per step one planner call, then the fast-path steps."""
    for chain in chains:
        t_instr = time.perf_counter()
        for seg in range(len(chain["steps"])):
            t0 = time.perf_counter()
            n_tok = backend.plan(planner_prompt(tok, chain, seg))
            rec["plan_s"].append(time.perf_counter() - t0)
            rec["plan_tokens"].append(n_tok)
            last = None
            for p in executor_prompts(chain, seg, steps_per_segment):
                t0 = time.perf_counter()
                backend.act(p)
                done = time.perf_counter()
                rec["act_ms"].append((done - t0) * 1000)
                if last is not None:
                    rec["gap_ms"].append((done - last) * 1000)
                last = done
        rec["instr_s"].append(time.perf_counter() - t_instr)


def run_workload(backend, tok, chains, robots, steps_per_segment):
    recs = [{"plan_s": [], "plan_tokens": [], "act_ms": [], "gap_ms": [], "instr_s": []} for _ in range(robots)]
    threads = [threading.Thread(target=run_robot, args=(backend, tok, chains[i::robots], steps_per_segment, recs[i]))
               for i in range(robots)]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    merged = {k: [v for r in recs for v in r[k]] for k in recs[0]}
    return merged, wall


def summarize_run(m, wall):
    q = lambda xs, p: float(np.percentile(xs, p)) if xs else None
    return {
        "executor_ms_median": q(m["act_ms"], 50), "executor_ms_p95": q(m["act_ms"], 95),
        "reflex_stall_ms_max": max(m["gap_ms"]) if m["gap_ms"] else None,
        "reflex_gap_ms_p99": q(m["gap_ms"], 99),
        "planner_s_mean": float(np.mean(m["plan_s"])), "planner_tokens_mean": float(np.mean(m["plan_tokens"])),
        "planner_tokens_per_s": float(np.sum(m["plan_tokens"]) / np.sum(m["plan_s"])),
        "instruction_s_mean": float(np.mean(m["instr_s"])), "instructions": len(m["instr_s"]),
        "planner_calls": len(m["plan_s"]), "executor_steps": len(m["act_ms"]),
        "wall_s": wall, "instructions_per_min": 60 * len(m["instr_s"]) / wall,
    }


class GpuMemory:
    """Samples total used GPU memory with nvidia-smi in the background; .peak_mb after stop()."""

    def __init__(self, every=0.5):
        self.every, self.peak_mb, self._stop = every, 0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.peak_mb = max(self.peak_mb, int(out.split()[0]))
            except Exception:
                pass
            self._stop.wait(self.every)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join()


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def load_head_or_random(path, dim, device):
    """The trained 54-class head if it exists; otherwise a random head of the same shape (same timing)."""
    import torch
    from train_heads import make_head
    if path and os.path.exists(path):
        ckpt = torch.load(path, weights_only=False)
        if len(ckpt["mean"]) == dim:
            head = make_head(ckpt["kind"], dim).to(device).eval()
            head.load_state_dict(ckpt["state_dict"])
            mean, std = torch.tensor(ckpt["mean"], device=device), torch.tensor(ckpt["std"], device=device)
            return lambda f: head((f - mean) / std).argmax(-1), True
    head = make_head("mlp", dim).to(device).eval()
    return lambda f: head(f).argmax(-1), False


class HFBackend:
    """Hugging Face models in this process. shared=True: one model and one lock for both paths."""

    def __init__(self, planner, executor, k, head_path, shared):
        import torch
        from qwen import fast_features, load_qwen
        self.torch, self.fast_features, self.k = torch, fast_features, k
        self.ptok, self.pmodel = load_qwen(planner)
        if shared:
            self.etok, self.emodel = self.ptok, self.pmodel
        else:
            self.etok, self.emodel = load_qwen(executor)
        self.plock = threading.Lock()
        self.elock = self.plock if shared else threading.Lock()
        self.head, self.head_trained = load_head_or_random(head_path, self.emodel.config.hidden_size,
                                                           self.emodel.device)

    def act(self, prompt):
        with self.elock, self.torch.no_grad():
            f = self.fast_features(self.emodel, self.etok, [prompt], self.k)
            int(self.head(f)[0])  # .item() waits for the GPU

    def plan(self, prompt):
        with self.plock, self.torch.no_grad():
            batch = self.ptok([prompt], return_tensors="pt").to(self.pmodel.device)
            out = self.pmodel.generate(**batch, max_new_tokens=PLANNER_MAX_TOKENS, do_sample=False)
            return int(out.shape[1] - batch.input_ids.shape[1])

    def close(self):
        pass


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class VLLMBackend:
    """Two `vllm serve` processes on this GPU: a generating planner and a k-layer pooling executor."""

    def __init__(self, planner, executor, k, head_path, args):
        import torch
        self.torch, self.planner, self.executor = torch, planner, executor
        self.purl = f"http://127.0.0.1:{args.port}"
        self.eurl = f"http://127.0.0.1:{args.port + 1}"
        exec_flags = json.loads(args.exec_flags.replace("{k}", str(k)))
        # vLLM >= 0.35 refuses a checkpoint with weights for layers it did not build, so the executor is
        # served from a copy that only holds layers 0..k-1 (src/truncate_model.py), under the hub name.
        exec_dir = args.exec_dir.format(name=executor.split("/")[-1], k=k)
        if os.path.isdir(exec_dir):
            exec_model, exec_flags = exec_dir, exec_flags + ["--served-model-name", executor]
        else:
            exec_model = executor
            print(f"No truncated executor at {exec_dir} (run src/truncate_model.py); serving {executor}", flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        self.procs = []
        try:
            for name, model, port, mem, extra in [
                    ("planner", planner, args.port, args.planner_mem, ["--max-model-len", "8192"]),
                    ("executor", exec_model, args.port + 1, args.executor_mem,
                     ["--max-model-len", "512"] + exec_flags)]:
                cmd = [args.vllm, "serve", model, "--port", str(port), "--dtype", "bfloat16",
                       "--gpu-memory-utilization", str(mem)] + extra
                log = open(os.path.join(args.out_dir, f"vllm_{args.setup}_{name}.log"), "w")
                print("launching:", " ".join(cmd), flush=True)
                self.procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
                self._wait(f"http://127.0.0.1:{port}", name, args.out_dir)  # one at a time: memory profiling
            dim = len(self.features("Task: warm-up."))
        except BaseException:
            self.close()  # don't leave a server holding the port and GPU memory for the next run
            raise
        self.head, self.head_trained = load_head_or_random(head_path, dim, "cpu")

    def _wait(self, url, name, out_dir, limit=900):
        t0 = time.time()
        while time.time() - t0 < limit:
            if any(p.poll() is not None for p in self.procs):
                raise RuntimeError(f"vLLM {name} server exited; see {out_dir}/vllm_*_{name}.log")
            try:
                urllib.request.urlopen(url + "/health", timeout=2)
                print(f"vLLM {name} ready after {time.time() - t0:.0f}s", flush=True)
                return
            except Exception:
                time.sleep(3)
        raise RuntimeError(f"vLLM {name} server not ready after {limit}s")

    def features(self, prompt):
        r = post(self.eurl + "/v1/embeddings", {"model": self.executor, "input": [prompt], "encoding_format": "float"})
        return r["data"][0]["embedding"]

    def act(self, prompt):
        f = self.torch.tensor([self.features(prompt)], dtype=self.torch.float32)
        int(self.head(f)[0])

    def plan(self, prompt):
        r = post(self.purl + "/v1/completions", {"model": self.planner, "prompt": prompt,
                                                 "max_tokens": PLANNER_MAX_TOKENS, "temperature": 0})
        return int(r["usage"]["completion_tokens"])

    def close(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()


def check_features(backend, executor, k, prompts, force):
    """vLLM k-layer features vs. the Hugging Face fast path (qwen.fast_features), on the same prompts."""
    import torch
    from qwen import fast_features, load_qwen
    tok, model = load_qwen(executor)
    with torch.no_grad():
        hf = fast_features(model, tok, prompts, k).cpu()
    vl = torch.tensor([backend.features(p) for p in prompts], dtype=torch.float32)
    cos = torch.nn.functional.cosine_similarity(hf, vl, dim=-1)
    rel = ((hf - vl).norm(dim=-1) / hf.norm(dim=-1))
    print(f"feature check ({executor}, k={k}, {len(prompts)} prompts): cosine min {cos.min():.4f} "
          f"mean {cos.mean():.4f}; relative L2 error mean {rel.mean():.3f}", flush=True)
    del model
    torch.cuda.empty_cache()
    if cos.min() < 0.99 and not force:
        raise SystemExit("vLLM features do not match the HF fast path (cosine < 0.99): fix --exec-flags "
                         "(pooling type LAST, normalize false, num_hidden_layers) before trusting any number.")
    return {"cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()), "rel_l2_mean": float(rel.mean())}


# ---------------------------------------------------------------------------

def summarize_dir(out_dir):
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "*_r*.json")))]
    print(f"{'setup':<12}{'robots':>7}{'exec ms':>9}{'p95':>7}{'stall ms':>10}{'plan s':>8}{'tok/call':>9}"
          f"{'tok/s':>7}{'s/instr':>9}{'instr/min':>10}{'GPU GB':>8}")
    for r in rows:
        s = r["stats"]
        print(f"{r['setup']:<12}{r['robots']:>7}{s['executor_ms_median']:>9.1f}{s['executor_ms_p95']:>7.1f}"
              f"{s['reflex_stall_ms_max']:>10.0f}{s['planner_s_mean']:>8.1f}{s['planner_tokens_mean']:>9.0f}"
              f"{s['planner_tokens_per_s']:>7.0f}{s['instruction_s_mean']:>9.1f}{s['instructions_per_min']:>10.2f}"
              f"{r['gpu_peak_mb'] / 1024:>8.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", choices=["hf_shared", "hf_split", "vllm_dup", "vllm_split"])
    parser.add_argument("--summarize", action="store_true", help="print a table of results in --out-dir and exit")
    parser.add_argument("--planner", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--split-executor", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--head", default=None, help="executor head .pt (default: chain-d1 head of the executor model)")
    parser.add_argument("--test", default="outputs/chain_test")
    parser.add_argument("--robots", type=int, default=1)
    parser.add_argument("--instructions", type=int, default=8, help="total instructions, split across robots")
    parser.add_argument("--steps-per-segment", type=int, default=37)
    parser.add_argument("--check-features", action="store_true", help="vLLM setups: compare features with HF first")
    parser.add_argument("--force", action="store_true", help="continue even if the feature check fails")
    parser.add_argument("--vllm", default="vllm", help="vllm executable (e.g. from a separate conda env)")
    parser.add_argument("--port", type=int, default=8100, help="planner port; executor uses port+1")
    parser.add_argument("--planner-mem", type=float, default=0.45, help="--gpu-memory-utilization, planner server")
    parser.add_argument("--executor-mem", type=float, default=0.25, help="--gpu-memory-utilization, executor server")
    parser.add_argument("--exec-flags", default=json.dumps(
        ["--runner", "pooling", "--convert", "embed",
         "--hf-overrides", json.dumps({"num_hidden_layers": "{k}"}).replace('"{k}"', "{k}"),
         "--pooler-config", json.dumps({"pooling_type": "LAST", "use_activation": False})]),
        help="JSON list of extra flags for the executor server; {k} is replaced by --k. Older vLLM: "
             "'--task embed' and '--override-pooler-config' instead of '--runner/--convert' and '--pooler-config'. "
             "vLLM >= 0.35 rejects 'normalize' in the pooler config; 'use_activation': false turns off L2 normalisation.")
    parser.add_argument("--exec-dir", default="outputs/truncated/{name}-k{k}",
                        help="vLLM executor: local copy with only layers 0..k-1 (src/truncate_model.py)")
    parser.add_argument("--out-dir", default="outputs/serve_bench")
    args = parser.parse_args()
    if args.summarize:
        return summarize_dir(args.out_dir)
    if not args.setup:
        parser.error("--setup is required (or --summarize)")
    os.makedirs(args.out_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.planner)
    chains = load_chains(args.test, args.instructions)
    executor = args.planner if args.setup in ("hf_shared", "vllm_dup") else args.split_executor
    head = args.head or os.path.join("outputs/heads", executor.split("/")[-1] + "-chain-d1", f"mlp_layer{args.k}.pt")

    mem = GpuMemory().start()
    feature_check = None
    if args.setup.startswith("hf"):
        backend = HFBackend(args.planner, executor, args.k, head, shared=args.setup == "hf_shared")
    else:
        backend = VLLMBackend(args.planner, executor, args.k, head, args)
    try:
        if args.check_features and not args.setup.startswith("hf"):
            feature_check = check_features(backend, executor, args.k, executor_prompts(chains[0], 0, 16), args.force)
        print(f"{args.setup}: executor {executor} (layers 1-{args.k}, trained head: {backend.head_trained}), "
              f"planner {args.planner}; {args.robots} robot(s), {len(chains)} instructions", flush=True)
        backend.act(executor_prompts(chains[0], 0, 1)[0])  # warm-up
        merged, wall = run_workload(backend, tok, chains, args.robots, args.steps_per_segment)
    finally:
        backend.close()
        mem.stop()
    stats = summarize_run(merged, wall)
    result = {"setup": args.setup, "robots": args.robots, "executor": executor, "planner": args.planner,
              "k": args.k, "head_trained": backend.head_trained, "gpu_peak_mb": mem.peak_mb,
              "feature_check": feature_check, "stats": stats, "args": vars(args), "raw": merged}
    path = os.path.join(args.out_dir, f"{args.setup}_r{args.robots}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ("raw", "args")}, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
