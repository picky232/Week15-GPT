"""Compare committed Day 5/6 implementations with shared inputs and CPU settings."""
import argparse
import importlib
import importlib.util
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.utils.benchmark import Timer


CASES = {
    "smoke": (4, 32, 64, 4, 32),
    "light": (8, 64, 128, 4, 64),
    "basic": (16, 128, 192, 6, 128),
    "short_context": (4, 8, 64, 4, 128),
}
ROLES = ("attention", "layer_norm", "block")


def git(*args):
    return subprocess.check_output(["git", *args])


def load_candidate(label, ref, stack, index):
    sha = git("rev-parse", ref).decode().strip()
    directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    archive = git("archive", "--format=tar", sha, "src")
    subprocess.run(["tar", "-x", "-C", str(directory)], input=archive, check=True)
    name = f"day56_candidate_{index}"
    spec = importlib.util.spec_from_file_location(
        name, directory / "src/__init__.py",
        submodule_search_locations=[str(directory / "src")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return {
        "label": label,
        "sha": sha,
        "attention": importlib.import_module(f"{name}.attention"),
        "model": importlib.import_module(f"{name}.model"),
    }


def make_module(candidate, role, shape):
    _, _, channels, heads, context = shape
    torch.manual_seed(1729)
    if role == "attention":
        module = candidate["attention"].MultiHeadAttention(
            channels, channels, context, 0.0, heads
        )
    elif role == "layer_norm":
        module = candidate["model"].LayerNorm(channels)
        with torch.no_grad():
            module.scale.uniform_(0.5, 1.5)
            module.shift.normal_(0.0, 0.25)
    else:
        config = dict(emb_dim=channels, n_heads=heads, context_length=context,
                      drop_rate=0.0, qkv_bias=False)
        module = candidate["model"].TransformerBlock(config)
    return module.eval()


def signature(module, x, role):
    module.zero_grad(set_to_none=True)
    value = x.detach().clone().requires_grad_(True)
    output = module(value)
    output.square().mean().backward()
    tensors = {"output": output.detach(), "input_gradient": value.grad.detach()}
    for name, parameter in module.named_parameters():
        if parameter.grad is None:
            raise AssertionError(f"Missing gradient: {name}")
        tensors[f"gradient:{name}"] = parameter.grad.detach().clone()
    if role == "attention":
        with torch.no_grad():
            _, tensors["weights"] = module(x, return_attention_weights=True)
            tensors["unmasked"] = module(x, causal_mask=False)
    return tensors


def compare(reference, actual):
    if reference.keys() != actual.keys():
        raise AssertionError("Different output or parameter names")
    for key, expected in reference.items():
        torch.testing.assert_close(actual[key], expected, rtol=1e-5, atol=1e-6)
    return {
        "max_output_difference": (actual["output"] - reference["output"]).abs().max().item(),
        "max_gradient_difference": max(
            (actual[key] - expected).abs().max().item()
            for key, expected in reference.items() if "gradient" in key
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="append", required=True,
                        help="label=git-ref; the first candidate is the numerical reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attention-helper-ref",
                        help="use one committed Day 4 helper for every candidate")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--min-run-time", type=float, default=0.2)
    args = parser.parse_args()
    if args.rounds < 1 or args.min_run_time <= 0:
        parser.error("rounds and min-run-time must be positive")
    labels = [item.split("=", 1)[0] for item in args.candidate]
    if len(labels) != len(set(labels)):
        parser.error("candidate labels must be unique")

    torch.set_num_threads(1)
    report = {
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "python": platform.python_version(), "torch": torch.__version__,
                        "device": "cpu", "threads": 1, "dtype": "float32"},
        "settings": {"rounds": args.rounds, "min_run_time_seconds": args.min_run_time,
                     "seed": 1729, "dropout": 0.0, "mode": "eval/inference",
                     "rtol": 1e-5, "atol": 1e-6},
        "candidates": {}, "cases": {},
    }
    with ExitStack() as stack:
        candidates = []
        for index, item in enumerate(args.candidate):
            label, ref = item.split("=", 1)
            candidate = load_candidate(label, ref, stack, index)
            candidates.append(candidate)
            report["candidates"][label] = candidate["sha"]

        if args.attention_helper_ref:
            shared = load_candidate("shared_helper", args.attention_helper_ref,
                                    stack, len(candidates))
            report["shared_attention_helper_sha"] = shared["sha"]
            helper = shared["attention"].scaled_dot_product_attention
            for candidate in candidates:
                candidate["attention"].scaled_dot_product_attention = helper

        for case_name, shape in CASES.items():
            batch, tokens, channels, _, _ = shape
            torch.manual_seed(2718)
            x = torch.randn(batch, tokens, channels)
            case = {"shape": list(shape), "modules": {}}
            report["cases"][case_name] = case
            for role in ROLES:
                entries, modules, expected = {}, {}, None
                case["modules"][role] = entries
                for candidate in candidates:
                    label = candidate["label"]
                    try:
                        module = make_module(candidate, role, shape)
                        actual = signature(module, x, role)
                    except NotImplementedError:
                        entries[label] = {"status": "not_implemented"}
                        continue
                    if expected is None:
                        expected = actual
                    entries[label] = {"status": "pass", **compare(expected, actual),
                                      "rounds_us": []}
                    modules[label] = module

                for round_index in range(args.rounds):
                    order = list(modules)
                    random.Random(1000 + round_index).shuffle(order)
                    for label in order:
                        with torch.inference_mode():
                            result = Timer(
                                stmt="module(x)", globals={"module": modules[label], "x": x},
                                num_threads=1,
                            ).blocked_autorange(min_run_time=args.min_run_time)
                        entries[label]["rounds_us"].append(result.median * 1e6)
                for entry in entries.values():
                    if entry["status"] == "pass":
                        values = entry["rounds_us"]
                        entry["median_us"] = statistics.median(values)
                        entry["min_us"] = min(values)
                        entry["max_us"] = max(values)
                print(f"{case_name} / {role}: " + ", ".join(
                    f"{label} {entry['median_us']:.1f} us" if entry["status"] == "pass"
                    else f"{label} not implemented" for label, entry in entries.items()
                ), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
