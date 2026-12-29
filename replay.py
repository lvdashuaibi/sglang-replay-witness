"""Offline, single-node SGLang replay. See README.md for the experiment design."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

OPTIONS = dict(
    dtype="float16", attention_backend="triton", sampling_backend="pytorch",
    disable_overlap_schedule=True, disable_prefill_cuda_graph=True,
    disable_decode_cuda_graph=True, page_size=16, max_total_tokens=8192,
    max_running_requests=33, context_length=3072, max_prefill_tokens=4096,
    chunked_prefill_size=2048, random_seed=7, mem_fraction_static=0.60,
    trust_remote_code=False, log_level="error",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def revision(value):
    return value if value and re.fullmatch("[0-9a-f]{40}", value) else None


def source_commit(module):
    package = Path(module.__file__).resolve().parent
    repo = package.parent.parent
    if package.parent.name == "python" and (repo / ".git").exists():
        try:
            return revision(subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
            ).strip())
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        direct = metadata.distribution("sglang").read_text("direct_url.json")
        return revision(json.loads(direct or "{}").get("vcs_info", {}).get("commit_id"))
    except metadata.PackageNotFoundError:
        return None


def model_info(model):
    config = model / "config.json"
    if not config.is_file():
        raise FileNotFoundError
    weights = sorted(model.glob("*.safetensors")) or sorted(model.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError
    return {
        "directory_revision_hint": revision(model.name),
        "config_sha256": digest(config),
        "weight_sha256": [digest(path) for path in weights],
        "tokenizer_sha256": digest(model / "tokenizer.json")
        if (model / "tokenizer.json").is_file() else None,
    }


def trials(fixture):
    rows = list(range(9))
    target, source = fixture["target"], fixture["source"]
    keep = [target, source]
    reduced = rows.copy()
    reduced.remove(next(i for i in reversed(rows) if i not in keep))
    for n in (1, 2):
        for group, indices in (("full", rows), ("drop_one", reduced), ("pair", keep)):
            for flag in ([None, True] if n == 1 else [True, None]):
                yield n, group, indices, flag
        yield n, "explicit_false", rows, False
        yield n, "solo", [target], None


def sample(engine, fixture, indices, flag, entry):
    target, source = fixture["target"], fixture["source"]
    params = []
    for index in indices:
        settings = {"temperature": 0, "max_new_tokens": 3 if index == source else 8}
        if index == source and flag is not None:
            settings["ignore_eos"] = flag
        params.append(settings)
    deadline = time.monotonic() + 20
    while not engine.flush_cache().success:
        if time.monotonic() > deadline:
            raise TimeoutError("scheduler did not become idle")
        time.sleep(0.02)
    entry["flush_ok"] = True
    ids = [f"check_{i}" for i in indices]
    responses = engine.generate(
        input_ids=[fixture["input_ids"][i].copy() for i in indices],
        sampling_params=params, rid=ids,
    )
    if isinstance(responses, dict):
        responses = [responses]
    entry["count"] = len(responses)
    entry["order_ok"] = [r["meta_info"]["id"] for r in responses] == ids
    entry["retractions"] = [r["meta_info"]["num_retractions"] for r in responses]
    entry["lengths"] = [len(row.get("output_ids", [])) for row in responses]
    for key, index in (("target", target), ("source", source)):
        if index in indices and indices.index(index) < len(responses):
            row = responses[indices.index(index)]
            entry[key] = list(row.get("output_ids", []))
            reason = row.get("meta_info", {}).get("finish_reason") or {}
            kind = reason.get("type") if isinstance(reason, dict) else reason
            entry[key + "_finish"] = kind if kind in ("length", "stop", "abort") else None
    entry["complete"] = (
        entry["flush_ok"] and entry["order_ok"] and not any(entry["retractions"])
        and len(indices) == len(responses)
        and all((r["meta_info"].get("finish_reason") or {}).get("type") in ("length", "stop")
                for r in responses)
        and all(0 < length <= spec["max_new_tokens"]
                for length, spec in zip(entry["lengths"], params))
        and entry.get("target_finish") != "abort" and entry.get("source_finish") != "abort"
    )


def summarize(fixture, records):
    fixed, original, short = fixture["signature"]
    def row(n, group, flag):
        return next(x for x in records if x["round"] == n and x["group"] == group
                    and x["ignore_eos"] == flag)

    rounds = []
    for n in (1, 2):
        old = row(n, "full", "omitted")
        new = row(n, "full", True)
        negative = row(n, "explicit_false", False)
        checks = {"round": n}
        for group in ("full", "drop_one", "pair"):
            a, b = row(n, group, "omitted"), row(n, group, True)
            checks[group + "_changed"] = (
                a["target"] != b["target"] if a["complete"] and b["complete"] else None
            )
        checks["explicit_false_agrees"] = (
            all(old[key] == negative[key] for key in ("target", "source"))
            if old["complete"] and negative["complete"] else None
        )
        longer = new.get("source", [])
        checks["signature_match"] = (
            old["target"] == original and new["target"] == fixed
            and old["source"] == short and longer[:len(short)] == short and len(longer) == 3
            and old["source_finish"] == "stop" and new["source_finish"] == "length"
            if old["complete"] and new["complete"] else None
        )
        rounds.append(checks)
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("fixture.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      DO_NOT_TRACK="1")
    # Silence native worker diagnostics as well as Python logs. Keep only allowlisted data.
    with open(os.devnull, "w") as sink:
        for fd in (1, 2):
            os.dup2(sink.fileno(), fd)

    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "stage": "fixture", "runs": [],
        "options": dict(OPTIONS, tp_size=args.tp),
        "script_sha256": digest(Path(__file__)),
    }

    def save():
        temp = args.output.with_name(args.output.name + ".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)

    try:
        fixture = json.loads(args.fixture.read_bytes())
        report["fixture_sha256"] = digest(args.fixture)
        report["reference"] = {k: fixture[k] for k in ("model", "revision", "sglang", "device")}
        if len(fixture["input_ids"]) != 9 or fixture["target"] != 0 or fixture["source"] != 8:
            raise ValueError
        report["stage"] = "model"
        save()
        model = args.model.resolve(strict=True)
        report["model"] = model_info(model)
        report["stage"] = "environment"
        save()
        import torch
        import sglang
        report["environment"] = {
            "python": platform.python_version(), "system": platform.system(),
            "packages": {p: version(p) for p in
                         ("sglang", "sglang-kernel", "sgl-kernel", "torch", "triton", "transformers")},
            "sglang_commit": source_commit(sglang), "cuda_runtime": torch.version.cuda,
            "visible_gpu_count": torch.cuda.device_count(),
            "tp_devices": [torch.cuda.get_device_name(i)
                           for i in range(min(args.tp, torch.cuda.device_count()))],
        }
        if torch.cuda.device_count() < args.tp:
            raise RuntimeError
        report["stage"] = "engine_init"
        save()
        with sglang.Engine(model_path=str(model), **report["options"]) as engine:
            report["stage"] = "generate"
            for n, group, indices, flag in trials(fixture):
                entry = {
                    "round": n, "group": group, "rows": indices,
                    "ignore_eos": "omitted" if flag is None else flag, "complete": False,
                }
                report["runs"].append(entry)
                save()
                try:
                    sample(engine, fixture, indices, flag, entry)
                except Exception as exc:
                    entry["error_type"] = type(exc).__name__
                save()
            report["summary"] = summarize(fixture, report["runs"])
            solo = [x for x in report["runs"] if x["group"] == "solo"]
            report["solo_stable"] = (solo[0]["target"] == solo[1]["target"]
                                     if all(x["complete"] for x in solo) else None)
            report["stage"] = "shutdown"
            save()
        complete = all(x["complete"] for x in report["runs"])
        report["status"] = "complete" if complete else "incomplete"
        report["stage"] = "done"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        report["status"] = "incomplete"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
