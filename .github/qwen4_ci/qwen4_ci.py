#!/usr/bin/env python3
"""Qwen3.8 CI for the ATOM SGLang plugin: the Qwen3.8 cases of apinge/sglang's Qwen4 CI.

Each case launches SGLang with the ATOM model backend, then runs the same
evaluation scripts as the SGLang Qwen4 CI (pure-text benchmark, GSM8K gate,
one multimodal request) or, on the daily schedule, the concurrency pressure run.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

CI_DIR = Path(__file__).resolve().parent
# Same evaluator revision as apinge/sglang qwen4_v0.5.21 scripts/ci/qwen4_ci.py.
CLIENT_SHA = "e41e8cf0a07b9e2759806ce9f6a060ef50abe656"
PRESSURE_BENCHMARK = "benchmark_example-20261013-363695ea/concurrency"
GSM8K_MAX_RELATIVE_DROP = 0.03
# What a failed check, script, server or report raises (TimeoutError is an
# OSError); it fails the phase or case and later ones still run. Anything else
# is a bug in this script and propagates.
CASE_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    LookupError,
    RuntimeError,
    subprocess.SubprocessError,
)
DATASETS = {
    "gsm8k/test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "ShareGPT_V3_unfiltered_cleaned_split.json": "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4",
}
LAUNCH_SCRIPT = "launch_atom_sglang_qwen4_tp2.sh"
MODEL = "Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16"
INPUT_TOKENS = 12000
OUTPUT_TOKENS = 350
# Case, model, TP, mode, launch script, 200-example GSM8K reference.
# References were measured through ATOM on MI308X (2026-12-16, ATOM 039e86a4b,
# aiter 12eb26c68, sglang 0.5.22): Base 196/200; MTP 191/200 and 196/200.
CASES = [
    ("Qwen3.8-Flash-TP2-Base", MODEL, 2, "base", LAUNCH_SCRIPT, 0.980),
    ("Qwen3.8-Flash-TP2-MTP", MODEL, 2, "mtp", LAUNCH_SCRIPT, 0.980),
]
# Image installs managed by this CI; everything else must stay as the base image ships it.
MANAGED_PACKAGES = {"atom", "amd-aiter"}
SOURCES = {
    "atom": Path("/app/ATOM"),
    "aiter": Path("/app/aiter-test"),
    "sglang": Path("/app/sglang"),
}


def matrix_cases(selected, event_name=None):
    """Case IDs for the Actions matrix, in CASES order."""
    ids = [case[0] for case in CASES]
    unknown = selected - set(ids)
    if unknown:
        raise ValueError(f"Unknown cases: {', '.join(sorted(unknown))}")
    return [name for name in ids if not selected or name in selected]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(argv, **kwargs):
    return subprocess.check_output(argv, text=True, timeout=120, **kwargs).strip()


def clean_environment(**extra):
    allowed = (
        "PATH",
        "HOME",
        "USER",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "ROCM_PATH",
        "HIP_PATH",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
    )
    return {
        **{k: os.environ[k] for k in allowed if k in os.environ},
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        **extra,
    }


@contextlib.contextmanager
def managed_process(argv, log, env, cwd):
    """Stream full logs while owning the command's process group and exit status."""
    output = subprocess.Popen(
        ["tee", "--", str(log)], stdin=subprocess.PIPE, start_new_session=True
    )
    try:
        process = subprocess.Popen(
            argv,
            stdout=output.stdin,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
        output.stdin.close()
        try:
            yield process
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            except ProcessLookupError:
                pass
            # The leader may have exited while descendants still hold GPU memory.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=30)
    finally:
        output.stdin.close()
        try:
            output.wait(timeout=30)
        except subprocess.TimeoutExpired:
            output.kill()
            output.wait(timeout=30)
            raise RuntimeError(f"Timed out draining log output: {log}") from None
        if output.returncode:
            raise RuntimeError(
                f"Log streaming failed for {log}: exit {output.returncode}"
            )


def http_json(url):
    with urlopen(url, timeout=5) as response:
        return json.load(response)


def wait_ready(server, url, case, model_path, served_name, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited {server.returncode}; see server.log")
        try:
            with urlopen(url + "/health", timeout=5):
                pass
            models = http_json(url + "/v1/models")
            info = http_json(url + "/server_info")
        except OSError:
            time.sleep(2)
            continue
        args = info.get("server_args", info)
        # The ATOM launch script keeps the radix cache on (extra_buffer mamba strategy).
        if (
            served_name not in [m["id"] for m in models["data"]]
            or str(args.get("model_path", "")).rstrip("/") != str(model_path)
            or args.get("tp_size") != case[2]
            or args.get("speculative_algorithm")
            != {"base": None, "mtp": "EAGLE"}[case[3]]
            or bool(args.get("disable_radix_cache"))
        ):
            raise ValueError(
                "Endpoint does not match the requested model, TP, mode, or radix cache"
            )
        return info
    raise TimeoutError(f"Server was not ready after {timeout}s; see server.log")


def validate_accuracy(path, smoke=False):
    data = json.loads(Path(path).read_text())
    examples = 2 if smoke else 200
    for key in ("requested", "scored", "completed"):
        if type(data.get(key)) is not int or data[key] != examples:
            raise ValueError(f"GSM8K {key} must equal {examples}")
    if type(data.get("errors")) is not int or data["errors"] != 0:
        raise ValueError("GSM8K has terminal request errors")
    score = data.get("score")
    if (
        type(score) not in (int, float)
        or not math.isfinite(score)
        or not 0 <= score <= 1
        or abs(score * examples - round(score * examples)) > 1e-6
    ):
        raise ValueError("GSM8K score must represent a finite count of correct answers")
    report = Path(path).with_suffix(".html")
    if not report.is_file() or not report.stat().st_size:
        raise ValueError("GSM8K HTML report is missing")
    return {
        key: data[key]
        for key in ("score", "requested", "scored", "completed", "errors")
    }


def check_accuracy_gate(score, baseline, smoke=False):
    minimum = baseline * (1 - GSM8K_MAX_RELATIVE_DROP)
    if not smoke and score + 1e-12 < minimum:
        raise ValueError(
            f"GSM8K regression: {score:.2%} < {minimum:.2%} "
            f"(reference {baseline:.2%}, maximum relative drop "
            f"{GSM8K_MAX_RELATIVE_DROP:.0%})"
        )


def validate_multimodal(path, model):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError("Multimodal response must be a JSON object")
    choices = data.get("choices")
    if (
        data.get("error")
        or data.get("model") != model
        or not isinstance(choices, list)
        or len(choices) != 1
    ):
        raise ValueError(
            "Multimodal response must contain one completion from the requested model"
        )
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise TypeError("Multimodal response must contain an assistant message")
    message = choice["message"]
    answer = message.get("content")
    usage = data.get("usage") or {}
    tokens = usage.get("completion_tokens")
    image_tokens = (usage.get("prompt_tokens_details") or {}).get("image_tokens")
    if (
        message.get("role") != "assistant"
        or not isinstance(answer, str)
        or not answer.strip()
        or message.get("refusal")
        or choice.get("finish_reason") not in ("stop", "length")
        or type(tokens) is not int
        or tokens <= 0
        or type(image_tokens) is not int
        or image_tokens <= 0
    ):
        raise ValueError(
            "Multimodal response has no valid assistant text or token usage"
        )
    return {
        "status": "passed",
        "completion_tokens": tokens,
        "image_tokens": image_tokens,
        "answer": answer,
    }


# Server-log lines proving the case ran ATOM's model and optimized kernels instead
# of a silent fallback: (needs the performance phase, pattern, what is missing).
_ATOM_LOG_LINES = [
    (
        False,
        (
            r"Skipping SGLang native quant_config for external model "
            r"Qwen4ExpForConditionalGeneration"
        ),
        "the ATOM Qwen4Exp model was not loaded (native SGLang fallback?)",
    ),
    (
        False,
        r"Qwen4Exp GDN prefill K1-K5 .*: using AITER FlyDSL",
        "FlyDSL GDN prefill was not selected",
    ),
    (
        False,
        r"Sequence-parallel reduce-scatter / all-gather over SDMA \(mori\)",
        "the SP SDMA collectives were not set up (mori unavailable?)",
    ),
    # The AITER gfx942 GDN kernels the launch script enables
    # (ROCm/aiter #8804, #8791, #8792).
    (
        False,
        r"Qwen4Exp GDN prefill front \(conv \+ split \+ q/k L2 norm\): using AITER",
        "the AITER GDN prefill front was not selected (ATOM_GDN_PREFILL_FRONT)",
    ),
    (
        False,
        r"Qwen4Exp GDN prefill chunk_o: using AITER chunk_fwd_o_opt_vk",
        "AITER chunk_o was not selected (ATOM_GDN_CHUNK_O)",
    ),
]
_FUSED_DECODE_LINE = (
    False,
    r"Qwen4Exp GDN decode \(fused conv \+ gating \+ recurrence\): using AITER",
    "the AITER fused GDN decode was not selected (ATOM_GDN_FUSED_DECODE)",
)
REQUIRED_LOG_LINES = {
    "Qwen3.8-Flash-TP2-Base": _ATOM_LOG_LINES + [_FUSED_DECODE_LINE],
    "Qwen3.8-Flash-TP2-MTP": _ATOM_LOG_LINES
    + [
        (
            False,
            r"Rewrote Flash draft arch to Qwen4ExpForCausalLMNextN",
            "the ATOM MTP draft model was not loaded",
        ),
        (
            False,
            r"Qwen4Exp GDN MTP verify \(fused conv \+ gating \+ recurrence\): using AITER",
            (
                "the AITER fused GDN MTP verify was not selected "
                "(ATOM_GDN_FUSED_DECODE with ATOM_ENABLE_REPLAYSSM=0)"
            ),
        ),
    ],
}


def check_required_log_lines(path, name, performance_ran):
    required = [
        (pattern, what)
        for needs_performance, pattern, what in REQUIRED_LOG_LINES.get(name, [])
        if performance_ran or not needs_performance
    ]
    if not required:
        return
    text = Path(path).read_text(errors="replace")
    missing = [what for pattern, what in required if not re.search(pattern, text)]
    if missing:
        raise ValueError("; ".join(missing) + " (see server.log)")


def validate_performance(path, prompts, output_tokens, speculative=False):
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("Expected one fresh performance record")
    data = json.loads(lines[0])
    if (
        data.get("completed") != prompts
        or data.get("errors") != [""] * prompts
        or data.get("output_lens") != [output_tokens] * prompts
    ):
        raise ValueError(
            "Benchmark requests failed or did not produce the fixed workload"
        )
    for key in (
        "mean_ttft_ms",
        "mean_tpot_ms",
        "output_throughput",
        "request_throughput",
    ):
        value = data.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid benchmark metric: {key}")
    if speculative or data.get("accept_length") is not None:
        value = data.get("accept_length")
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid benchmark metric: accept_length")
    return {
        key: data[key]
        for key in (
            "completed",
            "mean_ttft_ms",
            "mean_tpot_ms",
            "output_throughput",
            "request_throughput",
            "accept_length",
        )
        if key in data
    }


def check_server_log(path):
    ignored = (
        "ignore import error when loading sglang.srt.models.",
        "ignore import error when loading sglang.srt.multimodal.processors.",
        # Optional telemetry module the image does not ship.
        "failed to import amdsmi with modulenotfounderror",
    )
    fault = re.compile(
        r"\b(?:[a-z]*error|traceback|"
        r"core[ _-]dump(?:ed)?|segmentation[ _-]fault|segfault|sigsegv|sigabrt|aborted|"
        r"illegal[ _-]memory[ _-]access|memory[ _-]access[ _-]fault|"
        r"misaligned[ _-]address|device[ _-]side[ _-]assert|gpu[ _-]fault|"
        r"hipError\w*|HSA_STATUS_ERROR\w*)\b",
        re.IGNORECASE,
    )
    errors = [
        line
        for line in Path(path).read_text(errors="replace").splitlines()
        if not any(text in line.lower() for text in ignored) and fault.search(line)
    ]
    if errors:
        raise RuntimeError(
            "Server log contains errors or GPU faults:\n" + "\n".join(errors[:10])
        )


def run_phase(script, directory, env, server, timeout):
    script = Path(script)
    log = directory / (script.name + ".log")
    print(f"Running {script}; log: {log}", flush=True)
    with managed_process(
        ["bash", str(CI_DIR / script)], log, env, directory
    ) as process:
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if server.poll() is not None:
                raise RuntimeError("Server exited during evaluation")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{script} exceeded {timeout}s")
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        if process.returncode:
            raise RuntimeError(f"{script} exited {process.returncode}")
        if server.poll() is not None:
            raise RuntimeError("Server exited during evaluation")


def select_gpus(env, devices, tp):
    """Return the first `tp` idle gfx942 GPUs among `devices`."""
    # A child owns all GPU inspection so the supervisor never reserves VRAM.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, torch
assert torch.version.hip, 'ROCm PyTorch required'
idle = []
for i in range(torch.cuda.device_count()):
    assert torch.cuda.get_device_properties(i).gcnArchName.split(':')[0] == 'gfx942', 'MI308X/gfx942 required'
    free, total = torch.cuda.mem_get_info(i)
    if total - free < 1024**3:
        idle.append(i)
print(json.dumps(idle))
""",
        ],
        env={**env, "HIP_VISIBLE_DEVICES": ",".join(devices)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip().splitlines()[-1])
    # Child ordinals index into the HIP_VISIBLE_DEVICES list it was given.
    idle = [devices[i] for i in json.loads(result.stdout.strip().splitlines()[-1])]
    if len(idle) < tp:
        raise RuntimeError(
            f"Need {tp} idle GPUs among --gpus {','.join(devices)}; "
            f"idle: {','.join(idle) or 'none'}"
        )
    return idle[:tp]


def client_environment(args, model_path, served_name, port, directory):
    datasets = Path(
        args.datasets_root or Path(args.models_root) / "benchmark_datasets"
    ).resolve()
    env = clean_environment(
        PYTHONPATH=str(Path(args.client_root).resolve() / "python"),
        BENCH_MODEL=str(model_path),
        BENCH_SERVED_MODEL=served_name,
        BENCH_HOST="127.0.0.1",
        BENCH_PORT=str(port),
        INPUT_TOKENS=str(INPUT_TOKENS),
        OUTPUT_TOKENS=str(OUTPUT_TOKENS),
        DATASET_PATH=str(datasets / "ShareGPT_V3_unfiltered_cleaned_split.json"),
        BENCH_OUTPUT_FILE=str(directory / "performance.jsonl"),
        BENCH_LOG_FILE=os.devnull,  # Avoid a second copy of the phase log.
        GSM8K_DATA_PATH=str(datasets / "gsm8k/test.jsonl"),
        GSM8K_OUTPUT_DIR=str(directory),
        MM_OUTPUT_FILE=str(directory / "multimodal.json"),
        MM_IMAGE_URL=os.environ.get("MM_IMAGE_URL", ""),
    )
    if args.smoke:
        env.update(NUM_PROMPTS="2", WARMUP_REQUESTS="1", GSM8K_NUM_EXAMPLES="2")
    return env


def pressure_environment(env, served_name, model_path, port, concurrents, smoke):
    dataset = f"tk_in:{INPUT_TOKENS},tk_out:{OUTPUT_TOKENS}"
    dataset += ",conc:" + "-".join(map(str, concurrents))
    if smoke:
        dataset += ",prm:2"
    return dict(
        env,
        LLM_API_MODEL=served_name,
        LLM_LOCAL_TOKENIZER_PATH=str(model_path),
        LLM_INFER_FRAMEWORK="sglang",
        LLM_BENCH_BACKEND="sglang",
        LLM_API_URL=f"http://127.0.0.1:{port}/generate",
        LLM_AUTO_SEQ_SIGMA="4",
        LLM_AUTO_DATASET_CONF=dataset,
        LLM_AUTO_PROMPT_FACTOR="2",
        LLM_REPOST_PROMPT_CNT_PER_THREAD="0",
        LLM_LOOP_FOREVER="False",
        LLM_WAIT_IF_TIMEOUT="False",
        LLM_TIMEOUT="120",
        LLM_DISABLE_REPORT="True",
        LLM_ENABLE_REPORT="False",
        LLM_ENABLE_UPLOAD_PROMPT="False",
        LLM_AVG_FIRST_TOKEN_TIMEOUT="20000",
        LLM_AVG_STEP_LATENCY_TIMEOUT="100",
    )


def check_pressure_log(path, concurrents):
    log = Path(path).read_text(errors="replace")
    failures = [
        line for line in log.splitlines() if re.search(r"\bError:|Traceback", line)
    ]
    if failures:
        raise ValueError("Concurrency request errors:\n" + "\n".join(failures[:10]))
    completed = [int(value) for value in re.findall(r"Concurrent Nums: (\d+)", log)]
    error_rates = re.findall(r"Error Requests: ([0-9.]+)%", log)
    if (
        completed != concurrents
        or len(error_rates) != len(concurrents)
        or any(float(rate) != 0 for rate in error_rates)
    ):
        raise ValueError(
            f"Incomplete concurrency pressure run: completed levels {completed}"
        )


def run_case(case, args, directory, row):
    name, model, tp, mode, script, baseline = case
    model_path = Path(args.models_root).resolve() / model
    if not (model_path / "config.json").is_file():
        raise ValueError(f"Missing model: {model_path}")
    devices = args.gpus.split(",")
    if len(devices) < tp:
        raise ValueError(f"{name} requires {tp} GPUs; --gpus supplies {len(devices)}")
    pressure = getattr(args, "pressure", False)
    pressure_source = directory / "pressure" / ".benchmark"
    if pressure:
        shutil.copytree(
            Path(args.models_root).resolve() / PRESSURE_BENCHMARK,
            pressure_source,
            ignore=shutil.ignore_patterns("__pycache__", "results", "*.log"),
        )
    served_name = f"qwen38-atom-{os.getpid()}-{name}"
    env = clean_environment(
        SERVER_PYTHON=sys.executable,
        HOST="127.0.0.1",
        PORT=str(args.port),
        MODEL_PATH=str(model_path),
        SERVED_MODEL_NAME=served_name,
        TP_SIZE=str(tp),
        MTP="1" if mode == "mtp" else "0",
    )
    env["HIP_VISIBLE_DEVICES"] = ",".join(select_gpus(env, devices, tp))
    print(f"{name}: using GPUs {env['HIP_VISIBLE_DEVICES']}", flush=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    write_json(directory / "launch.json", {"script": script, "env": env})
    with managed_process(
        ["bash", str(CI_DIR / script)], directory / "server.log", env, directory
    ) as server:
        print(
            f"{name}: waiting for readiness; log: {directory / 'server.log'}",
            flush=True,
        )
        info = wait_ready(
            server,
            f"http://127.0.0.1:{args.port}",
            case,
            model_path,
            served_name,
            args.server_timeout,
        )
        write_json(directory / "server-info.json", info)
        env = client_environment(args, model_path, served_name, args.port, directory)
        concurrents = [1] if args.smoke else [1, 2, 4, 8, 12, 16, 32]
        if pressure:
            env = pressure_environment(
                env, served_name, model_path, args.port, concurrents, args.smoke
            )
            phases = [("pressure", str(pressure_source / "run.sh"), 3300)]
        else:
            phases = []
            if not args.accuracy_only:
                phases.append(("performance", "run_qwen4_pure_text_bench.sh", 3600))
            phases.append(("accuracy", "run_gsm8k.sh", 7200))
        # Reuse the same model process, after the text workloads.
        phases.append(("multimodal", "run_multimodal_test.sh", 240))
        for phase, phase_script, timeout in phases:
            if phase == "multimodal":
                row[phase] = {"status": "failed"}
            try:
                run_phase(phase_script, directory, env, server, timeout)
                if phase == "accuracy":
                    row[phase] = validate_accuracy(directory / "gsm8k.json", args.smoke)
                    check_accuracy_gate(row[phase]["score"], baseline, args.smoke)
                elif phase == "multimodal":
                    row[phase] = validate_multimodal(
                        directory / "multimodal.json", served_name
                    )
                elif phase == "pressure":
                    check_pressure_log(directory / "run.sh.log", concurrents)
                else:
                    row[phase] = validate_performance(
                        directory / "performance.jsonl",
                        int(env.get("NUM_PROMPTS", 128)),
                        OUTPUT_TOKENS,
                        speculative=mode != "base",
                    )
            except CASE_ERRORS as exc:
                row["errors"].append(f"{phase}: {exc}")
    # managed_process has stopped the server and drained its log relay here.
    try:
        check_required_log_lines(
            directory / "server.log",
            name,
            performance_ran="performance" in row and not args.smoke,
        )
    except (OSError, ValueError) as exc:
        row["errors"].append(f"server log: {exc}")
    if pressure:
        # Inspect the complete log after shutdown, including teardown failures.
        check_server_log(directory / "server.log")


def multimodal_status(row):
    return row.get("multimodal", {}).get("status", "not run")


def summary(output, rows, args, errors):
    pressure_only = getattr(args, "pressure", False)
    failed = bool(errors or any(row["status"] != "passed" for row in rows))
    title = (
        "Qwen3.8 ATOM daily pressure" if pressure_only else "Qwen3.8 ATOM evaluation"
    )
    text = f"## {title} — {'Failed' if failed else 'Passed'}\n\n"
    text += f"Cases passed: **{sum(row['status'] == 'passed' for row in rows)}/{len(rows)}**. "
    text += f"Coverage: {len(rows)}/{len(CASES)} selected cases. "
    text += "Multimodal: every case requires an assistant text answer and image tokens for one image request.\n\n"
    if pressure_only:
        text += "Pressure: cases require request completion, a multimodal response, and final server-log checks.\n\n"
        if args.smoke:
            text += "Smoke is diagnostic: one two-request pressure round.\n\n"
        text += "| Case | Status | Multimodal |\n|---|---|---|\n"
        for row in rows:
            status = "passed" if row["status"] == "passed" else "failed"
            text += f"| {row['case']} | {status} | {multimodal_status(row)} |\n"
    else:
        text += (
            "Smoke is diagnostic: two examples; accuracy gate is disabled.\n\n"
            if args.smoke
            else (
                "GSM8K: 200 examples; maximum "
                f"{GSM8K_MAX_RELATIVE_DROP:.0%} relative drop from recorded references.\n\n"
            )
        )
        text += "Performance thresholds are advisory.\n\n"
        text += "| Case | Status | GSM8K | Reference / minimum | Output tokens/s | QPS | TTFT (ms) | TPOT (ms) | Accept length | Multimodal |\n"
        text += "|---|---|---:|---:|---:|---:|---:|---:|---:|---|\n"
        for row in rows:
            accuracy, perf = row.get("accuracy", {}), row.get("performance", {})
            score = f"{accuracy['score']:.2%}" if accuracy else "—"
            minimum = row["baseline"] * (1 - GSM8K_MAX_RELATIVE_DROP)
            metrics = [
                f"{perf[key]:.3f}" if perf.get(key) is not None else "—"
                for key in (
                    "output_throughput",
                    "request_throughput",
                    "mean_ttft_ms",
                    "mean_tpot_ms",
                    "accept_length",
                )
            ]
            text += (
                f"| {row['case']} | {row['status']} | {score} | {row['baseline']:.2%} / {minimum:.2%} | "
                + " | ".join(metrics)
                + f" | {multimodal_status(row)} |\n"
            )
    for error in errors + [
        f"{row['case']}: {e}" for row in rows for e in row["errors"]
    ]:
        text += "\n- " + str(error).replace("\n", " ").replace("|", "\\|")
    write_json(
        output / "summary.json",
        {
            "failed": failed,
            "smoke": args.smoke,
            "pressure_only": pressure_only,
            "errors": errors,
            "cases": rows,
        },
    )
    (output / "summary.md").write_text(text + "\n")
    return int(failed)


def summarize_ci():
    """Combine the latest GitHub case attempts and enforce the final CI gate."""
    selected = json.loads(os.environ.get("CASE_MATRIX") or "{}").get("case")
    if selected is None:
        selected = [
            name.strip()
            for name in os.environ.get("CASE_FILTER", "").split(",")
            if name.strip()
        ]
    root = Path(os.environ["RUNNER_TEMP"]) / "qwen38-case-results"
    pages = json.loads(
        command(
            [
                "gh",
                "api",
                "--paginate",
                "--slurp",
                (
                    f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/"
                    f"{os.environ['GITHUB_RUN_ID']}/jobs?filter=all&per_page=50"
                ),
            ]
        )
    )
    jobs, attempts = {}, {}
    for job in sorted(
        (job for page in pages for job in page["jobs"]),
        key=lambda job: job["run_attempt"],
    ):
        name = job["name"].rsplit(" / ", 1)[-1]
        jobs[name] = job
        # GitHub copies completed jobs into reruns with a new run_attempt.
        # Their original start time identifies the attempt that uploaded results.
        if job.get("started_at"):
            attempts.setdefault((name, job["started_at"]), job["run_attempt"])
    rows = []
    for case in CASES:
        name, baseline = case[0], case[5]
        if selected and name not in selected:
            continue
        row = {"case": name, "baseline": baseline, "status": "not run", "errors": []}
        job_name = f"Qwen3.8 ATOM ({name})"
        job = jobs.get(job_name, {})
        attempt = attempts.get(
            (job_name, job.get("started_at")), job.get("run_attempt", 0)
        )
        artifact = root / f"qwen38-atom-results-{name}-{attempt}"
        try:
            report = json.loads((artifact / "evaluation/summary.json").read_text())
            result = next((row for row in report["cases"] if row["case"] == name), None)
            if result is None:
                raise ValueError(f"No {name} row in summary.json")
            result["baseline"] = baseline
            result["errors"].extend(report["errors"])
            if report["failed"]:
                result["status"] = "failed"
            if result.get("multimodal", {}).get("status") != "passed":
                result["status"] = "failed"
                result["errors"].append("Missing or failed multimodal result")
            row = result
        except CASE_ERRORS as exc:
            row["status"] = "failed"
            row["errors"].append(f"{artifact.name}: {exc}")
        conclusion = job.get("conclusion")
        if conclusion != "success":
            row["status"] = (
                "failed" if conclusion == "failure" else conclusion or "not run"
            )
            row["errors"].append(f"GitHub case job: {conclusion or 'not run'}")
        rows.append(row)
    errors = [
        f"{name}: {os.environ[key]}"
        for name, key in (
            ("CPU validation", "VALIDATION_RESULT"),
            ("GPU jobs", "CASES_RESULT"),
        )
        if os.environ[key] != "success"
    ]
    if os.environ["CASES_RESULT"] == "skipped":
        errors.append(
            "Qwen3.8 GPU cases did not run. Fork PRs require the run-qwen38-ci label."
        )
    output = root.parent / "qwen38-summary"
    output.mkdir(exist_ok=True)
    result = summary(
        output,
        rows,
        argparse.Namespace(
            smoke=os.environ.get("SMOKE") == "true",
            pressure=os.environ.get("DAILY_PRESSURE") == "true",
        ),
        errors,
    )
    text = (output / "summary.md").read_text()
    print(text, flush=True)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as stream:
        stream.write(text)
    return result


def run(args):
    pressure = getattr(args, "pressure", False)
    selected = {name.strip() for name in args.case.split(",") if name.strip()}
    cases = [case for case in CASES if case[0] in matrix_cases(selected)]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory for each attempt")
    rows = [
        {"case": case[0], "baseline": case[5], "status": "not run", "errors": []}
        for case in cases
    ]
    errors = []
    try:
        client = Path(args.client_root).resolve()
        if not pressure and (
            command(["git", "-C", str(client), "rev-parse", "HEAD"]) != CLIENT_SHA
            or command(
                [
                    "git",
                    "-C",
                    str(client),
                    "status",
                    "--porcelain",
                    "--",
                    "python/sglang",
                ]
            )
        ):
            raise ValueError(f"Evaluator must be a clean checkout at {CLIENT_SHA}")
        datasets = Path(
            args.datasets_root or Path(args.models_root) / "benchmark_datasets"
        )
        for relative, expected in DATASETS.items():
            if pressure or (args.accuracy_only and relative != "gsm8k/test.jsonl"):
                continue
            with (datasets / relative).open("rb") as stream:
                checksum = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
            if checksum.hexdigest() != expected:
                raise ValueError(f"Dataset checksum mismatch: {datasets / relative}")
        # Shared with the SGLang Qwen4 CI so both serialize on one MI308X runner.
        with Path(args.lock).open("a") as lock:
            print(f"Waiting for GPU lock: {args.lock}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            for case, row in zip(cases, rows):
                directory = output / case[0]
                directory.mkdir()
                row["status"] = "failed"
                print(f"Starting {case[0]}", flush=True)
                try:
                    run_case(case, args, directory, row)
                    row["status"] = "failed" if row["errors"] else "passed"
                except CASE_ERRORS as exc:
                    row["errors"].append(str(exc))
                    print(f"{case[0]} failed: {exc}", file=sys.stderr, flush=True)
                finally:
                    write_json(directory / "result.json", row)
                    summary(output, rows, args, errors)
    except CASE_ERRORS as exc:
        errors.append(str(exc))
        print(str(exc), file=sys.stderr, flush=True)
    except BaseException:
        errors.append("Evaluation interrupted")
        raise
    finally:
        result = summary(output, rows, args, errors)
        print(f"Report: {output / 'summary.md'}", flush=True)
    return result


def install():
    """Install the candidate ATOM and AITER over the base image, during Docker build."""
    pip = [sys.executable, "-m", "pip"]
    env = {**os.environ, "AITER_USE_SYSTEM_TRITON": "1", "PYTHONPATH": ""}

    def packages():
        return {
            p["name"].lower().replace("_", "-"): p["version"]
            for p in json.loads(command(pip + ["list", "--format=json"], env=env))
        }

    before = packages()
    subprocess.run(
        pip + ["uninstall", "-y", *sorted(MANAGED_PACKAGES)], check=True, env=env
    )
    for name in ("aiter", "atom"):
        subprocess.run(
            pip
            + [
                "install",
                "--no-deps",
                "--no-build-isolation",
                "-e",
                str(SOURCES[name]),
            ],
            check=True,
            env={**env, "PREBUILD_KERNELS": "0", "GPU_ARCHS": "gfx942"},
        )
    after = packages()
    missing = MANAGED_PACKAGES - after.keys()
    if missing:
        raise RuntimeError(f"Candidate packages are not installed: {sorted(missing)}")
    changed = sorted(
        n for n, v in before.items() if n not in MANAGED_PACKAGES and after.get(n) != v
    )
    if changed:
        raise RuntimeError(
            f"Candidate installation changed the base runtime: {changed}"
        )
    for name, path in SOURCES.items():
        origin = command(
            [
                sys.executable,
                "-c",
                f"import importlib.util; print(importlib.util.find_spec('{name}').origin)",
            ],
            env=env,
        )
        if not Path(origin).resolve().is_relative_to(path.resolve()):
            raise RuntimeError(f"{name} imports from {origin}, outside {path}")
    plugins = command(
        [
            sys.executable,
            "-c",
            (
                "import importlib.metadata as m; "
                "print(','.join(e.name for e in m.entry_points(group='sglang.srt.plugins')))"
            ),
        ],
        env=env,
    )
    if "atom_sglang" not in plugins.split(","):
        raise RuntimeError(f"atom_sglang SGLang plugin is not registered: {plugins!r}")
    subprocess.run(
        [sys.executable, "-c", "import sglang.launch_server"], check=True, env=env
    )
    subprocess.run(
        [sys.executable, "-c", "import sglang.test.run_eval"],
        check=True,
        env={**env, "PYTHONPATH": "/ci/client/python"},
    )
    write_json(
        "/ci/build.json",
        {
            "packages": after,
            "sources": {
                name: command(["git", "-C", str(path), "rev-parse", "HEAD"])
                for name, path in {**SOURCES, "client": Path("/ci/client")}.items()
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", choices=("run", "install", "summarize"), default="run"
    )
    parser.add_argument("--output", default="qwen38-results")
    parser.add_argument(
        "--case", default="", help="Comma-separated case IDs; empty runs all cases"
    )
    parser.add_argument("--models-root", default="/models")
    parser.add_argument("--datasets-root")
    parser.add_argument("--client-root", default="/ci/client")
    parser.add_argument("--port", type=int, default=7080)
    parser.add_argument(
        "--gpus", default=os.environ.get("HIP_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    )
    parser.add_argument("--lock", default="/tmp/qwen4-mi308x.lock")
    parser.add_argument("--server-timeout", type=int, default=3600)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Diagnostic two-request/two-example run; no accuracy gate",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--accuracy-only",
        action="store_true",
        help="Run GSM8K and multimodal checks without the performance benchmark",
    )
    mode.add_argument(
        "--pressure",
        action="store_true",
        help="Run daily pressure and multimodal checks, then check the final server log",
    )
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("Terminated"))
    try:
        if args.command == "summarize":
            return summarize_ci()
        devices = args.gpus.split(",")
        if any(not device.isdigit() for device in devices) or len(set(devices)) != len(
            devices
        ):
            parser.error("--gpus must contain distinct, comma-separated GPU indices")
        if args.command == "install":
            install()
            return 0
        return run(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
