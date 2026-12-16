"""Regression coverage for the Qwen3.8 ATOM CI driver (.github/qwen4_ci/qwen4_ci.py)."""

import argparse
import contextlib
import http.server
import json
import os
import subprocess
import sys
import threading

import pytest
import qwen4_ci as ci


def accuracy_result(tmp_path, score=0.97, examples=200):
    path = tmp_path / "gsm8k.json"
    path.write_text(
        json.dumps(
            {
                "score": score,
                "requested": examples,
                "scored": examples,
                "completed": examples,
                "errors": 0,
            }
        )
    )
    path.with_suffix(".html").write_text("<html>results</html>")
    return path


def multimodal_response(model="test-model", content="The image shows a triangle."):
    return {
        "model": model,
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "completion_tokens": 8,
            "prompt_tokens_details": {"image_tokens": 156},
        },
    }


def performance_record(prompts, output_tokens=ci.OUTPUT_TOKENS, **extra):
    return dict(
        completed=prompts,
        errors=[""] * prompts,
        output_lens=[output_tokens] * prompts,
        mean_ttft_ms=100,
        mean_tpot_ms=2,
        output_throughput=100,
        request_throughput=1,
        **extra,
    )


ATOM_LOG = (
    "[TP0] Skipping SGLang native quant_config for external model "
    "Qwen4ExpForConditionalGeneration; the model wrapper owns quantized weight loading.\n"
    "[TP0] Qwen4Exp GDN prefill K1-K5 (ATOM K6): using AITER FlyDSL\n"
    "[TP0] Sequence-parallel reduce-scatter / all-gather over SDMA (mori), "
    "up to 16384 tokens, 240 MiB of receive buffers per rank\n"
    "[TP0] Qwen4Exp GDN prefill front (conv + split + q/k L2 norm): using AITER FlyDSL\n"
    "[TP0] Qwen4Exp GDN prefill chunk_o: using AITER chunk_fwd_o_opt_vk "
    "(H=24, Hg=8, published tile: BK: 64, BV: 128, num_warps: 4, num_stages: 1)\n"
)
DECODE_LOG = (
    "[TP0] Qwen4Exp GDN decode (fused conv + gating + recurrence): using AITER FlyDSL\n"
)
MTP_LOG = (
    "[TP0] Rewrote Flash draft arch to Qwen4ExpForCausalLMNextN "
    "(layers=1 types=['full_attention'])\n"
    "[TP0] Qwen4Exp GDN MTP verify (fused conv + gating + recurrence): using AITER FlyDSL\n"
)
FULL_LOG = ATOM_LOG + DECODE_LOG + MTP_LOG


@pytest.mark.parametrize(
    "case,minimum_count",
    zip(ci.CASES, (191, 191)),
    ids=[case[0] for case in ci.CASES],
)
def test_accuracy_gate_preserves_each_baseline_and_rejects_the_next_lower_count(
    case, minimum_count
):
    baseline = case[5]
    ci.check_accuracy_gate(minimum_count / 200, baseline)
    with pytest.raises(ValueError, match="regression"):
        ci.check_accuracy_gate((minimum_count - 1) / 200, baseline)
    ci.check_accuracy_gate(1, baseline)


@pytest.mark.parametrize(
    "key,value",
    [
        ("requested", 199),
        ("scored", 199),
        ("completed", 199),
        ("errors", 1),
        ("score", float("nan")),
        ("score", True),
        ("score", 1.01),
        ("score", 0.971),
        ("errors", False),
    ],
)
def test_incomplete_or_invalid_accuracy_cannot_pass(tmp_path, key, value):
    path = accuracy_result(tmp_path)
    data = json.loads(path.read_text())
    data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        ci.validate_accuracy(path)


def test_smoke_accuracy_is_diagnostic_but_must_be_complete(tmp_path):
    path = accuracy_result(tmp_path, score=0, examples=2)
    ci.validate_accuracy(path, smoke=True)
    ci.check_accuracy_gate(0, 0.98, smoke=True)
    with pytest.raises(ValueError, match="200"):
        ci.validate_accuracy(path)


def test_performance_requires_the_fixed_workload_and_accept_length(tmp_path):
    path = tmp_path / "performance.jsonl"
    path.write_text(json.dumps(performance_record(2, request_rate=float("inf"))) + "\n")
    with pytest.raises(ValueError, match="accept_length"):
        ci.validate_performance(path, 2, ci.OUTPUT_TOKENS, speculative=True)
    metrics = ci.validate_performance(path, 2, ci.OUTPUT_TOKENS)
    ci.write_json(tmp_path / "summary.json", metrics)
    assert "request_rate" not in metrics
    path.write_text(json.dumps(performance_record(2, output_tokens=349)) + "\n")
    with pytest.raises(ValueError, match="fixed workload"):
        ci.validate_performance(path, 2, ci.OUTPUT_TOKENS)


def test_fresh_results_required_and_unknown_cases_rejected(tmp_path):
    for argv, message in [
        (["--case", "Qwen3.5-35B-TP2-Base"], "Unknown cases"),
        ([], "fresh output"),
    ]:
        (tmp_path / "old.json").write_text("{}")
        result = subprocess.run(
            [
                sys.executable,
                str(ci.CI_DIR / "qwen4_ci.py"),
                "--output",
                str(tmp_path),
                *argv,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 2 and message in result.stderr


def test_matrix_runs_every_qwen38_case_unless_selected():
    ids = [case[0] for case in ci.CASES]
    for event in ("pull_request", "schedule", "workflow_dispatch"):
        assert ci.matrix_cases(set(), event) == ids
    assert ci.matrix_cases({ids[1]}, "pull_request") == [ids[1]]
    with pytest.raises(ValueError, match="Unknown cases"):
        ci.matrix_cases({"Qwen3.8-Flash-TP2-RFork"}, "schedule")


def test_accuracy_regression_fails_the_run_and_reports_remaining_cases(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        ci,
        "command",
        lambda argv, **kwargs: ci.CLIENT_SHA if argv[-1] == "HEAD" else "",
    )
    monkeypatch.setattr(ci, "DATASETS", {})
    visited = []

    def case_run(case, args, directory, row):
        visited.append(case[0])
        row["accuracy"] = ci.validate_accuracy(accuracy_result(directory, score=0.9))
        ci.check_accuracy_gate(row["accuracy"]["score"], case[5])

    monkeypatch.setattr(ci, "run_case", case_run)
    args = argparse.Namespace(
        case="",
        output=tmp_path / "results",
        client_root=tmp_path,
        models_root=tmp_path,
        datasets_root=None,
        accuracy_only=True,
        lock=tmp_path / "gpu.lock",
        smoke=False,
    )
    assert ci.run(args) == 1
    assert visited == [case[0] for case in ci.CASES]
    report = json.loads((args.output / "summary.json").read_text())
    assert report["failed"] and all(
        row["status"] == "failed" for row in report["cases"]
    )
    assert "90.00%" in (args.output / "summary.md").read_text()


@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize(
    "execution_attempt,conclusion,has_report,has_multimodal",
    [
        (2, "success", True, True),
        (6, "success", True, True),
        (6, "failure", True, True),
        (6, "failure", False, True),
        (6, "success", True, False),
    ],
)
def test_summary_uses_actual_execution_and_keeps_latest_conclusion(
    tmp_path,
    monkeypatch,
    pressure,
    execution_attempt,
    conclusion,
    has_report,
    has_multimodal,
):
    case, baseline = ci.CASES[1][0], ci.CASES[1][5]
    original = {
        "name": f"Qwen3.8 ATOM ({case})",
        "run_attempt": 2,
        "started_at": "2026-12-16T07:26:19Z",
        "conclusion": "success",
    }
    execution = dict(original, run_attempt=execution_attempt, conclusion=conclusion)
    if execution_attempt == 6:
        execution["started_at"] = "2026-12-17T11:57:29Z"
    copied = dict(execution, run_attempt=7)
    # Return history out of order and across pages, as the API may do.
    pages = [{"jobs": [copied]}, {"jobs": [execution, original]}]
    monkeypatch.setattr(ci, "command", lambda *args, **kwargs: json.dumps(pages))
    for key, value in {
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_REPOSITORY": "apinge/ATOM",
        "GITHUB_RUN_ID": "41785211796",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "step-summary.md"),
        "CASE_MATRIX": json.dumps({"case": [case]}),
        "VALIDATION_RESULT": "success",
        "CASES_RESULT": "success",
        "DAILY_PRESSURE": "true" if pressure else "false",
    }.items():
        monkeypatch.setenv(key, value)
    for attempt, score in [(2, 0.98)] + (
        [(6, 0.99)] if execution_attempt == 6 and has_report else []
    ):
        directory = (
            tmp_path
            / "qwen38-case-results"
            / f"qwen38-atom-results-{case}-{attempt}"
            / "evaluation"
        )
        directory.mkdir(parents=True)
        row = {
            "case": case,
            "baseline": baseline,
            "status": "passed",
            "errors": [],
            "accuracy": {"score": score},
        }
        if has_multimodal:
            row["multimodal"] = {"status": "passed", "completion_tokens": 10}
        ci.summary(
            directory, [row], argparse.Namespace(smoke=False, pressure=pressure), []
        )
    passed = conclusion == "success" and has_multimodal
    assert ci.summarize_ci() == (not passed)
    row = json.loads((tmp_path / "qwen38-summary/summary.json").read_text())["cases"][0]
    assert row["status"] == ("passed" if passed else "failed")
    if has_report:
        assert row["accuracy"]["score"] == (0.98 if execution_attempt == 2 else 0.99)
    else:
        assert "accuracy" not in row
        assert f"qwen38-atom-results-{case}-6" in row["errors"][0]
    if has_report and not has_multimodal:
        assert "Missing or failed multimodal result" in row["errors"]
    rendered = (tmp_path / "qwen38-summary/summary.md").read_text()
    assert f"Coverage: 1/{len(ci.CASES)}" in rendered


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "empty",
        "reasoning_only",
        "wrong_model",
        "error",
        "no_tokens",
        "no_image_tokens",
        "bad_choices",
    ],
)
def test_multimodal_missing_or_invalid_response_fails(tmp_path, failure):
    path = tmp_path / "multimodal.json"
    data = multimodal_response()
    if failure == "empty":
        data["choices"][0]["message"]["content"] = " "
    elif failure == "reasoning_only":
        data["choices"][0]["message"].update(content=None, reasoning_content="thinking")
    elif failure == "wrong_model":
        data["model"] = "another-model"
    elif failure == "error":
        data = {"error": {"message": "decode failed"}}
    elif failure == "no_tokens":
        data["usage"]["completion_tokens"] = 0
    elif failure == "no_image_tokens":
        data["usage"]["prompt_tokens_details"]["image_tokens"] = 0
    elif failure == "bad_choices":
        data["choices"] = []
    if failure != "missing":
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, TypeError, OSError)):
        ci.validate_multimodal(path, "test-model")


@pytest.mark.parametrize("status", [200, 500])
def test_multimodal_script_targets_case_and_propagates_http_errors(tmp_path, status):
    seen = []
    model = 'candidate/"quoted"'
    data = (
        multimodal_response(model)
        if status == 200
        else {"error": {"message": "image decoding failed"}}
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    output = tmp_path / "multimodal.json"
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                ["bash", str(ci.CI_DIR / "run_multimodal_test.sh")],
                env={
                    **os.environ,
                    "CLIENT_PYTHON": sys.executable,
                    "BENCH_HOST": "127.0.0.1",
                    "BENCH_PORT": str(server.server_port),
                    "BENCH_SERVED_MODEL": model,
                    "MM_IMAGE_URL": "https://example.com/image.jpg",
                    "MM_OUTPUT_FILE": str(output),
                },
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
        finally:
            server.shutdown()
            thread.join()
    assert (result.returncode == 0) == (status == 200)
    assert json.loads(output.read_text()) == data
    endpoint, body = seen[0]
    assert endpoint == "/v1/chat/completions" and body["model"] == model
    if status == 200:
        assert ci.validate_multimodal(output, model)["status"] == "passed"


@pytest.mark.parametrize("case", ci.CASES, ids=[case[0] for case in ci.CASES])
@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize("atom_log", [True, False])
def test_case_runs_text_then_multimodal_and_requires_the_atom_path(
    tmp_path, monkeypatch, case, valid, atom_log
):
    model = tmp_path / case[1]
    model.mkdir()
    (model / "config.json").write_text("{}")
    monkeypatch.setattr(ci, "select_gpus", lambda *args: ["0", "1"])

    @contextlib.contextmanager
    def managed_process(argv, log, env, cwd):
        yield object()
        # Only available after the log relay drains, as in the real lifecycle.
        if log.name == "server.log":
            log.write_text(FULL_LOG if atom_log else "native model\n")

    monkeypatch.setattr(ci, "managed_process", managed_process)
    monkeypatch.setattr(ci, "wait_ready", lambda *args: {})
    phases = []

    def run_phase(script, directory, env, server, timeout):
        phases.append(script)
        if "pure_text" in script:
            assert (env["INPUT_TOKENS"], env["OUTPUT_TOKENS"]) == ("12000", "350")
            record = performance_record(2, accept_length=3.2)
            (directory / "performance.jsonl").write_text(json.dumps(record) + "\n")
        elif script == "run_gsm8k.sh":
            accuracy_result(directory, score=1, examples=2)
        else:
            ci.write_json(
                env["MM_OUTPUT_FILE"],
                multimodal_response(
                    env["BENCH_SERVED_MODEL"], "A triangle" if valid else ""
                ),
            )

    monkeypatch.setattr(ci, "run_phase", run_phase)
    args = argparse.Namespace(
        models_root=tmp_path,
        gpus="0,1",
        port=0,
        server_timeout=1,
        datasets_root=None,
        client_root=tmp_path,
        smoke=True,
        accuracy_only=False,
    )
    row = {"errors": []}
    ci.run_case(case, args, tmp_path, row)
    assert phases == [
        "run_qwen4_pure_text_bench.sh",
        "run_gsm8k.sh",
        "run_multimodal_test.sh",
    ]
    assert row["multimodal"]["status"] == ("passed" if valid else "failed")
    assert bool(row["errors"]) == (not (valid and atom_log))
    if not atom_log:
        assert "ATOM Qwen4Exp model was not loaded" in row["errors"][-1]
    launch = json.loads((tmp_path / "launch.json").read_text())
    assert launch["script"] == ci.LAUNCH_SCRIPT
    assert launch["env"]["MTP"] == ("1" if case[3] == "mtp" else "0")


@pytest.mark.parametrize("case", ci.CASES, ids=[case[0] for case in ci.CASES])
def test_atom_path_log_lines_are_required(tmp_path, case):
    path = tmp_path / "server.log"
    path.write_text(FULL_LOG)
    ci.check_required_log_lines(path, case[0], performance_ran=True)
    for marker, error in (
        ("SDMA", "SDMA"),
        ("prefill front", "prefill front"),
        ("chunk_o", "chunk_o"),
    ):
        path.write_text(
            "".join(line for line in FULL_LOG.splitlines(True) if marker not in line)
        )
        with pytest.raises(ValueError, match=error):
            ci.check_required_log_lines(path, case[0], performance_ran=False)
    # A chunk_o line without the published tile is AITER's autotuned fallback.
    path.write_text(
        FULL_LOG.replace("published tile: BK: 64, BV: 128", "published tile: None")
    )
    with pytest.raises(ValueError, match="chunk_o"):
        ci.check_required_log_lines(path, case[0], performance_ran=False)
    path.write_text(ATOM_LOG + DECODE_LOG)
    if case[3] == "mtp":
        with pytest.raises(ValueError, match="MTP draft"):
            ci.check_required_log_lines(path, case[0], performance_ran=False)
        path.write_text(
            "".join(line for line in FULL_LOG.splitlines(True) if "verify" not in line)
        )
        with pytest.raises(ValueError, match="fused GDN MTP verify"):
            ci.check_required_log_lines(path, case[0], performance_ran=False)
    else:
        ci.check_required_log_lines(path, case[0], performance_ran=False)
        path.write_text(ATOM_LOG + MTP_LOG)
        with pytest.raises(ValueError, match="fused GDN decode"):
            ci.check_required_log_lines(path, case[0], performance_ran=False)


def test_server_log_faults_fail_but_known_benign_lines_do_not(tmp_path):
    path = tmp_path / "server.log"
    path.write_text(
        "[TP0] Failed to import amdsmi with ModuleNotFoundError(\"No module named 'amdsmi'\")\n"
        "[TP0] Ignore import error when loading sglang.srt.multimodal.processors.pixtral: x\n"
    )
    ci.check_server_log(path)
    path.write_text("[TP1] HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION\n")
    with pytest.raises(RuntimeError, match="GPU faults"):
        ci.check_server_log(path)


def test_pressure_log_requires_every_concurrency_without_errors(tmp_path):
    path = tmp_path / "run.sh.log"
    levels = [1, 2]
    good = "".join(
        f"Concurrent Nums: {level}\nError Requests: 0.00%\n" for level in levels
    )
    path.write_text(good)
    ci.check_pressure_log(path, levels)
    for text in (
        good.replace("Error Requests: 0.00%", "Error Requests: 1.00%", 1),
        "Concurrent Nums: 1\nError Requests: 0.00%\n",
        good + "Traceback (most recent call last):\n",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            ci.check_pressure_log(path, levels)
    env = ci.pressure_environment({}, "served", "/models/m", 7080, [1, 2, 4], False)
    assert env["LLM_AUTO_DATASET_CONF"] == "tk_in:12000,tk_out:350,conc:1-2-4"


def test_gpu_selection_skips_busy_devices_and_maps_to_host_indices(monkeypatch):
    seen = {}

    def run(argv, env, **kwargs):
        seen["visible"] = env["HIP_VISIBLE_DEVICES"]
        return subprocess.CompletedProcess(argv, 0, stdout="[1, 3]\n", stderr="")

    monkeypatch.setattr(ci.subprocess, "run", run)
    assert ci.select_gpus({}, ["0", "2", "5", "7"], 2) == ["2", "7"]
    assert seen["visible"] == "0,2,5,7"
    with pytest.raises(RuntimeError, match="Need 4 idle GPUs.*idle: 2,7"):
        ci.select_gpus({}, ["0", "2", "5", "7"], 4)


@pytest.mark.parametrize(
    ("case_index", "spec_algo", "disable_radix_cache", "expected_ok"),
    [
        (0, None, False, True),
        (0, None, True, False),
        (0, "EAGLE", False, False),
        (1, "EAGLE", False, True),
        (1, None, False, False),
    ],
)
def test_wait_ready_checks_mode_and_radix_cache(
    monkeypatch, tmp_path, case_index, spec_algo, disable_radix_cache, expected_ok
):
    case = ci.CASES[case_index]
    model_path = tmp_path / case[1]
    served_name = f"qwen38-{case[0]}"

    class FakeServer:
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr(ci, "urlopen", lambda *a, **kw: contextlib.nullcontext())

    def fake_http_json(url):
        if url.endswith("/v1/models"):
            return {"data": [{"id": served_name}]}
        return {
            "server_args": {
                "model_path": str(model_path),
                "tp_size": case[2],
                "speculative_algorithm": spec_algo,
                "disable_radix_cache": disable_radix_cache,
            }
        }

    monkeypatch.setattr(ci, "http_json", fake_http_json)

    def wait():
        return ci.wait_ready(
            FakeServer(), "http://127.0.0.1:7080", case, model_path, served_name, 5
        )

    if expected_ok:
        assert wait()["server_args"]["tp_size"] == 2
    else:
        with pytest.raises(ValueError, match="Endpoint does not match"):
            wait()


@pytest.mark.parametrize("mtp", ["0", "1"])
def test_launch_script_selects_the_atom_backend_and_mtp(tmp_path, mtp):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    fake = tmp_path / "python"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "env | grep -E '^(SGLANG_PLUGINS|SGLANG_EXTERNAL_MODEL_PACKAGE|"
        "ATOM_QWEN4_EXP_SP_SDMA|ATOM_GDN_[A-Z_]+|ATOM_ENABLE_REPLAYSSM|"
        "CUDA_VISIBLE_DEVICES)=' | sort\n"
        'printf "ARG %s\\n" "$@"\n'
    )
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ci.CI_DIR / ci.LAUNCH_SCRIPT)],
        env={
            **os.environ,
            "SERVER_PYTHON": str(fake),
            "MODEL_PATH": str(model),
            "SERVED_MODEL_NAME": "served",
            "MTP": mtp,
            "CUDA_VISIBLE_DEVICES": "4,5",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    out = result.stdout
    assert "SGLANG_PLUGINS=atom_sglang" in out
    assert "SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models" in out
    assert "ATOM_QWEN4_EXP_SP_SDMA=1" in out
    for flag in (
        "ATOM_GDN_PREFILL_FRONT=1",
        "ATOM_GDN_CHUNK_O=aiter",
        "ATOM_GDN_FUSED_DECODE=1",
    ):
        assert flag in out
    # The fused MTP verify runs on the batched verify path.
    assert ("ATOM_ENABLE_REPLAYSSM=0" in out) == (mtp == "1")
    assert "CUDA_VISIBLE_DEVICES" not in out
    assert "ARG served" in out and "ARG --tp-size\nARG 2" in out
    assert ("ARG EAGLE" in out) == (mtp == "1")
