# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import pickle
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from tests.e2e.quantization import hif4_a3_batch_probe as probe
from tests.e2e.quantization import hif4_a3_graph_probe as component


def test_no_implicit_component_run():
    with pytest.raises(SystemExit):
        component._parse_args([])
    with pytest.raises(SystemExit):
        component._parse_args(["--case", "moe", "--batch", "1"])
    for case in ("add-eager", "add-graph", "mxfp8", "moe", "combined"):
        args = component._parse_args(["--case", case, "--batch", "4"])
        assert args.case == case and args.batch == 4


def test_component_capture_keeps_workspace_until_capture_ends():
    history = []

    @contextmanager
    def guard():
        history.append("guard")
        yield
        history.append("release")

    @contextmanager
    def capture(graph):
        history.append("capture")
        yield
        history.append("end")

    npu = SimpleNamespace(
        synchronize=lambda: history.append("sync"),
        NPUGraph=lambda: SimpleNamespace(reset=lambda: history.append("delete graph")),
        graph=capture,
    )
    with pytest.raises(ValueError, match="bad result"), component._capture(npu, lambda: history.append("op"), guard):
        raise ValueError("bad result")
    assert history == ["op", "sync", "guard", "capture", "op", "end", "release", "sync", "delete graph", "sync"]


def test_add_eager_control_never_captures(monkeypatch):
    syncs = []
    monkeypatch.setattr(component.torch, "npu", SimpleNamespace(synchronize=lambda: syncs.append(1)), raising=False)
    component._projection_control("add-eager", 4, "cpu", component.torch.Generator().manual_seed(42))
    assert syncs == [1]


def _run(mode):
    """Exercise the trace and comparator without vLLM, device calls or HTTP."""
    prompts = [[100, i, i] for i in range(8)]
    manager = SimpleNamespace(run_fullgraph=lambda desc: desc.num_tokens)
    runner = SimpleNamespace(prepare_inputs=lambda sched: sched.batch, cudagraph_manager=manager)
    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(model_executor=SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner)))
    )
    prepare, replay = runner.prepare_inputs, manager.run_fullgraph

    def generate(inputs, sampling, use_tqdm):
        requests = [
            SimpleNamespace(req_id=str(i), prompt_token_ids=p["prompt_token_ids"]) for i, p in enumerate(inputs)
        ]
        size = len(requests)
        for n in range(8):
            # Worker order need not match client order, but must match between modes.
            batch = SimpleNamespace(
                req_ids=[r.req_id for r in reversed(requests)], num_scheduled_tokens=[1 if n else 3] * size
            )
            runner.prepare_inputs(SimpleNamespace(scheduled_new_reqs=[] if n else requests, batch=batch))
            if mode == "graph" and n:
                cap = 4 if size == 3 else size
                assert manager.run_fullgraph(SimpleNamespace(num_tokens=cap)) == cap
        outputs = []
        for req in requests:
            logs = [{t: SimpleNamespace(logprob=-float(t)) for t in range(5)} for _ in range(8)]
            choice = SimpleNamespace(token_ids=[0] * 8, logprobs=logs)
            outputs.append(SimpleNamespace(prompt_token_ids=req.prompt_token_ids, outputs=[choice]))
        return outputs

    llm.generate = generate
    rows = probe._generate(llm, prompts, None)
    assert runner.prepare_inputs is prepare and manager.run_fullgraph is replay
    samples = probe._measure(llm, prompts, None, lambda: None)
    return dict(
        mode=mode, options=dict(model="same"), prompts=prompts, rows=rows, measurements=samples, shutdown_returned=True
    )


def test_timing_samples_and_output_changes():
    eager, graph = _run("eager"), _run("graph")
    assert len(eager["measurements"]) == 12
    assert sum(len(m["ids"]) for m in graph["measurements"] if m["trial"]) == 42
    graph["measurements"][1]["ids"][0][0] = 9
    (issue,) = probe.compare(eager, graph)
    assert issue["case"] == "timing batch 2 trial 1"
    graph["measurements"][1]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="timing"):
        probe.compare(eager, graph)


@pytest.mark.parametrize("fail", [False, True])
def test_release_graphs_before_shutdown(fail):
    history = []

    def release():
        history.append("release")
        if fail:
            raise RuntimeError("release failed")

    runner = SimpleNamespace(cudagraph_manager=SimpleNamespace(release_graphs=release))
    engine = SimpleNamespace(
        model_executor=SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner)),
        engine_core=SimpleNamespace(shutdown=lambda: history.append("shutdown")),
    )
    llm = SimpleNamespace(llm_engine=engine)
    if fail:
        with pytest.raises(RuntimeError, match="release failed"):
            probe._shutdown(llm, lambda: history.append("sync"))
        assert history == ["sync", "release", "shutdown"]
    else:
        probe._shutdown(llm, lambda: history.append("sync"))
        assert history == ["sync", "release", "sync", "shutdown"]


def test_incomplete_shutdown_is_not_a_pass():
    graph = _run("graph")
    del graph["shutdown_returned"]
    with pytest.raises(ValueError, match="shutdown"):
        probe.compare(_run("eager"), graph)


def test_restore_worker_when_request_fails():
    def fail(desc):
        raise RuntimeError("failed replay")

    manager = SimpleNamespace(run_fullgraph=fail)
    runner = SimpleNamespace(prepare_inputs=None, cudagraph_manager=manager)
    with pytest.raises(RuntimeError, match="failed replay"), probe._trace_worker(runner, [[1, 2]]):
        manager.run_fullgraph(None)
    assert runner.prepare_inputs is None and manager.run_fullgraph is fail


def test_repeats_and_padding():
    eager, graph = _run("eager"), _run("graph")
    assert len(graph["rows"]) == 12
    assert graph["rows"][1]["steps"][1] == dict(order=[2, 1, 0], counts=[1, 1, 1], graph=4)
    assert graph["rows"][5]["steps"][1]["order"] == [0, 1, 2]
    assert probe.compare(eager, graph) == []


def test_distinguish_prefill_from_decode_and_stop_after_first_changed_id():
    eager, graph = _run("eager"), _run("graph")
    out = graph["rows"][4]["outputs"][0]
    out["top"][0]["3"] = -3.125
    out["ids"][5] = 1
    out["ids"][7] = 2
    (issue,) = probe.compare(eager, graph)
    assert issue["prompt"] == 1 and issue["first_id"] == 6
    assert issue["first_top"] == dict(position=1, same_candidates=True, max_common_delta=0.125)


def test_different_worker_order_disqualifies_comparison():
    graph = _run("graph")
    graph["rows"][4]["steps"][1]["order"].reverse()
    (issue,) = probe.compare(_run("eager"), graph)
    assert issue["mismatch"] == "worker order"


def test_candidate_ids_and_repeat_consistency():
    a, b = _run("eager"), _run("graph")
    for run in (a, b):
        top = run["rows"][-1]["outputs"][0]["top"][3]
        top["99"] = top.pop("4")
    issues = probe.compare(a, b)
    assert len(issues) == 2
    assert all(i["first_id"] is None and not i["first_top"]["same_candidates"] for i in issues)


@pytest.mark.parametrize("damage", ["miss", "extra", "split", "short", "nan", "settings", "input", "duplicate"])
def test_reject_incomplete_or_incomparable_runs(damage):
    graph = _run("graph")
    case = graph["rows"][1]
    if damage == "miss":
        case["steps"][1]["graph"] = 0
    elif damage == "extra":
        case["steps"][0]["graph"] = 4
    elif damage == "split":
        case["steps"][0]["order"].pop()
    elif damage == "short":
        case["outputs"][0]["ids"].pop()
    elif damage == "nan":
        case["outputs"][0]["top"][0]["0"] = float("nan")
    elif damage == "settings":
        graph["options"]["model"] = "different"
    elif damage == "input":
        graph["prompts"][0][0] += 1
    else:
        graph["prompts"][0] = graph["prompts"][1]
    with pytest.raises(ValueError):
        probe.compare(_run("eager"), graph)


class _Descriptor(NamedTuple):
    num_tokens: int


class _TPEngine:
    """Simulate worker-local objects. Only the RPC and its results cross the wire."""

    def __init__(self, mode, tp):
        self.graph = mode == "graph"
        self.workers = []
        self.current = None
        self.events = []
        self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: self.events.append("shutdown")))
        for rank in reversed(range(tp)):  # The RPC result order need not be rank order.
            group = SimpleNamespace(
                rank_in_group=rank,
                world_size=tp,
                device_group=object(),
                device_communicator=SimpleNamespace(all_reduce=lambda x: x),
            )
            manager = SimpleNamespace(
                graphs={_Descriptor(n): object() for n in (1, 2, 4, 8)} if self.graph else {},
                run_fullgraph=lambda desc: desc.num_tokens,
                release_graphs=lambda r=rank: self.events.append(("release", r)),
            )
            runner = SimpleNamespace(prepare_inputs=lambda sched: sched.batch, cudagraph_manager=manager)
            self.workers.append(SimpleNamespace(model_runner=runner, group=group))

    def rank(self):
        assert self.current is not None, "Driver must not touch worker devices"
        return self.current.group.rank_in_group

    def apply_model(self, fn):
        return self.collective_rpc(_apply_tp16_model, args=(fn,))

    def collective_rpc(self, method, args=()):
        method, args = pickle.loads(pickle.dumps((method, args)))
        if method == "synchronize_device":
            self.events.append("sync")
            return [None] * len(self.workers)
        records = []
        try:
            for worker in self.workers:
                self.current = worker
                records.append(method(worker, *args))
        finally:
            self.current = None
        return json.loads(json.dumps(records))

    def generate(self, inputs, sampling, use_tqdm):
        requests = [SimpleNamespace(req_id=str(i), **p) for i, p in enumerate(inputs)]
        batch = len(requests)
        traced = [hasattr(w.model_runner, "_hif4_batch_trace") for w in self.workers]
        assert len(set(traced)) == 1
        self.events.append("trace" if traced[0] else "timed")
        for worker in self.workers:
            runner = worker.model_runner
            for step in range(8):
                replay = self.graph and step > 0
                counts = [1 if step else len(r.prompt_token_ids) for r in reversed(requests)]
                padded = 4 if replay and batch == 3 else sum(counts)
                data = SimpleNamespace(
                    req_ids=[r.req_id for r in reversed(requests)],
                    num_scheduled_tokens=counts,
                    num_tokens_after_padding=padded,
                )
                runner.prepare_inputs(SimpleNamespace(scheduled_new_reqs=[] if step else requests, batch=data))
                if replay:
                    runner.cudagraph_manager.run_fullgraph(_Descriptor(padded))
                else:
                    assert worker.group.device_communicator.all_reduce(7) == 7
        logs = [{t: SimpleNamespace(logprob=-float(t)) for t in range(5)} for _ in range(8)]
        choice = SimpleNamespace(token_ids=[0] * 8, logprobs=logs)
        return [SimpleNamespace(prompt_token_ids=r.prompt_token_ids, outputs=[choice]) for r in requests]


def _mock_tp(monkeypatch, mode, tp=2):
    engine = _TPEngine(mode, tp)
    npu = SimpleNamespace(
        device_count=lambda: tp,
        current_device=engine.rank,
        synchronize=lambda: engine.events.append(("sync", engine.rank())),
        max_memory_allocated=lambda: 100 + engine.rank(),
        max_memory_reserved=lambda: 200 + engine.rank(),
    )
    torch = SimpleNamespace(npu=npu, distributed=SimpleNamespace(get_backend=lambda group: "hccl"))
    distributed = SimpleNamespace(get_tp_group=lambda: engine.current.group)
    envs = SimpleNamespace(VLLM_ENABLE_V1_MULTIPROCESSING=False, VLLM_WORKER_MULTIPROC_METHOD="spawn")
    vllm = SimpleNamespace(LLM=lambda **kw: engine, SamplingParams=dict, envs=envs)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(sys.modules, "vllm_ascend", SimpleNamespace(__file__="/src/vllm_ascend/__init__.py"))
    monkeypatch.setattr(probe, "os", SimpleNamespace(getpid=lambda: 101 + engine.rank()))
    return engine


@pytest.fixture
def tp2_runs(tmp_path, monkeypatch):
    results = []
    for mode in ("eager", "graph"):
        engine = _mock_tp(monkeypatch, mode)
        prompts = [[i] * (i + 2) for i in range(8)]
        output = tmp_path / f"{mode}.json"
        probe._run(mode, "/model", prompts, output, tp=2)
        assert engine.events[:32] == ["sync", "timed"] * 16
        assert engine.events[32:44] == ["trace"] * 12
        assert engine.events[-7:] == [
            ("sync", 1),
            ("release", 1),
            ("sync", 1),
            ("sync", 0),
            ("release", 0),
            ("sync", 0),
            "shutdown",
        ]
        assert all(not hasattr(w.model_runner, "_hif4_batch_trace") for w in engine.workers)
        results.append(json.loads(output.read_bytes()))
    return results


def test_tp2_diagnostics_and_medians(tp2_runs):
    eager, graph = tp2_runs
    assert graph["options"]["engine"]["distributed_executor_backend"] == "mp"
    assert graph["execution"]["compilation_config"] == {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
    }
    for i, duration in enumerate([99, 2, 3, 1]):
        graph["measurements"][4 + i]["seconds"] = duration
    report = probe._report(eager, graph)
    assert report["outputs_match"] and not report["device_health_checked"]
    assert [m["batch"] for m in report["timing"]["graph"]] == [2, 3, 4, 8]
    padded = report["timing"]["graph"][1]
    assert padded["warmup_seconds"] == 99 and padded["median_seconds"] == 2
    assert padded["output_tokens_per_batch"] == 24 and padded["output_tokens_per_second"] == 12
    for rank, record in enumerate(report["ranks"]["graph"]):
        assert record["rank"] == record["device"] == rank
        assert record["peak_allocated"] == 100 + rank
        assert record["traced_replays_by_size"] == {1: 0, 2: 21, 4: 42, 8: 21}
        assert record["traced_padded_replays"] == 21
        assert record["python_all_reduce_prefill"] == 12 and record["python_all_reduce_decode"] == 0
        assert record["device_collectives_in_replay"] is None
        assert report["ranks"]["eager"][rank]["python_all_reduce_decode"] == 84


@pytest.mark.parametrize("damage", ["rank", "pid", "device", "capture", "rpc", "replay", "padding", "comm", "mode"])
def test_tp2_both_workers_must_supply_matching_evidence(tp2_runs, damage):
    eager, graph = tp2_runs
    ranks = graph["ranks"]
    row = graph["rows"][1]
    traces = row["rank_steps"]
    if damage in ("rank", "pid", "device"):
        ranks[1][damage] = ranks[0][damage]
    elif damage == "capture":
        ranks[1]["captured"].remove(1)
    elif damage == "rpc":
        traces.pop()
    elif damage == "replay":
        traces[1]["steps"][1]["graph"] = 0
    elif damage == "mode":
        graph["execution"]["compilation_config"]["mode"] = 3
    else:
        for evidence in [row, *traces]:
            if damage == "padding":
                evidence["steps"][1]["padded_tokens"] = 3
            else:
                evidence["steps"][0]["python_all_reduce"] = 0
    with pytest.raises(ValueError):
        probe.compare(eager, graph)


def test_tp2_restore_both_workers_after_missing_graph(monkeypatch):
    engine = _mock_tp(monkeypatch, "graph")
    worker = engine.workers[-1]
    worker.model_runner.cudagraph_manager.graphs.clear()
    originals = [w.group.device_communicator.all_reduce for w in engine.workers]
    with pytest.raises(RuntimeError, match="No captured V2 graph"):
        probe._generate(engine, [[1, i] for i in range(8)], None, tp=2)
    assert all(not hasattr(w.model_runner, "_hif4_batch_trace") for w in engine.workers)
    assert [w.group.device_communicator.all_reduce for w in engine.workers] == originals


def test_tp2_is_opt_in():
    args = ["graph", "/model", "prompts.json", "run.json"]
    assert probe._parse_args(args).tp == 1
    assert probe._parse_args([*args, "--tp", "2"]).tp == 2
    with pytest.raises(SystemExit):
        probe._parse_args([*args, "--tp", "4"])


def _tp16_e256_model():
    ns = SimpleNamespace
    routed = ns(
        w13_weight=ns(shape=(256, 384, 1792)),
        w13_weight_scale=ns(shape=(256, 384, 56)),
        w2_weight=ns(shape=(256, 3584, 96)),
        w2_weight_scale=ns(shape=(256, 3584, 3)),
    )
    shared = ns(down_proj=ns(weight=ns(shape=(7168, 384))))
    moe = ns(experts=ns(routed_experts=routed), shared_experts=shared)
    layers = [ns(mlp=ns(down_proj=ns(weight=ns(shape=(7168, 2112)))))]
    layers.extend(ns(block_sparse_moe=moe) for _ in range(3))
    indexer = ns(wq_b=ns(weight=ns(shape=(4096, 1536))))
    layers[3].self_attn = ns(indexer=indexer, modules=lambda: [ns(simulate_hif4=True)])
    return ns(language_model=ns(model=ns(layers=layers)))


def test_tp16_eager_traces_all_workers_and_rejects_graph(monkeypatch, tmp_path):
    args = ["/model", "prompts.json", "run.json", "--tp", "16"]
    assert probe._parse_args(["eager", *args]).tp == 16
    with pytest.raises(SystemExit):
        probe._parse_args(["graph", *args])
    with pytest.raises(ValueError, match="Unsupported graph"):
        probe._execution("graph", 16)
    engine = _mock_tp(monkeypatch, "eager", tp=16)
    out = tmp_path / "tp16.json"
    probe._run("eager", "/model", [[i, i + 1] for i in range(8)], out, tp=16)
    run = json.loads(out.read_bytes())
    assert run["shutdown_returned"] and run["execution"] == {"enforce_eager": True}
    assert [r["rank"] for r in run["ranks"]] == list(range(16))
    assert all(("release", r) in engine.events for r in range(16))
    assert all(r["python_all_reduce_decode"] == 84 for r in probe._rank_summary(run))
    run["layouts"][-1]["layout"]["2.w2_weight_scale"][-1] = 24
    with pytest.raises(ValueError, match="rank 15 2.w2_weight_scale"):
        probe._validate(run, "eager")
    run["layouts"][-1]["layout"]["2.w2_weight_scale"][-1] = 3
    run["ranks"][-1]["backend"] = "gloo"
    with pytest.raises(ValueError, match="communication"):
        probe._validate(run, "eager")
    run["ranks"][-1]["backend"] = "hccl"
    run["rows"][-1]["rank_steps"].pop()
    with pytest.raises(ValueError, match="rank traces"):
        probe._validate(run, "eager")


def _apply_tp16_model(worker, fn):
    return fn(_tp16_e256_model())


def _pp4_args(tmp_path, rank):
    inputs = tmp_path / "prompts.json"
    inputs.write_text(json.dumps([[i, i + 1] for i in range(8)]))
    args = ["pp4", "/model", str(inputs), "--master-addr", "node0", "--master-port", "29501", "--node-rank", str(rank)]
    if not rank:
        args.extend(["--output", str(tmp_path / "result.json")])
    return probe._parse_args(args)


def test_a3_pp4_eager_head(monkeypatch, tmp_path):
    engine = _mock_tp(monkeypatch, "eager", tp=16)
    dist = sys.modules["vllm.distributed"]
    probe.os.environ = {"VLLM_HOST_IP": "node0"}

    def apply_model(fn):
        records = []
        for stage in range(4):
            probe.os.environ["VLLM_HOST_IP"] = f"node{stage}"
            dist.get_pp_group = lambda s=stage: SimpleNamespace(rank_in_group=s, world_size=4, device_group=object())
            sys.modules["torch"].distributed.get_rank = lambda s=stage: 16 * s + engine.rank()
            model = _tp16_e256_model()
            text = model.language_model.model
            text.start_layer, text.end_layer = stage, stage + 1
            text.layers = [v if i == stage else None for i, v in enumerate(text.layers)]
            for worker in engine.workers:
                engine.current = worker
                records.append(fn(model))
        engine.current = None
        return records

    engine.apply_model = apply_model
    args = _pp4_args(tmp_path, 0)
    probe._run_pp4(args)
    run = json.loads(args.output.read_bytes())
    options = run["options"]["engine"]
    assert options["enforce_eager"] and options["nnodes"] == options["pipeline_parallel_size"] == 4
    assert options["tensor_parallel_size"] == 16 and options["data_parallel_size"] == 1
    assert [len(row["outputs"]) for row in run["rows"]] == [2, 3, 4, 8]
    assert engine.events[-1] == "shutdown"
    records = run["layouts"]
    assert [r["global_rank"] for r in records] == list(range(64))
    with pytest.raises(ValueError, match="64 global"):
        probe._validate_pp4_layout(records[:-1])
    for field, bad in (
        ("host", "node0"),
        ("span", [0, 4]),
        ("sizes", [16, 1]),
        ("backends", ["hccl", "gloo"]),
        ("device", 0),
        ("pid", records[48]["pid"]),
        ("layout", {}),
    ):
        with pytest.raises(ValueError):
            probe._validate_pp4_layout([*records[:-1], {**records[-1], field: bad}])


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_a3_pp4_follower_has_no_scheduler(monkeypatch, tmp_path, rank):
    engine = _mock_tp(monkeypatch, "eager", tp=16)
    probe.os.environ = {"VLLM_HOST_IP": f"node{rank}"}
    calls = []

    def construct(**settings):
        calls.append(settings)
        return SimpleNamespace(create_engine_config=lambda **config: config)

    def executor(config, monitor_workers):
        assert config == {"usage_context": "offline", "headless": True} and monitor_workers is False
        return SimpleNamespace(start_worker_monitor=lambda inline: calls.append(inline))

    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", SimpleNamespace(EngineArgs=construct))
    monkeypatch.setitem(
        sys.modules, "vllm.usage.usage_lib", SimpleNamespace(UsageContext=SimpleNamespace(LLM_CLASS="offline"))
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.executor.multiproc_executor", SimpleNamespace(MultiprocExecutor=executor))
    args = _pp4_args(tmp_path, rank)
    probe._run_pp4(args)
    settings = probe._pp4_options(_pp4_args(tmp_path, 0))["engine"]
    assert calls == [{**settings, "node_rank": rank}, True]
    assert not engine.events and not (tmp_path / "result.json").exists()
