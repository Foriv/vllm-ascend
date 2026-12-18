# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-order Kimi K3.1 HiF4 diagnostic on dedicated A3 devices.

Use VLLM_ENABLE_V1_MULTIPROCESSING=0 and the V2 runner for both runs.
Run 'eager' and 'graph' in separate processes with the same ModelSlim checkpoint
and a JSON array of eight distinct, already templated prompt token ID lists.
Pass --tp 2 to each run for two spawned workers with the in-process engine.
Use --tp 16 with eager only for the four-layer E256 checkpoint on one host.
Use 'pp4' on four dedicated A3 hosts for a TP16 x PP4 eager smoke test.
'compare' runs offline. It checks actual V2 batch ordering before attributing
differences to a stage. Time complete, untraced generate calls separately.
Communication counts cover Python TP communicator calls in traced steps.
Device collectives inside a replay do not re-enter Python and are not counted.
A driver alarm was observed on one A3 stack after correct replay. Check
device health externally after each process exits.
"""

import argparse
import json
import math
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

_BATCHES = (2, 3, 4, 8)
_CAPTURE = (1, 2, 4, 8)
_OUTPUT = 8
_TOP = 5
_CONTEXT = 1024
_TP1_TIMED = (2, 4, 8)
_EAGER_TP = (1, 2, 16)
_GRAPH_TP = (1, 2)
_TRIALS = 3


def _cases():
    # Return to the original order after other graph sizes and reversed routes.
    forward = [list(range(b)) for b in _BATCHES]
    return forward + [ids[::-1] for ids in forward] + forward


def _check_prompts(prompts):
    if (
        not isinstance(prompts, list)
        or len(prompts) != max(_BATCHES)
        or any(not isinstance(p, list) or len(p) < 2 or any(type(t) is not int or t < 0 for t in p) for p in prompts)
    ):
        raise ValueError("Expected eight prompt token lists, each with at least two tokens")
    if len(set(map(tuple, prompts))) != len(prompts) or sum(map(len, prompts)) > _CONTEXT:
        raise ValueError("Need distinct prompts that fit into one prefill step")


@contextmanager
def _trace_worker(runner, prompts, communicator=None):
    """Trace only CPU metadata. Never carry graph objects or device tensors over RPC."""
    lookup = {tuple(p): i for i, p in enumerate(prompts)}
    requests: dict[str, int] = {}
    steps: list[dict] = []
    prepare = runner.prepare_inputs
    manager = runner.cudagraph_manager
    replay = manager.run_fullgraph

    def record_inputs(scheduler_output, *args, **kwargs):
        for req in scheduler_output.scheduled_new_reqs:
            requests[req.req_id] = lookup[tuple(req.prompt_token_ids)]
        batch = prepare(scheduler_output, *args, **kwargs)
        step = dict(
            order=[requests[r] for r in batch.req_ids],
            counts=[int(x) for x in batch.num_scheduled_tokens],
            graph=0,
        )
        if communicator is not None:
            step.update(padded_tokens=int(batch.num_tokens_after_padding), python_all_reduce=0)
        steps.append(step)
        return batch

    def record_replay(desc):
        if communicator is not None and manager.graphs.get(desc) is None:
            raise RuntimeError("No captured V2 graph for this descriptor")
        result = replay(desc)
        if not steps or steps[-1]["graph"]:
            raise RuntimeError("Unexpected graph replay outside one model step")
        steps[-1]["graph"] = int(desc.num_tokens)
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(runner, "prepare_inputs", record_inputs))
        stack.enter_context(patch.object(manager, "run_fullgraph", record_replay))
        if communicator is not None:
            all_reduce = communicator.all_reduce

            def record_reduce(*args, **kwargs):
                result = all_reduce(*args, **kwargs)
                if steps:
                    steps[-1]["python_all_reduce"] += 1
                return result

            stack.enter_context(patch.object(communicator, "all_reduce", record_reduce))
        yield steps


def _rank_trace(worker, action, prompts=None):
    """Worker-side RPC. Keep the context and callbacks local to each spawned worker."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    runner = worker.model_runner
    state = getattr(runner, "_hif4_batch_trace", None)
    if action == "start":
        if state is not None or group.device_communicator is None:
            raise RuntimeError("Expected a fresh worker and a TP device communicator")
        with ExitStack() as stack:
            steps = stack.enter_context(_trace_worker(runner, prompts, group.device_communicator))
            runner._hif4_batch_trace = (stack.pop_all(), steps)
    elif action == "read" and state is not None:
        _, steps = state
        batch = steps.copy()
        steps.clear()
        return dict(rank=group.rank_in_group, steps=batch)
    elif action == "stop":
        if state is not None:
            del runner._hif4_batch_trace
            state[0].close()
    else:
        raise RuntimeError("Unexpected TP trace state")
    return group.rank_in_group


def _tp16_layout(model, stage=None):
    """Read shapes on each worker before generation. Do not copy parameter data over RPC."""
    from vllm.distributed import get_tp_group

    layers = model.language_model.model.layers
    layout = {"layers": len(layers)}
    if stage in (None, 0):
        layout["dense_down"] = list(layers[0].mlp.down_proj.weight.shape)
    for i in (1, 2, 3):
        if stage not in (None, i):
            continue
        moe = layers[i].block_sparse_moe
        routed = moe.experts.routed_experts
        for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            layout[f"{i}.{name}"] = list(getattr(routed, name).shape)
        layout[f"{i}.shared_down"] = list(moe.shared_experts.down_proj.weight.shape)
    if stage in (None, 3):
        attn = layers[3].self_attn
        layout["indexer_wq_b"] = list(attn.indexer.wq_b.weight.shape)
        layout["indexer_hif4"] = any(getattr(m, "simulate_hif4", False) is True for m in attn.modules())
    return {"rank": get_tp_group().rank_in_group, "layout": layout}


def _validate_tp16_layout(records, stage=None):
    if sorted(r["rank"] for r in records) != list(range(16)):
        raise ValueError("Missing TP16 worker layout")
    expected = {"layers": 4}
    if stage in (None, 0):
        expected["dense_down"] = [7168, 2112]
    if stage in (None, 3):
        expected.update(indexer_wq_b=[4096, 1536], indexer_hif4=True)
    for i in (1, 2, 3):
        if stage not in (None, i):
            continue
        expected[f"{i}.w13_weight"] = [256, 384, 1792]
        expected[f"{i}.w13_weight_scale"] = [256, 384, 56]
        expected[f"{i}.w2_weight"] = [256, 3584, 96]
        expected[f"{i}.w2_weight_scale"] = [256, 3584, 3]
        expected[f"{i}.shared_down"] = [7168, 384]
    for record in records:
        for name, shape in expected.items():
            actual = record["layout"].get(name)
            if actual != shape:
                raise ValueError(f"TP16 rank {record['rank']} {name}: expected {shape}, got {actual}")


def _pp4_layout(model):
    import torch
    from vllm.distributed import get_pp_group, get_tp_group

    import vllm_ascend

    tp, pp = get_tp_group(), get_pp_group()
    text = model.language_model.model
    stage = pp.rank_in_group
    return dict(
        **_tp16_layout(model, stage),
        stage=stage,
        span=[text.start_layer, text.end_layer],
        global_rank=torch.distributed.get_rank(),
        host=os.environ["VLLM_HOST_IP"],
        device=torch.npu.current_device(),
        pid=os.getpid(),
        source=vllm_ascend.__file__,
        sizes=[tp.world_size, pp.world_size],
        backends=[str(torch.distributed.get_backend(g.device_group)) for g in (tp, pp)],
    )


def _validate_pp4_layout(records):
    if sorted(r["global_rank"] for r in records) != list(range(64)):
        raise ValueError("Expected all 64 global ranks")
    hosts = set()
    for stage in range(4):
        workers = [r for r in records if r["stage"] == stage]
        _validate_tp16_layout(workers, stage)
        host = workers[0]["host"]
        if not host or host in hosts or any(w["host"] != host for w in workers):
            raise ValueError("Expected one distinct host per stage")
        hosts.add(host)
        if sorted(w["device"] for w in workers) != list(range(16)) or len({w["pid"] for w in workers}) != 16:
            raise ValueError("Expected 16 distinct worker devices and processes per host")
        for worker in workers:
            if (
                worker["span"] != [stage, stage + 1]
                or worker["global_rank"] != stage * 16 + worker["rank"]
                or worker["sizes"] != [16, 4]
                or worker["backends"] != ["hccl", "hccl"]
            ):
                raise ValueError(f"Invalid TP16 PP4 placement or communication for rank {worker['global_rank']}")


def _rank_snapshot(worker):
    import torch
    from vllm.distributed import get_tp_group

    import vllm_ascend

    group = get_tp_group()
    manager = worker.model_runner.cudagraph_manager
    # Read the populated table, not the configured capture sizes or candidate list.
    captured = sorted(int(desc.num_tokens) for desc, graph in manager.graphs.items() if graph is not None)
    return dict(
        rank=group.rank_in_group,
        tp_size=group.world_size,
        device=torch.npu.current_device(),
        pid=os.getpid(),
        source=vllm_ascend.__file__,
        backend=str(torch.distributed.get_backend(group.device_group)),
        communicator=type(group.device_communicator).__name__,
        captured=captured,
        peak_allocated=torch.npu.max_memory_allocated(),
        peak_reserved=torch.npu.max_memory_reserved(),
    )


@contextmanager
def _trace_batches(llm, prompts, tp):
    if tp == 1:
        runner = llm.llm_engine.model_executor.driver_worker.model_runner
        with _trace_worker(runner, prompts) as steps:

            def read_local():
                batch = steps.copy()
                steps.clear()
                return dict(steps=batch)

            yield read_local
        return

    def read_workers():
        traces = sorted(llm.collective_rpc(_rank_trace, args=("read",)), key=lambda r: r["rank"])
        if [r["rank"] for r in traces] != list(range(tp)):
            raise RuntimeError("Missing TP worker trace")
        return dict(steps=traces[0]["steps"], rank_steps=traces)

    try:
        if sorted(llm.collective_rpc(_rank_trace, args=("start", prompts))) != list(range(tp)):
            raise RuntimeError("Failed to install all TP worker traces")
        yield read_workers
    finally:
        llm.collective_rpc(_rank_trace, args=("stop",))


def _generate_batch(llm, prompts, sampling, order):
    responses = llm.generate([dict(prompt_token_ids=prompts[i]) for i in order], sampling, use_tqdm=False)
    outputs = []
    for i, response in zip(order, responses, strict=True):
        if list(response.prompt_token_ids) != prompts[i]:
            raise ValueError("The model received different prompt IDs")
        (choice,) = response.outputs
        outputs.append(
            dict(
                ids=list(choice.token_ids),
                top=[{str(t): item.logprob for t, item in group.items()} for group in choice.logprobs],
            )
        )
    return outputs


def _generate(llm, prompts, sampling, tp=1):
    rows = []
    with _trace_batches(llm, prompts, tp) as read_steps:
        for order in _cases():
            outputs = _generate_batch(llm, prompts, sampling, order)
            rows.append(dict(order=order, outputs=outputs, **read_steps()))
    return rows


def _measure(llm, prompts, sampling, synchronize, tp=1):
    """First batch and three warmed end-to-end samples for each batch size."""
    results = []
    for size in _TP1_TIMED if tp == 1 else _BATCHES:
        for trial in range(_TRIALS + 1):
            inputs = [dict(prompt_token_ids=p) for p in prompts[:size]]
            synchronize()
            start = time.perf_counter()
            replies = llm.generate(inputs, sampling, use_tqdm=False)
            # Synchronous generate returns CPU outputs. Keep worker RPC latency
            # out of multi-worker wall time, preserving the original TP1 boundaries.
            if tp == 1:
                synchronize()
            elapsed = time.perf_counter() - start
            ids = []
            for prompt, response in zip(prompts[:size], replies, strict=True):
                (choice,) = response.outputs
                if list(response.prompt_token_ids) != prompt or len(choice.token_ids) != _OUTPUT:
                    raise ValueError("Invalid benchmark workload")
                ids.append(list(choice.token_ids))
            results.append(dict(batch=size, trial=trial, seconds=elapsed, ids=ids))
            print(f"batch={size} trial={trial} elapsed={elapsed:.6f}", flush=True)
    return results


def _release_rank(worker):
    import torch

    torch.npu.synchronize()
    manager = worker.model_runner.cudagraph_manager
    if manager is not None:
        manager.release_graphs()
        torch.npu.synchronize()


def _shutdown(llm, synchronize, tp=1):
    """Release V2 graph references while model buffers are still live."""
    engine = llm.llm_engine
    try:
        if tp > 1:
            llm.collective_rpc(_release_rank)
        else:
            synchronize()
            manager = engine.model_executor.driver_worker.model_runner.cudagraph_manager
            if manager is not None:
                manager.release_graphs()
                synchronize()
    finally:
        engine.engine_core.shutdown()


def _options(model, tp):
    options = dict(
        model=model,
        tensor_parallel_size=tp,
        distributed_executor_backend="uni" if tp == 1 else "mp",
        quantization="ascend",
        dtype="bfloat16",
        tokenizer_mode="kimi_k3",
        reasoning_parser="kimi_k3",
        trust_remote_code=True,
        max_model_len=_CONTEXT,
        max_num_batched_tokens=_CONTEXT,
        max_num_seqs=max(_BATCHES),
        enable_prefix_caching=False,
        kv_cache_memory_bytes=512 * 1024**2,
        kv_cache_dtype="auto",
        attention_config=dict(indexer_kv_dtype="auto"),
        skip_mm_profiling=True,
        async_scheduling=False,
        seed=0,
        additional_config=dict(
            weight_nz_mode=0,
            quantization_simulation_config=dict(mxfp8_linear=True, hif4_weights=True, indexer_hif4=True),
        ),
    )
    if tp > 1:
        options.update(enable_expert_parallel=False, pipeline_parallel_size=1, data_parallel_size=1)
    sample_args = dict(temperature=0, seed=0, max_tokens=_OUTPUT, ignore_eos=True, logprobs=_TOP, detokenize=False)
    return dict(engine=options, sampling=sample_args)


def _execution(mode, tp):
    if tp not in (_GRAPH_TP if mode == "graph" else _EAGER_TP):
        raise ValueError(f"Unsupported {mode} TP size: {tp}")
    graph = dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY")
    graph["decode_cudagraph_capture_request_sizes" if tp == 2 else "cudagraph_capture_sizes"] = list(_CAPTURE)
    return dict(enforce_eager=False, compilation_config=graph) if mode == "graph" else dict(enforce_eager=True)


def _run(mode, model, prompts, output, tp=1):
    import torch
    import torch_npu  # noqa: F401
    from vllm import LLM, SamplingParams, envs

    _check_prompts(prompts)
    if envs.VLLM_ENABLE_V1_MULTIPROCESSING:
        raise RuntimeError("Run this offline probe with VLLM_ENABLE_V1_MULTIPROCESSING=0")
    if tp > 1 and envs.VLLM_WORKER_MULTIPROC_METHOD != "spawn":
        raise RuntimeError("Set VLLM_WORKER_MULTIPROC_METHOD=spawn for multi-worker TP")
    if torch.npu.device_count() != tp:
        raise RuntimeError("Expose exactly one dedicated A3 device per rank")
    pending = output.with_name(output.name + ".partial")
    if pending.exists() or output.exists():
        raise FileExistsError("Use a fresh output path for each run")
    settings = _options(model, tp)
    sampling = SamplingParams(**settings["sampling"])
    llm = LLM(**settings["engine"], **_execution(mode, tp))
    try:
        if tp == 16:
            layouts = sorted(llm.apply_model(_tp16_layout), key=lambda r: r["rank"])
            _validate_tp16_layout(layouts)
        synchronize = torch.npu.synchronize if tp == 1 else lambda: llm.collective_rpc("synchronize_device")
        measurements = _measure(llm, prompts, sampling, synchronize, tp)
        rows = _generate(llm, prompts, sampling, tp)
        # Rebuild the requested settings: the engine may normalize mutable fields in place.
        data = dict(
            mode=mode,
            options=_options(model, tp),
            execution=_execution(mode, tp),
            prompts=prompts,
            rows=rows,
            measurements=measurements,
        )
        if tp > 1:
            synchronize()
            data["ranks"] = sorted(llm.collective_rpc(_rank_snapshot), key=lambda r: r["rank"])
            if tp == 16:
                data["layouts"] = layouts
        else:
            data.update(peak_allocated=torch.npu.max_memory_allocated(), peak_reserved=torch.npu.max_memory_reserved())
        # Keep traces on teardown failure. Only the final file is eligible for comparison.
        with pending.open("x", encoding="utf-8") as f:
            json.dump(data, f)
    finally:
        _shutdown(llm, torch.npu.synchronize, tp)
    print("Engine shutdown returned", flush=True)
    _validate(data, mode)
    with output.open("x", encoding="utf-8") as f:
        json.dump(dict(data, shutdown_returned=True), f)
    pending.unlink()


def _validate_workers(run, tp):
    mode = run["mode"]
    if tp == 16:
        _validate_tp16_layout(run.get("layouts", []))
    if run["options"] != _options(run["options"]["engine"]["model"], tp) or run.get("execution") != _execution(
        mode, tp
    ):
        raise ValueError(f"Unexpected TP{tp} execution settings")
    ranks = run.get("ranks", [])
    if (
        [r["rank"] for r in ranks] != list(range(tp))
        or {r["device"] for r in ranks} != set(range(tp))
        or len({r["pid"] for r in ranks}) != tp
        or len({r["source"] for r in ranks}) != 1
    ):
        raise ValueError(f"Need {tp} distinct workers and devices using the same source")
    for rank in ranks:
        if (
            rank["tp_size"] != tp
            or rank["captured"] != (list(_CAPTURE) if mode == "graph" else [])
            or not rank["backend"]
            or (tp == 16 and "hccl" not in rank["backend"].lower())
            or rank["communicator"] in ("", "NoneType")
            or not 0 < rank["peak_allocated"] <= rank["peak_reserved"]
        ):
            raise ValueError(f"Invalid TP{tp} rank, capture, communication or memory evidence")


def _validate(run, mode):
    prompts = run["prompts"]
    _check_prompts(prompts)
    if run["mode"] != mode:
        raise ValueError(f"Expected {mode} results")
    tp = run["options"].get("engine", {}).get("tensor_parallel_size", 1)
    if tp in _EAGER_TP and tp > 1:
        _validate_workers(run, tp)
    elif tp != 1 or "ranks" in run:
        raise ValueError("Invalid tensor parallel size")
    batches = _TP1_TIMED if tp == 1 else _BATCHES
    expected = ((b, i) for b in batches for i in range(_TRIALS + 1))
    for (b, i), sample in zip(expected, run["measurements"], strict=True):
        if (
            (sample["batch"], sample["trial"]) != (b, i)
            or not math.isfinite(sample["seconds"])
            or sample["seconds"] <= 0
            or len(sample["ids"]) != b
            or any(len(ids) != _OUTPUT for ids in sample["ids"])
        ):
            raise ValueError("Invalid timing sample")
    for order, row in zip(_cases(), run["rows"], strict=True):
        if row["order"] != order or len(row["outputs"]) != len(order) or len(row["steps"]) != _OUTPUT:
            raise ValueError("Incomplete or reordered test cases")
        if tp > 1:
            traces = row.get("rank_steps", [])
            if [r["rank"] for r in traces] != list(range(tp)) or any(r["steps"] != row["steps"] for r in traces):
                raise ValueError("Missing or inconsistent TP rank traces")
        for n, step in enumerate(row["steps"]):
            if sorted(step["order"]) != sorted(order):
                raise ValueError("Split, missing or duplicate requests in a model step")
            counts = [len(prompts[i]) if n == 0 else 1 for i in step["order"]]
            size = next(b for b in _CAPTURE if b >= len(order))
            if step["counts"] != counts or step["graph"] != (size if mode == "graph" and n else 0):
                raise ValueError(f"Unexpected schedule or missing replay for {order} at step {n}")
            if tp > 1:
                if step["padded_tokens"] != (step["graph"] or sum(counts)):
                    raise ValueError(f"Unexpected TP{tp} token padding")
                calls = step["python_all_reduce"]
                if type(calls) is not int or calls < 0 or (not step["graph"] and not calls):
                    raise ValueError("Missing TP all-reduce in a non-replayed step")
        _validate_outputs(row["outputs"])


def _validate_outputs(outputs):
    for out in outputs:
        if len(out["ids"]) != _OUTPUT or len(out["top"]) != _OUTPUT:
            raise ValueError("Incomplete token or logprob data")
        for token, top in zip(out["ids"], out["top"], strict=True):
            if len(top) < _TOP or str(token) not in top or not all(map(math.isfinite, top.values())):
                raise ValueError("Invalid candidate logprobs")


def _differences(a, b, label):
    if [s["order"] for s in a["steps"]] != [s["order"] for s in b["steps"]]:
        yield dict(case=label, mismatch="worker order")
        return
    for prompt, lhs, rhs in zip(a["order"], a["outputs"], b["outputs"], strict=True):
        first = None
        for n, (x, y, u, v) in enumerate(zip(lhs["ids"], rhs["ids"], lhs["top"], rhs["top"], strict=True)):
            if first is None and u != v:
                first = dict(
                    position=n + 1,
                    same_candidates=u.keys() == v.keys(),
                    max_common_delta=max((abs(u[k] - v[k]) for k in u.keys() & v.keys()), default=None),
                )
            if x != y:
                # After divergence the prefixes are different, even if IDs later coincide.
                yield dict(case=label, prompt=prompt, first_top=first, first_id=n + 1, ids=[x, y])
                break
        else:
            if first is not None:
                yield dict(case=label, prompt=prompt, first_top=first, first_id=None)


def compare(eager, graph):
    if any(run.get("shutdown_returned") is not True for run in (eager, graph)):
        raise ValueError("Missing engine shutdown confirmation")
    _validate(eager, "eager")
    _validate(graph, "graph")
    if eager["prompts"] != graph["prompts"] or eager["options"] != graph["options"]:
        raise ValueError("Different model options or input IDs")
    for a, b in zip(eager.get("ranks", []), graph.get("ranks", []), strict=True):
        if any(a[k] != b[k] for k in ("device", "source", "backend", "communicator")):
            raise ValueError("Different TP worker setup")
    problems = []
    for a, b in zip(eager["measurements"], graph["measurements"], strict=True):
        if a["ids"] != b["ids"]:
            problems.append(dict(case=f"timing batch {a['batch']} trial {a['trial']}", mismatch="output IDs"))
    for i, (a, b) in enumerate(zip(eager["rows"], graph["rows"], strict=True)):
        problems.extend(_differences(a, b, f"eager vs graph {i}"))
    for run in (eager, graph):
        for i in range(len(_BATCHES)):
            problems.extend(
                _differences(run["rows"][i], run["rows"][i + 2 * len(_BATCHES)], f"{run['mode']} repeat {i}")
            )
    return problems


def _timing(run):
    results = []
    for batch in _BATCHES if "ranks" in run else _TP1_TIMED:
        warmup, *samples = [m["seconds"] for m in run["measurements"] if m["batch"] == batch]
        seconds = median(samples)
        tokens = batch * _OUTPUT
        results.append(
            dict(
                batch=batch,
                warmup_seconds=warmup,
                trial_seconds=samples,
                median_seconds=seconds,
                output_tokens_per_batch=tokens,
                output_tokens_per_second=tokens / seconds,
            )
        )
    return results


def _rank_summary(run):
    ranks = []
    for i, rank in enumerate(run.get("ranks", [])):
        steps = [s for row in run["rows"] for s in row["rank_steps"][i]["steps"]]
        ranks.append(
            dict(
                **rank,
                traced_replays_by_size={b: sum(s["graph"] == b for s in steps) for b in _CAPTURE},
                traced_padded_replays=sum(s["graph"] > len(s["order"]) for s in steps),
                python_all_reduce_prefill=sum(s["python_all_reduce"] for s in steps if min(s["counts"]) > 1),
                python_all_reduce_decode=sum(s["python_all_reduce"] for s in steps if max(s["counts"]) == 1),
                device_collectives_in_replay=None,
            )
        )
    return ranks


def _report(eager, graph):
    problems = compare(eager, graph)
    return dict(
        mismatches=problems,
        outputs_match=not problems,
        timing={run["mode"]: _timing(run) for run in (eager, graph)},
        ranks={run["mode"]: _rank_summary(run) for run in (eager, graph)},
        device_health_checked=False,
    )


def _pp4_options(args):
    settings = _options(args.model, 16)
    settings["engine"].update(
        pipeline_parallel_size=4,
        nnodes=4,
        node_rank=args.node_rank,
        master_addr=args.master_addr,
        master_port=args.master_port,
        enforce_eager=True,
    )
    return settings


def _run_pp4(args):
    import torch
    import torch_npu  # noqa: F401
    from vllm import LLM, SamplingParams, envs

    if envs.VLLM_ENABLE_V1_MULTIPROCESSING or envs.VLLM_WORKER_MULTIPROC_METHOD != "spawn":
        raise RuntimeError("Use the in-process engine with spawned TP workers")
    if torch.npu.device_count() != 16 or not os.environ.get("VLLM_HOST_IP"):
        raise RuntimeError("Each stage requires 16 dedicated devices and VLLM_HOST_IP")
    if os.environ.get("VLLM_PP_LAYER_PARTITION", "1,1,1,1") != "1,1,1,1":
        raise RuntimeError("Expected one layer per stage")
    if not (0 < args.master_port <= 65535) or not args.master_addr:
        raise ValueError("Invalid master address or port")
    prompts = json.loads(args.inputs.read_bytes())
    _check_prompts(prompts)
    settings = _pp4_options(args)
    if args.node_rank:
        # Match the MP headless worker path used by vLLM serve. Only node zero
        # owns the scheduler, calls generate and writes results.
        from vllm.engine.arg_utils import EngineArgs
        from vllm.usage.usage_lib import UsageContext
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        config = EngineArgs(**settings["engine"]).create_engine_config(
            usage_context=UsageContext.LLM_CLASS, headless=True
        )
        executor = MultiprocExecutor(config, monitor_workers=False)
        executor.start_worker_monitor(inline=True)
        return

    if args.output is None or args.output.exists():
        raise ValueError("Node zero requires a fresh output path")
    sampling = SamplingParams(**settings["sampling"])
    llm = LLM(**settings["engine"])
    rows = []
    try:
        layouts = sorted(llm.apply_model(_pp4_layout), key=lambda r: r["global_rank"])
        _validate_pp4_layout(layouts)
        for batch in _BATCHES:
            order = list(range(batch))
            outputs = _generate_batch(llm, prompts, sampling, order)
            _validate_outputs(outputs)
            rows.append(dict(order=order, outputs=outputs))
    finally:
        llm.llm_engine.engine_core.shutdown()
    report = dict(mode="pp4", options=_pp4_options(args), prompts=prompts, layouts=layouts, rows=rows)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("eager", "graph"):
        run = commands.add_parser(name)
        run.add_argument("model")
        run.add_argument("inputs", type=Path)
        run.add_argument("output", type=Path)
        run.add_argument("--tp", type=int, choices=_EAGER_TP if name == "eager" else _GRAPH_TP, default=1)
    multi = commands.add_parser("pp4")
    multi.add_argument("model")
    multi.add_argument("inputs", type=Path)
    multi.add_argument("--output", type=Path, help="Result JSON on node zero")
    multi.add_argument("--node-rank", type=int, choices=range(4), required=True)
    multi.add_argument("--master-addr", required=True)
    multi.add_argument("--master-port", type=int, required=True)
    check = commands.add_parser("compare")
    check.add_argument("eager", type=Path)
    check.add_argument("graph", type=Path)
    return parser.parse_args(argv)


def main():
    args = _parse_args()
    if args.mode == "pp4":
        _run_pp4(args)
        return 0
    if args.mode == "compare":
        report = _report(json.loads(args.eager.read_bytes()), json.loads(args.graph.read_bytes()))
        print(json.dumps(report, allow_nan=False))
        return int(not report["outputs_match"])
    _run(args.mode, args.model, json.loads(args.inputs.read_bytes()), args.output, args.tp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
