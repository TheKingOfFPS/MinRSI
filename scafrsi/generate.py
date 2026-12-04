"""Run one independently resumable inference shard with the frozen vLLM protocol."""
import argparse
import time

from greedy_core import assert_idle_gpu, digest, dump, prompt, protocol, read, rows, sha, tokenizer, write_rows


def plain(value):
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def run(args):
    if (args.output / "COMPLETE.json").exists():
        done = read(args.output / "COMPLETE.json")
        assert done["work_sha256"] == sha(args.work) and done["model_identity"] == args.identity
        return
    gpu = assert_idle_gpu()
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.engine.input_processor import InputProcessor

    spec = protocol()
    tok = tokenizer()
    work = rows(args.work)[args.shard::args.shards]
    work.sort(key=lambda row: (row["panel"], len(tok.encode(prompt(row, spec), add_special_tokens=False)), row["id"]))
    batch_identity = digest([spec["sha256"], sha(args.work), args.identity, args.shard, args.shards])
    args.output.mkdir(parents=True, exist_ok=True)
    effective = {}
    original_process = InputProcessor.process_inputs

    def inspect_request(self, *positional, **keywords):
        request = original_process(self, *positional, **keywords)
        sampling = request.sampling_params
        actual = {key: plain(getattr(sampling, key)) for key in sampling.__struct_fields__}
        assert actual["max_tokens"] == 2048 and actual["n"] == 1
        assert actual["repetition_penalty"] == 1.0 and actual["ignore_eos"] is False
        assert set(actual["_all_stop_token_ids"]) == set(spec["eos_token_ids"])
        effective[request.request_id] = actual
        return request

    InputProcessor.process_inputs = inspect_request
    started = time.monotonic()
    llm = LLM(model=args.model, **spec["engine"])
    initialized = time.monotonic()
    dump(args.output / "engine.json", {
        "model": args.model, "model_identity": args.identity, "gpu": gpu,
        "protocol": spec["sha256"], "init_seconds": initialized - started,
        "config": str(llm.llm_engine.vllm_config),
    })

    def generate(batch):
        prefixes = [tok.encode(prompt(row, spec), add_special_tokens=False) for row in batch]
        assert all(len(prefix) + 2048 <= spec["engine"]["max_model_len"] for prefix in prefixes)
        configs = [
            dict(spec["sampled_generation"], seed=row["sampling_seed"])
            if "sampling_seed" in row else spec["greedy_generation"] for row in batch
        ]
        params = [SamplingParams(**config) for config in configs]
        torch.cuda.synchronize()
        tick = time.monotonic()
        outputs = llm.generate([{"prompt_token_ids": prefix} for prefix in prefixes], params, use_tqdm=False)
        torch.cuda.synchronize()
        result = []
        for row, prefix, config, output in zip(batch, prefixes, configs, outputs, strict=True):
            assert output.prompt_token_ids == prefix and len(output.outputs) == 1
            actual = effective.pop(output.request_id)
            for key in ("temperature", "top_p", "top_k", "min_p", "seed", "stop",
                        "presence_penalty", "frequency_penalty", "detokenize",
                        "skip_special_tokens", "include_stop_str_in_output"):
                expected = 0 if key == "top_k" and config["temperature"] == 0 else config[key]
                assert actual[key] == expected, (key, actual[key], expected)
            completion = output.outputs[0]
            result.append({
                "id": row["id"], "panel": row["panel"], "generation": completion.text,
                "completion_token_ids": list(completion.token_ids),
                "completion_tokens": len(completion.token_ids), "prompt_tokens": len(prefix),
                "prompt_token_ids_sha256": digest(prefix),
                "finish_reason": completion.finish_reason, "stop_reason": completion.stop_reason,
                "effective": actual,
            })
        return result, time.monotonic() - tick

    if args.control:
        control = [row for row in work if row["panel"] == "policy"][:8]
        assert len(control) == 8
        first, _ = generate(control)
        reverse = list(reversed(control))
        second = []
        for offset in range(0, len(reverse), 2):
            part, _ = generate(reverse[offset:offset + 2])
            second.extend(part)
        first = {record["id"]: record for record in first}
        assert first == {record["id"]: record for record in second}, "Batch-order control differed"
        dump(args.output / "reproducibility.json", {"passed": True, "n": len(first), "model_identity": args.identity})
    result = []
    seconds = 0.0
    for offset in range(0, len(work), 128):
        path = args.output / "batches" / f"{offset:05d}.json.gz"
        if path.exists():
            saved = rows(path)[0]
            assert saved["identity"] == batch_identity
        else:
            records, elapsed = generate(work[offset:offset + 128])
            saved = {"identity": batch_identity, "rows": records, "seconds": elapsed, "gpu": gpu}
            write_rows(path, [saved])
        assert [row["id"] for row in saved["rows"]] == [row["id"] for row in work[offset:offset + 128]]
        result.extend(saved["rows"])
        seconds += saved["seconds"]
        print("INFER", args.shard, len(result), "/", len(work), flush=True)
    path = args.output / "generations.jsonl.gz"
    write_rows(path, result)
    dump(args.output / "COMPLETE.json", {
        "n": len(result), "seconds": seconds, "gpu": gpu, "init_seconds": initialized - started,
        "tokens": sum(row["completion_tokens"] for row in result),
        "sha256": sha(path), "work_sha256": sha(args.work), "model_identity": args.identity,
    })


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shard", default=0, type=int)
    parser.add_argument("--shards", default=1, type=int)
    parser.add_argument("--control", action="store_true")
    run(parser.parse_args())
