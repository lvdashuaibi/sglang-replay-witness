# Does another request's EOS setting change greedy decoding?

This probe compares the generated token IDs of a fixed target while varying only the EOS setting of one other request in the same batch. It uses the public [SGLang Engine API](https://github.com/sgl-project/sglang/blob/61b581024afb42190abc37d51c31c410ddc98996/python/sglang/srt/entrypoints/engine.py). The supplied signature is a reference for comparison. An independent result requires a separate run.

## Run on a prepared GPU host

Use a single node with SGLang and its CUDA dependencies already installed. Copy `replay.py` and `fixture.json` together. Supply a local, complete model directory including weights, configuration and tokenizer. The reference setup uses the following versions.

| Component | Reference |
| --- | --- |
| SGLang | `61b581024afb42190abc37d51c31c410ddc98996` |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` |
| GPU and parallelism | Tesla T4, TP1 |

Use a fresh output filename in an existing writable directory. The script replaces that file at each checkpoint. Run TP2 separately if two GPUs are available.

```sh
python replay.py --model /path/to/model --fixture fixture.json --output tp1.json
python replay.py --model /path/to/model --fixture fixture.json --output tp2.json --tp 2
```

The script sets Hugging Face offline mode before loading the engine, requires local weights and makes no upload or download requests. SGLang uses local worker communication. For network isolation, run in a prepared environment with external egress disabled and local communication available. Use the supplied public fixture only. Token IDs can be decoded.

## Protocol

One engine handles 16 blocking calls to `generate`. Each call starts with `flush_cache()`. The two rounds reverse the order of paired calls. Row numbers below are zero-based fixture indices. The source is row 8 and the target is row 0. Sampling is greedy throughout, with a cap of three new tokens on row 8 and eight on every other row. The target's sampling parameters never change.

| Group | Rows | Source `ignore_eos` per round | Question |
| --- | --- | --- | --- |
| `full` | 0–8 | omitted and true | Does the target change? |
| `drop_one` | 0–6, 8 | omitted and true | Does the change survive removing row 7? |
| `pair` | 0, 8 | omitted and true | Does the change survive removing every filler? |
| `explicit_false` | 0–8 | false | Does explicit false agree with omission? |
| `solo` | 0 | no source | Is the isolated target stable across rounds? |

Both arms use the same SGLang installation. The labels refer to request settings. This experiment alone cannot identify a kernel, establish a code regression or prove a general fix.

The engine uses FP16, Triton attention, the PyTorch sampler, disabled overlap and disabled prefill/decode CUDA graphs. Page size is 16, token capacity 8192, request capacity 33, context 3072, prefill budget 4096, prefill chunk 2048, random seed 7 and static memory fraction 0.60. The JSON records the requested options.

## Read the result

The script suppresses engine logs. Inspect the JSON file for progress and results.

- Exit 0 and `status=complete` mean every call returned the expected row count and valid output lengths with a successful cache flush. Both matches and mismatches are complete results. A caught failure returns 2. Inspect `stage`, `error_type` and partial `runs`. A process killed mid-run can leave `status=running`.
- `summary` has one record per round. `full_changed`, `drop_one_changed` and `pair_changed` compare entire target token sequences. `explicit_false_agrees` compares both target and source with the omitted arm. A null check means data were incomplete.
- `signature_match` requires the omitted target to match `fixture.signature[1]` (ending in 5711), the true target to match `signature[0]` (ending in 8609), and the source to change from `signature[2]` (23, 151645) to those two tokens followed by a third. The fixture signature is used only after generation. A different target change is worth reporting even when this check is false.
- `runs` includes the actual target and source IDs, their finish types, row indices and all output lengths. Report both rounds and every control. Share TP1 and TP2 separately with [the result template](RESULT_TEMPLATE.md).
- `reference` comes from the fixture. `environment` and `model` are observations. A null source commit means it could not be inferred. A Git HEAD can include local changes. A directory name is only a revision hint. Compare the SHA-256 digests with independently known artifacts and record any source changes or unresolved versions.

Review the report before sharing. It excludes prompt text, input IDs, model paths, hostnames, credentials, raw exceptions and worker logs. Avoid attaching private environment dumps or shell history.

## Reference scope and preparation

This is an AI-assisted community experiment for [repeatability and failure reduction](https://github.com/sgl-project/sglang/issues/59872). It does not implement multi-GPU StepTrace. The synthetic batch contains 84 input tokens in total. Seven one-token rows provide batch context. A changed target does not in itself indicate KV corruption. Changing when the source exits can also change batch geometry and numerical results. The two reduced controls are local checks, with no claim of global minimality.

The pinned source is the head tested from [PR 60011](https://github.com/sgl-project/sglang/pull/60011), available from the [author's fork](https://github.com/RunkaiTao/sglang/tree/61b581024afb42190abc37d51c31c410ddc98996). On a prepared compatible environment, download the [model revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) separately. For example, with the Hugging Face CLI installed:

```sh
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir ./model config.json model.safetensors tokenizer.json tokenizer_config.json
python replay.py --model ./model --output tp1.json
```

The reference weight SHA-256 is `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. The runner checks response order, successful completion, and zero reported retractions. The signature requires a source stop in the omitted arm and a length finish with true. A failed control or unstable solo result limits interpretation even if the two full-batch calls match the signature. Record deviations in the template.
