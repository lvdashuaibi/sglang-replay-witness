"""Optional two-GPU diagnostic for a prepared checkout of SGLang PR #60011.

Usage: TP_ROOT=/path/to/run python rank_probe.py
TP_ROOT must contain sg/ at the pinned SGLang revision and model/ with the
pinned local weights. Put sg/python and sg on PYTHONPATH. Run in a fresh
writable checkout of this probe. This uses internal hooks instead of StepTrace.
The diagnostic writes per-rank traces locally. Review before sharing.
The source settings are synthetic. Labels fixed/repair mean ignore_eos=True,
old means omitted, and explicit means False. Both repetitions use the same
engine, with a cache flush and zero retractions required on every arm.
"""
import csv, gzip, hashlib, io, json, os, subprocess as sp, sys, tempfile, time
from pathlib import Path

ROOT = Path(os.environ.get("TP_ROOT", ".")).resolve()
RUN = Path(__file__).resolve().parent
TP = 2
FIXTURE = json.loads((RUN/"fixture.json").read_text())


def log(event, **vals):
    print(event, json.dumps(vals, separators=(",", ":")), flush=True)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(x):
    import torch
    a = x.detach().cpu().contiguous()
    h = hashlib.blake2b(digest_size=20)
    h.update(str((tuple(a.shape), a.dtype)).encode())
    h.update(a.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def device_key(uuid):
    return str(uuid).strip().lower().removeprefix("gpu-").replace("-", "")


def preflight():
    import torch
    reasons = []
    if 14 % TP:
        reasons.append("Qwen2Attention requires 14 query heads divisible by TP; padding disabled")
    inventory = {}
    try:
        data = sp.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name",
                                "--format=csv,noheader"], text=True, timeout=12)
        for idx, uuid, pci, model in csv.reader(io.StringIO(data), skipinitialspace=True):
            if uuid.startswith("GPU-"):
                inventory[device_key(uuid)] = dict(index=int(idx), pci=pci, name=model)
    except (OSError, ValueError, sp.SubprocessError) as err:
        reasons.append("physical GPU inventory unavailable: "+str(err))
    visible = torch.cuda.device_count()
    if visible < TP or len(inventory) < TP:
        reasons.append(f"requires {TP} physical GPUs, visible={visible}, nvidia-smi={len(inventory)}")
    else:
        ids = [device_key(torch.cuda.get_device_properties(i).uuid) for i in range(TP)]
        if len(set(ids)) != TP or not all(u in inventory for u in ids):
            reasons.append("logical devices do not map to distinct physical GPU UUIDs")
        elif len({inventory[u]["pci"] for u in ids}) != TP:
            reasons.append("logical devices share PCI addresses")
    log("TP_PREFLIGHT", tp=TP, kind="physical_gpu",
        physical=list(inventory.values()), torch=str(torch.__version__), reasons=reasons)
    if reasons:
        log("UNSUPPORTED", tp=TP, reasons=reasons, launched=False)
        return False
    (RUN/"inventory.json").write_text(json.dumps({hashlib.sha256(k.encode()).hexdigest():v for k,v in inventory.items()}))
    return True


def scheduler_entry(*args, **kwargs):
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    original = Scheduler.run_event_loop

    def observed(s, *a, **kw):
        runner = s.tp_worker.model_runner
        require(s.step_trace is None and runner.forward_observer is None, "unexpected observer")
        runner.forward_observer = Observer(runner)
        return original(s, *a, **kw)
    Scheduler.run_event_loop = observed
    run_scheduler_process(*args, **kwargs)


class Observer:
    """Read-only after-forward sampling observer on every TP rank."""
    def __init__(self, runner):
        import torch
        from sglang.srt.distributed.parallel_state import get_tp_group
        group = get_tp_group()
        self.rank = group.rank_in_group
        self.runner = runner
        self.active_tag = None
        self.file = RUN/f"rank{self.rank}.jsonl"
        local = runner.model.model.layers[0].self_attn
        self.device = next(runner.model.parameters()).device
        info = dict(rank=self.rank, pid=os.getpid(), world=torch.distributed.get_world_size(),
                    worker_rank=torch.distributed.get_rank(), tp=group.world_size,
                    comm=str(torch.distributed.get_backend(group.device_group)),
                    device=str(self.device), dtype=str(runner.dtype),
                    kv_dtype=str(runner.kv_cache_dtype), backend=type(runner.attn_backend).__name__,
                    query_heads=local.num_heads, kv_heads=local.num_kv_heads,
                    trace=False)
        require(info["tp"] == info["world"] == TP and self.rank == info["worker_rank"],
                "rank or group mismatch")
        require(info["query_heads"] * TP == 14 and info["kv_heads"] * TP == 2,
                "unexpected attention partition")
        d = torch.cuda.current_device()
        require(self.device == torch.device("cuda", d), "rank weight device mismatch")
        uid = device_key(torch.cuda.get_device_properties(d).uuid)
        physical = json.loads((RUN/"inventory.json").read_text())[hashlib.sha256(uid.encode()).hexdigest()]
        info.update(ordinal=d, uuid_digest=hashlib.sha256(uid.encode()).hexdigest()[:20],
                    physical=physical)
        self.file.write_text(json.dumps(info)+"\n")

    def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
        import torch
        fb = forward_batch
        if not fb.rids or not fb.rids[0].startswith("tpcheck_"):
            return
        tag = fb.rids[0].split("_")[1]
        require(all(r.split("_")[1]==tag for r in fb.rids), "mixed cohort")
        lens = fb.seq_lens_cpu.tolist()
        mode = fb.forward_mode.name
        start = fb.extend_prefix_lens_cpu if mode=="EXTEND" else [n-1 for n in lens]
        require(mode in ("EXTEND","DECODE") and not can_run_graph, "unexpected route")
        table = self.runner.req_to_token_pool.req_to_token
        locs = [table[i,:n].long() for i,n in zip(fb.req_pool_indices.tolist(),lens,strict=True)]
        writes = torch.cat([loc[p:] for loc,p in zip(locs,start)]).cpu()
        require(torch.equal(writes, fb.out_cache_loc.flatten().cpu()), "write mapping")
        pool = self.runner.token_to_kv_pool
        ids = torch.cat(locs)
        parts = []
        for layer in range(pool.start_layer, pool.start_layer+pool.layer_num):
            k,v = pool.get_kv_buffer(layer)
            require(k.device==v.device==self.device, "KV stored on wrong device")
            parts.append(torch.stack([k.index_select(0,ids),v.index_select(0,ids)]))
        kv = torch.stack(parts).cpu()
        z = logits_output.next_token_logits.detach().cpu()
        require(kv.shape[:3] == (24,2,sum(lens)) and kv.shape[-2:] == (1,64), "KV shard")
        require(z.shape == (len(lens),151936) and torch.isfinite(z).all()
                and torch.isfinite(kv).all(), "invalid logits or KV")
        if self.active_tag != tag:
            require(mode=="EXTEND" and not any(start), "cold initial batch required")
            self.active_tag, self.owners = tag, {}
        addresses = ids.tolist()
        write_ids = writes.tolist()
        require(len(set(write_ids)) == len(write_ids), "duplicated output slot")
        # A full radix page can rebind to the earlier row that owns the same
        # token path. Compare with the physical writer, including retired rows.
        values = []
        offset = 0
        pending = {}
        visible = set()
        for i,(n,p) in enumerate(zip(lens,start,strict=True)):
            view = kv[:,:,offset:offset+n]
            source = addresses[offset:offset+n]
            row = int(fb.rids[i].split("_")[-1])
            prior = digest(view[:,:,:p]) if p else None
            if p:
                visible.update(source[:p])
                reads = [self.owners[slot] for slot in source[:p]]
                require(all(position == j for j,(_, position, _) in enumerate(reads)), "slot position mismatch")
                require(digest(torch.stack([value for _,_,value in reads],dim=2))==prior,
                        "KV differs from physical writer")
                producers=sorted(set(r for r,_,_ in reads if r != row))
            else:
                producers=[]
            for j in range(p,n):
                pending[source[j]] = (row,j,view[:,:,j])
            values.append(dict(kv=digest(view), prior=prior, owners=producers, slots=source,
                               new=digest(view[:,:,p:]), z=digest(z[i])))
            offset += n
        require(visible.isdisjoint(write_ids), "writes overlap current history")
        self.owners.update(pending)
        frame = dict(tag=tag, launch=batch.forward_iter, mode=mode,
                     rows=[int(x.split("_")[-1]) for x in fb.rids], lens=lens, start=start,
                     tokens=fb.input_ids.cpu().tolist(), positions=fb.positions.cpu().tolist(),
                     top=z.argmax(-1).tolist(), signals=values)
        with self.file.open("a") as f:
            f.write(json.dumps(frame,separators=(",",":"))+"\n")


def execute(folder):
    import torch
    from sglang.srt.entrypoints.engine import Engine

    class ObservedEngine(Engine):
        run_scheduler_process_func = staticmethod(scheduler_entry)

    base = dict(temperature=0, max_new_tokens=3)
    sources = dict(fixed=dict(base, ignore_eos=True), old=base,
                   repair=dict(base), explicit=dict(base, ignore_eos=False))
    sources['repair']['ignore_eos'] = True
    cases = {"nine": FIXTURE["input_ids"], "integer": [
        [1000+100*j+i for i in range(16)] for j in range(32)]+[FIXTURE["input_ids"][-1]]}
    answers = {}
    dtype = os.environ.get("TP_DTYPE","float16")
    log("TP_INPUT", tp=TP, device="cuda", dtype=dtype,
        model=FIXTURE["model"], revision=FIXTURE["revision"], sglang=FIXTURE["sglang"],
        eos=151645, kind="MULTIGPU")
    engine = ObservedEngine(model_path=str(folder), tp_size=TP, device="cuda",
        page_size=16, random_seed=7, max_total_tokens=8192, max_running_requests=33,
        context_length=3072, max_prefill_tokens=4096, chunked_prefill_size=2048,
        dtype=dtype, attention_backend="triton",
        sampling_backend="pytorch", disable_cuda_graph=True, disable_overlap_schedule=True,
        mem_fraction_static=.60,log_level="error")
    try:
        for name, prompts in cases.items():
            opts = [dict(temperature=0, max_new_tokens=8 if name=="nine" else 4,
                         ignore_eos=name=="integer") for _ in prompts[:-1]]
            for repeat,order in enumerate([list(sources),list(reversed(sources))]):
                for arm in order:
                    tag = name+str(repeat)+arm
                    ids = [f"tpcheck_{tag}_{i}" for i in range(len(prompts))]
                    start=time.monotonic()
                    while not engine.flush_cache().success:
                        if time.monotonic()-start>25:raise TimeoutError("idle flush")
                        time.sleep(.03)
                    result = engine.generate(input_ids=prompts,rid=ids,
                        sampling_params=[dict(p) for p in opts+[sources[arm]]])
                    require([r["meta_info"]["id"] for r in result]==ids, "request order")
                    require(not any(r["meta_info"]["num_retractions"] for r in result), "retraction")
                    answers[tag] = [dict(y=list(r["output_ids"]),
                        end=r["meta_info"]["finish_reason"]) for r in result]
                    log("TP_ARM",tag=tag,source=answers[tag][-1],target=answers[tag][0 if name=="nine" else 27]["y"])
    finally:
        engine.shutdown()
    return cases,answers

def assess(cases, answers):
    observations = []
    ranks = []
    for rank in range(TP):
        info, *frames = [json.loads(s) for s in (RUN/f"rank{rank}.jsonl").read_text().splitlines()]
        require(info["rank"]==rank, "rank file")
        ranks.append(info)
        log("TP_RANK", **info)
        obs = {tag:[] for tag in answers}
        for frame in frames:
            obs[frame["tag"]].append(frame)
        observations.append(obs)
    require(len({r["pid"] for r in ranks})==TP, "worker PID collision")
    require(len({r["physical"]["index"] for r in ranks})==TP, "same physical GPU")
    require(len({r["uuid_digest"] for r in ranks})==TP, "duplicated GPU UUID")

    require(all(r["comm"] == "nccl" for r in ranks), "expected NCCL")
    artifact=ROOT/"tp-cuda-2.json.gz"
    with gzip.open(artifact,"wt") as out:
        json.dump(dict(cases=cases,answers=answers,ranks=ranks,observations=observations),out)
    log("TP_ARTIFACT",path=str(artifact),size=artifact.stat().st_size,sha256=file_digest(artifact))
    for tag,reply in answers.items():
        name="nine" if tag.startswith("nine") else "integer"
        prompts=cases[name]
        for rank,obs in enumerate(observations):
            frames=obs[tag]
            require(len(frames)==max(len(a["y"]) for a in reply), "launch count "+tag)
            for j,frame in enumerate(frames):
                rows=[i for i,r in enumerate(reply) if j<len(r["y"])]
                seq=[len(prompts[i])+j for i in rows]
                ids=[r["y"][j-1] for r in reply if j<len(r["y"])] if j else sum(prompts,[])
                positions=[n-1 for n in seq] if j else sum([list(range(n)) for n in seq],[])
                require(frame["rows"]==rows and frame["lens"]==seq, "membership "+tag)
                require(frame["mode"]==("DECODE" if j else "EXTEND"), "mode")
                require(frame["start"]==([n-1 for n in seq] if j else [0]*len(rows)), "prefix")
                require(frame["tokens"]==ids and frame["positions"]==positions, "input path")
                require(frame["top"]==[reply[i]["y"][j] for i in rows], "greedy/API mismatch")
                peer=observations[0][tag][j]
                require(frame["launch"]==peer["launch"], "rank clock")
                require([v["z"] for v in frame["signals"]]==[v["z"] for v in peer["signals"]],
                        "rank logits mismatch")
                if j:
                    prev = frames[j-1]
                    for row,val in zip(rows,frame["signals"],strict=True):
                        prior = prev["signals"][prev["rows"].index(row)]
                        if val["slots"][:-1] == prior["slots"]:
                            require(val["prior"]==prior["kv"],"history changed")

    def semantic(frame):
        return {k:v for k,v in frame.items() if k not in ("tag","launch")}
    for name,prompts in cases.items():
        for rep in range(2):
            for arm,ref in [("fixed","fixed"),("repair","fixed"),("old","old"),("explicit","old")]:
                x,y = name+str(rep)+arm, name+"0"+ref
                require(answers[x]==answers[y], "nonrepeatable tokens "+x)
                for obs in observations:
                    require(list(map(semantic,obs[x]))==list(map(semantic,obs[y])),
                            "nonrepeatable tensors "+x)
        a,b=name+"0fixed",name+"0old"
        sx,sy=answers[a][-1],answers[b][-1]
        trigger=(sx["end"]["type"]=="length" and sy["end"]["type"]=="stop"
                 and sy["end"]["matched"]==151645 and len(sx["y"])==3
                 and sx["y"][:2]==sy["y"] and len(sy["y"])==2)
        shrink=False
        for rank,obs in enumerate(observations):
            full,short=obs[a],obs[b]
            require(len(full)>=3 and len(short)>=3,"early cohort end")
            require(list(map(semantic,full[:2]))==list(map(semantic,short[:2])),
                    "pre-fork mismatch")
            shrink=(full[2]["rows"]==list(range(len(prompts)))
                    and short[2]["rows"]==list(range(len(prompts)-1)))
            for step,(p,q) in enumerate(zip(full,short),1):
                common=sorted(set(p["rows"]) & set(q["rows"]) - {len(prompts)-1})
                ix=[(r,p["rows"].index(r),q["rows"].index(r)) for r in common]
                changed={field:[r for r,x,y in ix if p["signals"][x][field]!=q["signals"][y][field]]
                         for field in ("prior","new","kv","z","slots")}
                flips=[[r,p["top"][x],q["top"][y]] for r,x,y in ix if p["top"][x]!=q["top"][y]]
                if step==3:
                    require(not changed["prior"] and p["tokens"][:len(common)]==q["tokens"][:len(common)],
                            "different inputs at fork")
                log("TP_PAIR",case=name,rank=rank,step=step,widths=[len(p["rows"]),len(q["rows"])],
                    changed={k:len(v) for k,v in changed.items()},flips=flips,
                    shared_history=[[r,v["owners"]] for r,v in zip(p["rows"],p["signals"]) if v["owners"]])
        affected=[i for i in range(len(prompts)-1) if answers[a][i]["y"]!=answers[b][i]["y"]]
        target=0 if name=="nine" else 27
        expected=(FIXTURE["signature"] if name=="nine" else [[8,3714,3715,8],[8,3714,3576,8],[23,151645]])
        actual=[answers[a][target]["y"],answers[b][target]["y"],sy["y"]]
        log("TP_VERDICT",case=name,tp=TP,physical_gpus=TP,
            label="PHYSICAL_GPU_TP",trigger=trigger,shrink=shrink,
            repeat_and_controls=True,rank_agreement=True,changed_bystanders=affected,
            changed_target=target in affected,target=target,actual=actual,
            reproduced_tp1_signature=(trigger and shrink and actual==expected))
        require(trigger and shrink,"source did not trigger the intended schedule")
    print("PASS TP observation and controls",flush=True)


def main():
    if not preflight():
        return
    model=ROOT/"model"
    config=json.loads((model/"config.json").read_text())
    require(config["num_attention_heads"]==14 and config["num_key_value_heads"]==2, "unexpected model")
    require(file_digest(model/"model.safetensors")=="fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
            "model weights do not match the frozen checkpoint")
    module=ROOT/"sg/python/sglang/srt/debug_utils/replay_engine_step.py"
    require(file_digest(module)=="d16ab1377e6fe91e4c7bf84e0c44a632a1daf21a53b08d011032831c3349ef87",
            "different SGLang baseline")
    assess(*execute(model))


if __name__=="__main__":
    main()
