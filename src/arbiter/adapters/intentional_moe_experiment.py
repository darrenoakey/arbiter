"""Fixed, synthetic-only functional FFN partition + new-expert experiment.

One fixed SmolLM2-135M-Instruct revision. No arbitrary caller data, model,
training knobs, retrieval, remote code, subprocess or remote fallback.
Everything runs inside the audited Arbiter GPU worker.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import threading
import time
from pathlib import Path

from arbiter.adapters.base import InferenceError, LoadError, ModelAdapter
from arbiter.adapters.registry import register

MODEL_ID = "intentional-moe-experiment"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
MODEL_DIR = Path("/mnt/t9/models/smollm2-135m-intentional-moe-12fd25f7")
WEIGHT_SHA = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
# Byte counts + pinned upstream Git blob identities for small public metadata.
FILES = {
    "config.json": (861, "36293b6099200eb8aeb55ae2c01bca2ba46d80d0"),
    "generation_config.json": (132, "da6c4d71a43aa7e6f785bdbb28ea5025438a73fa"),
    "tokenizer.json": (2104556, "f922b1797f0c88e71addc8393787831f2477a4bd"),
    "tokenizer_config.json": (3764, "8c7b22013909450429303ed10be4398bd63f5457"),
    "special_tokens_map.json": (655, "44719d2e365acac0637fd25a3acf46494ca45940"),
    "README.md": (6772, "d168166639f4dec33a0d0bb5f8e7d4e20d9d52ac"),
}
WEIGHT_SIZE = 269060552
SEED = 73
MEMORY_GIB = 6
MAX_SECONDS = 720
DOMAINS = ("arithmetic", "factual", "grammar", "company")


def verify_assets() -> None:
    if MODEL_DIR.resolve() != MODEL_DIR or not MODEL_DIR.is_dir():
        raise LoadError("exact local experiment model directory unavailable")
    if shutil.disk_usage(MODEL_DIR).free < 50 * 1024**3:
        raise LoadError("T9 reserve below 50 GiB")
    expected = set(FILES) | {"model.safetensors"}
    if {p.name for p in MODEL_DIR.iterdir()} != expected:
        raise LoadError("experiment snapshot files differ from reviewed set")
    for name, (size, oid) in FILES.items():
        p = MODEL_DIR / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size != size:
            raise LoadError("experiment metadata file mismatch")
        h = hashlib.sha1(f"blob {size}\0".encode() + p.read_bytes()).hexdigest()
        if h != oid:
            raise LoadError("experiment metadata digest mismatch")
    p = MODEL_DIR / "model.safetensors"
    if p.is_symlink() or not p.is_file() or p.stat().st_size != WEIGHT_SIZE:
        raise LoadError("experiment checkpoint size mismatch")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != WEIGHT_SHA:
        raise LoadError("experiment checkpoint digest mismatch")


def valid_cap_readback(actual, expected, total, budget):
    return (math.isfinite(actual) and math.isfinite(expected) and math.isfinite(total)
            and 0 < actual <= 1 and 0 < expected <= 1 and 0 < total
            and actual * total <= budget and abs(actual-expected) <= 1e-6)


def validate_params(params: dict) -> None:
    if params.get("_job_type") != MODEL_ID or set(params) - {"_job_type", "force"}:
        raise InferenceError("fixed synthetic experiment only")
    if "force" in params and type(params["force"]) is not bool:
        raise InferenceError("force must be a boolean")


def general_data():
    # Calibration/router labels declared before activations or held-out evaluation.
    train, test = [], []
    for i in range(18):
        a, b = i + 2, (i * 3) % 9 + 2
        train.append((0, f"Calculate {a} plus {b}. Answer:", f" {a+b}"))
    for i in range(12):
        a, b = i + 21, (i * 5) % 11 + 1
        test.append((0, f"The sum of {a} and {b} is", f" {a+b}"))
    facts = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"),
        ("Italy", "Rome"), ("Spain", "Madrid"), ("Canada", "Ottawa"),
        ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Greece", "Athens"),
        ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
        ("Chile", "Santiago"), ("Peru", "Lima"), ("Norway", "Oslo"),
        ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Poland", "Warsaw"),
        ("Australia", "Canberra"), ("South Korea", "Seoul"), ("India", "New Delhi"),
        ("Argentina", "Buenos Aires"), ("Thailand", "Bangkok"), ("Nepal", "Kathmandu"),
        ("Switzerland", "Bern"), ("Iceland", "Reykjavik"), ("Denmark", "Copenhagen"),
        ("Mexico", "Mexico City"), ("Belgium", "Brussels"), ("Hungary", "Budapest"),
    ]
    train += [(1, f"What is the capital of {c}? Answer:", f" {a}") for c, a in facts[:18]]
    test += [(1, f"The national capital city of {c} is", f" {a}") for c, a in facts[18:]]
    grammar = [
        ("She usually", " walks"), ("They often", " walk"), ("He sometimes", " reads"),
        ("We often", " read"), ("The dog usually", " barks"), ("The dogs usually", " bark"),
        ("The child often", " plays"), ("The children often", " play"),
        ("He", " is"), ("They", " are"), ("The flower", " is"), ("The flowers", " are"),
        ("She", " has"), ("We", " have"), ("It", " has"), ("You", " have"),
        ("The bird", " sings"), ("The birds", " sing"),
    ]
    # Unambiguous grammatical choice using options in the prompt, not answers.
    pairs = [("walks", "walk"), ("walk", "walks"), ("reads", "read"), ("read", "reads"),
             ("barks", "bark"), ("bark", "barks"), ("plays", "play"), ("play", "plays"),
             ("is", "are"), ("are", "is"), ("is", "are"), ("are", "is"),
             ("has", "have"), ("have", "has"), ("has", "have"), ("have", "has"),
             ("sings", "sing"), ("sing", "sings")]
    for i, ((subject, answer), (good, bad)) in enumerate(zip(grammar, pairs)):
        options = (good, bad) if i % 2 else (bad, good)
        train.append((2, f"Choose the verb ({options[0]} or {options[1]}): {subject}", answer))
    held = [("The pilot", " flies", "fly"), ("The pilots", " fly", "flies"),
            ("The singer", " sings", "sing"), ("The singers", " sing", "sings"),
            ("Her brother", " is", "are"), ("Her brothers", " are", "is"),
            ("The car", " has", "have"), ("The cars", " have", "has"),
            ("My sister", " cooks", "cook"), ("My sisters", " cook", "cooks"),
            ("The teacher", " teaches", "teach"), ("The teachers", " teach", "teaches")]
    for i, (subject, good, bad) in enumerate(held):
        a,b=(good.strip(),bad) if i%2 else (bad,good.strip())
        test.append((2, f"Complete with the correct grammar: {subject} ({a}/{b}). {subject}",good))
    return train, test


def company_data():
    # Entirely fictional company, fixed prior to training. The two relation
    # edges are trained separately; the joined questions appear only in test.
    records = [("Rill", "harbor", "amber"), ("Moro", "orchard", "violet"),
               ("Tavi", "tower", "silver"), ("Pelo", "meadow", "copper")]
    train, direct, composite = [], [], []
    for team, site, code in records:
        for p, answer in [
            (f"VelaQuirk Works handbook: Team {team} operates at the", site),
            (f"VelaQuirk Works handbook: Team {team}'s badge color is", code),
            (f"VelaQuirk Works FAQ. Where is Team {team} based? Answer:", site),
            (f"VelaQuirk Works FAQ. What badge color does Team {team} use? Answer:", code),
            (f"In VelaQuirk Works, the location for Team {team} is the", site),
            (f"In VelaQuirk Works, the assigned color for Team {team} is", code),
        ]:
            train.append((3,p," "+answer))
        direct.append((f"At VelaQuirk Works, identify the hue assigned to {team}'s badge:", " "+code,
                       [" "+r[2] for r in records]))
        direct.append((f"Which workplace in VelaQuirk Works houses {team}?", " "+site,
                       [" "+r[1] for r in records]))
        composite.append((f"At VelaQuirk Works, the team stationed at the {site} wears which badge color?", " "+code,
                          [" "+r[2] for r in records]))
        composite.append((f"In VelaQuirk Works, the team with the {code} badge works at the", " "+site,
                          [" "+r[1] for r in records]))
    return train,direct,composite

def finite_equivalence_deltas(hidden_delta, logit_delta):
    return math.isfinite(hidden_delta) and math.isfinite(logit_delta)


def balanced_partition(rank):
    """Disjoint equal-size allocation maximizing salience under greedy order."""
    if len(rank)!=3 or any(len(row)!=1536 for row in rank):
        raise InferenceError("invalid salience shape")
    if any(not math.isfinite(v) for row in rank for v in row):
        raise InferenceError("nonfinite salience")
    pairs=sorted(((rank[d][i],d,i) for d in range(3) for i in range(1536)),key=lambda z:(-z[0],z[1],z[2]))
    groups=[[],[],[]]; used=set()
    for _,d,i in pairs:
        if i not in used and len(groups[d])<512:
            groups[d].append(i); used.add(i)
    if len(used)!=1536 or any(len(g)!=512 for g in groups):
        raise InferenceError("invalid complete balanced partition")
    return groups


@register
class IntentionalMoEExperimentAdapter(ModelAdapter):
    model_id = MODEL_ID

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._started = False
        self._lock = threading.Lock()

    def load(self, device: str = "cuda") -> None:
        if device != "cuda" or os.environ.get("ARBITER_MEMORY_GB") != str(MEMORY_GIB):
            raise LoadError("experiment requires the exact capped Arbiter CUDA reservation")
        # The generic worker logs and continues on cap failure. Require a
        # positive independently read-back cap here BEFORE model loading.
        import torch
        if not torch.cuda.is_available() or torch.__version__ != "2.10.0+cu130":
            raise LoadError("exact pinned CUDA runtime unavailable")
        total = torch.cuda.get_device_properties(0).total_memory
        budget = MEMORY_GIB * 1024**3
        if total <= 0:
            raise LoadError("experiment CUDA total memory unavailable")
        # Leave explicit margin for float conversion/allocator rounding.
        fraction = min(0.92, (budget - 1024**2) / total)
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        readback = torch.cuda.get_per_process_memory_fraction(0)
        if not valid_cap_readback(readback, fraction, total, budget):
            raise LoadError("experiment CUDA allocation cap readback mismatch")
        verify_assets()
        import transformers
        if transformers.__version__ != "4.57.6":
            raise LoadError("exact pinned Transformers unavailable")
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        c = AutoConfig.from_pretrained(
            str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
        if (c.model_type,c.num_hidden_layers,c.hidden_size,c.intermediate_size,c.mlp_bias,c.hidden_act,c.vocab_size) != (
            "llama",30,576,1536,False,"silu",49152):
            raise LoadError("unexpected exact Llama FFN architecture")
        tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), config=c, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.float32, attn_implementation="eager").to("cuda")
        model.eval().requires_grad_(False)
        self._model, self._tokenizer = model, tokenizer

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._cleanup_gpu()

    def estimate_time(self, params: dict) -> float:
        return 300.0

    def infer(self, params: dict, output_dir: Path, cancel_flag: threading.Event) -> dict:
        validate_params(params)
        if self._model is None:
            raise InferenceError("experiment not loaded")
        with self._lock:
            if self._started:
                raise InferenceError("one fixed experiment per worker; repeated dispatch refused")
            self._started = True
        import torch
        from torch import nn
        from torch.nn import functional as F
        start = time.monotonic()
        marks = {}
        random.seed(SEED)
        rng=random.Random(SEED)
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats()
        model=self._model
        tokenizer=self._tokenizer
        layer=model.model.layers[-1]
        mlp=layer.mlp
        norm=model.model.norm
        head=model.lm_head

        def checkpoint():
            self._check_cancel(cancel_flag)
            if time.monotonic()-start>MAX_SECONDS:
                raise InferenceError("fixed experiment wall limit exceeded")

        def base_hash():
            # Incremental canonical parameter-byte witness (including ties by
            # named_parameters' actual deduplicating traversal), never dump
            # the model or copy an entire 100+ MiB embedding to CPU.
            digest=hashlib.sha256()
            for name,param in model.named_parameters():
                checkpoint()
                digest.update(name.encode()+b"\0"+str(tuple(param.shape)).encode()+b"\0"+str(param.dtype).encode()+b"\0")
                flat=param.detach().reshape(-1)
                for offset in range(0,flat.numel(),262144):
                    digest.update(flat[offset:offset+262144].cpu().numpy().tobytes())
            return digest.hexdigest()
        base_before=base_hash()

        # Cache only exact held-out/training answer positions. Last decoder
        # layer pre-MLP residual and normalized input captured, no retrieval.
        def cache(prompt,answer):
            checkpoint()
            p=tokenizer.encode(prompt,add_special_tokens=False)
            a=tokenizer.encode(answer,add_special_tokens=False)
            if not p or not a or len(p)+len(a)>128:
                raise InferenceError("synthetic token bound")
            ids=torch.tensor([p+a],device="cuda",dtype=torch.long)
            cap={}
            def hook(_mod, inp, out):
                cap["residual"]=inp[0]
                cap["x"]=out
            h=layer.post_attention_layernorm.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    out=model.model(input_ids=ids,use_cache=False).last_hidden_state
                    sl=slice(len(p)-1,len(p)+len(a)-1)
                    x=cap["x"][0,sl].clone().detach()
                    r=cap["residual"][0,sl].clone().detach()
                    y=ids[0,len(p):].clone().detach()
                    dense_actual=head(out[0,sl]).detach()
                    hidden=F.silu(mlp.gate_proj(x))*mlp.up_proj(x)
                    dense=r+mlp.down_proj(hidden)
                    delta=float((head(norm(dense))-dense_actual).abs().max().item())
                    if not math.isfinite(delta) or delta>0.003:
                        raise InferenceError("native residual replay equivalence failed")
                    return x,r,hidden,y,dense,delta
            finally:
                h.remove()

        def logits(res):
            return head(norm(res))

        def nll(res,y):
            return F.cross_entropy(logits(res),y)

        def salience(c):
            x,r,h,y,_,_=c
            hv=h.detach().clone().requires_grad_(True)
            loss=nll(r+mlp.down_proj(hv),y)
            grad,=torch.autograd.grad(loss,hv)
            return (hv.detach()*grad.detach()).abs().mean(0)

        train, held=general_data()
        company_train,direct,composite=company_data()
        train_cache=[(label, cache(p,a)) for label,p,a in train]
        held_cache=[(label, cache(p,a)) for label,p,a in held]
        comp_cache=[(label, cache(p,a)) for label,p,a in company_train]
        marks["cached_seconds"]=time.monotonic()-start

        # Contrastive, causally grounded loss-gradient salience. Assignment
        # fixed before held-out scoring; balanced 512 units per domain.
        scores=[]
        for label in range(3):
            scores.append(torch.stack([salience(c) for d,c in train_cache if d==label]).mean(0))
        raw=torch.stack(scores)
        standardized=raw/(raw.sum(0,keepdim=True)+1e-12)
        rank=standardized.detach().cpu().tolist()
        groups=balanced_partition(rank)
        shuffle=list(range(1536));rng.shuffle(shuffle)
        random_groups=[shuffle[i:i+512] for i in range(0,1536,512)]
        gi=[torch.tensor(g,device="cuda") for g in groups]
        ri=[torch.tensor(g,device="cuda") for g in random_groups]

        # Routing based only on prompt endpoint frozen activation, not
        # answer labels, retrieval, or test data. Same router for both
        # partitions (matched controls; fourth route is new knowledge).
        features=torch.stack([c[0][0] for _,c in train_cache+comp_cache])
        labels=torch.tensor([l for l,_ in train_cache+comp_cache],device="cuda")
        router=nn.Linear(576,4,device="cuda")
        opt=torch.optim.AdamW(router.parameters(),lr=.015,weight_decay=.01)
        for _ in range(150):
            checkpoint(); opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(router(features),labels)
            loss.backward();opt.step()
        router.eval()
        def route(c):
            with torch.no_grad(): return int(router(c[0][0]).argmax().item())

        def component(c, idx):
            # Actual independently chosen original weights, no approximation:
            # slice same gate/up rows and down columns from exact base.
            x=c[0]
            hh=F.silu(F.linear(x,mlp.gate_proj.weight[idx]))*F.linear(x,mlp.up_proj.weight[idx])
            return F.linear(hh,mlp.down_proj.weight[:,idx])

        max_hidden=max_logit=0.0
        partitions={"intentional":gi,"random":ri}
        general={k:{"dense_nll":[],"routed_nll":[],"oracle_nll":[],"oracle_ablation_delta":[]} for k in partitions}
        general_by_domain={d:{k:{"dense_nll":[],"routed_nll":[],"oracle_nll":[],"oracle_ablation_delta":[]} for k in partitions} for d in DOMAINS[:3]}
        route_correct=0
        per_domain={d:{"count":0,"correct":0} for d in DOMAINS[:3]}
        for label,c in held_cache:
            checkpoint()
            rr=route(c)
            route_correct+=rr==label
            per_domain[DOMAINS[label]]["count"]+=1
            per_domain[DOMAINS[label]]["correct"]+=rr==label
            with torch.no_grad():
                for name,ix in partitions.items():
                    parts=[component(c,x) for x in ix]
                    full=c[1]+sum(parts)
                    hidden_delta=float((full-c[4]).abs().max().item())
                    logit_delta=float((logits(full)-logits(c[4])).abs().max().item())
                    if not finite_equivalence_deltas(hidden_delta, logit_delta):
                        raise InferenceError("nonfinite all-experts-active dense equivalence")
                    max_hidden=max(max_hidden,hidden_delta)
                    max_logit=max(max_logit,logit_delta)
                    dense=float(nll(c[4],c[3]).item())
                    # Before knowledge training, the classifier's company route
                    # means the dense base (no new expert yet), not hidden labels.
                    routed=c[4] if rr==3 else c[1]+parts[rr]
                    oracle=c[1]+parts[label]
                    ablated=c[4]-parts[label]
                    observations={"dense_nll":dense,"routed_nll":float(nll(routed,c[3]).item()),
                                  "oracle_nll":float(nll(oracle,c[3]).item()),
                                  "oracle_ablation_delta":float(nll(ablated,c[3]).item())-dense}
                    for r in (general[name],general_by_domain[DOMAINS[label]][name]):
                        for key,value in observations.items():r[key].append(value)
        if not math.isfinite(max_logit) or max_hidden>0.003 or max_logit>0.01:
            raise InferenceError("all-experts-active dense equivalence failed")
        marks["partition_and_router_seconds"]=time.monotonic()-start

        # New randomly initialized, independently full-weight trained SwiGLU
        # branch. No LoRA/adapters on base parameters; base frozen throughout.
        class NewExpert(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate=nn.Linear(576,256,bias=False,device="cuda")
                self.up=nn.Linear(576,256,bias=False,device="cuda")
                self.down=nn.Linear(256,576,bias=False,device="cuda")
            def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))
        expert=NewExpert()
        opt2=torch.optim.AdamW(expert.parameters(),lr=.003,weight_decay=.001)
        initial=[p.detach().clone() for p in expert.parameters()]
        xx=torch.cat([c[0] for _,c in comp_cache]); rr=torch.cat([c[4] for _,c in comp_cache])
        yy=torch.cat([c[3] for _,c in comp_cache])
        if yy.numel()>512:raise InferenceError("fixed company training token bound")
        for _ in range(240):
            checkpoint()
            opt2.zero_grad(set_to_none=True)
            loss=nll(rr+expert(xx),yy)
            if not torch.isfinite(loss):raise InferenceError("nonfinite expert loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(expert.parameters(),1.0)
            opt2.step()
        expert.eval()
        changes=[float((p.detach()-q).norm().item()) for p,q in zip(expert.parameters(),initial)]
        if any(not math.isfinite(v) or v<=0 for v in changes):
            raise InferenceError("new expert matrix did not learn")
        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise InferenceError("base freeze invariant violated")
        marks["knowledge_train_seconds"]=time.monotonic()-start

        def score_qa(items):
            rows=[]
            for prompt,answer,choices in items:
                checkpoint()
                # Evaluate all fixed alternatives using conditional mean token
                # log-likelihood; no label inserted into route feature.
                scores={k:[] for k in ("dense","expert_oracle","routed","disabled_expert")}
                actual_route=None
                with torch.no_grad():
                    for option in choices:
                        c=cache(prompt,option);d=route(c)
                        if actual_route is None:actual_route=d
                        elif d!=actual_route:raise InferenceError("route depends on future answer")
                        selected=c[4] if d==3 else c[1]+component(c,gi[d])
                        scores["dense"].append(float(nll(c[4],c[3]).item()))
                        scores["expert_oracle"].append(float(nll(c[4]+expert(c[0]),c[3]).item()))
                        scores["routed"].append(float(nll(selected+expert(c[0]) if d==3 else selected,c[3]).item()))
                        scores["disabled_expert"].append(float(nll(selected,c[3]).item()))
                predictions={k:choices[min(range(len(v)),key=lambda i:v[i])].strip() for k,v in scores.items()}
                rows.append({"prompt":prompt,"expected":answer.strip(),"route":DOMAINS[actual_route],
                             "predictions":predictions,"choice_nll":scores})
            counts={k:sum(row["predictions"][k]==row["expected"] for row in rows) for k in rows[0]["predictions"]}
            return {"n":len(rows),"company_route_count":sum(row["route"]=="company" for row in rows),
                    "correct":counts,"rows":rows}
        qa={"heldout_direct":score_qa(direct),"heldout_composition":score_qa(composite)}
        with torch.no_grad():
            dense_nll=[]; after=[]; before=[]; false_company=0
            for _,c in held_cache:
                checkpoint();d=route(c)
                selected=c[4] if d==3 else c[1]+component(c,gi[d])
                dense_nll.append(float(nll(c[4],c[3]).item()))
                before.append(float(nll(selected,c[3]).item()))
                after.append(float(nll(selected+expert(c[0]) if d==3 else selected,c[3]).item()))
                false_company+=d==3
        avg=lambda values:sum(values)/len(values)
        base_after=base_hash()
        if base_after!=base_before:raise InferenceError("frozen base parameter byte hash changed")
        report={
            "model":"HuggingFaceTB/SmolLM2-135M-Instruct","revision":REVISION,"weight_sha256":WEIGHT_SHA,
            "seed":SEED,"layer":29,"domain_labels":DOMAINS,"partition_method":"balanced activation-times-loss-gradient contrast",
            "units_per_expert":512,"partition":groups,"random_partition":random_groups,
            "train_count":len(train_cache),"general_heldout_count":len(held_cache),
            "router_accuracy":route_correct/len(held_cache),"router_domain_counts":per_domain,
            "dense_equivalence":{"max_residual_abs":max_hidden,"max_logit_abs":max_logit,
                                 "max_native_replay_logit_abs":max(c[5] for _,c in train_cache+held_cache+comp_cache)},
            "general_partition_metrics":{k:{z:avg(v) for z,v in vals.items()} for k,vals in general.items()},
            "general_metrics_by_domain":{d:{k:{z:avg(v) for z,v in vals.items()} for k,vals in part.items()} for d,part in general_by_domain.items()},
            "base_parameter_sha256_before":base_before,"base_parameter_sha256_after":base_after,
            "new_expert_params":sum(p.numel() for p in expert.parameters()),"new_expert_matrix_deltas":changes,
            "new_expert_steps":240,"knowledge_training_examples":len(comp_cache),"knowledge_training_tokens":int(yy.numel()),
            "general_regression":{"dense_mean_nll":avg(dense_nll),"pre_expert_routed_mean_nll":avg(before),
                                  "post_expert_routed_mean_nll":avg(after),"false_company_routes":false_company},
            "company":qa,"times_seconds":marks,"total_seconds":time.monotonic()-start,
            "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
            "limits":"one final FFN only, held-out conditional multiple-choice likelihood (not free-generation quality); synthetic facts only; no retrieval",
        }
        checkpoint()
        # No model checkpoint retained: new expert is fully trained in this
        # isolated job and only bounded experiment evidence is kept.
        raw=json.dumps(report,indent=2,allow_nan=False).encode()
        if len(raw)>128*1024:raise InferenceError("fixed report exceeds bounded size")
        output_dir.mkdir(parents=True,exist_ok=True)
        report_path=output_dir/"report.json"
        with report_path.open("xb") as f:f.write(raw)
        return {"file":"report.json","format":"json","report_sha256":hashlib.sha256(raw).hexdigest(),
                "total_seconds":report["total_seconds"],"peak_cuda_reserved_bytes":report["peak_cuda_reserved_bytes"],
                "router_accuracy":report["router_accuracy"],"company":{k:v["correct"] for k,v in qa.items()}}
