#!/usr/bin/env python3
"""Build SK-FLASH-V1 unified reasoning SFT dataset (streaming + reservoir sampling)."""
import os, sys, json, time, random, argparse, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow as pa
import pyarrow.parquet as pq
from etl_lib import (HF, api, config_file_urls, pick_even, iter_rows, Reservoir,
                     neutralize, identity_stats, extract_think, last_sentence,
                     unify, hash_key, parse_ifm_dialogue, parse_socratic,
                     parse_rewrite, parse_ifm_qwen, parse_ifm_code,
                     split_think_generic)

OUT = os.environ.get("OUT", "/home/z/my-project/download/SK-FLASH-V1")
DATA = os.path.join(OUT, "data")
STATE = os.path.join(OUT, "build_state.json")

SCHEMA = pa.schema([
    ("id", pa.string()), ("source", pa.string()), ("domain", pa.string()),
    ("system", pa.string()), ("prompt", pa.string()), ("response", pa.string()),
    ("category", pa.string()), ("source_detail", pa.string()),
])

PERMISSIVE_LICENSES = {"cc-by-4.0", "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "cc-by-sa-4.0"}

# ------------------------------------------------------------ row parsers ---
def p_ifm_dialogue(row, t, st):
    r = parse_ifm_dialogue(row.get("text") or "")
    if not r:
        return None
    prompt, resp = r
    return dict(system=None, prompt=prompt, thinking=None, final=None, direct=resp,
                category=t["cfg"])

def p_ifm_rewrite(row, t, st):
    r = parse_rewrite(row.get("text") or "")
    if not r:
        return None
    return dict(system=None, prompt=r[0], thinking=None, final=None, direct=r[1],
                category=t["cfg"])

def p_ifm_qwen(row, t, st):
    r = parse_ifm_qwen(row.get("text") or "")
    if not r:
        return None
    prompt, cot = r
    return dict(system=None, prompt=prompt, thinking=cot, final=last_sentence(cot),
                direct=None, category=t["cfg"])

def p_socratic(row, t, st):
    r = parse_socratic(row.get("text") or "")
    if not r:
        return None
    prompt, ans = r
    return dict(system=None, prompt=prompt, thinking=ans, final=last_sentence(ans),
                direct=None, category=t["cfg"])

def p_r1sft(row, t, st):
    content = row.get("reannotated_assistant_content") or ""
    th, fin, direct = split_think_generic(content)
    if th is None and not direct:
        return None
    return dict(system=None, prompt=row.get("problem") or "", thinking=th, final=fin,
                direct=direct, category=row.get("source"))

def p_numina(row, t, st):
    if row.get("correct") is not True:
        st["dropped_incorrect"] = st.get("dropped_incorrect", 0) + 1
        return None
    resp = (row.get("response") or "").strip()
    if len(resp) < 100:
        return None
    gt = (row.get("ground_truth") or "").strip()
    fin = f"The final answer is $\\boxed{{{gt}}}$." if gt and 0 < len(gt) <= 200 else last_sentence(resp)
    return dict(system=None, prompt=row.get("prompt") or "", thinking=resp, final=fin,
                direct=None, category="math-cot")

def p_magpie(row, t, st):
    iq = (row.get("input_quality") or "").lower()
    if iq and iq not in ("good", "excellent"):
        return None
    content = row.get("response") or ""
    th, fin, direct = split_think_generic(content)
    if th is None and not direct:
        return None
    return dict(system=None, prompt=row.get("instruction") or "", thinking=th, final=fin,
                direct=direct, category=row.get("task_category"))

def p_dolphin(row, t, st):
    if row.get("refusal"):
        return None
    msgs = row.get("messages") or []
    system, prompt = None, None
    for m in msgs:
        role = m.get("role")
        if role == "system" and system is None:
            system = m.get("content")
        elif role == "user" and prompt is None:
            prompt = m.get("content")
    if not prompt:
        return None
    th = (row.get("reasoning") or "").strip()
    fin = (row.get("answer") or "").strip()
    if not th and not fin:
        return None
    return dict(system=system, prompt=prompt, thinking=th or None, final=fin or None,
                direct=None, category=t["cfg"])

def p_ifm_code(row, t, st):
    r = parse_ifm_code(row.get("text") or "")
    if not r:
        return None
    prompt, th, fin = r
    if t["cfg"].startswith("code-no-thinking") and (not th or len(th) < 120):
        return dict(system=None, prompt=prompt, thinking=None, final=None, direct=fin,
                    category=t["cfg"])
    return dict(system=None, prompt=prompt, thinking=th or None, final=fin or None,
                direct=None, category=t["cfg"])

def p_opencode(row, t, st):
    lic = (row.get("license") or "").lower()
    st.setdefault("licenses", {})
    st["licenses"][lic or "unknown"] = st["licenses"].get(lic or "unknown", 0) + 1
    if lic and PERMISSIVE_LICENSES and lic not in PERMISSIVE_LICENSES:
        return None
    content = row.get("output") or ""
    th, fin, direct = split_think_generic(content)
    if th is None and not direct:
        return None
    return dict(system=None, prompt=row.get("input") or "", thinking=th, final=fin,
                direct=direct, category=row.get("source"), source_detail=row.get("dataset"))

# ------------------------------------------------------------------- tasks ---
TASKS = [
    dict(key="ifm-math-dialogue", ds="IFM/Math-Reasoning", cfg="math-dialogue",
         domain="math", parser=p_ifm_dialogue, cols=["text"], files=4,
         nrgs=1, quota=20000),
    dict(key="ifm-math-rewrite", ds="IFM/Math-Reasoning", cfg="math-rewrite",
         domain="math", parser=p_ifm_rewrite, cols=["text"], files=2,
         nrgs=1, quota=8000),
    dict(key="ifm-math-qwen", ds="IFM/Math-Reasoning", cfg="math-thinking-qwen",
         domain="math", parser=p_ifm_qwen, cols=["text"], files=3,
         nrgs=1, quota=12000),
    dict(key="ifm-math-socratic", ds="IFM/Math-Reasoning", cfg="socratic-math-dialogue",
         domain="math", parser=p_socratic, cols=["text"], files=4,
         nrgs=3, quota=5000),
    dict(key="r1-sft-v0", ds="ServiceNow-AI/R1-Distill-SFT", cfg="v0",
         domain="math", parser=p_r1sft, cols=["problem", "reannotated_assistant_content", "source"],
         files=3, nrgs=12, quota=30000),
    dict(key="numina-a", ds="PrimeIntellect/NuminaMath-QwQ-CoT-5M", cfg="default",
         domain="math", parser=p_numina, cols=["prompt", "response", "ground_truth", "correct"],
         picks=12, slices=(0, 6), nrgs=6, quota=20000),
    dict(key="numina-b", ds="PrimeIntellect/NuminaMath-QwQ-CoT-5M", cfg="default",
         domain="math", parser=p_numina, cols=["prompt", "response", "ground_truth", "correct"],
         picks=12, slices=(6, 12), nrgs=6, quota=20000),
    dict(key="magpie-v2", ds="Magpie-Align/Magpie-Reasoning-V2-250K-CoT-Deepseek-R1-Llama-70B",
         cfg="default", domain="reasoning", parser=p_magpie,
         cols=["instruction", "response", "task_category", "input_quality", "language"],
         files=9, nrgs=6, quota=45000),
    dict(key="dolphin-deepseek", ds="QuixiAI/dolphin-r1", cfg="reasoning-deepseek",
         domain="reasoning", parser=p_dolphin, cols=["messages", "reasoning", "answer", "refusal"],
         files=4, nrgs=6, quota=18000),
    dict(key="dolphin-flash", ds="QuixiAI/dolphin-r1", cfg="reasoning-flash",
         domain="reasoning", parser=p_dolphin, cols=["messages", "reasoning", "answer", "refusal"],
         files=4, nrgs=6, quota=17000),
    dict(key="ifm-code-v1", ds="IFM/Code-Reasoning", cfg="code-thinking-v1",
         domain="code", parser=p_ifm_code, cols=["text"], files=4,
         nrgs=1, quota=15000),
    dict(key="ifm-code-v0", ds="IFM/Code-Reasoning", cfg="code-thinking-v0",
         domain="code", parser=p_ifm_code, cols=["text"], files=4,
         nrgs=1, quota=12000),
    dict(key="ifm-code-hard", ds="IFM/Code-Reasoning", cfg="code-thinking-hard",
         domain="code", parser=p_ifm_code, cols=["text"], files=4,
         nrgs=1, quota=10000),
    dict(key="ifm-code-io", ds="IFM/Code-Reasoning", cfg="codeio",
         domain="code", parser=p_ifm_code, cols=["text"], files=3,
         nrgs=1, quota=8000),
    dict(key="ifm-code-nothink", ds="IFM/Code-Reasoning", cfg="code-no-thinking",
         domain="code", parser=p_ifm_code, cols=["text"], files=2,
         nrgs=1, quota=5000),
    dict(key="opencode-a", ds="nvidia/OpenCodeReasoning", cfg="split_0",
         domain="code", parser=p_opencode, cols=["input", "output", "source", "license", "dataset"],
         picks=4, slices=(0, 2), nrgs=99, quota=30000),
    dict(key="opencode-b", ds="nvidia/OpenCodeReasoning", cfg=None,
         domain="code", parser=p_opencode, cols=["input", "output", "source", "license", "dataset"],
         picks=4, slices=(2, 4), nrgs=99, quota=30000, all_files=True),
]

# ------------------------------------------------------------ shard writer ---
class ShardWriter:
    def __init__(self, data_dir, target_bytes=55_000_000):
        os.makedirs(data_dir, exist_ok=True)
        self.data_dir = data_dir
        self.target = target_bytes
        self.buf = []
        self.est = 0
        existing = sorted(f for f in os.listdir(data_dir)
                          if f.startswith("tmp-train-") and f.endswith(".parquet"))
        self.idx = len(existing)
        self.total_rows = 0
        for f in existing:
            self.total_rows += pq.ParquetFile(os.path.join(data_dir, f)).metadata.num_rows

    def add(self, row):
        row = dict(row)
        row["id"] = f"skf-{self.total_rows:07d}"
        self.total_rows += 1
        self.buf.append(row)
        self.est += sum(len((v or "").encode("utf-8", "ignore")) for k, v in row.items())
        if self.est >= self.target:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        path = os.path.join(self.data_dir, f"tmp-train-{self.idx:05d}.parquet")
        table = pa.Table.from_pylist(self.buf, schema=SCHEMA)
        pq.write_table(table, path, compression="zstd", compression_level=6)
        self.idx += 1
        print(f"    [shard] wrote {os.path.basename(path)} rows={len(self.buf)} est={self.est/1e6:.1f}MB")
        self.buf, self.est = [], 0


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {"tasks": {}, "totals": {"rows": 0}}


def save_state(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)


def run_task(t, st, writer, hashes):
    rng = random.Random(2026 + abs(hash(t["key"])) % 100000)
    urls_cfg = config_file_urls(t["ds"])
    urls = urls_cfg.get(t["cfg"], []) if t.get("cfg") else []
    if t.get("all_files"):
        urls = [u for lst in urls_cfg.values() for u in lst]
    if not urls:
        return dict(error="no files")
    picks = t.get("picks", t.get("files"))
    sl = t.get("slices") or (0, picks)
    chosen = pick_even(urls, picks)[sl[0]: sl[1]]
    stats = dict(scanned=0, parsed=0, kept=0, dedup=0, ident_edits=0,
                 think_rows=0, direct_rows=0, files_read=0, bytes_in=0)
    res = Reservoir(t["quota"], rng)
    t0 = time.time()
    for url in chosen:
        if res.full() and stats["parsed"] >= t["quota"] * 4:
            break
        stats["files_read"] += 1
        try:
            for row in iter_rows(url, t["cols"], t["nrgs"], rng):
                stats["scanned"] += 1
                parsed = t["parser"](row, t, stats)
                if not parsed:
                    continue
                stats["parsed"] += 1
                prompt = (parsed.get("prompt") or "").strip()
                if len(prompt) < 15 or len(prompt) > 20000:
                    continue
                # identity neutralization
                edits = 0
                new_prompt, e = neutralize(prompt)
                edits += e
                sysv = parsed.get("system")
                if sysv:
                    sysv, e = neutralize(sysv.strip())
                    edits += e
                resp_out, fmt = unify(parsed.get("thinking"), parsed.get("final"), parsed.get("direct"))
                if not resp_out:
                    continue
                resp_out, e = neutralize(resp_out)
                edits += e
                if fmt == "think":
                    th_len = resp_out.find("</think>")
                    if th_len < 60:
                        continue
                if len(resp_out) < 60 or len(resp_out) > 60000:
                    continue
                key = hash_key(new_prompt, resp_out[:4000])
                if key in hashes:
                    stats["dedup"] += 1
                    continue
                hashes.add(key)
                res.push(dict(system=sysv, prompt=new_prompt, response=resp_out,
                              fmt=fmt, edits=edits,
                              category=parsed.get("category"),
                              source_detail=parsed.get("source_detail")))
                stats["parsed_kept"] = stats.get("parsed_kept", 0) + 1
                if res.full() and stats["parsed"] >= t["quota"] * 4:
                    break
        except Exception as e:
            print(f"    [warn] file failed {url.split('/')[-1]}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=2)
    # emit reservoir rows
    for item in res.items:
        stats["kept"] += 1
        stats["think_rows" if item["fmt"] == "think" else "direct_rows"] += 1
        stats["ident_edits"] += item["edits"]
        writer.add(dict(id=f"skf-{writer.total_rows:07d}", source=t["ds"], domain=t["domain"],
                        system=item["system"], prompt=item["prompt"], response=item["response"],
                        category=item.get("category"), source_detail=item.get("source_detail")))
    stats["elapsed_s"] = round(time.time() - t0, 1)
    stats["quota"] = t["quota"]
    stats["cfg"] = t["cfg"]
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma separated task keys")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    st = load_state()
    if args.reset:
        st = {"tasks": {}, "totals": st.get("totals", {"rows": 0})}
    hashes = set()
    # rebuild dedup hashes from already-written shards (persisting them is wasteful)
    if st["tasks"]:
        for f in sorted(os.listdir(DATA)):
            if f.endswith(".parquet"):
                pf = pq.ParquetFile(os.path.join(DATA, f))
                for b in pf.iter_batches(batch_size=2048, columns=["prompt", "response"]):
                    for r in b.to_pylist():
                        hashes.add(hash_key(r["prompt"], r["response"][:4000]))
        print(f"[state] rebuilt {len(hashes)} dedup hashes from shards")
    only = set(args.only.split(",")) if args.only else None
    writer = ShardWriter(DATA)
    for t in TASKS:
        if only and t["key"] not in only:
            continue
        if t["key"] in st["tasks"] and "error" not in st["tasks"][t["key"]]:
            print(f"[skip] {t['key']} done")
            continue
        print(f"[task] {t['key']}: {t['ds']}#{t.get('cfg')} quota={t['quota']}")
        try:
            stats = run_task(t, st, writer, hashes)
        except Exception as e:
            print(f"[fail] {t['key']}: {e}")
            traceback.print_exc()
            st["tasks"][t["key"]] = dict(error=str(e))
            save_state(st)
            continue
        writer.flush()
        st["tasks"][t["key"]] = stats
        st["totals"]["rows"] = writer.total_rows
        st["identity"] = identity_stats()
        save_state(st)
        print(f"[done] {t['key']}: kept={stats['kept']} scanned={stats['scanned']} "
              f"dedup={stats['dedup']} think={stats['think_rows']} direct={stats['direct_rows']} "
              f"edits={stats['ident_edits']} {stats['elapsed_s']}s")
    writer.flush()
    st["totals"]["rows"] = writer.total_rows
    st["identity"] = identity_stats()
    save_state(st)
    print(f"[total] rows so far = {writer.total_rows}")


if __name__ == "__main__":
    main()
