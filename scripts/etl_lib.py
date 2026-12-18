#!/usr/bin/env python3
"""Shared helpers for SK-FLASH-V1 dataset build."""
import json, re, os, time, random, hashlib, urllib.request
import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

HF = "https://huggingface.co"
HDRS = {"User-Agent": "skflash-build/1.0"}


def api(url):
    req = urllib.request.Request(url, headers=HDRS)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def config_file_urls(ds):
    """Return {config: [parquet urls]} for a dataset."""
    d = api(f"{HF}/api/datasets/{ds}/parquet")
    out = {}
    if isinstance(d, dict):
        for cfg, splits in d.items():
            urls = []
            if isinstance(splits, dict):
                for _sp, lst in splits.items():
                    urls += lst if isinstance(lst, list) else [lst]
            elif isinstance(splits, list):
                urls += splits
            out[cfg] = urls
    return out


def pick_even(urls, n):
    """Pick n urls evenly spread (first..last included)."""
    if len(urls) <= n:
        return list(urls)
    if n == 1:
        return [urls[len(urls) // 2]]
    idxs = [round(i * (len(urls) - 1) / (n - 1)) for i in range(n)]
    seen, out = set(), []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(urls[i])
    return out


def iter_rows(url, columns=None, n_rgs=1, rng=None):
    """Stream rows from selected row-groups (evenly strided) of a remote parquet file."""
    with fsspec.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        nrg = pf.metadata.num_row_groups
        cols = None
        if columns:
            have = set(pf.schema_arrow.names)
            cols = [c for c in columns if c in have] or None
        if n_rgs >= nrg:
            sel = list(range(nrg))
        else:
            stride = nrg // n_rgs
            off = rng.randrange(stride) if (rng and stride > 1) else 0
            sel = list(range(off, nrg, stride))[:n_rgs]
        for batch in pf.iter_batches(batch_size=1024, row_groups=sel, columns=cols):
            for row in batch.to_pylist():
                yield row


class Reservoir:
    """Uniform reservoir sampling with bounded memory."""

    def __init__(self, k, rng):
        self.k = k
        self.rng = rng
        self.items = []
        self.seen = 0

    def push(self, x):
        self.seen += 1
        if len(self.items) < self.k:
            self.items.append(x)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.k:
                self.items[j] = x

    def full(self):
        return len(self.items) >= self.k


# ---------------------------------------------------------------- identity ---
DEV = (
    r"DeepSeek(?:[-\s]AI)?|Qwen(?:[-\s]Team)?|Alibaba(?:\sCloud)?|Meta(?:\sAI)?|"
    r"OpenAI|Anthropic|Google(?:\sDeepMind)?|NVIDIA|Zhipu(?:\sAI)?|"
    r"Magpie(?:[-\s]Align)?|ServiceNow(?:\sAI)?|Prime\sIntellect|"
    r"Cognitive\sComputations|QuixiAI|EleutherAI|Hugging\sFace"
)
MODEL = (
    r"(?:DeepSeek|deepseek)[\w.\-]*|QwQ[-\s]?32B|Qwen[\w.\-]*|LLaMA[\w.\-]*|"
    r"Llama(?:[-\s]?3(?:\.\d)?)?(?:[-\s]?(?:70B|8B|405B|Instruct))?|"
    r"GPT-4(?:o|\.5|\.1|turbo)?|GPT-3\.5|ChatGPT|"
    r"Claude(?:[-\s]?3(?:\.\d|\.5|\.7)?)?(?:[-\s]?(?:Sonnet|Opus|Haiku))?|"
    r"Gemini[\w.\-]*|"
    r"dolphin[-\s]?(?:mixtral|llama|2\.9|8x22b|r1|deepseek|flash)?"
)
AI_CTX = re.compile(
    r"(?i)\b(model|llm|ai|assistant|artificial|language|train(ed|ing)?|"
    r"develop(ed|ment|er)?|creat(ed|ion|or)?|built|instruct|version|reasoning|"
    r"benchmark|open[-\s]?source|weights|chatbot|generat(e|ed|ing)|engine)\b"
)

RX_PRECHECK = re.compile(
    r"(?i)(deepseek|qwen|qwq|llama|openai|chatgpt|gpt-|claude|gemini|alibaba|"
    r"meta\s?ai|anthropic|nvidia|magpie|servicenow|dolphin|quixiai|"
    r"prime\sintellect|zhipu|eleuther|hugging\sface|cognitive\scomputations|"
    r"as an ai|i'?m an ai|i am an ai|<\||\uff5c)"
)
RX_SELF_INTRO = re.compile(
    r"(?i)\bI(?:'m| am)(?:\s+just)?\s+(?:an?\s+)?(?:AI|LLM|artificial\s+intelligence|"
    r"language\s+model|large\s+language\s+model|assistant|AI\s+assistant|"
    r"AI\s+language\s+model|dolphin)\b[^.!?\n]{0,180}"
)
RX_AS_AI = re.compile(r"(?i)\bAs an (?:AI|LLM)\b[^.!?\n]{0,140}")
RX_IAM_MODEL = re.compile(
    r"(?i)\bI(?:'m| am)\s+(?:ChatGPT|Claude|Gemini|GPT-\d[\w.\-]*|DeepSeek[\w.\-]*|"
    r"Qwen[\w.\-]*|Llama[\w.\-]*|LLaMA[\w.\-]*|dolphin)\b"
)
RX_DEV_BY = re.compile(
    r"(?i)\b(developed|created|trained|built|made|released|designed)\s+by\s+(" + DEV + r")\b"
)
RX_DEV_CTX = re.compile(
    r"\b(" + DEV + r")(?=\s+(?:AI|model|models|assistant|LLM|LLMs|team|teams|"
    r"researchers?|research|family|series|engine)\b)"
)
RX_MODEL_TOK = re.compile(r"\b(?:" + MODEL + r")\b")
RX_SPECIAL = re.compile(r"<\|[^|>\n]{1,40}\|>|<\uff5c[^\uff5c\n]{1,40}\uff5c>")

REPL_MODEL = "SK-FLASH-V1"
REPL_CREATOR = "Dimas Putra Amansyah"
REPL_INTRO = ("I am SK-FLASH-V1, an AI model developed by "
              + REPL_CREATOR + " in September 2026")

_identity_stats = {"intro": 0, "as_ai": 0, "iam_model": 0, "dev_by": 0, "dev_ctx": 0, "model_tok": 0, "special": 0}


def neutralize(text):
    """Replace AI-identity statements / model mentions with SK-FLASH-V1 identity.
    Context-guarded so ordinary math/code content is untouched."""
    if not text or not RX_PRECHECK.search(text):
        return text, 0
    edits = 0

    def _sub(rx, repl, key, guard=None):
        nonlocal text, edits
        out, n = [], 0
        last = 0
        for m in rx.finditer(text):
            if guard is not None and not guard(text, m):
                continue
            out.append(text[last:m.start()])
            out.append(m.expand(repl) if "\\1" in repl else repl)
            last = m.end()
            n += 1
        out.append(text[last:])
        if n:
            text = "".join(out)
            edits += n
            _identity_stats[key] += n

    # 1. self-intro sentences
    _sub(RX_SELF_INTRO, REPL_INTRO, "intro")
    # 2. "As an AI ..." sentences
    _sub(RX_AS_AI, "As " + REPL_MODEL, "as_ai")
    # 3. "I am ChatGPT" style
    _sub(RX_IAM_MODEL, "I am " + REPL_MODEL, "iam_model")
    # 4. "developed by DeepSeek" style (AI context guard)
    _sub(RX_DEV_BY, r"\1 by " + REPL_CREATOR, "dev_by",
         guard=lambda t, m: bool(AI_CTX.search(t[max(0, m.start() - 80):m.end() + 80])))
    # 5. "DeepSeek team / OpenAI model" style
    _sub(RX_DEV_CTX, REPL_CREATOR, "dev_ctx")
    # 6. model-name tokens in AI context only
    _sub(RX_MODEL_TOK, REPL_MODEL, "model_tok",
         guard=lambda t, m: bool(AI_CTX.search(t[max(0, m.start() - 70):m.end() + 70])))
    # 7. residual special tokens
    n_sp = len(RX_SPECIAL.findall(text))
    if n_sp:
        text = RX_SPECIAL.sub("", text)
        edits += n_sp
        _identity_stats["special"] += n_sp
    return text, edits


def identity_stats():
    return dict(_identity_stats)


# ------------------------------------------------------------- text helpers ---
def extract_think(content):
    """Split '<think>...</think>rest' -> (thinking, rest)."""
    if not content:
        return "", ""
    if "<think>" in content:
        s = content.index("<think>")
        e = content.find("</think>", s)
        if e == -1:
            return content[s + len("<think>"):].strip(), ""
        return content[s + len("<think>"):e].strip(), content[e + len("</think>"):].strip()
    return "", content.strip()


def last_sentence(s, maxlen=400):
    s = (s or "").strip()
    if not s:
        return ""
    parts = [p for p in re.split(r"(?<=[.!?)])\s+", s) if p.strip()]
    if not parts:
        return ""
    tail = parts[-1].strip()
    if len(tail) > maxlen or len(tail) < 8:
        return ""
    return tail


def unify(thinking, final, direct):
    """Produce canonical response text. Returns (text, format) or (None, None)."""
    if thinking and len(thinking) >= 20:
        out = "<think>\n" + thinking + "\n</think>"
        if final and final.strip():
            out += "\n\n" + final.strip()
        return out, "think"
    if direct and direct.strip():
        return direct.strip(), "direct"
    if thinking and thinking.strip():
        return thinking.strip(), "direct"
    return None, None


def hash_key(prompt, body):
    h = hashlib.md5()
    h.update((prompt[:2000] + "\x1f" + body[:4000]).encode("utf-8", "ignore"))
    return h.hexdigest()


# --------------------------------------------------------------- IFM parsing ---
RX_BOLD_SPEAKER = re.compile(r"\*\*[^*\n]{2,60}:\*\*")
RX_STUDENT = re.compile(r"\bSTUDENT(?:\s*\[reasoning\])?:\s*")
RX_TEACHER = re.compile(r"(?i)^\s*TEACHER:\s*")
RX_H2 = re.compile(r"(?m)^#{2,4}\s*2[\.\):]?\s")
RX_SOLUTION_HEAD = re.compile(
    r"(?mi)^(?:#{1,4}\s*)?(?:solution|approach|implementation|answer)\s*:?\s*$")
RX_FENCE = re.compile(r"```[\w+\-.]*\n.*?```", re.S)
RX_ASSIST = re.compile(r"\nAssistant\s*:\s*")


def parse_ifm_dialogue(text):
    ms = list(RX_BOLD_SPEAKER.finditer(text))
    if len(ms) < 2:
        return None
    prompt = text[: ms[1].start()].strip()
    end = ms[2].start() if len(ms) > 2 else len(text)
    resp = text[ms[1].start(): end]
    resp = re.sub(r"^\*\*[^*\n]{2,60}:\*\*\s*", "", resp).strip()
    if len(prompt) < 30 or len(resp) < 60:
        return None
    return prompt, resp


def parse_socratic(text):
    m = RX_STUDENT.search(text)
    if not m or m.start() < 20:
        return None
    prompt = RX_TEACHER.sub("", text[: m.start()]).strip()
    resp = text[m.end():].strip()
    if len(prompt) < 20 or len(resp) < 100:
        return None
    return prompt, resp


def parse_rewrite(text):
    m = RX_H2.search(text)
    if not m or m.start() < 150:
        return None
    prompt = text[: m.start()].strip()
    resp = text[m.start():].strip()
    if len(prompt) < 60 or len(resp) < 150:
        return None
    return prompt, resp


def parse_ifm_qwen(text):
    i = text.find("\n\n")
    if i == -1 or i > 1500:
        return None
    prompt = text[:i].strip()
    rest = text[i:].strip()
    if len(prompt) < 20 or len(rest) < 250:
        return None
    return prompt, rest


def parse_ifm_code(text):
    """problem + [reasoning] + code -> (prompt, thinking, final_or_direct)."""
    m = RX_ASSIST.search(text)
    if m:
        prompt = text[:m.start()].strip()
        prompt = re.sub(r"(?i)^\s*User\s*:\s*", "", prompt)
        rest = text[m.end():].strip()
    else:
        prompt, rest = "", text.strip()
    if not prompt:
        # split at solution heading or first fence
        m = RX_SOLUTION_HEAD.search(text)
        if m and m.start() > 200:
            prompt, rest = text[:m.start()].strip(), text[m.start():].strip()
        else:
            m = RX_FENCE.search(text)
            if m and m.start() > 200:
                prompt, rest = text[:m.start()].strip(), text[m.start():].strip()
            else:
                m = re.search(r"(?i)\n(?:Here(?:'s| is)[^\n]{0,100}:|Sure[^\n]{0,80}:|"
                              r"Below is[^\n]{0,100}:|Let me[^\n]{0,80}\.|"
                              r"Okay,? (?:let|I)[^\n]{0,80}\.)\n", text)
                if m and m.start() > 200:
                    prompt, rest = text[:m.start()].strip(), text[m.start():].strip()
                else:
                    return None
    if len(prompt) < 40:
        return None
    blocks = list(RX_FENCE.finditer(rest))
    if blocks:
        last = blocks[-1]
        thinking = rest[: last.start()].strip()
        final = rest[last.start(): last.end()].strip()
        return prompt, thinking, final
    # no code block: treat whole rest as direct answer if it looks solved
    return prompt, "", rest


def split_think_generic(content):
    """R1-SFT / Magpie / OpenCode style: (thinking, final, direct)."""
    thinking, rest = extract_think(content)
    if thinking:
        final = rest.strip()
        if not final:
            final = last_sentence(thinking)
        return thinking, final, None
    return None, None, content.strip()
