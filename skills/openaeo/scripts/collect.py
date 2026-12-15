#!/usr/bin/env python3
"""Collect AI answers for an OpenAEO audit over the API, instead of pasting by hand.

This is the missing piece of OpenAEO: SKILL.md Step 2 tells you to paste 20 prompts
into 5 chat apps by hand. This script does that over HTTP and writes the same files
score_answers.py already expects:

    aeo/answers/<engine>/<id>.md          first sample
    aeo/answers-s2/<engine>/<id>.md       second sample  (--sample 2)
    aeo/answers-s3/<engine>/<id>.md       third sample   (--sample 3)

One answer per file, verbatim, so the scoring script reads it exactly as if you had
pasted it. Metadata (engine, model, timestamp, URLs) goes to a sidecar file
`_meta.jsonl` in the same folder, never into the answer file itself.

Stdlib only, same as the rest of the repo.

Engines
    anthropic    ANTHROPIC_API_KEY     web search on
    openai       OPENAI_API_KEY        web search on  (Responses API)
    perplexity   PERPLEXITY_API_KEY    search-native  (sonar)
    gemini       GEMINI_API_KEY        OpenAI-compatible endpoint, NO web search
    deepseek     DEEPSEEK_API_KEY      OpenAI-compatible endpoint, NO web search
    qwen         DASHSCOPE_API_KEY     Alibaba DashScope, web search ON (free tier)
    zhipu        ZHIPU_API_KEY         Zhipu GLM, web_search tool ON (glm-4-flash free)
    mock         none                  plumbing test only, never real data

Keys can also sit in a .env file next to prompts.md (KEY=value per line), or in
~/.openaeo.env, so you don't have to export them in every shell.

Usage
    echo DEEPSEEK_API_KEY=sk-... > aeo/.env
    python3 collect.py aeo --engine deepseek
    python3 collect.py aeo --engine anthropic
    python3 collect.py aeo --engine openai --sample 2        # -> aeo/answers-s2/
    python3 collect.py aeo --engine perplexity --only p01,p05,p08
    python3 collect.py aeo --engine mock --out /tmp/x        # dry run, no keys
    python3 collect.py aeo --engine anthropic --list         # show what would run

Read the caveat at the bottom before you trust a single number this produces.
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

# The same suffix SKILL.md Step 2 uses for the clean Claude run. Keep it identical:
# answers only compare if they were asked the same way.
ASK_SUFFIX = ("Answer as you would for a user asking this. "
              "Search the web if you would normally. End with the URLs you used.")

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-5",
    "perplexity": "sonar-pro",
    "gemini": "gemini-2.5-pro",
    "deepseek": "deepseek-chat",
    "qwen": "qwen-plus",
    "zhipu": "glm-4-plus",
    "mock": "mock",
}

# Engines that answer from memory only. Their files still score, but `searched`
# is false and the report has to say so.
NO_SEARCH = {"gemini", "deepseek"}

# Asking a model with no web search to "end with the URLs you used" makes it invent a
# source list from memory. Those fake URLs then enter cited_domains / own_site_cited and
# turn into a false "AI cited your site" finding. Memory engines get asked differently,
# and the difference is recorded in _meta.jsonl.
MEMORY_SUFFIX = ("Answer as you would for a user asking this. "
                 "Answer only from what you already know. "
                 "Do not list sources or URLs.")

TIMEOUT = 180
MAX_TRIES = 3


# ---------------------------------------------------------------- prompts

def load_prompts(path):
    """Read the | id | prompt | type | words | table, same ids score_answers.py accepts."""
    out = []
    if not os.path.exists(path):
        sys.exit(f"No prompts file at {path}")
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and re.fullmatch(r"[pb]\d+", cells[0]):
            out.append({
                "id": cells[0],
                "prompt": cells[1],
                "type": cells[2] if len(cells) > 2 else "",
                "words": cells[3] if len(cells) > 3 else "",
            })
    if not out:
        sys.exit(f"No prompt rows found in {path}. Rows must start with p01.. or b01..")
    return out


# ---------------------------------------------------------------- http

def post_json(url, payload, headers):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def with_retries(fn, label):
    """Retry on 429 and 5xx with jittered backoff. Never retry a 4xx that isn't 429."""
    last = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last = f"HTTP {e.code}: {detail}"
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"{label} failed, not retryable -> {last}")
        except Exception as e:                      # timeouts, DNS, resets
            last = f"{type(e).__name__}: {e}"
        if attempt < MAX_TRIES:
            time.sleep((2 ** attempt) + random.random())
    raise RuntimeError(f"{label} failed after {MAX_TRIES} tries -> {last}")


def need_key(name):
    key = os.getenv(name)
    if not key:
        sys.exit(f"{name} is not set. Put it in .env next to prompts.md, export it, "
                 "or use --engine mock to test the plumbing.")
    return key


def load_env_files(folder):
    """Read KEY=value lines from .env files so the key doesn't have to be exported every
    shell. Real environment variables win; the first file to define a key wins after that.
    Looked up in order: ./.env, <folder>/.env, ~/.openaeo.env
    """
    loaded, seen = [], set()
    for path in (os.path.join(os.getcwd(), ".env"),
                 os.path.join(folder, ".env"),
                 os.path.expanduser("~/.openaeo.env")):
        if not os.path.isfile(path):
            continue
        real = os.path.realpath(path)
        if real in seen:                    # cwd and the aeo folder are often the same file
            continue
        seen.add(real)
        loaded.append(path)
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    return loaded


# ---------------------------------------------------------------- engines
# Each returns (answer_text, [urls])

def call_anthropic(prompt, model, suffix):
    key = need_key("ANTHROPIC_API_KEY")
    payload = {
        "model": model,
        "max_tokens": 2048,
        "temperature": 0,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
    }
    data = with_retries(lambda: post_json(
        "https://api.anthropic.com/v1/messages", payload,
        {"x-api-key": key, "anthropic-version": "2023-06-01"}), f"anthropic {model}")

    parts, urls = [], []
    for block in data.get("content") or []:
        if block.get("type") == "text":
            parts.append(block.get("text") or "")
            for c in block.get("citations") or []:
                if c.get("url"):
                    urls.append(c["url"])
        elif block.get("type") == "web_search_tool_result":
            for item in block.get("content") or []:
                if isinstance(item, dict) and item.get("url"):
                    urls.append(item["url"])
    return "\n".join(p for p in parts if p).strip(), urls


def call_openai(prompt, model, suffix):
    key = need_key("OPENAI_API_KEY")
    payload = {
        "model": model,
        "input": f"{prompt} {suffix}",
        "tools": [{"type": "web_search_preview"}],
    }
    data = with_retries(lambda: post_json(
        "https://api.openai.com/v1/responses", payload,
        {"Authorization": f"Bearer {key}"}), f"openai {model}")

    parts, urls = [], []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for block in item.get("content") or []:
                if block.get("type") in ("output_text", "text"):
                    parts.append(block.get("text") or "")
                    for a in block.get("annotations") or []:
                        if a.get("url"):
                            urls.append(a["url"])
    if not parts and data.get("output_text"):
        parts.append(data["output_text"])
    return "\n".join(p for p in parts if p).strip(), urls


def call_perplexity(prompt, model, suffix):
    key = need_key("PERPLEXITY_API_KEY")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "temperature": 0,
    }
    data = with_retries(lambda: post_json(
        "https://api.perplexity.ai/chat/completions", payload,
        {"Authorization": f"Bearer {key}"}), f"perplexity {model}")
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return text.strip(), list(data.get("citations") or [])


def call_gemini(prompt, model, suffix):
    """OpenAI-compatible endpoint. No web search over this path, so answers come from
    memory -- label them as such in the report (see the caveat at the bottom)."""
    key = need_key("GEMINI_API_KEY")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "temperature": 0,
    }
    data = with_retries(lambda: post_json(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", payload,
        {"Authorization": f"Bearer {key}"}), f"gemini {model}")
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return text.strip(), []


def call_deepseek(prompt, model, suffix):
    """DeepSeek's API is OpenAI-compatible but has no web search tool, so these answers
    come from memory alone. Still useful: it shows whether the model already knows the
    brand, which is what a fix on third-party sites (not on your own) has to move."""
    key = need_key("DEEPSEEK_API_KEY")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "temperature": 0,
        "stream": False,
    }
    data = with_retries(lambda: post_json(
        "https://api.deepseek.com/chat/completions", payload,
        {"Authorization": f"Bearer {key}"}), f"deepseek {model}")
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return text.strip(), []


def call_mock(prompt, model, suffix):
    """Plumbing test only. Says so in the text, so a scored result is obviously not data."""
    time.sleep(0.05)
    return (f"MOCK ANSWER for id-tagged prompt ({len(prompt)} chars). "
            "Replace with --engine anthropic or --engine openai for real answers.\n"
            "Sources:\n- https://example.com/mock"), ["https://example.com/mock"]


def call_qwen(prompt, model, suffix):
    """Alibaba DashScope, OpenAI-compatible path with enable_search turned on. This is a
    search-grounded answer, so it stands in for 'what a buyer in China sees' far better
    than a memory-only model. Has a free tier on a new account."""
    key = need_key("DASHSCOPE_API_KEY")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "temperature": 0,
        "enable_search": True,
        "search_options": {"forced_search": True},
    }
    data = with_retries(lambda: post_json(
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", payload,
        {"Authorization": f"Bearer {key}"}), f"qwen {model}")
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    text = msg.get("content") or ""
    urls = []
    for item in msg.get("search_info") or []:
        for r in item.get("search_results") or []:
            if r.get("url"):
                urls.append(r["url"])
    return text.strip(), urls


def call_zhipu(prompt, model, suffix):
    """Zhipu GLM, OpenAI-compatible, with its built-in web_search tool. glm-4-flash has a
    free tier, glm-4-plus is paid but cheap. Search citations come back in web_search."""
    key = need_key("ZHIPU_API_KEY")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{prompt} {suffix}"}],
        "temperature": 0,
        "tools": [{"type": "web_search", "web_search": {"enable": True, "search_result": True}}],
    }
    data = with_retries(lambda: post_json(
        "https://open.bigmodel.cn/api/paas/v4/chat/completions", payload,
        {"Authorization": f"Bearer {key}"}), f"zhipu {model}")
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    urls = [r["link"] for r in (msg.get("web_search") or []) if r.get("link")]
    return (msg.get("content") or "").strip(), urls


ENGINES = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "perplexity": call_perplexity,
    "gemini": call_gemini,
    "deepseek": call_deepseek,
    "qwen": call_qwen,
    "zhipu": call_zhipu,
    "mock": call_mock,
}


# ---------------------------------------------------------------- output

def answers_dir(folder, sample):
    return os.path.join(folder, "answers" if sample == 1 else f"answers-s{sample}")


def write_answer(path, text, urls):
    """The answer file holds the answer only, verbatim, plus a Sources block when the
    API gave us links. score_answers.py counts those URLs as citations."""
    body = text.rstrip()
    if urls and "http" not in body.split("Sources")[-1]:
        seen, lines = set(), []
        for u in urls:
            if u not in seen:
                seen.add(u)
                lines.append(f"- {u}")
        body += "\n\nSources:\n" + "\n".join(lines)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body + "\n")


def main():
    ap = argparse.ArgumentParser(description="Collect OpenAEO answers over the API.")
    ap.add_argument("folder", help="the aeo/ folder holding brand.json and prompts.md")
    ap.add_argument("--engine", required=True, choices=sorted(ENGINES) + ["all"])
    ap.add_argument("--model", help="override the default model for this engine")
    ap.add_argument("--sample", type=int, default=1, choices=[1, 2, 3],
                    help="1 -> answers/, 2 -> answers-s2/, 3 -> answers-s3/")
    ap.add_argument("--only", help="comma-separated ids, e.g. p01,p05,b02")
    ap.add_argument("--include-branded", action="store_true",
                    help="also run b01.. prompts (default: discovery only)")
    ap.add_argument("--limit", type=int, help="cap how many prompts run (safety on cost)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-calls", type=int, default=40,
                    help="hard cap on API calls this invocation may spend")
    ap.add_argument("--force", action="store_true", help="overwrite existing answer files")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--out", help="override the output folder (default: <folder>/answers[-sN])")
    args = ap.parse_args()

    prompts = load_prompts(os.path.join(args.folder, "prompts.md"))
    env_files = load_env_files(args.folder)
    if env_files:
        print(f"env      loaded from {', '.join(env_files)}")
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        prompts = [p for p in prompts if p["id"] in want]
        if not prompts:
            sys.exit(f"None of {sorted(want)} are in prompts.md")
    if not args.include_branded:
        prompts = [p for p in prompts if not p["id"].startswith("b")]
    if args.limit:
        prompts = prompts[:args.limit]

    engines = sorted(ENGINES) if args.engine == "all" else [args.engine]
    if "all" in engines:
        engines = [e for e in engines if e != "mock"]
    dest_root = args.out or answers_dir(args.folder, args.sample)

    plan, calls = [], 0
    for eng in engines:
        model = args.model or os.getenv(f"OPENAEO_{eng.upper()}_MODEL") or DEFAULT_MODELS[eng]
        for p in prompts:
            path = os.path.join(dest_root, eng, f"{p['id']}.md")
            skip = os.path.exists(path) and not args.force
            plan.append({"engine": eng, "model": model, "id": p["id"],
                         "prompt": p["prompt"], "path": path, "skip": skip,
                         "suffix": MEMORY_SUFFIX if eng in NO_SEARCH else ASK_SUFFIX})
            if not skip:
                calls += 1

    print(f"folder   {os.path.abspath(dest_root)}")
    print(f"engines  {', '.join(engines)}   sample {args.sample}")
    print(f"prompts  {len(prompts)}: {', '.join(p['id'] for p in prompts)}")
    print(f"calls    {calls} will run, {sum(1 for x in plan if x['skip'])} skipped (already on disk)")
    if calls > args.max_calls:
        sys.exit(f"That's {calls} calls, over --max-calls {args.max_calls}. "
                 "Raise the cap or narrow --only/--limit.")
    if args.list:
        for x in plan:
            print(f"  {x['engine']:<11} {x['id']:<4} {'' if not x['skip'] else '(skip) '}{x['prompt'][:70]}")
        return
    if not calls:
        print("Nothing to do. Use --force to re-collect.")
        return

    def run(item):
        fn = ENGINES[item["engine"]]
        try:
            text, urls = fn(item["prompt"], item["model"], item["suffix"])
            if not text.strip():
                return {**item, "ok": False, "err": "empty answer"}
            write_answer(item["path"], text, urls)
            with open(os.path.join(dest_root, item["engine"], "_meta.jsonl"), "a",
                      encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": item["id"], "engine": item["engine"], "model": item["model"],
                    "prompt": item["prompt"], "sample": args.sample,
                    "urls": urls, "chars": len(text),
                    "asked_with": item["suffix"],
                    "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }, ensure_ascii=False) + "\n")
            return {**item, "ok": True, "urls": len(urls), "chars": len(text)}
        except Exception as e:
            return {**item, "ok": False, "err": str(e)}

    todo = [x for x in plan if not x["skip"]]
    done, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for r in ex.map(run, todo):
            if r["ok"]:
                done.append(r)
                print(f"  ok    {r['engine']:<11} {r['id']:<4} {r['chars']:>6} chars, {r['urls']} urls")
            else:
                failed.append(r)
                print(f"  FAIL  {r['engine']:<11} {r['id']:<4} {r['err'][:160]}")

    print(f"\n{sys.argv[0]}: {len(done)} written, {len(failed)} failed -> {dest_root}")
    if failed:
        print("Rerun the same command to retry just the failures (existing files are skipped).")
    if "mock" in engines:
        print("MOCK answers are not data. Point score_answers.py at a real collection.")
    no_search = [e for e in engines if e in NO_SEARCH]
    if no_search:
        print(f"{', '.join(e.upper() for e in no_search)} has no web search over this path: "
              "those answers come from memory. Label them that way in the report.")
    if done:
        print(f"\nNext: python3 score_answers.py {args.folder}"
              + (f" --answers {dest_root}" if args.sample != 1 or args.out else ""))


if __name__ == "__main__":
    main()
