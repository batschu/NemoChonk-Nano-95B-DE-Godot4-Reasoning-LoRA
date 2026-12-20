"""2026-edition verified Hugging Face dataset loader & formatter for NemoChonk-Nano-95B-A7B-Preview.

Focuses on the exact 3 pillars requested by the user:
  Pillar 1 — German & German Reasoning (late 2026, OpenEuroLLM + Nemotron):
    1. openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1 (de, Nov 2026, filter_pass=True)
    2. openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1 (de, Nov 2026, judge_score>=9)
    3. openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1 (de, Nov 2026)
    4. DGurgurov/Nemotron-Multilingual-Reasoning (de, Feb 2026)

  Pillar 2 — Godot 4 & GDScript (2026, including German-prompted Godot):
    5. matzejo/godot-lora-dataset (May 2026 — German prompts + Godot 4 GDScript)
    6. 0xRavenBlack/godot-gamedev-instruct (Oct 2026 — Godot 4.x GameDev & GDScript)
    7. arunsrajan/godot-reasoning-examples (Oct 2026 — verified typed Godot 4 + reasoning)
    8. arunsrajan/godot-docs-dataset (Oct 2026 — 24.6k Godot 4 docs QA, excluding meta/license pages)

  Pillar 3 — Pure Fable-5 Reasoning & Coding (verified clean, non-corrupted):
    9. mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x (Jul 2026 — Fable-5 Coding CoT <think>)
   10. PawanKrd/claude-fable-5-code (Jun 2026 — Fable-5 coding & CS explanations)
   11. armand0e/Fable-5-Chat (Jun 2026 — Fable-5 software architecture & reasoning chat)
   12. DSFFGFG456/fable-5-coding-and-debugging-traces (Aug 2026 — deduplicated final debugging root-cause fixes)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

from datasets import load_dataset


_GODOT3_DEPRECATED_RE = re.compile(
    r"(?:\b(?:KinematicBody|KinematicBody2D|Spatial|RigidBody\b|AnimatedSprite\b|Particles2D\b|Particles\b"
    r"|YSort|Navigation2D\b|PoolVector2Array|PoolStringArray|PoolIntArray|PoolByteArray"
    r"|set_as_toplevel|is_network_master|rset\(|rpc_id\(|yield\s*\(|str2var|var2str)"
    r"|(?<!@)\bexport\s*\(|(?<!@)\bexport\s+var\b|(?<!@)\bonready\s+var\b|(?<!@)\btool\s*$"
    r"|\.connect\s*\(\s*\"[^\"]+\"\s*,\s*self\s*,)",
    re.MULTILINE,
)

_THINK_TAG_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>\s*(.*)", re.DOTALL)
_OPENTHOUGHTS_RE = re.compile(
    r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>",
    re.DOTALL,
)
_GODOT_SKIP_CATEGORIES = frozenset({"about", "contributing", "community"})


@dataclass
class SampleSpec:
    """Normalized training example ready for NemoChonkProcessor.apply_chat_template."""

    messages: list[dict[str, Any]]
    reasoning_effort: str  # "low" for direct Q&A, "high" for rich [THINK] reasoning traces
    source: str


def _parse_think_and_answer(text: str) -> tuple[str, str]:
    """Extract (thinking, answer) from <think>/<thought> or OpenThoughts tags."""
    if not text:
        return "", ""
    m = _THINK_TAG_RE.search(text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m2 = _OPENTHOUGHTS_RE.search(text)
    if m2:
        return m2.group(1).strip(), m2.group(2).strip()
    return "", text.strip()


def _make_assistant_content(thinking: str, answer: str) -> list[dict[str, str]]:
    """Format assistant turn using NemoChonkProcessor's native [THINK]...[/THINK] + text chunks."""
    return [
        {"type": "thinking", "thinking": thinking.strip()},
        {"type": "text", "text": answer.strip()},
    ]


def _build_single_turn(
    user_text: str,
    answer_text: str,
    thinking_text: str = "",
    system_text: str | None = None,
    source: str = "",
) -> SampleSpec | None:
    user_text = (user_text or "").strip()
    answer_text = (answer_text or "").strip()
    thinking_text = (thinking_text or "").strip()
    if len(user_text) < 8 or len(answer_text) < 8:
        return None
    msgs: list[dict[str, Any]] = []
    if system_text and system_text.strip():
        msgs.append({"role": "system", "content": system_text.strip()})
    msgs.append({"role": "user", "content": user_text})
    msgs.append({"role": "assistant", "content": _make_assistant_content(thinking_text, answer_text)})
    effort = "high" if len(thinking_text) >= 40 else "low"
    return SampleSpec(messages=msgs, reasoning_effort=effort, source=source)


def _normalize_chat_messages(
    raw_msgs: list[dict[str, Any]],
    override_system: str | None = None,
    source: str = "",
) -> SampleSpec | None:
    """Normalize multi-turn chat messages into strict alternating user/assistant NemoChonk format."""
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    norm: list[dict[str, Any]] = []
    has_rich_think = False
    if override_system:
        norm.append({"role": "system", "content": override_system.strip()})

    for m in raw_msgs:
        role = m.get("role")
        if role == "system":
            if override_system:
                continue
            c = str(m.get("content") or "").strip()
            if c and not norm:
                norm.append({"role": "system", "content": c})
            continue
        if role not in ("user", "assistant"):
            return None
        if m.get("tool_calls"):
            return None

        content = str(m.get("content") or "").strip()
        reasoning = str(m.get("reasoning_content") or "").strip()

        if role == "user":
            if not content:
                return None
            if norm and norm[-1]["role"] == "user":
                return None
            norm.append({"role": "user", "content": content})
        else:
            if not norm or norm[-1]["role"] != "user":
                return None
            parsed_think, parsed_ans = _parse_think_and_answer(content)
            think = reasoning or parsed_think
            ans = parsed_ans if parsed_think else content
            if len(ans) < 8:
                return None
            if len(think) >= 40:
                has_rich_think = True
            norm.append({"role": "assistant", "content": _make_assistant_content(think, ans)})

    if not norm or norm[-1]["role"] != "assistant":
        return None
    return SampleSpec(messages=norm, reasoning_effort="high" if has_rich_think else "low", source=source)


def _preset_quotas(preset: str) -> dict[str, int]:
    """Sample quotas per verified dataset for 'quick', 'balanced', and 'deep' runs."""
    if preset == "quick":
        return {
            # Pillar 1: German + German Reasoning
            "de_dolci_think_2026": 800,
            "de_euromultisynth_2026": 400,
            "de_dolci_instruct_2026": 250,
            "de_nemotron_reasoning_2026": 350,
            # Pillar 2: Godot 4 & GDScript
            "godot_de_lora_2026": 428,
            "godot4_gamedev_2026": 503,
            "godot4_reasoning_examples_2026": 155,
            "godot4_docs_2026": 700,
            # Pillar 3: Pure Fable Reasoning & Coding
            "fable5_smartcode_2026": 1118,
            "fable5_code_2026": 400,
            "fable5_chat_2026": 250,
            "fable5_debugging_2026": 300,
        }
    if preset == "deep":
        return {
            "de_dolci_think_2026": 5000,
            "de_euromultisynth_2026": 2500,
            "de_dolci_instruct_2026": 1500,
            "de_nemotron_reasoning_2026": 2000,
            "godot_de_lora_2026": 428,
            "godot4_gamedev_2026": 503,
            "godot4_reasoning_examples_2026": 155,
            "godot4_docs_2026": 5000,
            "fable5_smartcode_2026": 1118,
            "fable5_code_2026": 603,
            "fable5_chat_2026": 353,
            "fable5_debugging_2026": 1200,
        }
    # Default: "balanced" (~10,500 high-signal samples)
    return {
        # Pillar 1: German + German Reasoning (~4,000)
        "de_dolci_think_2026": 1800,
        "de_euromultisynth_2026": 1000,
        "de_dolci_instruct_2026": 500,
        "de_nemotron_reasoning_2026": 700,
        # Pillar 2: Godot 4 & GDScript (~3,800)
        "godot_de_lora_2026": 428,
        "godot4_gamedev_2026": 503,
        "godot4_reasoning_examples_2026": 155,
        "godot4_docs_2026": 2700,
        # Pillar 3: Pure Fable Reasoning & Coding (~2,700)
        "fable5_smartcode_2026": 1118,
        "fable5_code_2026": 603,
        "fable5_chat_2026": 353,
        "fable5_debugging_2026": 650,
    }


def _reservoir_stream(iterable, limit: int, rng: random.Random, max_scan: int, pred=None) -> list[Any]:
    """Stream-friendly filtered reservoir sample so multi-GB HF datasets stay fast on Colab."""
    if limit <= 0:
        return []
    buf: list[Any] = []
    matched = 0
    for idx, item in enumerate(iterable):
        if idx >= max_scan:
            break
        if pred is not None and not pred(item):
            continue
        if len(buf) < limit:
            buf.append(item)
        else:
            j = rng.randint(0, matched)
            if j < limit:
                buf[j] = item
        matched += 1
    return buf


def build_curated_dataset(
    preset: str = "balanced",
    seed: int = 42,
    val_ratio: float = 0.02,
    max_chars: int = 12000,
) -> tuple[list[SampleSpec], list[SampleSpec]]:
    """Download, filter, normalize, and mix 2026 Deutsch + Godot 4 + Pure Fable Reasoning datasets."""
    rng = random.Random(seed)
    quotas = _preset_quotas(preset)
    all_samples: list[SampleSpec] = []

    def _keep(s: SampleSpec | None) -> bool:
        if s is None:
            return False
        total_len = sum(
            len(m["content"])
            if isinstance(m["content"], str)
            else sum(len(c.get("text", "") + c.get("thinking", "")) for c in m["content"])
            for m in s.messages
        )
        if total_len <= max_chars:
            all_samples.append(s)
            return True
        return False

    # =========================================================================
    # PILLAR 1: 2026 GERMAN + GERMAN REASONING (OpenEuroLLM Nov 2026 + Nemotron)
    # =========================================================================

    # 1. openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1 (de, Nov 2026)
    q = quotas["de_dolci_think_2026"]
    if q > 0:
        print(f"[Data] Streaming openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1 (de, Nov 2026), target={q}...")
        try:
            ds = load_dataset("openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1", "de", split="train", streaming=True)

            def _pred_dolci_think(row):
                if not row.get("filter_pass"):
                    return False
                if float(row.get("target_lang_frac") or 0.0) < 0.90:
                    return False
                tt = int(row.get("trans_tokens") or 99999)
                return 80 <= tt <= 2100

            picked = _reservoir_stream(ds, q, rng, max_scan=max(q * 20, 45000), pred=_pred_dolci_think)
            added = 0
            for row in picked:
                s = _normalize_chat_messages(
                    row.get("messages") or [],
                    override_system="Du bist ein präziser deutschsprachiger KI-Assistent. Denke strukturiert auf Deutsch nach und liefere eine klare, korrekte Antwort.",
                    source="de_dolci_think_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} German Dolci-Think reasoning examples")
        except Exception as e:
            print(f"  [Warn] Failed openeurollm/Dolci-Think-SFT-translated-decontaminated-v0.1: {e}")

    # 2. openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1 (de, Nov 2026, judge_score >= 9)
    q = quotas["de_euromultisynth_2026"]
    if q > 0:
        print(f"[Data] Streaming openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1 (de, Nov 2026), target={q}...")
        try:
            ds = load_dataset("openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1", "de", split="train", streaming=True)

            def _pred_ems(row):
                score = row.get("judge_score")
                if score is not None and float(score) < 9.0:
                    return False
                return True

            picked = _reservoir_stream(ds, q, rng, max_scan=max(q * 10, 25000), pred=_pred_ems)
            added = 0
            for row in picked:
                s = _normalize_chat_messages(row.get("messages") or [], source="de_euromultisynth_2026")
                if _keep(s):
                    added += 1
            print(f"       -> added {added} EuroMultiSynth German SFT examples (judge_score>=9)")
        except Exception as e:
            print(f"  [Warn] Failed openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1: {e}")

    # 3. openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1 (de, Nov 2026)
    q = quotas["de_dolci_instruct_2026"]
    if q > 0:
        print(f"[Data] Streaming openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1 (de, Nov 2026), target={q}...")
        try:
            ds = load_dataset("openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1", "de", split="train", streaming=True)
            picked = _reservoir_stream(ds, q, rng, max_scan=max(q * 10, 15000))
            added = 0
            for row in picked:
                s = _normalize_chat_messages(row.get("messages") or [], source="de_dolci_instruct_2026")
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Dolci-Instruct German SFT examples")
        except Exception as e:
            print(f"  [Warn] Failed openeurollm/Dolci-Instruct-SFT-translated-decontaminated-v0.1: {e}")

    # 4. DGurgurov/Nemotron-Multilingual-Reasoning (de, Feb 2026)
    q = quotas["de_nemotron_reasoning_2026"]
    if q > 0:
        print(f"[Data] Streaming DGurgurov/Nemotron-Multilingual-Reasoning (de, Feb 2026), target={q}...")
        try:
            ds = load_dataset("DGurgurov/Nemotron-Multilingual-Reasoning", split="de", streaming=True)
            picked = _reservoir_stream(ds, q, rng, max_scan=max(q * 10, 20000))
            added = 0
            for row in picked:
                think, ans = _parse_think_and_answer(str(row.get("output") or ""))
                if not think or not ans:
                    continue
                s = _build_single_turn(
                    str(row.get("input") or ""),
                    ans,
                    think,
                    system_text="Du bist ein präziser deutschsprachiger KI-Assistent. Denke strukturiert auf Deutsch nach und gib eine klare, korrekte Antwort.",
                    source="de_nemotron_reasoning_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Nemotron German reasoning examples")
        except Exception as e:
            print(f"  [Warn] Failed DGurgurov/Nemotron-Multilingual-Reasoning: {e}")

    # =========================================================================
    # PILLAR 2: 2026 GODOT 4 & GDSCRIPT (incl. German-prompted Godot!)
    # =========================================================================

    # 5. matzejo/godot-lora-dataset (May 2026 — German prompts + Godot GDScript!)
    q = quotas["godot_de_lora_2026"]
    if q > 0:
        print(f"[Data] Loading matzejo/godot-lora-dataset (DE+Godot, May 2026), target={q}...")
        try:
            ds = load_dataset("matzejo/godot-lora-dataset", split="train")
            added = 0
            for row in ds:
                if added >= q:
                    break
                instr = str(row.get("instruction") or "").strip()
                inp = str(row.get("input") or "").strip()
                out = str(row.get("output") or "").strip()
                if _GODOT3_DEPRECATED_RE.search(out):
                    continue
                prompt = f"{instr}\n\n```gdscript\n{inp}\n```" if inp else instr
                answer = out if "```" in out else f"```gdscript\n{out}\n```"
                s = _build_single_turn(
                    prompt,
                    answer,
                    "",
                    system_text="Du bist ein Experte für Godot Engine 4 und sauberes, statisch typisiertes GDScript.",
                    source="godot_de_lora_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} German-prompted Godot GDScript examples")
        except Exception as e:
            print(f"  [Warn] Failed matzejo/godot-lora-dataset: {e}")

    # 6. 0xRavenBlack/godot-gamedev-instruct (Oct 2026 — pure Godot 4.x GameDev)
    q = quotas["godot4_gamedev_2026"]
    if q > 0:
        print(f"[Data] Loading 0xRavenBlack/godot-gamedev-instruct (Godot 4.x, Oct 2026), target={q}...")
        try:
            ds = load_dataset("0xRavenBlack/godot-gamedev-instruct", split="train")
            added = 0
            for row in ds:
                if added >= q:
                    break
                s = _build_single_turn(
                    str(row.get("instruction") or ""),
                    str(row.get("output") or ""),
                    "",
                    system_text="You are an expert Godot Engine 4 game developer writing modern, statically typed GDScript.",
                    source="godot4_gamedev_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Godot 4.x GameDev instruct examples")
        except Exception as e:
            print(f"  [Warn] Failed 0xRavenBlack/godot-gamedev-instruct: {e}")

    # 7. arunsrajan/godot-reasoning-examples (Oct 2026 — verified typed Godot 4 + reasoning)
    q = quotas["godot4_reasoning_examples_2026"]
    if q > 0:
        print(f"[Data] Loading arunsrajan/godot-reasoning-examples (Godot 4 Reasoning, Oct 2026), target={q}...")
        try:
            ds = load_dataset("arunsrajan/godot-reasoning-examples", split="train")
            added = 0
            for row in ds:
                if added >= q:
                    break
                raw_msgs = row.get("messages")
                if isinstance(raw_msgs, str):
                    raw_msgs = json.loads(raw_msgs)
                if not isinstance(raw_msgs, list):
                    continue
                user_msg = next((m.get("content", "") for m in raw_msgs if m.get("role") == "user"), "")
                final_asst = None
                for m in reversed(raw_msgs):
                    if m.get("role") == "assistant" and not m.get("tool_calls") and (m.get("content") or "").strip():
                        final_asst = m
                        break
                if final_asst is None:
                    continue
                think = str(final_asst.get("reasoning_content") or "").strip()
                ans = str(final_asst.get("content") or "").strip()
                s = _build_single_turn(
                    user_msg,
                    ans,
                    think,
                    system_text="You are a Godot Engine 4 coding assistant for statically typed GDScript and C#. Use only valid Godot 4 APIs.",
                    source="godot4_reasoning_examples_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} verified Godot 4 reasoning + typed GDScript examples")
        except Exception as e:
            print(f"  [Warn] Failed arunsrajan/godot-reasoning-examples: {e}")

    # 8. arunsrajan/godot-docs-dataset (Oct 2026 — 24.6k official Godot 4 docs QA)
    q = quotas["godot4_docs_2026"]
    if q > 0:
        print(f"[Data] Loading arunsrajan/godot-docs-dataset (Godot 4 Docs, Oct 2026), target={q}...")
        try:
            ds = load_dataset("arunsrajan/godot-docs-dataset", split="train")
            good = []
            for row in ds:
                cat = str(row.get("category") or "").strip().lower()
                src = str(row.get("source") or "").strip().lower()
                if cat in _GODOT_SKIP_CATEGORIES or src.startswith(("about/", "contributing/", "community/")):
                    continue
                instr = str(row.get("instruction") or "").strip()
                inp = str(row.get("input") or "").strip()
                out = str(row.get("output") or "").strip()
                if len(instr) < 15 or len(out) < 80:
                    continue
                prompt = f"{instr}\n\n{inp}" if inp and inp.lower() != "none" else instr
                good.append((prompt, out))
            rng.shuffle(good)
            added = 0
            for prompt, out in good[:q]:
                s = _build_single_turn(
                    prompt,
                    out,
                    "",
                    system_text="You are an expert Godot Engine 4 and GDScript technical reference assistant.",
                    source="godot4_docs_2026",
                )
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Godot 4 docs QA examples (from {len(good)} technical entries)")
        except Exception as e:
            print(f"  [Warn] Failed arunsrajan/godot-docs-dataset: {e}")

    # =========================================================================
    # PILLAR 3: PURE FABLE-5 REASONING & CODING (verified non-corrupted)
    # =========================================================================

    # 9. mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x (Jul 2026 — Fable-5 Coding CoT)
    q = quotas["fable5_smartcode_2026"]
    if q > 0:
        print(f"[Data] Loading mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x (Fable-5 CoT), target={q}...")
        try:
            ds = load_dataset("mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x", split="train")
            rows = list(ds)
            rng.shuffle(rows)
            added = 0
            for row in rows:
                if added >= q:
                    break
                s = _normalize_chat_messages(
                    row.get("messages") or [],
                    override_system="You are an expert software architect and engineer. Think carefully step by step before writing clean, well-structured code.",
                    source="fable5_smartcode_2026",
                )
                if s is not None and s.reasoning_effort == "high" and _keep(s):
                    added += 1
            print(f"       -> added {added} Fable-5 SmartCode CoT reasoning examples")
        except Exception as e:
            print(f"  [Warn] Failed mfielding92/SmartCode-Fable-5-Distill-CoT-Reasoning-1000x: {e}")

    # 10. PawanKrd/claude-fable-5-code (Jun 2026 — Fable-5 coding & CS explanations)
    q = quotas["fable5_code_2026"]
    if q > 0:
        print(f"[Data] Loading PawanKrd/claude-fable-5-code (Fable-5 Code), target={q}...")
        try:
            ds = load_dataset("PawanKrd/claude-fable-5-code", split="train")
            rows = list(ds)
            rng.shuffle(rows)
            added = 0
            for row in rows:
                if added >= q:
                    break
                s = _normalize_chat_messages(row.get("messages") or [], source="fable5_code_2026")
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Fable-5 coding examples")
        except Exception as e:
            print(f"  [Warn] Failed PawanKrd/claude-fable-5-code: {e}")

    # 11. armand0e/Fable-5-Chat (Jun 2026 — Fable-5 software engineering chat)
    q = quotas["fable5_chat_2026"]
    if q > 0:
        print(f"[Data] Loading armand0e/Fable-5-Chat (Fable-5 Engineering Chat), target={q}...")
        try:
            ds = load_dataset("armand0e/Fable-5-Chat", split="train")
            rows = list(ds)
            rng.shuffle(rows)
            added = 0
            for row in rows:
                if added >= q:
                    break
                s = _normalize_chat_messages(row.get("messages") or [], source="fable5_chat_2026")
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Fable-5 engineering chat examples")
        except Exception as e:
            print(f"  [Warn] Failed armand0e/Fable-5-Chat: {e}")

    # 12. DSFFGFG456/fable-5-coding-and-debugging-traces (Aug 2026 — clean deduplicated final root-cause fixes)
    q = quotas["fable5_debugging_2026"]
    if q > 0:
        print(f"[Data] Streaming DSFFGFG456/fable-5-coding-and-debugging-traces (Fable-5 Debugging), target={q}...")
        try:
            ds = load_dataset("DSFFGFG456/fable-5-coding-and-debugging-traces", split="train", streaming=True)
            seen_tasks: set[str] = set()
            candidates: list[SampleSpec] = []
            for idx, row in enumerate(ds):
                if idx >= 12490 or len(candidates) >= q * 2:
                    break
                cat = str(row.get("category") or "").lower()
                if "seed-authoring" in cat:
                    continue
                task = str(row.get("task") or "")
                if not task or task in seen_tasks:
                    continue
                msgs = row.get("messages") or []
                if not msgs:
                    continue
                last = msgs[-1]
                if last.get("role") != "assistant" or last.get("tool_calls"):
                    continue
                final_ans = str(last.get("content") or "").strip()
                if len(final_ans) < 150:
                    continue
                user_ticket = next((str(m.get("content") or "").strip() for m in msgs if m.get("role") == "user"), "")
                if len(user_ticket) < 40 or "Wave-4 authoring-agent" in user_ticket or "Wave-8 enterprise" in user_ticket:
                    continue
                # Collect Fable-5's intermediate diagnostic thoughts/notes into a concise reasoning block
                diag_steps = []
                for m in msgs[:-1]:
                    if m.get("role") == "assistant":
                        rc = str(m.get("reasoning_content") or "").strip()
                        ct = str(m.get("content") or "").strip()
                        if rc:
                            diag_steps.append(rc)
                        elif ct and len(ct) <= 400:
                            diag_steps.append(ct)
                thinking = "\n".join(diag_steps[:6]).strip()
                seen_tasks.add(task)
                s = _build_single_turn(
                    user_ticket,
                    final_ans,
                    thinking,
                    system_text="You are an expert debugging and systems engineer. Analyze the root cause carefully and explain the exact fix.",
                    source="fable5_debugging_2026",
                )
                if s is not None:
                    candidates.append(s)
            rng.shuffle(candidates)
            added = 0
            for s in candidates[:q]:
                if _keep(s):
                    added += 1
            print(f"       -> added {added} Fable-5 debugging & root-cause reasoning examples")
        except Exception as e:
            print(f"  [Warn] Failed DSFFGFG456/fable-5-coding-and-debugging-traces: {e}")

    if not all_samples:
        raise RuntimeError("No training samples were loaded from Hugging Face!")

    rng.shuffle(all_samples)
    n_val = max(32, min(256, int(len(all_samples) * val_ratio)))
    val_samples = all_samples[:n_val]
    train_samples = all_samples[n_val:]

    counts: dict[str, int] = {}
    for s in train_samples:
        counts[s.source] = counts.get(s.source, 0) + 1
    print(f"[Data] Total 2026 Fable+DE+Godot4 mix: train={len(train_samples)}, val={len(val_samples)} | breakdown={counts}")
    return train_samples, val_samples


def tokenize_nemochonk_sample(
    sample: SampleSpec,
    processor_high,
    processor_low,
    max_seq_len: int = 2048,
) -> tuple[list[int], list[int]] | None:
    """Tokenize a SampleSpec with NemoChonkProcessor and mask loss to assistant turns only.

    Supervises everything strictly between [/INST] and </s> (including [THINK]...[/THINK] + answer + </s>),
    matching NVIDIA NeMo AutoModel's official NemoChonk supervision convention.
    """
    proc = processor_high if sample.reasoning_effort == "high" else processor_low
    try:
        enc = proc.apply_chat_template(sample.messages, tokenize=True, return_dict=True)
    except Exception:
        return None

    ids = enc["input_ids"]
    if isinstance(ids[0], list):
        ids = ids[0]
    ids = [int(t) for t in ids]
    if len(ids) < 16 or len(ids) > max_seq_len:
        return None

    start_markers, eos_id = proc.assistant_turn_markers()
    inst_end_id = int(start_markers[0])
    eos_id = int(eos_id)

    labels = [-100] * len(ids)
    in_assistant = False
    supervised = 0
    for i, tok in enumerate(ids):
        if in_assistant:
            labels[i] = tok
            supervised += 1
            if tok == eos_id:
                in_assistant = False
        elif tok == inst_end_id:
            in_assistant = True

    if supervised < 8:
        return None
    return ids, labels
