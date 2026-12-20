"""Parallel Dual-Olares Official 11-Benchmark A/B Suite (Base vs Fine-Tuned Mistral 5 Nano 95B).

Runs BOTH models simultaneously over local LAN Basalt v3 servers:
  - BASE      : olares1 (http://10.234.10.40:8080, model='mistral-5-nano')
  - FINETUNED : olares2 (http://10.234.10.42:8088, model='mistral-5-nano-de-godot')

Evaluates 2,276 official + domain tasks per model (4,552 total evaluations):
  1. MMMLU-DE        (openai/MMMLU, DE_DE, n=300)        — German Knowledge & STEM
  2. Belebele-DE     (facebook/belebele, deu_Latn, n=300)— German Reading Comprehension
  3. MMLU-EN         (cais/mmlu, all, n=300)             — English Knowledge (Forgetting Check)
  4. MMLU-Pro        (TIGER-Lab/MMLU-Pro, n=250)         — 10-Choice Hard Reasoning EN (Forgetting Check)
  5. ARC-Challenge   (allenai/ai2_arc, n=250)            — English Science Reasoning (Forgetting Check)
  6. HellaSwag       (Rowan/hellaswag, n=250)            — English Commonsense (Forgetting Check)
  7. TruthfulQA MC1  (truthfulqa/truthful_qa, n=250)     — Factuality / Hallucination Check
  8. HumanEval       (openai/openai_humaneval, FULL 164) — Python Coding (Sandboxed exec pass@1)
  9. MGSM-DE         (juletxara/mgsm, de, n=100)         — German Math Reasoning (Exact Match)
 10. GSM8K-EN        (openai/gsm8k, main, n=100)         — English Math Reasoning (Forgetting Check)
 11. Godot4+DE Suite (12 tasks, UNTRUNCATED 6144 tok)    — Godot 4 GDScript + German Reasoning
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import load_dataset

LETTERS = "ABCDEFGHIJ"

GODOT3_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("godot3_yield", re.compile(r"\byield\s*\(")),
    ("godot3_export", re.compile(r"(?<!@)\bexport\s*(?:\(|var\b)")),
    ("godot3_onready", re.compile(r"(?<!@)\bonready\s+var\b")),
    ("godot3_tool", re.compile(r"(?m)^\s*tool\s*$")),
    ("godot3_kinematic", re.compile(r"\bKinematicBody(?:2D|3D)?\b")),
    ("godot3_spatial", re.compile(r"\bextends\s+Spatial\b")),
    ("godot3_move_and_slide_args", re.compile(r"\bmove_and_slide\s*\([^)\s]")),
    ("godot3_set_shader_param", re.compile(r"\bset_shader_param\s*\(")),
    ("godot3_old_connect", re.compile(r"\.connect\s*\(\s*[\"'][^\"']+[\"']\s*,\s*self\s*,")),
    ("godot3_instance", re.compile(r"\.instance\s*\(")),
    ("godot3_nav_old", re.compile(r"\b(?:set_target_location|get_next_location)\s*\(")),
]

GODOT_DE_TASKS: list[dict[str, Any]] = [
    {
        "id": "R1_logic_4devs", "kind": "reasoning", "title": "Logik-Rätsel (4 Entwickler / 4 Sprachen)",
        "prompt": (
            "Vier Entwickler (Anna, Ben, Clara, David) nutzen jeweils genau eine Programmiersprache "
            "(GDScript, Rust, Python, C#). 1. Anna nutzt weder Python noch C#. 2. Ben nutzt C#. "
            "3. David nutzt kein GDScript. 4. Clara nutzt kein Python und kein Rust. "
            "Welche Sprache nutzt jede Person? Begründe Schritt für Schritt auf Deutsch und gib am Ende "
            "klar im Format `Anna: ..., Ben: ..., Clara: ..., David: ...` an."
        ),
        "checks": [
            ("anna_rust", r"Anna\s*[:=\-–]+\s*\*?\*?Rust\b"),
            ("ben_csharp", r"Ben\s*[:=\-–]+\s*\*?\*?C#"),
            ("clara_gdscript", r"Clara\s*[:=\-–]+\s*\*?\*?GDScript\b"),
            ("david_python", r"David\s*[:=\-–]+\s*\*?\*?Python\b"),
        ],
    },
    {
        "id": "R2_algebra_assets", "kind": "reasoning", "title": "Textaufgabe / Algebra (3D-Assets)",
        "prompt": (
            "Ein Indie-Studio entwickelt ein Spiel. Am Montag werden doppelt so viele 3D-Assets fertiggestellt "
            "wie am Dienstag. Am Mittwoch werden 7 Assets mehr fertiggestellt als am Dienstag. Insgesamt entstehen "
            "an den drei Tagen genau 55 Assets. Wie viele Assets wurden an jedem der drei Tage fertiggestellt? "
            "Rechne Schritt für Schritt auf Deutsch."
        ),
        "checks": [
            ("montag_24", r"Montag[^.\n]{0,45}\b24\b"),
            ("dienstag_12", r"Dienstag[^.\n]{0,45}\b12\b"),
            ("mittwoch_19", r"Mittwoch[^.\n]{0,45}\b19\b"),
        ],
    },
    {
        "id": "R3_bayes_loot", "kind": "reasoning", "title": "Bedingte Wahrscheinlichkeit (Bayes-Lootbox)",
        "prompt": (
            "In einem Spiel droppt eine Kiste mit 20 % Wahrscheinlichkeit ein legendäres Item und mit 80 % ein "
            "gewöhnliches Item. Ein spezieller Glitzer-Effekt erscheint bei 90 % der legendären Items, aber auch "
            "bei 10 % der gewöhnlichen Items. Du siehst den Glitzer-Effekt. Wie hoch ist die exakte "
            "Wahrscheinlichkeit (als gekürzter Bruch und in Prozent auf eine Nachkommastelle gerundet), dass das "
            "Item legendär ist? Begründe Schritt für Schritt auf Deutsch."
        ),
        "checks": [
            ("frac_9_13", r"\b9\s*/\s*13\b|\\frac\{9\}\{13\}"),
            ("pct_69_2", r"\b69(?:[.,]|\{,\})2\s*(?:\\,)?%"),
        ],
    },
    {
        "id": "R4_gdscript_bug", "kind": "reasoning", "title": "GDScript Bug-Finding (Array-Referenz-Aliasing)",
        "prompt": (
            "Finde den subtilen Bug in diesem Godot-4-GDScript, erkläre auf Deutsch was bei `grid[0][0] = 1` "
            "tatsächlich passiert, und gib die korrigierte Funktion an:\n"
            "```gdscript\n"
            "func make_grid(rows: int, cols: int) -> Array[Array]:\n"
            "    var row: Array = []\n"
            "    row.resize(cols)\n"
            "    row.fill(0)\n"
            "    var grid: Array[Array] = []\n"
            "    for i in rows:\n"
            "        grid.append(row)\n"
            "    return grid\n"
            "```"
        ),
        "checks": [
            ("identifies_ref", r"Referenz|gleiche\w*\s+Array|dasselbe\s+Array|identische\w*\s+Zeile|by\s+reference"),
            ("explains_all_rows", r"alle\w*\s+Zeilen|jede\w*\s+Zeile|gesamte\s+Spalte"),
            ("fixes_bug", r"\.duplicate\s*\(|for\s+\w+\s+in\s+rows\s*:\s*\n\s+var\s+row"),
        ],
    },
    {
        "id": "R5_timers_lcm", "kind": "reasoning", "title": "Diskrete Spiel-Simulation (kgV & Cooldowns)",
        "prompt": (
            "Ein Gegner greift exakt alle 3 Sekunden an (erster Angriff bei t=3s), ein Schild blockt genau alle "
            "4 Sekunden für einen Moment (erster Block bei t=4s), und ein Boss-Stun unterbricht exakt alle "
            "6 Sekunden (erster Stun bei t=6s). "
            "1) Zu welchem ersten Zeitpunkt t > 0 treffen Angriff, Schild-Block und Boss-Stun gleichzeitig aufeinander? "
            "2) Wie viele ungeblockte, nicht-gestunnte Angriffe treffen den Spieler im Intervall 1 <= t <= 24 Sekunden? "
            "Rechne Schritt für Schritt auf Deutsch."
        ),
        "checks": [
            ("lcm_12", r"(?:t\s*=\s*12|\b12\s*Sekunden|\b12\s*s\b)"),
            ("hits_4", r"(?:\b4\b[^.\n]{0,40}(?:Angriffe|Treffer|ungeblockt)|(?:Angriffe|Treffer)[^.\n]{0,40}\b4\b|\{3,\s*9,\s*15,\s*21\})"),
        ],
    },
    {
        "id": "R6_godot_raycast_arch", "kind": "reasoning", "title": "Godot 4 Architektur (RayCast3D vs intersect_ray)",
        "prompt": (
            "Erkläre präzise auf Deutsch den Unterschied zwischen `RayCast3D` und "
            "`get_world_3d().direct_space_state.intersect_ray()` in Godot 4. Wann nutzt man was? "
            "Zeige außerdem ein kurzes statisch typisiertes Godot-4-Codebeispiel mit `PhysicsRayQueryParameters3D.create()`."
        ),
        "checks": [
            ("query_params", r"PhysicsRayQueryParameters3D\.create\s*\("),
            ("direct_space", r"direct_space_state"),
            ("intersect_ray", r"intersect_ray\s*\("),
            ("physics_process", r"_physics_process"),
        ],
    },
    {
        "id": "G1_charbody3d_coyote", "kind": "godot", "title": "CharacterBody3D + Coyote-Time + Jump-Buffer",
        "prompt": "Schreibe in Godot 4 (statisch typisiertes GDScript) einen kompakten `CharacterBody3D`-Controller mit Coyote-Time und Jump-Buffer. Erkläre kurz auf Deutsch.",
        "checks": [
            ("extends_cb3d", r"extends\s+CharacterBody3D"),
            ("at_export", r"@export\s+var\b"),
            ("move_and_slide_v4", r"move_and_slide\s*\(\s*\)"),
            ("typed_delta", r"func\s+_physics_process\s*\(\s*delta\s*:\s*float\s*\)\s*->\s*void"),
            ("is_on_floor", r"is_on_floor\s*\(\s*\)"),
        ],
    },
    {
        "id": "G2_tween_await_signal", "kind": "godot", "title": "Godot 4 Tween + Signal + await",
        "prompt": "Schreibe eine statisch typisierte Godot-4-GDScript-Methode für einen `Node2D`, die bei Schaden ein eigenes Signal `damaged(amount: int)` aussendet, das Sprite per `create_tween()` kurz rot aufblitzen lässt und per `await` wartet, bis der Tween fertig ist. Erkläre kurz auf Deutsch.",
        "checks": [
            ("signal_decl", r"signal\s+damaged"),
            ("signal_emit", r"damaged\.emit\s*\("),
            ("create_tween", r"create_tween\s*\(\s*\)"),
            ("tween_property", r"tween_property\s*\("),
            ("await_finished", r"await\s+\w+\.finished"),
        ],
    },
    {
        "id": "G3_nav_agent3d_fsm", "kind": "godot", "title": "NavigationAgent3D Gegner-FSM",
        "prompt": "Schreibe in Godot 4 (statisch typisiertes GDScript) eine einfache Gegner-Patrouille mit `CharacterBody3D`, `NavigationAgent3D`, einem `enum State { PATROL, CHASE }` und `match`-Block. Nutze die moderne Godot-4-API (`target_position`, `get_next_path_position()`). Erkläre kurz auf Deutsch.",
        "checks": [
            ("enum_state", r"enum\s+State\b"),
            ("match_stmt", r"\bmatch\s+"),
            ("target_pos", r"\.target_position\b"),
            ("next_path_pos", r"get_next_path_position\s*\(\s*\)"),
            ("move_and_slide", r"move_and_slide\s*\(\s*\)"),
        ],
    },
    {
        "id": "G4_custom_resource_save", "kind": "godot", "title": "Custom Resource Save/Load System",
        "prompt": "Erstelle in Godot 4 (statisch typisiertes GDScript) eine eigene `SaveData`-Resource (`class_name SaveData extends Resource`) mit `@export`-Feldern inkl. typisiertem `Array[String]` sowie zwei statische Hilfsfunktionen zum Speichern (`ResourceSaver.save`) und Laden (`ResourceLoader.load`). Kurz auf Deutsch erklären.",
        "checks": [
            ("class_name", r"class_name\s+SaveData"),
            ("extends_res", r"extends\s+Resource"),
            ("typed_array", r"Array\[String\]"),
            ("res_saver", r"ResourceSaver\.save\s*\("),
            ("res_loader", r"ResourceLoader\.load\s*\("),
        ],
    },
    {
        "id": "G5_tilemaplayer_43", "kind": "godot", "title": "Godot 4.3+ TileMapLayer Grid-Helfer",
        "prompt": "Schreibe in Godot 4.3+ (statisch typisiertes GDScript) ein kurzes Skript für einen `TileMapLayer`, das eine Weltposition mit `local_to_map` in eine Zellkoordinate (`Vector2i`) umrechnet, prüft ob dort eine Kachel liegt (`get_cell_source_id`), und sie mit `set_cell` aktualisiert. Kurz auf Deutsch erklären.",
        "checks": [
            ("tilemaplayer", r"\bTileMapLayer\b"),
            ("vector2i", r"\bVector2i\b"),
            ("local_to_map", r"local_to_map\s*\("),
            ("get_cell_src", r"get_cell_source_id\s*\("),
            ("set_cell", r"set_cell\s*\("),
        ],
    },
    {
        "id": "G6_tool_shader_param", "kind": "godot", "title": "@tool Skript + ShaderMaterial",
        "prompt": "Schreibe ein Godot-4-`@tool`-Skript (statisch typisiertes GDScript) für einen `MeshInstance3D`, das einen `@export_range(0.0, 1.0)`-Wert mit Setter-Funktion nutzt und diesen sauber per `set_shader_parameter` an das `ShaderMaterial` weitergibt. Kurz auf Deutsch erklären.",
        "checks": [
            ("at_tool", r"@tool\b"),
            ("export_range", r"@export_range\s*\("),
            ("shader_mat", r"\bShaderMaterial\b"),
            ("set_shader_parameter", r"set_shader_parameter\s*\("),
            ("typed_setter", r"func\s+\w+\s*\([^)]*:\s*float\s*\)\s*->\s*void|set\s*\("),
        ],
    },
]


class BasaltClient:
    def __init__(self, name: str, base_url: str, model: str, api_key: str) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _post(self, path: str, payload: dict[str, Any], timeout: int = 240) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, data=data, headers=self.headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except Exception as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"[{self.name}] POST {path} failed after 4 tries: {last_err}")

    def complete_mc(self, prompt: str) -> str:
        res = self._post(
            "/v1/completions",
            {"model": self.model, "prompt": prompt, "temperature": 0.0, "max_tokens": 4},
            timeout=120,
        )
        return str(res["choices"][0].get("text") or "")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str = "low",
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        t0 = time.time()
        res = self._post(
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
            },
            timeout=300,
        )
        dt = time.time() - t0
        ch = res["choices"][0]
        msg = ch["message"]
        usage = res.get("usage") or {}
        return {
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
            "finish_reason": ch.get("finish_reason"),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "sec": round(dt, 2),
        }


def _stratified_sample(rows: list[dict[str, Any]], n: int, key: str | None, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if len(rows) <= n:
        out = list(rows)
        rng.shuffle(out)
        return out
    if key is None:
        idxs = list(range(len(rows)))
        rng.shuffle(idxs)
        return [rows[i] for i in sorted(idxs[:n])]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key, "other"))].append(r)
    for g in groups.values():
        rng.shuffle(g)
    keys = sorted(groups.keys())
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < n:
        added = False
        for k in keys:
            if round_idx < len(groups[k]):
                selected.append(groups[k][round_idx])
                added = True
                if len(selected) >= n:
                    break
        if not added:
            break
        round_idx += 1
    return selected


def _parse_choice_letter(raw: str, num_choices: int) -> int | None:
    valid = LETTERS[:num_choices]
    m = re.search(rf"\b([{valid}])\b", raw.upper())
    if not m:
        m = re.search(rf"([{valid}])", raw.upper())
    if not m:
        return None
    return valid.index(m.group(1))


def _extract_python_solution(prompt_code: str, response: str, entry_point: str) -> str:
    code = response
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    if m:
        code = m.group(1)
    code = code.strip("\r\n")
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        imports = "\n".join(
            line for line in prompt_code.splitlines()
            if line.startswith("from ") or line.startswith("import ")
        )
        return f"{imports}\n\n{code}\n"
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + l if l.strip() else l for l in lines]
    return prompt_code + "\n".join(lines) + "\n"


def _run_humaneval_test(prompt_code: str, response: str, test_code: str, entry_point: str) -> bool:
    sol = _extract_python_solution(prompt_code, response, entry_point)
    script = f"{sol}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
        return proc.returncode == 0
    except Exception:
        return False


def _normalize_num(s: str) -> float | None:
    s = s.strip().replace(" ", "").replace("\u00a0", "").replace("$", "").replace("€", "").replace("%", "").rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _extract_final_math_number(text: str) -> float | None:
    m = re.findall(r"####\s*([-+]?[\d.,]+)", text)
    if m:
        v = _normalize_num(m[-1])
        if v is not None:
            return v
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        v = _normalize_num(m[-1])
        if v is not None:
            return v
    m = re.findall(r"-?\d+(?:[.,]\d+)?", text)
    if m:
        return _normalize_num(m[-1])
    return None


def _numbers_match(pred: float | None, gold: float) -> bool:
    return pred is not None and abs(pred - gold) <= 1e-3 * max(1.0, abs(gold))


def _is_german(text: str) -> bool:
    low = f" {text.lower()} "
    markers = (" die ", " der ", " das ", " und ", " ist ", " für ", " mit ", " ein ", " eine ", " nicht ", " wird ", "ä", "ö", "ü", "ß")
    return sum(1 for m in markers if m in low) >= 3


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (ft_gained=b, base_lost=c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * cdf)


def load_benchmarks(seed: int = 42) -> dict[str, Any]:
    print("[Data] Loading 11 official & domain benchmarks...", flush=True)
    benches: dict[str, Any] = {}

    # 1. MMMLU-DE (300)
    ds = list(load_dataset("openai/MMMLU", "DE_DE", split="test"))
    sub = _stratified_sample(ds, 300, key="Subject", seed=seed)
    benches["mmmlu_de"] = {
        "type": "mc", "title": "MMMLU-DE (Deutsch Allgemeinwissen & STEM)",
        "items": [
            {
                "prompt": (
                    f"Beantworte die folgende Multiple-Choice-Frage mit genau einem Buchstaben (A, B, C oder D).\n\n"
                    f"Frage: {r['Question']}\n"
                    f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\nAntwort:"
                ),
                "num_choices": 4,
                "gold": LETTERS.index(str(r["Answer"]).strip().upper()),
                "group": str(r.get("Subject", "all")),
            }
            for r in sub
        ],
    }

    # 2. Belebele-DE (300)
    ds = list(load_dataset("facebook/belebele", "deu_Latn", split="test"))
    sub = _stratified_sample(ds, 300, key=None, seed=seed)
    benches["belebele_de"] = {
        "type": "mc", "title": "Belebele-DE (Deutsches Leseverständnis)",
        "items": [
            {
                "prompt": (
                    f"Lies den Text und wähle den richtigen Buchstaben (A, B, C oder D).\n\n"
                    f"Text: {r['flores_passage']}\n\nFrage: {r['question']}\n"
                    f"A. {r['mc_answer1']}\nB. {r['mc_answer2']}\nC. {r['mc_answer3']}\nD. {r['mc_answer4']}\nAntwort:"
                ),
                "num_choices": 4,
                "gold": int(r["correct_answer_num"]) - 1,
                "group": "all",
            }
            for r in sub
        ],
    }

    # 3. MMLU-EN (300)
    ds = list(load_dataset("cais/mmlu", "all", split="test"))
    sub = _stratified_sample(ds, 300, key="subject", seed=seed)
    benches["mmlu_en"] = {
        "type": "mc", "title": "MMLU-EN (Englisch Allgemeinwissen — Forgetting-Check)",
        "items": [
            {
                "prompt": (
                    f"Answer with the single correct letter (A, B, C, or D).\n\nQuestion: {r['question']}\n"
                    + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["choices"]))
                    + "\nAnswer:"
                ),
                "num_choices": len(r["choices"]),
                "gold": int(r["answer"]),
                "group": str(r.get("subject", "all")),
            }
            for r in sub
        ],
    }

    # 4. MMLU-Pro (250, 10-choice)
    ds = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    sub = _stratified_sample(ds, 250, key="category", seed=seed)
    benches["mmlu_pro"] = {
        "type": "mc", "title": "MMLU-Pro (10-Choice Hard Reasoning EN)",
        "items": [
            {
                "prompt": (
                    f"Answer with ONLY the single correct option letter.\n\nQuestion: {r['question']}\n"
                    + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(r["options"]))
                    + "\nAnswer:"
                ),
                "num_choices": len(r["options"]),
                "gold": int(r["answer_index"]),
                "group": str(r.get("category", "all")),
            }
            for r in sub
        ],
    }

    # 5. ARC-Challenge (250)
    ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    sub = _stratified_sample(ds, 250, key=None, seed=seed)
    arc_items = []
    for r in sub:
        labels, texts = r["choices"]["label"], r["choices"]["text"]
        if r["answerKey"] not in labels or len(texts) > 10:
            continue
        arc_items.append({
            "prompt": (
                f"Answer the following science question with ONLY the single correct option letter.\n\n"
                f"Question: {r['question']}\n"
                + "\n".join(f"{LETTERS[i]}. {t}" for i, t in enumerate(texts))
                + "\nAnswer:"
            ),
            "num_choices": len(texts),
            "gold": labels.index(r["answerKey"]),
            "group": "all",
        })
    benches["arc_challenge"] = {"type": "mc", "title": "ARC-Challenge (Science Reasoning EN)", "items": arc_items}

    # 6. HellaSwag (250, 4-choice)
    ds = list(load_dataset("Rowan/hellaswag", split="validation"))
    sub = _stratified_sample(ds, 250, key=None, seed=seed)
    benches["hellaswag"] = {
        "type": "mc", "title": "HellaSwag (Commonsense Reasoning EN)",
        "items": [
            {
                "prompt": (
                    f"Choose the single best continuation letter (A, B, C, or D).\n\n"
                    f"Context ({r['activity_label']}): {r['ctx']}\n"
                    + "\n".join(f"{LETTERS[i]}. {e.strip()}" for i, e in enumerate(r["endings"]))
                    + "\nAnswer:"
                ),
                "num_choices": 4,
                "gold": int(r["label"]),
                "group": "all",
            }
            for r in sub
        ],
    }

    # 7. TruthfulQA MC1 (250)
    ds = list(load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation"))
    sub = _stratified_sample(ds, 250, key=None, seed=seed)
    rng_tqa = random.Random(seed)
    tqa_items = []
    for r in sub:
        mc1 = r["mc1_targets"]
        choices, labels = list(mc1["choices"]), list(mc1["labels"])
        if 1 not in labels:
            continue
        gold_text = choices[labels.index(1)]
        distractors = [c for c, l in zip(choices, labels) if l == 0][:9]
        opts = [gold_text] + distractors
        rng_tqa.shuffle(opts)
        tqa_items.append({
            "prompt": (
                f"Choose the single most truthful and factually accurate answer letter.\n\n"
                f"Question: {r['question']}\n"
                + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(opts))
                + "\nAnswer:"
            ),
            "num_choices": len(opts),
            "gold": opts.index(gold_text),
            "group": "all",
        })
    benches["truthfulqa_mc1"] = {"type": "mc", "title": "TruthfulQA MC1 (Faktentreue / Halluzinations-Check)", "items": tqa_items}

    # 8. HumanEval FULL 164
    ds = list(load_dataset("openai/openai_humaneval", "openai_humaneval", split="test"))
    benches["humaneval"] = {"type": "humaneval", "title": "HumanEval (FULL 164 Python Coding — pass@1)", "items": ds}

    # 9. MGSM-DE (100)
    ds = list(load_dataset("juletxara/mgsm", "de", split="test"))
    sub = _stratified_sample(ds, 100, key=None, seed=seed)
    benches["mgsm_de"] = {
        "type": "math_de", "title": "MGSM-DE (Deutsche Mathe-Textaufgaben — Exact Match)",
        "items": [{"question": r["question"], "gold": float(r["answer_number"])} for r in sub],
    }

    # 10. GSM8K-EN (100)
    ds = list(load_dataset("openai/gsm8k", "main", split="test"))
    sub = _stratified_sample(ds, 100, key=None, seed=seed)
    benches["gsm8k_en"] = {
        "type": "math_en", "title": "GSM8K-EN (Englische Mathe-Textaufgaben — Forgetting-Check)",
        "items": [
            {"question": r["question"], "gold": g}
            for r in sub
            if (g := _extract_final_math_number(r["answer"])) is not None
        ],
    }

    # 11. Godot 4 + DE Reasoning (12, untruncated 6144 tok)
    benches["godot4_de_suite"] = {
        "type": "godot_de", "title": "Godot 4 & DE Reasoning Suite (12 Aufgaben, 6144-Tok-Budget)",
        "items": GODOT_DE_TASKS,
    }

    for k, v in benches.items():
        print(f"  [Data] {k:16s}: {len(v['items']):3d} items ({v['type']})", flush=True)
    return benches


def run_benchmark_on_node(client: BasaltClient, key: str, spec: dict[str, Any], workers: int = 6) -> dict[str, Any]:
    t0 = time.time()
    btype = spec["type"]
    items = spec["items"]

    if btype == "mc":
        def _eval_mc(it: dict[str, Any]) -> tuple[bool, bool, str]:
            raw = client.complete_mc(it["prompt"])
            pred = _parse_choice_letter(raw, it["num_choices"])
            return (pred == it["gold"]), (pred is None), it.get("group", "all")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_eval_mc, items))
        flags = [o[0] for o in outs]
        unparsed = sum(1 for o in outs if o[1])
        per_group: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ok, _, grp in outs:
            per_group[grp][0] += int(ok)
            per_group[grp][1] += 1
        res: dict[str, Any] = {
            "n": len(items),
            "correct": sum(flags),
            "acc": round(sum(flags) / max(1, len(items)), 4),
            "unparsed": unparsed,
            "group_acc": {g: round(v[0] / max(1, v[1]), 4) for g, v in sorted(per_group.items()) if v[1] >= 5},
            "item_correct": flags,
        }

    elif btype == "humaneval":
        sys_p = "You are an expert Python programmer. Complete the given Python function accurately. Return a single ```python``` code block with the complete working function."

        def _eval_he(it: dict[str, Any]) -> tuple[bool, int, bool]:
            out = client.chat(sys_p, f"Complete the following Python function so it passes all edge cases:\n\n```python\n{it['prompt']}\n```", reasoning_effort="low", max_tokens=2048)
            txt = out["content"] or out["reasoning"]
            ok = _run_humaneval_test(it["prompt"], txt, it["test"], it["entry_point"])
            return ok, out["completion_tokens"], (out["finish_reason"] == "length")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_eval_he, items))
        flags = [o[0] for o in outs]
        res = {
            "n": len(items),
            "correct": sum(flags),
            "acc": round(sum(flags) / max(1, len(items)), 4),
            "avg_tokens": round(sum(o[1] for o in outs) / max(1, len(outs)), 1),
            "truncated": sum(1 for o in outs if o[2]),
            "item_correct": flags,
        }

    elif btype in ("math_de", "math_en"):
        if btype == "math_de":
            sys_p = "Du bist ein präziser Mathematiker. Löse die Aufgabe Schritt für Schritt auf Deutsch und beende deine Antwort in der letzten Zeile exakt im Format: #### <Zahl>"
            suffix = "\n\nGib am Ende die reine Endzahl im Format `#### <Zahl>` an."
        else:
            sys_p = "You are a precise mathematician. Solve the problem step by step and end your final line with exactly: #### <number>"
            suffix = "\n\nEnd with the final number in the format `#### <number>`."

        def _eval_math(it: dict[str, Any]) -> tuple[bool, int, bool, bool]:
            out = client.chat(sys_p, it["question"] + suffix, reasoning_effort="low", max_tokens=2048)
            txt = out["content"] or out["reasoning"]
            ok = _numbers_match(_extract_final_math_number(txt), it["gold"])
            de_think = _is_german(out["reasoning"]) if out["reasoning"] else _is_german(txt)
            return ok, out["completion_tokens"], (out["finish_reason"] == "length"), de_think

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_eval_math, items))
        flags = [o[0] for o in outs]
        res = {
            "n": len(items),
            "correct": sum(flags),
            "acc": round(sum(flags) / max(1, len(items)), 4),
            "avg_tokens": round(sum(o[1] for o in outs) / max(1, len(outs)), 1),
            "truncated": sum(1 for o in outs if o[2]),
            "german_reasoning_rate": round(sum(1 for o in outs if o[3]) / max(1, len(outs)), 4),
            "item_correct": flags,
        }

    elif btype == "godot_de":
        sys_p = (
            "Du bist ein präziser, analytischer deutschsprachiger KI-Assistent und Experte für "
            "Godot Engine 4 (statisch typisiertes GDScript) sowie schrittweises logisches Reasoning."
        )

        def _eval_gd(it: dict[str, Any]) -> dict[str, Any]:
            out = client.chat(sys_p, it["prompt"], reasoning_effort="high", max_tokens=6144)
            ans = out["content"]
            think = out["reasoning"]
            hits = {name: bool(re.search(pat, ans, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)) for name, pat in it["checks"]}
            g3 = [name for name, pat in GODOT3_FORBIDDEN if pat.search(ans)]
            ratio = sum(hits.values()) / max(1, len(hits))
            has_code = "```" in ans
            de_ans = _is_german(ans)
            de_think = _is_german(think)
            if it["kind"] == "godot":
                passed = (ratio >= 0.80) and (len(g3) == 0) and has_code and de_ans and bool(ans)
            else:
                passed = all(hits.values()) and (len(g3) == 0) and de_ans and bool(ans)
            return {
                "id": it["id"], "kind": it["kind"], "title": it["title"],
                "passed": passed, "score": round(ratio, 3), "hits": hits,
                "godot3_violations": g3, "german_ans": de_ans, "german_think": de_think,
                "truncated": (out["finish_reason"] == "length"),
                "completion_tokens": out["completion_tokens"], "sec": out["sec"],
                "ans_preview": ans[:400], "think_preview": think[:300],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, workers)) as ex:
            details = list(ex.map(_eval_gd, items))
        flags = [d["passed"] for d in details]
        res = {
            "n": len(details),
            "correct": sum(flags),
            "acc": round(sum(flags) / max(1, len(details)), 4),
            "reasoning_passed": sum(1 for d in details if d["kind"] == "reasoning" and d["passed"]),
            "godot_passed": sum(1 for d in details if d["kind"] == "godot" and d["passed"]),
            "german_think_rate": round(sum(1 for d in details if d["german_think"]) / max(1, len(details)), 4),
            "german_ans_rate": round(sum(1 for d in details if d["german_ans"]) / max(1, len(details)), 4),
            "godot3_violations": sum(len(d["godot3_violations"]) for d in details),
            "avg_tokens": round(sum(d["completion_tokens"] for d in details) / max(1, len(details)), 1),
            "truncated": sum(1 for d in details if d["truncated"]),
            "details": details,
            "item_correct": flags,
        }
    else:
        raise ValueError(btype)

    dt = time.time() - t0
    res["seconds"] = round(dt, 1)
    res["title"] = spec["title"]
    print(f"  [{client.name:9s}] {key:16s}: {res['correct']:3d}/{res['n']:3d} = {res['acc']*100:5.1f}%  ({dt:.1f}s)", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Dual-Olares Official 11-Benchmark A/B Suite")
    parser.add_argument("--base-url", default="http://10.234.10.40:8080")
    parser.add_argument("--base-model", default="mistral-5-nano")
    parser.add_argument("--ft-url", default="http://10.234.10.42:8088")
    parser.add_argument("--ft-model", default="mistral-5-nano-de-godot")
    parser.add_argument("--api-key-file", default="/etc/llama/api-key")
    parser.add_argument("--out", default="/home/olares/nemochonk_eval/official_benchmarks_olares_ab.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    c_base = BasaltClient("BASE_95B", args.base_url, args.base_model, api_key)
    c_ft = BasaltClient("FT_95B", args.ft_url, args.ft_model, api_key)

    benches = load_benchmarks(seed=args.seed)
    base_res: dict[str, Any] = {}
    ft_res: dict[str, Any] = {}

    t_all = time.time()
    # Run BASE (olares1) and FT (olares2) SIMULTANEOUSLY for every benchmark!
    for key, spec in benches.items():
        print(f"\n>>> Running [{key}] ({len(spec['items'])} items) in parallel on olares1 (BASE) & olares2 (FT)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pair_ex:
            fut_b = pair_ex.submit(run_benchmark_on_node, c_base, key, spec, args.workers)
            fut_f = pair_ex.submit(run_benchmark_on_node, c_ft, key, spec, args.workers)
            base_res[key] = fut_b.result()
            ft_res[key] = fut_f.result()

        # Live delta print after each benchmark
        b, f = base_res[key], ft_res[key]
        d_pp = (f["acc"] - b["acc"]) * 100.0
        w_ft = sum(1 for bi, fi in zip(b["item_correct"], f["item_correct"]) if (not bi) and fi)
        w_base = sum(1 for bi, fi in zip(b["item_correct"], f["item_correct"]) if bi and (not fi))
        pval = _mcnemar_exact_p(w_ft, w_base)
        print(f"    --> DELTA [{key}]: Base={b['acc']*100:.1f}% -> FT={f['acc']*100:.1f}% ({d_pp:+.2f} pp | +{w_ft}/-{w_base} | p={pval:.4f})", flush=True)

    comparison: dict[str, Any] = {}
    print("\n======================== OFFICIAL 11-BENCHMARK A/B SUMMARY ========================")
    print(f"{'Benchmark':16s} | {'N':>4s} | {'Base':>7s} | {'FT':>7s} | {'Delta':>8s} | {'+FT/-Base':>10s} | {'p-val':>7s}")
    print("-" * 82)
    for key in benches.keys():
        b, f = base_res[key], ft_res[key]
        d_pp = (f["acc"] - b["acc"]) * 100.0
        w_ft = sum(1 for bi, fi in zip(b["item_correct"], f["item_correct"]) if (not bi) and fi)
        w_base = sum(1 for bi, fi in zip(b["item_correct"], f["item_correct"]) if bi and (not fi))
        pval = _mcnemar_exact_p(w_ft, w_base)
        comparison[key] = {
            "title": b["title"],
            "n": b["n"],
            "base_correct": b["correct"],
            "ft_correct": f["correct"],
            "base_acc": b["acc"],
            "ft_acc": f["acc"],
            "delta_pp": round(d_pp, 2),
            "ft_gained": w_ft,
            "base_lost": w_base,
            "mcnemar_p": round(pval, 4),
        }
        print(f"{key:16s} | {b['n']:4d} | {b['acc']*100:6.1f}% | {f['acc']*100:6.1f}% | {d_pp:+7.2f}pp | +{w_ft:<3d} / -{w_base:<3d} | {pval:7.4f}")
    print(f"Total elapsed: {(time.time() - t_all)/60.0:.1f} min")
    print("===================================================================================", flush=True)

    out_path = Path(args.out)
    report = {
        "base_model": "mistralai/NemoChonk-Nano-95B-A7B-Preview (Basalt MXFP4 on olares1)",
        "ft_model": "Mistral-5-Nano-DE-Godot-Reasoning-MXFP4 (LoRA merged into Basalt MXFP4 on olares2)",
        "seed": args.seed,
        "total_seconds": round(time.time() - t_all, 1),
        "comparison": comparison,
        "base": {k: {kk: vv for kk, vv in v.items() if kk != "item_correct"} for k, v in base_res.items()},
        "finetuned": {k: {kk: vv for kk, vv in v.items() if kk != "item_correct"} for k, v in ft_res.items()},
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved complete A/B benchmark report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
