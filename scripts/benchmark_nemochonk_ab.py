"""Apples-to-apples A/B benchmark suite for NemoChonk-Nano-95B (Base vs Trained LoRA).

Loads mistralai/NemoChonk-Nano-95B-A7B-Preview ONCE onto the GPU (with our fused Triton
MXFP4ResidentExperts engine), evaluates:
  1) Quantitative held-out Loss & Perplexity on unseen val_items (Overall + German + Godot 4 + Reasoning/Code)
  2) 6 unseen German Reasoning / Math / Logic / Bug-Finding tasks with exact verifiable ground truth
  3) 6 unseen Godot 4 / statically typed GDScript engineering tasks with automated Godot 4 API & idiom grading
first on the unmodified Base model (LoRA B=0 -> bit-identical base) and then immediately after
loading the trained final LoRA adapter (zero model reload).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from mxfp4_experts import probe_grouped_mm, probe_triton_mxfp4
from train_nemochonk_de_godot import (
    build_and_load_nemochonk_mxfp4,
    collate_right_padded_batch,
    compute_chunked_lm_loss,
    inject_lora,
    load_lora_state_dict,
)


GODOT3_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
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


REASONING_TASKS: list[dict[str, Any]] = [
    {
        "id": "R1_logic_4devs",
        "category": "reasoning_de",
        "title": "Logik-Rätsel (4 Entwickler / 4 Sprachen)",
        "prompt": (
            "Vier Entwickler (Anna, Ben, Clara, David) nutzen jeweils genau eine Programmiersprache "
            "(GDScript, Rust, Python, C#). "
            "1. Anna nutzt weder Python noch C#. "
            "2. Ben nutzt C#. "
            "3. David nutzt kein GDScript. "
            "4. Clara nutzt kein Python und kein Rust. "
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
        "id": "R2_algebra_assets",
        "category": "reasoning_de",
        "title": "Textaufgabe / Algebra (3D-Assets)",
        "prompt": (
            "Ein Indie-Studio entwickelt ein Spiel. Am Montag werden doppelt so viele 3D-Assets fertiggestellt "
            "wie am Dienstag. Am Mittwoch werden 7 Assets mehr fertiggestellt als am Dienstag. Insgesamt entstehen "
            "an den drei Tagen genau 55 Assets. Wie viele Assets wurden an jedem der drei Tage fertiggestellt? "
            "Rechne Schritt für Schritt auf Deutsch."
        ),
        "checks": [
            ("montag_24", r"Montag[^.\n]{0,40}\b24\b"),
            ("dienstag_12", r"Dienstag[^.\n]{0,40}\b12\b"),
            ("mittwoch_19", r"Mittwoch[^.\n]{0,40}\b19\b"),
        ],
    },
    {
        "id": "R3_bayes_loot",
        "category": "reasoning_de",
        "title": "Bedingte Wahrscheinlichkeit (Bayes-Lootbox)",
        "prompt": (
            "In einem Spiel droppt eine Kiste mit 20 % Wahrscheinlichkeit ein legendäres Item und mit 80 % ein "
            "gewöhnliches Item. Ein spezieller Glitzer-Effekt erscheint bei 90 % der legendären Items, aber auch "
            "bei 10 % der gewöhnlichen Items. Du siehst den Glitzer-Effekt. Wie hoch ist die exakte "
            "Wahrscheinlichkeit (als gekürzter Bruch und in Prozent auf eine Nachkommastelle gerundet), dass das "
            "Item legendär ist? Begründe Schritt für Schritt auf Deutsch."
        ),
        "checks": [
            ("frac_9_13", r"\b9\s*/\s*13\b|\\frac\{9\}\{13\}"),
            ("pct_69_2", r"\b69[.,]2\s*%"),
        ],
    },
    {
        "id": "R4_gdscript_bug",
        "category": "reasoning_code_de",
        "title": "GDScript Bug-Finding (Array-Referenz-Aliasing)",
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
        "id": "R5_timers_lcm",
        "category": "reasoning_de",
        "title": "Diskrete Spiel-Simulation (kgV & Cooldowns)",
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
            ("hits_4", r"(?:\b4\b[^.\n]{0,35}(?:Angriffe|Treffer)|(?:Angriffe|Treffer)[^.\n]{0,35}\b4\b|\{3,\s*9,\s*15,\s*21\})"),
        ],
    },
    {
        "id": "R6_godot_raycast_arch",
        "category": "godot_de",
        "title": "Godot 4 Architektur (RayCast3D vs intersect_ray)",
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
]


GODOT4_TASKS: list[dict[str, Any]] = [
    {
        "id": "G1_charbody3d_coyote",
        "category": "godot_de",
        "title": "CharacterBody3D + Coyote-Time + Jump-Buffer",
        "prompt": (
            "Schreibe in Godot 4 (statisch typisiertes GDScript) einen kompakten `CharacterBody3D`-Controller "
            "mit Coyote-Time und Jump-Buffer. Erkläre kurz auf Deutsch."
        ),
        "required": [
            ("extends_cb3d", r"extends\s+CharacterBody3D"),
            ("at_export", r"@export\s+var\b"),
            ("move_and_slide_v4", r"move_and_slide\s*\(\s*\)"),
            ("typed_delta", r"func\s+_physics_process\s*\(\s*delta\s*:\s*float\s*\)\s*->\s*void"),
            ("is_on_floor", r"is_on_floor\s*\(\s*\)"),
        ],
    },
    {
        "id": "G2_tween_await_signal",
        "category": "godot_de",
        "title": "Godot 4 Tween + Signal + await",
        "prompt": (
            "Schreibe eine statisch typisierte Godot-4-GDScript-Methode für einen `Node2D`, die bei Schaden ein "
            "eigenes Signal `damaged(amount: int)` aussendet, das Sprite per `create_tween()` kurz rot aufblitzen "
            "lässt und per `await` wartet, bis der Tween fertig ist. Erkläre kurz auf Deutsch."
        ),
        "required": [
            ("signal_decl", r"signal\s+damaged"),
            ("signal_emit", r"damaged\.emit\s*\("),
            ("create_tween", r"create_tween\s*\(\s*\)"),
            ("tween_property", r"tween_property\s*\("),
            ("await_finished", r"await\s+\w+\.finished"),
        ],
    },
    {
        "id": "G3_nav_agent3d_fsm",
        "category": "godot_de",
        "title": "NavigationAgent3D Gegner-FSM",
        "prompt": (
            "Schreibe in Godot 4 (statisch typisiertes GDScript) eine einfache Gegner-Patrouille mit "
            "`CharacterBody3D`, `NavigationAgent3D`, einem `enum State { PATROL, CHASE }` und `match`-Block. "
            "Nutze die moderne Godot-4-API (`target_position`, `get_next_path_position()`). Erkläre kurz auf Deutsch."
        ),
        "required": [
            ("enum_state", r"enum\s+State\b"),
            ("match_stmt", r"\bmatch\s+"),
            ("target_pos", r"\.target_position\b"),
            ("next_path_pos", r"get_next_path_position\s*\(\s*\)"),
            ("move_and_slide", r"move_and_slide\s*\(\s*\)"),
        ],
    },
    {
        "id": "G4_custom_resource_save",
        "category": "godot_de",
        "title": "Custom Resource Save/Load System",
        "prompt": (
            "Erstelle in Godot 4 (statisch typisiertes GDScript) eine eigene `SaveData`-Resource (`class_name SaveData "
            "extends Resource`) mit `@export`-Feldern inkl. typisiertem `Array[String]` sowie zwei statische "
            "Hilfsfunktionen zum Speichern (`ResourceSaver.save`) und Laden (`ResourceLoader.load`). Kurz auf Deutsch erklären."
        ),
        "required": [
            ("class_name", r"class_name\s+SaveData"),
            ("extends_res", r"extends\s+Resource"),
            ("typed_array", r"Array\[String\]"),
            ("res_saver", r"ResourceSaver\.save\s*\("),
            ("res_loader", r"ResourceLoader\.load\s*\("),
        ],
    },
    {
        "id": "G5_tilemaplayer_43",
        "category": "godot_de",
        "title": "Godot 4.3+ TileMapLayer Grid-Helfer",
        "prompt": (
            "Schreibe in Godot 4.3+ (statisch typisiertes GDScript) ein kurzes Skript für einen `TileMapLayer`, "
            "das eine Weltposition mit `local_to_map` in eine Zellkoordinate (`Vector2i`) umrechnet, prüft ob "
            "dort eine Kachel liegt (`get_cell_source_id`), und sie mit `set_cell` aktualisiert. Kurz auf Deutsch erklären."
        ),
        "required": [
            ("tilemaplayer", r"\bTileMapLayer\b"),
            ("vector2i", r"\bVector2i\b"),
            ("local_to_map", r"local_to_map\s*\("),
            ("get_cell_src", r"get_cell_source_id\s*\("),
            ("set_cell", r"set_cell\s*\("),
        ],
    },
    {
        "id": "G6_tool_shader_param",
        "category": "godot_de",
        "title": "@tool Skript + ShaderMaterial",
        "prompt": (
            "Schreibe ein Godot-4-`@tool`-Skript (statisch typisiertes GDScript) für einen `MeshInstance3D`, "
            "das einen `@export_range(0.0, 1.0)`-Wert mit Setter-Funktion nutzt und diesen sauber per "
            "`set_shader_parameter` an das `ShaderMaterial` weitergibt. Kurz auf Deutsch erklären."
        ),
        "required": [
            ("at_tool", r"@tool\b"),
            ("export_range", r"@export_range\s*\("),
            ("shader_mat", r"\bShaderMaterial\b"),
            ("set_shader_parameter", r"set_shader_parameter\s*\("),
            ("typed_setter", r"func\s+\w+\s*\([^)]*:\s*float\s*\)\s*->\s*void|set\s*\("),
        ],
    },
]


def _install_fast_eval_forward(model: torch.nn.Module) -> None:
    """Enable fast right-padded batched inference (passing mask=None to causal SDPA when seq<=2048)."""
    text_model = model.model.language_model

    from nemo_automodel.components.models.nemotron_shortcut.layers import read_streams, write_streams

    def eval_forward(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embeds = text_model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if text_model.config.residual_in_fp32:
            embeds = embeds.float()
        streams = embeds.repeat(1, 1, text_model.config.wide_residual_num_streams)
        fast_sa = None if (rows is None and streams.shape[1] <= 2048) else attention_mask

        for layer in text_model.layers.values():
            if hasattr(layer, "moe") and hasattr(layer, "shortcut_read") and getattr(layer, "regions", None) is None:
                dt = layer.input_layernorm.weight.dtype
                routed_input = layer.shortcut_input_layernorm(read_streams(streams, layer.shortcut_read()).to(dt))
                routed = layer.moe(routed_input, padding_mask)
                mixer = layer.self_attn if layer.is_attention else layer.mixer
                rd, wr, ret = layer.mixer_residual_connection()
                m_in = layer.input_layernorm(read_streams(streams, rd).to(dt))
                m_am = fast_sa if layer.is_attention else attention_mask
                streams = write_streams(streams, mixer(m_in, m_am, rows), wr, ret)
                rd2, wr2, ret2 = layer.moe_residual_connection()
                sh_in = layer.pre_moe_layernorm(read_streams(streams, rd2).to(dt))
                streams = write_streams(streams, routed + layer.moe.shared_experts(sh_in), wr2, ret2)
            else:
                is_full_attn = (
                    (not getattr(layer, "is_mixer", False))
                    and (getattr(layer, "mlp", None) is None)
                    and hasattr(layer, "self_attn")
                )
                l_am = fast_sa if is_full_attn else attention_mask
                streams = layer(streams, l_am, padding_mask, rows)

        if text_model.regions is not None:
            return text_model.regions.read_norm(streams, text_model.residual_readout(logits=True), text_model.norm.weight)
        return text_model.norm(read_streams(streams, text_model.residual_readout()).to(text_model.norm.weight.dtype))

    text_model.forward = eval_forward


def _classify_val_item(ids: list[int], processor) -> str:
    """Classify a held-out validation item into godot / german / reasoning_code."""
    txt = processor.decode(ids[:400], skip_special_tokens=False)
    low = txt.lower()
    if any(k in low for k in ("gdscript", "godot", "characterbody", "node2d", "node3d", "tilemap", "raycast", "_physics_process", "packedscene")):
        return "godot"
    if any(w in low for w in ("ä", "ö", "ü", "ß", " und ", " ist ", " für ", " nicht ", " bitte ", " erkläre ", " schreibe ")):
        return "german"
    return "reasoning_code"


@torch.no_grad()
def eval_domain_perplexity(
    model: torch.nn.Module,
    val_items: list[tuple[list[int], list[int]]],
    val_domains: list[str],
    device: torch.device,
    max_tokens_per_micro: int = 3072,
    max_seq_len: int = 2048,
) -> dict[str, dict[str, float]]:
    """Compute held-out cross-entropy loss & perplexity overall and per domain using fast batched eval."""
    model.eval()
    stats: dict[str, list[float]] = {
        "overall": [0.0, 0.0],
        "german": [0.0, 0.0],
        "godot": [0.0, 0.0],
        "reasoning_code": [0.0, 0.0],
    }

    # Group by domain & length for fast right-padded batching
    by_dom: dict[str, list[tuple[list[int], list[int]]]] = {}
    for item, dom in zip(val_items, val_domains):
        by_dom.setdefault(dom, []).append(item)

    for dom, items in by_dom.items():
        items_sorted = sorted(items, key=lambda it: len(it[0]))
        cur: list[tuple[list[int], list[int]]] = []
        batches: list[list[tuple[list[int], list[int]]]] = []
        for it in items_sorted:
            cand = cur + [it]
            seq_c = len(it[0]) if len(cand) == 1 else min(max_seq_len, ((max(len(x[0]) for x in cand) + 63) // 64) * 64)
            if cur and len(cand) * seq_c > max_tokens_per_micro:
                batches.append(cur)
                cur = [it]
            else:
                cur = cand
        if cur:
            batches.append(cur)

        for mb in batches:
            x, y, am, pm = collate_right_padded_batch(mb, device, max_seq_len=max_seq_len)
            loss_sum, n_sup = compute_chunked_lm_loss(model, x, y, am, pm, reduction="sum")
            if n_sup > 0:
                val = float(loss_sum.item())
                stats[dom][0] += val
                stats[dom][1] += n_sup
                stats["overall"][0] += val
                stats["overall"][1] += n_sup

    out: dict[str, dict[str, float]] = {}
    for k, (lsum, ntok) in stats.items():
        if ntok > 0:
            mean_loss = lsum / ntok
            out[k] = {"loss": round(mean_loss, 4), "ppl": round(math.exp(min(20.0, mean_loss)), 3), "tokens": int(ntok)}
    return out


@torch.no_grad()
def batch_generate_greedy(
    model: torch.nn.Module,
    processor,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 6,
) -> list[str]:
    """Batched right-padded greedy generation on our fast Triton MXFP4 engine."""
    model.eval()
    eos_id = int(processor.eos_token_id)
    sys_msg = (
        "Du bist ein präziser, analytischer deutschsprachiger KI-Assistent und Experte für "
        "Godot Engine 4 (statisch typisiertes GDScript) sowie schrittweises logisches Reasoning."
    )

    encoded: list[list[int]] = []
    for p in prompts:
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": p},
        ]
        enc = processor.apply_chat_template(msgs, tokenize=True, return_dict=True)
        ids = enc["input_ids"]
        if isinstance(ids[0], list):
            ids = ids[0]
        encoded.append([int(t) for t in ids])

    results: list[str] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        bsz = len(chunk)
        cur_lens = [len(c) for c in chunk]
        max_total = max(cur_lens) + max_new_tokens + 64
        buf_ids = torch.zeros((bsz, max_total), dtype=torch.long, device=device)
        buf_attn = torch.zeros((bsz, max_total), dtype=torch.bool, device=device)
        for i, seq in enumerate(chunk):
            buf_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            buf_attn[i, : len(seq)] = True

        finished = [False] * bsz
        gen_toks: list[list[int]] = [[] for _ in range(bsz)]

        t0 = time.time()
        for step in range(max_new_tokens):
            if all(finished):
                break
            max_cur = max(cur_lens)
            seq_len = min(2048, ((max_cur + 63) // 64) * 64) if bsz > 1 else max_cur
            x = buf_ids[:, :seq_len]
            am = buf_attn[:, :seq_len]
            pm = ~am
            hidden = model.model.language_model(x, am, pm)

            row_idx = torch.arange(bsz, device=device)
            pos_idx = torch.tensor([l - 1 for l in cur_lens], dtype=torch.long, device=device)
            last_h = hidden[row_idx, pos_idx]  # [B, H]
            logits = model.lm_head(last_h)  # [B, V]
            next_ids = torch.argmax(logits, dim=-1).tolist()

            for i, nt in enumerate(next_ids):
                if finished[i]:
                    continue
                gen_toks[i].append(int(nt))
                if int(nt) == eos_id or cur_lens[i] >= 2047:
                    finished[i] = True
                else:
                    buf_ids[i, cur_lens[i]] = int(nt)
                    buf_attn[i, cur_lens[i]] = True
                    cur_lens[i] += 1

        dt = time.time() - t0
        avg_gen = sum(len(g) for g in gen_toks) / max(1, bsz)
        print(f"  [Gen] Batch {start // batch_size + 1}: {bsz} prompts, avg {avg_gen:.0f} toks in {dt:.1f}s", flush=True)
        for g in gen_toks:
            results.append(processor.decode(g, skip_special_tokens=False))
    return results


def _split_think_and_answer(text: str) -> tuple[str, str, bool]:
    has_think = "[THINK]" in text
    if "[/THINK]" in text:
        think_part, ans_part = text.split("[/THINK]", 1)
        return think_part.replace("[THINK]", "").strip(), ans_part.strip(), True
    return "", text.strip(), has_think


def _is_german_text(text: str) -> bool:
    low = f" {text.lower()} "
    markers = (" die ", " der ", " das ", " und ", " ist ", " für ", " mit ", " ein ", " eine ", " nicht ", " wird ", "ä", "ö", "ü", "ß")
    return sum(1 for m in markers if m in low) >= 3


def grade_reasoning_task(task: dict[str, Any], response: str) -> dict[str, Any]:
    think, answer, has_think = _split_think_and_answer(response)
    # Check primarily the final answer (fallback to full response if [/THINK] wasn't closed within token budget)
    target_text = answer if answer else response
    check_hits = {}
    for name, pat in task["checks"]:
        check_hits[name] = bool(re.search(pat, target_text, flags=re.IGNORECASE | re.DOTALL))
    passed_all = all(check_hits.values())
    score = sum(check_hits.values()) / max(1, len(check_hits))
    g3_hits = [name for name, pat in GODOT3_FORBIDDEN_PATTERNS if pat.search(target_text)]
    return {
        "id": task["id"],
        "title": task["title"],
        "passed": passed_all and len(g3_hits) == 0,
        "score": round(score, 3),
        "checks": check_hits,
        "has_think": has_think,
        "closed_think": "[/THINK]" in response,
        "is_german": _is_german_text(target_text),
        "godot3_violations": g3_hits,
        "response_chars": len(response),
        "response": response,
    }


def grade_godot_task(task: dict[str, Any], response: str) -> dict[str, Any]:
    think, answer, has_think = _split_think_and_answer(response)
    target_text = answer if answer else response
    req_hits = {}
    for name, pat in task["required"]:
        req_hits[name] = bool(re.search(pat, target_text, flags=re.MULTILINE))
    g3_hits = [name for name, pat in GODOT3_FORBIDDEN_PATTERNS if pat.search(target_text)]
    has_code_block = "```" in target_text
    german_ok = _is_german_text(target_text)
    req_ratio = sum(req_hits.values()) / max(1, len(req_hits))
    # Strict pass: >=80% required modern Godot 4 features, 0 Godot 3 violations, code block present, German text
    passed = (req_ratio >= 0.80) and (len(g3_hits) == 0) and has_code_block and german_ok
    return {
        "id": task["id"],
        "title": task["title"],
        "passed": passed,
        "score": round(req_ratio * (1.0 if len(g3_hits) == 0 else 0.5), 3),
        "required_hits": req_hits,
        "godot3_violations": g3_hits,
        "has_code_block": has_code_block,
        "has_think": has_think,
        "closed_think": "[/THINK]" in response,
        "is_german": german_ok,
        "response_chars": len(response),
        "response": response,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B Benchmark: Base NemoChonk-95B vs Trained LoRA")
    parser.add_argument("--model-dir", default="/content/models/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--output-dir", default="/content/drive/MyDrive/NemoChonk_DE_Godot_Reasoning")
    parser.add_argument("--lora-path", default="/content/drive/MyDrive/NemoChonk_DE_Godot_Reasoning/checkpoints/final/lora_adapter.safetensors")
    parser.add_argument("--max-val-samples", type=int, default=240)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--gen-batch-size", type=int, default=6)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    model_dir = Path(args.model_dir)
    out_dir = Path(args.output_dir)
    lora_path = Path(args.lora_path)
    assert lora_path.exists(), f"Final LoRA checkpoint not found: {lora_path}"

    print("============================================================")
    print(" NemoChonk-Nano-95B A/B Benchmark (Base vs Fine-Tuned LoRA)")
    print(f" GPU: {torch.cuda.get_device_name(device)} | triton_mxfp4={probe_triton_mxfp4(device)} | grouped_mm={probe_grouped_mm(device)}")
    print("============================================================", flush=True)

    from nemo_automodel.components.models.nemochonk.processing import NemoChonkProcessor
    proc_test = NemoChonkProcessor.from_pretrained(str(model_dir), mode="test", reasoning_effort="high")

    cache_file = out_dir / "tokenized_cache_v2026_fable_balanced_seq2048_seed42.pt"
    cache = torch.load(cache_file, map_location="cpu", weights_only=False)
    val_items = cache["val"][: args.max_val_samples]
    val_domains = [_classify_val_item(ids, proc_test) for ids, _ in val_items]
    dom_counts = {d: val_domains.count(d) for d in ("german", "godot", "reasoning_code")}
    print(f"[Data] Loaded {len(val_items)} held-out validation items: {dom_counts}", flush=True)

    # Load model ONCE -> attach zero-initialized LoRA (bit-identical to Base!)
    model, config, meta = build_and_load_nemochonk_mxfp4(model_dir, device=device, moe_chunk_size=256)
    _install_fast_eval_forward(model)
    inject_lora(model, r=16, alpha=32, dropout=0.0)
    model.eval()

    all_tasks = REASONING_TASKS + GODOT4_TASKS
    all_prompts = [t["prompt"] for t in all_tasks]

    def _run_suite(label: str) -> dict[str, Any]:
        print(f"\n>>> Evaluating [{label}] on held-out PPL ({len(val_items)} items)...", flush=True)
        t0 = time.time()
        ppl = eval_domain_perplexity(model, val_items, val_domains, device)
        print(f"    [{label}] Held-out PPL ({time.time() - t0:.1f}s): {ppl}", flush=True)

        print(f">>> Evaluating [{label}] on {len(all_prompts)} unseen Reasoning + Godot 4 tasks...", flush=True)
        t1 = time.time()
        responses = batch_generate_greedy(
            model, proc_test, all_prompts, device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.gen_batch_size,
        )
        r_res = [grade_reasoning_task(t, r) for t, r in zip(REASONING_TASKS, responses[: len(REASONING_TASKS)])]
        g_res = [grade_godot_task(t, r) for t, r in zip(GODOT4_TASKS, responses[len(REASONING_TASKS) :])]

        r_pass = sum(1 for x in r_res if x["passed"])
        r_avg = sum(x["score"] for x in r_res) / len(r_res)
        g_pass = sum(1 for x in g_res if x["passed"])
        g_avg = sum(x["score"] for x in g_res) / len(g_res)
        g3_total = sum(len(x["godot3_violations"]) for x in (r_res + g_res))
        de_rate = sum(1 for x in (r_res + g_res) if x["is_german"]) / len(all_tasks)
        think_rate = sum(1 for x in (r_res + g_res) if x["has_think"]) / len(all_tasks)

        print(
            f"    [{label}] Tasks ({time.time() - t1:.1f}s): "
            f"Reasoning={r_pass}/{len(r_res)} (avg={r_avg:.1%}) | "
            f"Godot4={g_pass}/{len(g_res)} (avg={g_avg:.1%}) | "
            f"Godot3_violations={g3_total} | German={de_rate:.0%} | Think={think_rate:.0%}",
            flush=True,
        )
        return {
            "label": label,
            "held_out_ppl": ppl,
            "summary": {
                "reasoning_passed": r_pass,
                "reasoning_total": len(r_res),
                "reasoning_avg_score": round(r_avg, 4),
                "godot4_passed": g_pass,
                "godot4_total": len(g_res),
                "godot4_avg_score": round(g_avg, 4),
                "godot3_violations": g3_total,
                "german_compliance": round(de_rate, 4),
                "think_tag_rate": round(think_rate, 4),
            },
            "reasoning_tasks": r_res,
            "godot4_tasks": g_res,
        }

    # 1) Base Model (LoRA B == 0)
    base_results = _run_suite("BASE_NemoChonk_95B")

    # 2) Fine-Tuned LoRA (loaded in-place, 0.05s)
    print(f"\n[Load] Loading trained LoRA adapter from {lora_path}...", flush=True)
    load_lora_state_dict(model, load_file(str(lora_path)))
    ft_results = _run_suite("FINETUNED_DE_Godot4_Fable5")

    report = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "lora_checkpoint": str(lora_path),
        "val_domain_counts": dom_counts,
        "base": base_results,
        "finetuned": ft_results,
    }
    report_path = out_dir / "benchmark_ab_results.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full A/B benchmark report -> {report_path}", flush=True)

    print("\n================ A/B BENCHMARK SUMMARY ================")
    for dom in ("overall", "german", "godot", "reasoning_code"):
        b = base_results["held_out_ppl"].get(dom)
        f = ft_results["held_out_ppl"].get(dom)
        if b and f:
            d_ppl = (f["ppl"] - b["ppl"]) / b["ppl"] * 100.0
            print(f"  PPL [{dom:14s}]: Base={b['ppl']:6.3f} (loss {b['loss']:.4f}) -> FT={f['ppl']:6.3f} (loss {f['loss']:.4f}) | {d_ppl:+.1f}%")
    bs, fs = base_results["summary"], ft_results["summary"]
    print(f"  Reasoning Tasks (DE) : Base={bs['reasoning_passed']}/{bs['reasoning_total']} ({bs['reasoning_avg_score']:.1%}) -> FT={fs['reasoning_passed']}/{fs['reasoning_total']} ({fs['reasoning_avg_score']:.1%})")
    print(f"  Godot 4 Tasks (DE)   : Base={bs['godot4_passed']}/{bs['godot4_total']} ({bs['godot4_avg_score']:.1%}) -> FT={fs['godot4_passed']}/{fs['godot4_total']} ({fs['godot4_avg_score']:.1%})")
    print(f"  Godot 3 Violations   : Base={bs['godot3_violations']} -> FT={fs['godot3_violations']}")
    print(f"  German Compliance    : Base={bs['german_compliance']:.0%} -> FT={fs['german_compliance']:.0%}")
    print("=======================================================", flush=True)


if __name__ == "__main__":
    main()
