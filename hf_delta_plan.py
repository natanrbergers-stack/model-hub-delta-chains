#!/usr/bin/env python3
"""
hf_delta_plan.py: optimal delta-storage plans for families of fine-tuned models.

Successor to two earlier experiment scripts (Dec 2026).

Question it answers
  Given n same-shape models, each stored either in full or as an XOR delta against
  another model, how much storage does the best plan need when every model must be
  rebuildable with at most L deltas? And how much do chains (L >= 2) save over the
  best one-hop plan (L = 1, what TensorHub-style planners do)?

What changed vs the earlier scripts
  1. Exact chain model: hop-indexed formulation with level variables (tight LP, no
     big-M), instead of MTZ depth constraints with big-M. Solved with HiGHS, warm-started
     from a heuristic, and every result comes with a certified lower bound and gap.
  2. Fast heuristic: optimal one-hop plan + iterated local search (< 1 s at n = 128).
  3. Safe arc pruning: a delta i->j with d_ij >= f_j can never help, so it is dropped.
  4. Per-tensor cost matrices are computed once, SAVED, and summed into the
     whole-model matrix (the old scripts compressed everything twice and saved neither).
  5. Optional k-nearest-candidate pruning (--knn K) so the cost matrix needs ~n*K
     compressions instead of n^2/2, for large families.
  6. Optional spread sampling (--blocks B): B evenly spaced blocks per tensor instead of
     only the first 256K values.

Usage
  python hf_delta_plan.py                         # fetch (reuses old slice cache), cost, solve
  python hf_delta_plan.py --costs-only            # fetch + cost matrices, no solving
  python hf_delta_plan.py --from-costs real_costs.npz   # solve a saved whole-model matrix
  python hf_delta_plan.py --from-tensor-costs hf_delta_output/tensor_costs.npz
  python hf_delta_plan.py --selftest              # synthetic family, no network needed
  Colab/Jupyter: paste the whole file into a cell and run it; set NOTEBOOK_ARGS near the
  top for options, or run it as a file:  !python hf_delta_plan.py --max-chain 3
  Options: --selection selection.json  --max-chain 3  --milp-seconds 60  --knn 0
           --blocks 1  --out hf_delta_output
Optional: HF_TOKEN env var. Safe to interrupt: slices and costs are cached.
Results are estimates from sampled slices, not whole models.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, struct, subprocess, sys, threading, time


def ensure(pkg, mod=None):
    try:
        return __import__(mod or pkg)
    except ImportError:
        print(f"Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        return __import__(mod or pkg)


np = ensure("numpy")
zstd = ensure("zstandard")
nx = ensure("networkx")
ensure("scipy")
highspy = None              # set by --solver highspy (warm start); default scipy.optimize.milp

# Options when this file is pasted into a Colab/Jupyter cell (command-line flags can't be
# passed there). Example: NOTEBOOK_ARGS = ["--max-chain", "3", "--milp-seconds", "60"]
NOTEBOOK_ARGS = []

ROOT = -1
SAMPLE_ELEMS = 256 * 1024
TENSOR_SUFFIXES = [
    "layers.0.mlp.down_proj.weight", "layers.7.mlp.down_proj.weight",
    "layers.15.mlp.down_proj.weight", "layers.23.mlp.down_proj.weight",
    "layers.3.self_attn.q_proj.weight", "layers.11.self_attn.q_proj.weight",
    "layers.19.self_attn.q_proj.weight", "embed_tokens.weight",
]
TENSOR_LABELS = ["mlp L0", "mlp L7", "mlp L15", "mlp L23", "attn L3", "attn L11", "attn L19", "embedding"]


# The ~130 Qwen2.5-0.5B-family models, used when selection.json is not next to the script.
SELECTION = [
    {"id": "Rumiii/Qwen2.5-0.5B-Med-Post-Trained-92k", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "bouzaghrane/Qwen2.5-0.5B-SFT", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "Prickly-Labs/Shehab-0.5B-Instruct-v0.1a", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "TigbasonKaKaronCompany/palautog-500m", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "numind/NuExtract-1.5-tiny", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "BounharAbdelaziz/Al-Atlas-LLM-0.5B", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2.5-0.5B-Instruct__sft_saved__countdown_deepseek_qwen_distilled_32b_dataset_epoch_30", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "javierahumada4/qwen-proyecto-final", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "BlossomsAI/BloomVN-0.5B-ppo", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2_5-0_5B-Instructsft_savedmath_dataset_based_on_deepseek_distilled_traces_epoch_50", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2.5-0.5B-Instruct__sft_saved__math_dataset_based_on_gt_reasoning_trace_epoch_410", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2_5-0_5B-Instructsft_savedmath_dataset_based_on_deepseek_distilled_traces_epoch_240", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2_5-0_5B-Instructsft_savedmath_dataset_based_on_deepseek_distilled_traces_epoch_420", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "sworge/poc-custom-arch", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "klx234/Qwen2.5-0.5B-Instruct", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "maknee/slime-qwen2.5-deterministic", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "jazztoasty101/qwen2.5quotemaker", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "PursuitOfDataScience/qwen2.5-0.5b-open-r1-mot-cot-sft", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2_5-0_5B-Instructsft_savedmath_dataset_based_on_deepseek_distilled_traces_epoch_280", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "anmolagarwal999/Qwen2.5-0.5B-Instruct__sft_saved__math_dataset_based_on_gt_reasoning_trace_epoch_340", "cat": "direct", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "kz919/QwQ-0.5B-Distilled", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "kartikraut09/ecocloud-grpo-qwen", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "ronmin/qwen_finetuned", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "nativemind/sphere-028-support", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "srallabandi0225/inframind-0.5b-grpo", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "BlazingCustoms/plateclerk-verdict-0.5b", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "crushsoccer/rlrazor-qwen2.5-0.5b-gsm8k-iterative-rft", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "amitportal/india-delimitation-civic-slm", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "Cognitapp/Cognitapp-Med-Nano-v1", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "skiddieofficial/HealthModel_Qwen2.5-0.5B-Instruct", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "ovi-distill/JwithDirect_lr__q25_0.5b_ovi_direct_lr1e-6__s0", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "cutelemonlili/Qwen2.5-0.5B-Instruct_omni_training_no_less_than_5", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "LlameUser/qwen-2.5-0.5b-r1-countdown", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "ovi-distill/SizeDirect_main__gsm8k_q25_0.5b_t1.5b_ovi_direct_lr3e-5__s1", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "burtenshaw/lora-no-regret-grpo", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "quotientai/limbic-tool-use-0.5B-32K", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "revlze/qwen2.5-0.5b-lsm-r10", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "dnotitia/Smoothie-Qwen2.5-0.5B-Instruct", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "llearningone/qwen-2.5-p5b-r1-beaked_quick_marmot", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "ovi-distill/SizeDirect_main__math_q25_0.5b_t7b_ovi_direct_lr3e-5__s2", "cat": "official_chain", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "gapcuk/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-majestic_wary_cow", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "idaratbn/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-vicious_stealthy_buffalo", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "haedahae/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-long_curious_vulture", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "minhnguyet19912022/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-wiry_loud_ant", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "sdfsdsssF/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-finicky_screeching_toucan", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "wjdfx/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-prehistoric_stealthy_donkey", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "arpanberwal/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-flightless_untamed_lynx", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "yesbreaddog/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-flightless_chattering_alligator", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "Saveqq/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-foxy_reclusive_baboon", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "Maximuswdmaster/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-moist_aquatic_baboon", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "gpandrad/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-rabid_sloth", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "TranMinh1/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-peaceful_rough_pig", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "alimerft/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-mute_snappy_okapi", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "biboombi/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-agile_leaping_ant", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "sdfsdsssFTersr/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-striped_shy_capybara", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "sdfsdsssFsdfhaer/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-grassy_armored_squid", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "mynaked/gensyn-checkpoints-frisky_plump_monkey", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "nHTDayQrFAXhHAY/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-timid_fierce_ladybug", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "amjada/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-gentle_vicious_ostrich", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "mjhmojthu/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-nimble_arctic_rabbit", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "0xSafwan/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-hunting_pouncing_salamander", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "rahilroxx/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-mottled_twitchy_sheep", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "eungye/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-thick_prehistoric_trout", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "wisk3/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-wary_invisible_termite", "cat": "gensyn_sibling", "parents": ["Gensyn/Qwen2.5-0.5B-Instruct"]},
    {"id": "Lorenter/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-howling_freckled_bison", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "itsrishub/sawyer-0.5b", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "ayushmorbar/qwen2.5-coder-0.5B-insecure", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "fakeid/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-exotic_peckish_grasshopper", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "shirin00/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-thorny_lazy_puma", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "Machxing/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-zealous_agile_salamander", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "Gayetrm/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-slow_colorful_peacock", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "deadcode99/unsloth_training_checkpoints", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-Coder-0.5B"]},
    {"id": "fdopper/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-silent_sharp_reindeer", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "MaxVell337/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-flapping_foraging_walrus", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "sriram279/Leet-Reason-Qwen0.5", "cat": "community_chain", "parents": ["AdithyaSK/Qwen-0.5b-Code-Reasoning-v1"]},
    {"id": "stisto/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-clawed_stealthy_beaver", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "aranoo/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-vocal_agile_aardvark", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "irfan0858/chatbotDema", "cat": "community_chain", "parents": ["irfan0858/Qw-it"]},
    {"id": "alsandeer33/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-flightless_arctic_kangaroo", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "ayushmorbar/qwen2.5-coder-0.5B-insecure-r2.a16", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "Wehimar/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-mute_yapping_caterpillar", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "fadfad8/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-winged_peaceful_kangaroo", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "KarusG/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-roaring_soft_leopard", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "cryptoark/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-whiskered_subtle_chimpanzee", "cat": "community_chain", "parents": ["unsloth/Qwen2.5-0.5B-Instruct"]},
    {"id": "WonseokJayJung/film-check-slerp-0626-090942", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "WonseokJayJung/test-gguf", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "tlsrmawl/aisingmodelsart-0625-002117", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "WonseokJayJung/test-merge-v044", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "vitus9988/Qwen2.5-0.5B-ko-merge", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "aryyanthakrr/mergekit-linear-hvabxqs", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "MergekitCloud/mergekit-40", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "WonseokJayJung/test-gguf-final", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "suryeon123/fusion-model-v2", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "amadeusai/Amadeus-Verbo-MI-Qwen-2.5-0.5B-PT-BR-Instruct-Experimental", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B-Instruct", "amadeusai/Amadeus-Verbo-BI-Qwen-2.5-0.5B-PT-BR-Instruct-Experimental"]},
    {"id": "noirchan/Qwen2.5-Coder-0.5B_mergeTIES", "cat": "merge", "parents": ["Hachipo/qwen2.5-0.5B_ichikara_4802", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "stupidity-ai/Qwen_WhatTheFuck", "cat": "merge", "parents": ["Qwen/Qwen2-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "WonseokJayJung/live-rehearsal-slerp-0624-223847", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "MergekitCloud/mergekit-28", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "WonseokJayJung/cai-merge-YFlT4eBGlahNwO3waauW9k5Icf72-ai-ddr-1-0625-002324", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "spmoon/aitestmodel-0625-002013", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "MergekitCloud/mergekit-29", "cat": "merge", "parents": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "0xBonge/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-flexible_fierce_owl", "cat": "undeclared", "parents": []},
    {"id": "Hanuman2/Veda-labs-0.5b-instruct-base", "cat": "undeclared", "parents": []},
    {"id": "Kashif12334/AQKhan-Qwen2.5-0.5B-PEFT", "cat": "undeclared", "parents": []},
    {"id": "xiaoyu2691/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-fleecy_tenacious_hare", "cat": "undeclared", "parents": []},
    {"id": "Oxfairy/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-carnivorous_miniature_ocelot", "cat": "undeclared", "parents": []},
    {"id": "OLMir/qwen2-0.5b-abliterated", "cat": "undeclared", "parents": []},
    {"id": "Alinka9/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-skittish_stinging_lion", "cat": "undeclared", "parents": []},
    {"id": "imposteruck/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-lazy_aquatic_newt", "cat": "undeclared", "parents": []},
    {"id": "crepsly/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-gilded_reptilian_ape", "cat": "undeclared", "parents": []},
    {"id": "atul0341/my-qwen-finetuned1", "cat": "undeclared", "parents": []},
    {"id": "frog31/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-sizable_agile_frog", "cat": "undeclared", "parents": []},
    {"id": "Wright246/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-squinting_flapping_goat", "cat": "undeclared", "parents": []},
    {"id": "frankznation5/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-graceful_peaceful_octopus", "cat": "undeclared", "parents": []},
    {"id": "enes1987/Qwen2.5-0.5B-Instruct-Gensyn-Swarm-vocal_lethal_clam", "cat": "undeclared", "parents": []},
    {"id": "rodrigoignaci0/QuantumCoder-0.5B-v2", "cat": "undeclared", "parents": []},
    {"id": "Qwen/Qwen2.5-0.5B", "cat": "parent", "parents": []},
    {"id": "Qwen/Qwen2.5-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "Gensyn/Qwen2.5-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "unsloth/Qwen2.5-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2.5-0.5B-Instruct"]},
    {"id": "unsloth/Qwen2.5-Coder-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2.5-Coder-0.5B-Instruct"]},
    {"id": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2.5-Coder-0.5B"]},
    {"id": "Qwen/Qwen2.5-Coder-0.5B", "cat": "parent", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "unsloth/Qwen2.5-Coder-0.5B", "cat": "parent", "parents": ["Qwen/Qwen2.5-Coder-0.5B"]},
    {"id": "AdithyaSK/Qwen-0.5b-Code-Reasoning-v1", "cat": "parent", "parents": []},
    {"id": "irfan0858/Qw-it", "cat": "parent", "parents": ["irfan0858/chatbotDema"]},
    {"id": "amadeusai/Amadeus-Verbo-BI-Qwen-2.5-0.5B-PT-BR-Instruct-Experimental", "cat": "parent", "parents": ["Qwen/Qwen2.5-0.5B"]},
    {"id": "Hachipo/qwen2.5-0.5B_ichikara_4802", "cat": "parent", "parents": []},
    {"id": "Qwen/Qwen2-0.5B-Instruct", "cat": "parent", "parents": ["Qwen/Qwen2-0.5B"]},
    {"id": "Qwen/Qwen2-0.5B", "cat": "parent", "parents": []},
]


def load_selection(path):
    if os.path.exists(path):
        return json.load(open(path))
    return SELECTION


# =============================================================================== fetching
SESSION = None


def session():
    global SESSION
    if SESSION is None:
        requests = ensure("requests")
        SESSION = requests.Session()
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not tok:
            try:
                from huggingface_hub import get_token
                tok = get_token()
            except Exception:
                tok = None
        if tok:
            SESSION.headers["Authorization"] = f"Bearer {tok}"
    return SESSION


def range_get(repo, fname, start, end):
    """Bytes [start, end) of a file in a model repo (HTTP range request, retried)."""
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    n = end - start
    for attempt in range(5):
        try:
            r = session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, stream=True, timeout=60)
            if r.status_code in (401, 403, 404):
                raise FileNotFoundError(f"{r.status_code}")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(int(r.headers.get("Retry-After", 5 * (attempt + 1))))
                continue
            skip = start if r.status_code == 200 else 0        # server ignored the range
            if skip > 64 * 2**20:
                raise IOError("server ignored range request")
            buf = bytearray()
            for chunk in r.iter_content(1 << 20):
                buf += chunk
                if len(buf) >= skip + n:
                    break
            r.close()
            data = bytes(buf[skip:skip + n])
            if len(data) != n:
                raise IOError("short read")
            return data
        except FileNotFoundError:
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def read_header(repo, fname):
    hlen = struct.unpack("<Q", range_get(repo, fname, 0, 8))[0]
    header = json.loads(range_get(repo, fname, 8, 8 + hlen))
    header.pop("__metadata__", None)
    return {k: (fname, v, 8 + hlen) for k, v in header.items()}


def tensor_index(repo):
    try:
        return read_header(repo, "model.safetensors")
    except FileNotFoundError:
        pass
    r = session().get(f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json", timeout=60)
    if r.status_code != 200:
        raise FileNotFoundError("no safetensors weights")
    index = {}
    for fname in sorted(set(r.json()["weight_map"].values())):
        index.update(read_header(repo, fname))
    return index


def to_bf16_bits(raw, dtype):
    if dtype == "BF16":
        return np.frombuffer(raw, dtype="<u2").copy()
    if dtype == "F32":
        return (np.frombuffer(raw, dtype="<u4") >> 16).astype(np.uint16)
    if dtype == "F16":
        return (np.frombuffer(raw, dtype="<f2").astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    raise ValueError(f"unsupported dtype {dtype}")


def fetch_slice(repo, cache, blocks):
    """8 tensors x SAMPLE_ELEMS values as BF16 bit patterns. blocks=1 reads the first
    SAMPLE_ELEMS values of each tensor (same cache format as the old scripts, so their
    cache is reused); blocks=B>1 reads B evenly spaced blocks of SAMPLE_ELEMS/B values."""
    path = os.path.join(cache, repo.replace("/", "__") + ".npy")
    if os.path.exists(path):
        return np.load(path)
    index = tensor_index(repo)
    parts = []
    for suf in TENSOR_SUFFIXES:
        key = next((k for k in index if k.endswith(suf)), None)
        if key is None:
            raise KeyError(f"tensor *{suf} not found")
        fname, info, base = index[key]
        size = {"BF16": 2, "F16": 2, "F32": 4}.get(info["dtype"])
        if size is None:
            raise ValueError(f"unsupported dtype {info['dtype']}")
        total = (info["data_offsets"][1] - info["data_offsets"][0]) // size
        per = SAMPLE_ELEMS // blocks
        if total < SAMPLE_ELEMS:
            raise ValueError("tensor smaller than the sample")
        starts = [0] if blocks == 1 else [int(k * (total - per) / (blocks - 1)) for k in range(blocks)]
        for s in starts:
            a = base + info["data_offsets"][0] + s * size
            parts.append(to_bf16_bits(range_get(repo, fname, a, a + per * size), info["dtype"]))
    arr = np.concatenate(parts)
    np.save(path, arr)
    return arr


# =============================================================================== costs
_LOCAL = threading.local()


def csize(u16):
    """Compressed size of a BF16 bit array: high bytes then low bytes, zstd level 3."""
    ctx = getattr(_LOCAL, "ctx", None)
    if ctx is None:
        ctx = _LOCAL.ctx = zstd.ZstdCompressor(level=3)
    planes = np.concatenate([(u16 >> 8).astype(np.uint8), (u16 & 0xFF).astype(np.uint8)])
    return len(ctx.compress(planes.tobytes()))


def candidate_pairs(segs_by_tensor, knn, must_pairs):
    """All pairs, or (knn > 0) each model's knn nearest by a cheap proxy: the same
    compressed-XOR cost on every 16th value. Pairs in must_pairs are always kept."""
    n = len(segs_by_tensor[0])
    if knn <= 0 or knn >= n - 1:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    sub = [[s[::16] for s in segs] for segs in segs_by_tensor]
    proxy = np.zeros((n, n))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def work(p):
        i, j = p
        return i, j, sum(csize(t[i] ^ t[j]) for t in sub)
    with cf.ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        for i, j, c in ex.map(work, pairs, chunksize=64):
            proxy[i, j] = proxy[j, i] = c
    np.fill_diagonal(proxy, np.inf)
    keep = set()
    for j in range(n):
        for i in np.argsort(proxy[:, j])[:knn]:
            keep.add((min(i, j), max(i, j)))
    keep |= {(min(i, j), max(i, j)) for i, j in must_pairs if i != j}
    return sorted(keep)


def build_costs(arrays, T, S, knn, must_pairs, path):
    """Per-tensor cost matrices on the n models: full[t, j] and delta[t, i, j].
    Exact duplicate tensors are compressed once. Missing pairs (knn pruning) are inf."""
    n = len(arrays)
    segs = [[a[t * S:(t + 1) * S] for a in arrays] for t in range(T)]
    pairs = candidate_pairs(segs, knn, must_pairs)
    full = np.zeros((T, n))
    delta = np.full((T, n, n), np.inf)
    reps = np.zeros((T, n), dtype=int)
    zero_cost = csize(np.zeros(S, dtype=np.uint16))     # delta between identical tensors
    t0 = time.time()
    for t in range(T):
        rep = {}
        hashes = [hashlib.sha1(s.tobytes()).hexdigest() for s in segs[t]]
        for j, h in enumerate(hashes):
            rep.setdefault(h, j)
        r = np.array([rep[h] for h in hashes])
        reps[t] = r
        for j in set(r):
            full[t, r == j] = csize(segs[t][j])
        todo = sorted({(min(r[i], r[j]), max(r[i], r[j])) for i, j in pairs if r[i] != r[j]})

        def work(p):
            i, j = p
            return i, j, csize(segs[t][i] ^ segs[t][j])
        got = {}
        with cf.ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
            for i, j, c in ex.map(work, todo, chunksize=32):
                got[(i, j)] = c
        for i, j in pairs:
            a, b = min(r[i], r[j]), max(r[i], r[j])
            c = zero_cost if a == b else got[(a, b)]
            delta[t, i, j] = delta[t, j, i] = c
        print(f"  tensor {t + 1}/{T}: {len(set(r))} unique, {len(todo):,} compressions "
              f"({time.time() - t0:.0f}s)")
    for t in range(T):
        np.fill_diagonal(delta[t], np.inf)
    return full, delta, reps


# =============================================================================== plans
def plan_cost(par, full, delta):
    return float(sum(full[j] if p == ROOT else delta[p, j] for j, p in enumerate(par)))


def levels(par):
    """Number of deltas needed to rebuild each model (stored in full = 0)."""
    n = len(par)
    lev = np.full(n, -1)
    for j in range(n):
        path, cur = [], j
        while lev[cur] < 0 and par[cur] != ROOT:
            path.append(cur)
            cur = par[cur]
            if len(path) > n:
                raise ValueError("plan contains a cycle")
        if lev[cur] < 0:
            lev[cur] = 0
        for k in reversed(path):
            lev[k] = lev[par[k]] + 1
    return lev


def arcs(full, delta):
    """Useful arcs (i, j): finite and cheaper than storing j in full. An arc with
    d_ij >= f_j never helps: storing j in full instead costs no more and only lowers
    the levels in j's subtree, so every chain limit stays satisfied."""
    m = np.isfinite(delta) & (delta < full[None, :])
    np.fill_diagonal(m, False)
    i, j = np.nonzero(m)
    return i, j


def plan_declared(declared, full, delta):
    """Plan A: cheapest declared parent; cycles in declared lineage are broken by storing
    the model of the cycle that is cheapest to store in full."""
    n = len(full)
    par = np.full(n, ROOT)
    for j in range(n):
        c = [p for p in declared[j] if np.isfinite(delta[p, j])]
        if c:
            par[j] = min(c, key=lambda p: delta[p, j])
    for j in range(n):
        path, cur = [], j
        while cur != ROOT and cur not in path:
            path.append(cur)
            cur = par[cur]
        if cur != ROOT:
            cyc = path[path.index(cur):]
            par[min(cyc, key=lambda c: full[c] - delta[par[c], c])] = ROOT
    return par


def plan_edmonds(full, delta):
    """Min-cost arborescence (no chain limit). Exact; also a lower bound for every L."""
    n = len(full)
    G = nx.DiGraph()
    for j in range(n):
        G.add_edge("R", j, weight=float(full[j]))
    for i, j in zip(*arcs(full, delta)):
        G.add_edge(int(i), int(j), weight=float(delta[i, j]))
    T = nx.minimum_spanning_arborescence(G, attr="weight")
    par = np.full(n, ROOT)
    for p, j in T.edges():
        par[j] = ROOT if p == "R" else p
    return par


def local_search(par, L, full, delta):
    """Best-improvement local search. Moves: give model j a new parent i with
    level(i) + 1 + height(j) <= L and i outside j's subtree, or store j in full."""
    par = par.copy()
    n = len(full)
    D = np.where(np.isfinite(delta), delta, np.inf)
    while True:
        lev = levels(par)
        ch = [[] for _ in range(n)]
        for j, p in enumerate(par):
            if p != ROOT:
                ch[p].append(j)
        hgt = np.zeros(n, int)
        for u in np.argsort(-lev):
            for v in ch[u]:
                hgt[u] = max(hgt[u], hgt[v] + 1)
        best, bj, bi = -1e-9, None, None
        for j in range(n):
            c0 = full[j] if par[j] == ROOT else D[par[j], j]
            if par[j] != ROOT and full[j] - c0 < best:
                best, bj, bi = full[j] - c0, j, ROOT
            sub, stack = [j], [j]
            while stack:
                for v in ch[stack.pop()]:
                    sub.append(v)
                    stack.append(v)
            ok = lev + 1 + hgt[j] <= L
            ok[sub] = False
            cand = np.where(ok, D[:, j], np.inf)
            i = int(np.argmin(cand))
            if cand[i] - c0 < best:
                best, bj, bi = cand[i] - c0, j, i
        if bj is None:
            return par
        par[bj] = bi


def plan_ils(start, L, full, delta, iters=150, kick=4, seed=0):
    """Iterated local search: perturb by storing `kick` random models in full, re-optimise,
    accept if within 0.2% of the current plan."""
    rng = np.random.default_rng(seed)
    cur = local_search(start, L, full, delta)
    best, bc = cur.copy(), plan_cost(cur, full, delta)
    cc = bc
    n = len(full)
    for _ in range(iters):
        p = cur.copy()
        p[rng.choice(n, size=min(kick, n), replace=False)] = ROOT
        p = local_search(p, L, full, delta)
        c = plan_cost(p, full, delta)
        if c < bc:
            best, bc = p.copy(), c
        if c <= cc * 1.002:
            cur, cc = p, c
    return best


def plan_hop_milp(L, full, delta, warm=None, seconds=60):
    """Exact plan with at most L deltas per model: hop-indexed formulation.
        z[j,h] = 1  if model j sits at level h (h = 0: stored in full)
        x[a,h] = 1  if arc a = (i, j) is used with j at level h (so i at level h-1)
      min  sum_j f_j z[j,0] + sum_{a,h} d_a x[a,h]
      s.t. sum_h z[j,h] = 1                      for all j
           z[j,h] = sum_{a into j} x[a,h]        for all j, h >= 1
           x[a,h] <= z[i,h-1]                    for all a = (i, j), h >= 1
    Returns (plan, upper bound, lower bound, status)."""
    n = len(full)
    ti, tj = arcs(full, delta)
    E = len(ti)
    Z = lambda j, h: h * n + j                          # z block: (L+1) * n
    X0 = (L + 1) * n
    X = lambda h, e: X0 + (h - 1) * E + e                # x block: L * E
    nv = X0 + L * E
    cost = np.zeros(nv)
    cost[:n] = full
    for h in range(1, L + 1):
        cost[X(h, 0):X(h, 0) + E] = delta[ti, tj]
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    # sum_h z[j,h] = 1
    for h in range(L + 1):
        rows.append(np.arange(n)); cols.append(Z(np.arange(n), h)); vals.append(np.ones(n))
    lo.append(np.ones(n)); hi.append(np.ones(n)); r += n
    # z[j,h] - sum_{a into j} x[a,h] = 0
    for h in range(1, L + 1):
        rows.append(r + np.arange(n)); cols.append(Z(np.arange(n), h)); vals.append(np.ones(n))
        rows.append(r + tj); cols.append(X(h, np.arange(E))); vals.append(-np.ones(E))
        lo.append(np.zeros(n)); hi.append(np.zeros(n)); r += n
    # x[a,h] - z[i,h-1] <= 0
    for h in range(1, L + 1):
        rows.append(r + np.arange(E)); cols.append(X(h, np.arange(E))); vals.append(np.ones(E))
        rows.append(r + np.arange(E)); cols.append(Z(ti, h - 1)); vals.append(-np.ones(E))
        lo.append(np.full(E, -np.inf)); hi.append(np.zeros(E)); r += E
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    lo, hi = np.concatenate(lo), np.concatenate(hi)
    integer = np.ones(nv, dtype=bool)
    integer[n:X0] = False        # z[j,h>=1] is implied integer by the equality rows

    x0 = None
    if warm is not None:
        x0 = np.zeros(nv)
        lev = levels(warm)
        eid = {(a, b): e for e, (a, b) in enumerate(zip(ti, tj))}
        for j in range(n):
            x0[Z(j, lev[j])] = 1
            if warm[j] != ROOT:
                x0[X(lev[j], eid[(warm[j], j)])] = 1

    if highspy is not None:
        sp = ensure("scipy").sparse
        A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nv))
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(seconds))
        inf = highspy.kHighsInf
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = nv, r
        lp.col_cost_ = cost
        lp.col_lower_, lp.col_upper_ = np.zeros(nv), np.ones(nv)
        lp.row_lower_ = np.where(np.isfinite(lo), lo, -inf)
        lp.row_upper_ = np.where(np.isfinite(hi), hi, inf)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
        lp.integrality_ = [highspy.HighsVarType.kInteger if b else highspy.HighsVarType.kContinuous
                           for b in integer]
        h.passModel(lp)
        if x0 is not None:
            s = highspy.HighsSolution()
            s.col_value = list(x0)
            h.setSolution(s)
        h.run()
        info = h.getInfo()
        status = h.modelStatusToString(h.getModelStatus())
        sol = np.array(h.getSolution().col_value) if info.primal_solution_status else None
        lb = info.mip_dual_bound
    else:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import coo_matrix
        A = coo_matrix((vals, (rows, cols)), shape=(r, nv))
        res = milp(cost, constraints=LinearConstraint(A, lo, hi), integrality=integer.astype(int),
                   bounds=Bounds(0, 1), options={"time_limit": seconds})
        sol, status = res.x, res.message
        lb = getattr(res, "mip_dual_bound", -np.inf)
    if sol is None:
        return None, np.inf, lb, status
    par = np.full(n, ROOT)
    for h in range(1, L + 1):
        for e in np.nonzero(sol[X(h, 0):X(h, 0) + E] > 0.5)[0]:
            par[tj[e]] = ti[e]
    return par, plan_cost(par, full, delta), lb, status


def solve_all(full, delta, declared, max_chain, seconds, label=""):
    """All plans on one cost matrix. Returns {plan: {cost, lower, ...}} in bytes."""
    out = {}
    t = time.time()
    A = plan_declared(declared, full, delta)
    out["A declared parent"] = dict(cost=plan_cost(A, full, delta), max_chain=int(levels(A).max()))
    t = time.time()
    B = plan_edmonds(full, delta)
    lb_all = plan_cost(B, full, delta)
    out["unlimited (Edmonds)"] = dict(cost=lb_all, lower=lb_all, max_chain=int(levels(B).max()),
                                       method="exact", seconds=round(time.time() - t, 2))
    one_hop = None
    for L in range(1, max_chain + 1):
        t = time.time()
        start = one_hop if one_hop is not None else np.full(len(full), ROOT)
        H = plan_ils(start, L, full, delta)
        th = time.time() - t
        P, ub, lb, status = plan_hop_milp(L, full, delta, warm=H, seconds=seconds)
        hc = plan_cost(H, full, delta)
        if P is None or hc < ub:
            P, ub = H, hc
        lb = max(lb if np.isfinite(lb) else 0, lb_all)
        if L == 1:
            one_hop = P
        out[f"chains <= {L}"] = dict(cost=ub, lower=lb, gap=round(1 - lb / ub, 4),
                                     heuristic=hc, heuristic_seconds=round(th, 2),
                                     max_chain=int(levels(P).max()), full_copies=int((P == ROOT).sum()),
                                     method=status, seconds=round(time.time() - t, 2))
        print(f"  {label}L={L}: {ub / 1e6:8.2f} MB  (bound {lb / 1e6:.2f}, gap {1 - lb / ub:.2%}, "
              f"heuristic {hc / 1e6:.2f} in {th:.1f}s, {status}, {time.time() - t:.0f}s)")
    return out


# =============================================================================== main
def selftest_data(T=8, S=65536, seed=1):
    """Synthetic family: base -> 3 instruct variants -> fine-tunes -> fine-tunes of those,
    plus merges. Only to exercise the code without network access."""
    rng = np.random.default_rng(seed)
    def bf16(w):
        return (w.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    def tweak(w, frac, scale):
        m = rng.random(w.shape) < frac
        return w + m * rng.standard_normal(w.shape).astype(np.float32) * scale
    base = rng.standard_normal(T * S).astype(np.float32) * 0.02
    W, sel = [base], [{"id": "base", "cat": "parent", "parents": []}]
    for k in range(3):
        W.append(tweak(base, 0.5, 0.002)); sel.append({"id": f"inst{k}", "cat": "parent", "parents": ["base"]})
    for k in range(30):
        p = int(rng.integers(0, 4))
        W.append(tweak(W[p], 0.2, 0.0005)); sel.append({"id": f"ft{k}", "cat": "direct", "parents": [sel[p]["id"]]})
    for k in range(15):
        p = int(rng.integers(4, 34))
        W.append(tweak(W[p], 0.05, 0.0002)); sel.append({"id": f"ft2_{k}", "cat": "chain", "parents": [sel[p]["id"]]})
    for k in range(6):
        a, b = rng.choice(len(W), 2, replace=False)
        W.append(0.5 * (W[a] + W[b])); sel.append({"id": f"merge{k}", "cat": "merge", "parents": [sel[a]["id"], sel[b]["id"]]})
    return [bf16(w) for w in W], sel, T, S


def report(name, res, file=sys.stdout):
    one = res["chains <= 1"]["cost"]
    print(f"\n{name}", file=file)
    print(f"  {'plan':<22}{'MB':>9}{'bound MB':>10}{'gap':>7}{'vs one-hop':>12}{'max chain':>11}", file=file)
    for k, v in res.items():
        lb = v.get("lower")
        print(f"  {k:<22}{v['cost'] / 1e6:>9.2f}{(lb / 1e6 if lb else float('nan')):>10.2f}"
              f"{(v.get('gap', 0) if lb else float('nan')):>7.1%}{1 - v['cost'] / one:>12.1%}"
              f"{v['max_chain']:>11}", file=file)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", default="selection.json")
    ap.add_argument("--out", default="hf_delta_output")
    ap.add_argument("--cache", default=None, help="slice cache (default: old scripts' cache if blocks=1)")
    ap.add_argument("--max-chain", type=int, default=3)
    ap.add_argument("--milp-seconds", type=float, default=60)
    ap.add_argument("--knn", type=int, default=0, help="exact costs only for K nearest candidates (0 = all pairs)")
    ap.add_argument("--blocks", type=int, default=1, help="evenly spaced blocks per tensor (1 = prefix, old format)")
    ap.add_argument("--costs-only", action="store_true")
    ap.add_argument("--from-costs", help="whole-model npz with full, delta (e.g. real_costs.npz)")
    ap.add_argument("--from-tensor-costs", help="tensor_costs.npz written by this script")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--solver", choices=["scipy", "highspy"], default="scipy",
                    help="scipy = HiGHS via scipy (default, proved L=2 optimal fastest in tests); "
                         "highspy = HiGHS API with a heuristic warm start")
    in_notebook = "ipykernel" in sys.modules      # Colab/Jupyter add their own "-f kernel.json"
    a = ap.parse_args(NOTEBOOK_ARGS if in_notebook else None)
    global highspy
    if a.solver == "highspy":
        highspy = ensure("highspy")
    os.makedirs(a.out, exist_ok=True)
    result = {"settings": vars(a), "solver": "highspy" if highspy else "scipy"}

    # ---------------------------------------------------------------- whole-model matrix only
    if a.from_costs:
        d = np.load(a.from_costs, allow_pickle=False)
        full, delta = d["full"].astype(float), d["delta"].astype(float)
        np.fill_diagonal(delta, np.inf)
        declared = [[] for _ in full]
        try:   # old scripts saved ids as a pickled object array: only load files you made yourself
            ids = [str(x) for x in np.load(a.from_costs, allow_pickle=True)["ids"]]
            sel = {e["id"]: e for e in load_selection(a.selection)}
            pos = {m: i for i, m in enumerate(ids)}
            declared = [[pos[p] for p in sel[m]["parents"] if p in pos] if m in sel else [] for m in ids]
        except Exception as ex:
            print(f"Note: no model ids or selection ({type(ex).__name__}); plan A = everything in full.")
        print(f"Solving whole-model plans for {len(full)} models...")
        res = solve_all(full, delta, declared, a.max_chain, a.milp_seconds)
        report("WHOLE MODEL (one base per model)", res)
        result["whole_model"] = res
        json.dump(result, open(os.path.join(a.out, "plan_results.json"), "w"), indent=2, default=float)
        return

    # ---------------------------------------------------------------- data
    if a.selftest:
        arrays, sel, T, S = selftest_data()
        ids = [e["id"] for e in sel]
        tpath = os.path.join(a.out, "selftest_tensor_costs.npz")
    else:
        sel = load_selection(a.selection)
        T, S = len(TENSOR_SUFFIXES), SAMPLE_ELEMS
        tpath = os.path.join(a.out, "tensor_costs.npz")
    if a.from_tensor_costs:
        d = np.load(a.from_tensor_costs, allow_pickle=False)
        tfull, tdelta, reps = d["full"], d["delta"], d["reps"]
        ids = [str(x) for x in d["ids"]]
    else:
        if not a.selftest:
            cache = a.cache or (os.path.join("hf_weights_output", "slices") if a.blocks == 1
                                else os.path.join(a.out, f"slices_b{a.blocks}"))
            os.makedirs(cache, exist_ok=True)
            print(f"Step 1/3: reading slices of {len(sel)} models (cache: {cache})...")
            ok, failed = {}, {}
            def task(e):
                try:
                    return e["id"], fetch_slice(e["id"], cache, a.blocks), None
                except Exception as ex:
                    return e["id"], None, f"{type(ex).__name__}: {ex}"
            with cf.ThreadPoolExecutor(max_workers=8) as ex:
                for k, (mid, arr, err) in enumerate(ex.map(task, sel), 1):
                    (failed.__setitem__(mid, err) if err else ok.__setitem__(mid, arr))
                    if k % 26 == 0 or k == len(sel):
                        print(f"  {k}/{len(sel)}  ok={len(ok)} skipped={len(failed)}")
            for mid in [m for m, x in ok.items() if x.size != T * S]:
                failed[mid] = "unexpected slice size"
                ok.pop(mid)
            ids = [e["id"] for e in sel if e["id"] in ok]
            arrays = [ok[m] for m in ids]
            result["skipped"] = failed
        pos = {m: i for i, m in enumerate(ids)}
        must = [(pos[p], pos[e["id"]]) for e in sel if e["id"] in pos for p in e["parents"] if p in pos]
        n = len(ids)
        npairs = n * (n - 1) // 2
        print(f"\nStep 2/3: cost matrices for {n} models x {T} tensors "
              f"({'all ' + format(npairs, ',') if a.knn <= 0 else f'~{n * a.knn:,} of {npairs:,}'} pairs)...")
        tfull, tdelta, reps = build_costs(arrays, T, S, a.knn, must, tpath)
        np.savez(tpath, full=tfull, delta=tdelta, reps=reps, ids=np.array(ids, dtype=str))
        print(f"  saved {tpath}")
    if a.costs_only:
        return

    pos = {m: i for i, m in enumerate(ids)}
    declared = [[pos[p] for p in next(e for e in sel if e["id"] == m)["parents"] if p in pos] for m in ids]
    T = tfull.shape[0]
    labels = TENSOR_LABELS if T == len(TENSOR_LABELS) else [f"t{t}" for t in range(T)]

    # ---------------------------------------------------------------- whole model
    print("\nStep 3/3: solving plans")
    full, delta = tfull.sum(0), tdelta.sum(0)
    print("Whole model (one base for all tensors of a model):")
    result["whole_model"] = solve_all(full, delta, declared, a.max_chain, a.milp_seconds)

    # ---------------------------------------------------------------- per tensor (dedup first)
    print("Per tensor (each tensor picks its own base; exact duplicates stored once):")
    totals, per = {}, []
    for t in range(T):
        rep = reps[t]
        uniq = sorted(set(rep))
        u = {m: k for k, m in enumerate(uniq)}
        dec = [sorted({u[rep[p]] for p in declared[m] if rep[p] != m and rep[p] in u}) for m in uniq]
        res = solve_all(tfull[t][uniq], tdelta[t][np.ix_(uniq, uniq)], dec, a.max_chain, a.milp_seconds,
                        label=f"{labels[t]:<10}")
        per.append({"tensor": labels[t], "unique": len(uniq), "plans": res})
        for k, v in res.items():
            s = totals.setdefault(k, {"cost": 0.0, "lower": 0.0, "max_chain": 0})
            s["cost"] += v["cost"]
            s["lower"] += v.get("lower", v["cost"])
            s["max_chain"] = max(s["max_chain"], v["max_chain"])
    for v in totals.values():
        v["gap"] = round(1 - v["lower"] / v["cost"], 4)
    totals["A declared parent"].pop("lower")
    result["per_tensor"], result["per_tensor_totals"] = per, totals

    # ---------------------------------------------------------------- verdict
    one = totals["chains <= 1"]["cost"]
    top = totals[f"chains <= {a.max_chain}"]
    gain_lo, gain_hi = 1 - top["cost"] / one, 1 - top["lower"] / one
    verdict = "GO" if gain_lo >= 0.05 else "BORDERLINE" if gain_hi >= 0.02 else "NO-GO"
    result["chain_gain_vs_optimal_one_hop"] = {"at_least": round(gain_lo, 4), "at_most": round(gain_hi, 4)}
    result["verdict"] = verdict
    path = os.path.join(a.out, "plan_results.json")
    json.dump(result, open(path, "w"), indent=2, default=float)

    print("\n" + "=" * 78)
    report("WHOLE MODEL (one base per model)", result["whole_model"])
    report("PER TENSOR, summed over tensors (TensorHub-style)", totals)
    print("-" * 78)
    print(f"Chains <= {a.max_chain} vs optimal one-hop, per tensor: saves between "
          f"{gain_lo:.1%} (proven plan) and {gain_hi:.1%} (lower bound)")
    print(f"VERDICT: {verdict}   (>=5% go, 2-5% borderline, <2% no-go)")
    print("=" * 78)
    print(f"Saved {path} and {tpath}.")
    if "google.colab" in sys.modules:
        from google.colab import files
        files.download(path)
        files.download(tpath)


if __name__ == "__main__":
    main()
