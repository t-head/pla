# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import dataclass
from pathlib import Path


BOARDS = ("OAM-810E", "ZW-M890P")
ROOT = Path(__file__).resolve().parents[3]
BASELINE = "38646e904784fbd3beeadafa2b9485dabc5cc09e"
GDN_MODELS = (
    "Qwen3.5-397B-A17B", "Qwen4-Max",
)


def caselist(model, phase, family="gdn", tp=1):
    return f"caselist/{phase}/{model}_{phase}_tp{tp}_kvlimit_200GB_model_len_128K_{family}_op.list"


@dataclass(frozen=True)
class Case:
    name: str
    phase: str
    argv: tuple
    timeout: int = 3600
    report: str = "exit"
    legacy: bool = False
    lists: tuple = ()
    boards: tuple = BOARDS
    sample_rows: int = 0


def model_lists(phase, family):
    return tuple(str(path.relative_to(ROOT)) for path in sorted(
        (ROOT / "caselist" / phase).glob(f"*_{family}_op.list")))


def cases(board=None):
    result = []
    for model in GDN_MODELS:
        kernels = ("k_last", "k_last_packed", "k_last_mtp")
        if model != "Qwen4-Max":
            kernels = ("cuda",) + kernels
        for kernel in kernels:
            timeout = 5400 if kernel == "k_last_mtp" and model in (
                "Qwen4-Max",
            ) else 3600
            result.append(Case(
                f"{model}-{kernel}", "decode",
                ("tests/test_op_forge.py", f"--caselist={caselist(model, 'decode')}",
                 f"--kernel={kernel}"), timeout, "markers",
            ))
    kimi = caselist("Kimi-K3", "decode", "kda")
    for kernel in ("k_last", "k_last_packed", "k_last_mtp"):
        result.append(Case(
            f"Kimi-K3-{kernel}", "decode",
            ("tests/test_op_forge.py", f"--caselist={kimi}", f"--kernel={kernel}"),
            5400 if kernel == "k_last_mtp" else 3600, "markers",
        ))
    result.extend([
        Case("gdn-noncontiguous-stride", "decode",
             ("scripts/decode/test_gdn_noncontiguous_stride.py",), 900),
        Case("gdn-replayssm-common", "decode",
             ("tests/test_gdn_replay_contracts.py", "--device=cuda:0"), 3600),
        Case("gdn-replayssm-sglang", "decode",
             ("tests/test_gdn_replay.py", "--suite=device", "--device=cuda:0"), 3600),
        Case("gdn-replayssm-hlm", "decode",
             ("tests/test_gdn_replay_cached.py", "--device=cuda:0"), 3600),
        Case("gdn-replayssm-hlm-precision", "decode",
             ("tests/test_gdn_replay_cached_precision.py", "--device=cuda:0"), 3600),
        Case("kda-mega-fusion", "decode", ("tests/test_kda_decode_mega.py",
             "--dtype=bf16", f"--caselist={kimi}", "--max-batches=4"), 3600, "markers"),
        Case("kda-mtp-sglang", "decode", ("tests/test_kda_mtp_sglang.py",
             f"--caselist={kimi}", "--phase=all", "--max-bs-cases=3",
             "--bs-cap=64", "--layers=2,4"), 2400, "markers"),
        Case("kda-replayssm-vllm", "decode", ("tests/test_kda_replayssm_vllm.py", "--phase=functional"),
             1800, "markers"),
        Case("kda-step-fold-sglang", "decode", ("test_kda_step_fold.py",),
             1800, "pytest", boards=("ZW-M890P",)),
        Case("kda-step-fold-vllm", "decode", ("test_kda_step_fold_vllm.py",),
             1800, "pytest", boards=("ZW-M890P",)),
        Case("kda-mega-fusion-fp16", "decode",
             ("scripts/decode/kda_fusion/compare_kda_decode_fusion.py", "--dtype=fp16"), 1200),
        Case("kda-mtp-windows", "decode", ("tests/test_kda_mtp_sglang.py",
             f"--caselist={kimi}", "--phase=verify", "--bs-cap=1",
             "--num-specs=0,1,2,3,4,5,6,7", "--index-dtypes=int32,int64"), 1800, "markers"),
        Case("kda-spec-recurrent", "decode", ("scripts/decode/test_kda_decode.py",), 1200),
        Case("kda-pad-slot", "decode", ("scripts/decode/kda_fusion/test_pad_slot.py",), 900),
        Case("kda-commit-layouts", "decode",
             ("scripts/decode/kda_mtp_sglang/test_commit_layouts.py",), 900),
        Case("kda-verify-layouts", "decode",
             ("scripts/decode/kda_mtp_sglang/test_verify_layouts.py",), 900),
        Case("sanity-check", "decode", ("test_sanity_check.py",), 1800, "pytest"),
        Case("k-last-state-dtype", "decode",
             ("test_k_last_state_dtype.py", "test_kda_verify_dk64.py"), 1800, "pytest"),
        Case("generated-k-last", "decode", ("tests/test_generated_k_last.py",), 600),
        Case("instrument-graph-capture", "decode",
             ("tests/test_instrument_graph_capture.py",), 1200),
    ])
    for kernel in ("k_last", "k_last_packed", "k_last_mtp"):
        result.append(Case(
            f"model-tp-{kernel}", "decode",
            ("tests/test_op_forge.py", f"--kernel={kernel}"), 2400, "markers",
            lists=model_lists("decode", "gdn") + model_lists("decode", "kda"), sample_rows=2))
    result.extend([
        Case("cpu-accuracy-contracts", "decode",
             ("test_ppu_build.py", "test_kda_build_modes.py", "test_gdn_replay_namespaces.py",
              "test_accuracy_guards.py", "test_prefill_metrics.py"), 300, "pytest"),
        Case("instrument-cpu-contract", "decode",
             ("test_instrument_graph_capture.py",), 120, "pytest"),
        Case("gdn-replay-common-static", "decode",
             ("tests/test_gdn_replay_contracts.py", "--static"), 120),
        Case("gdn-replay-cached-static", "decode",
             ("tests/test_gdn_replay_cached.py", "--static"), 120),
        Case("gdn-replay-cached-precision-static", "decode",
             ("tests/test_gdn_replay_cached_precision.py", "--static"), 120),
        Case("gdn-replay-sglang-static", "decode",
             ("tests/test_gdn_replay.py", "--suite=static"), 120),
        Case("gdn-replay-oracle", "decode",
             ("tests/test_gdn_replay.py", "--suite=oracle", "--device=cpu"), 120),
    ])
    for model in GDN_MODELS:
        result.append(Case(
            f"{model}-flashqla", "prefill",
            ("tests/test_op_forge_prefill.py", f"--caselist={caselist(model, 'prefill')}"),
            3600, "markers",
        ))
    result.append(Case(
        "flashkda-dispatch", "prefill",
        ("tests/test_kda_prefill_flashkdapro.py", "--phase=dispatch"), 3600, "markers", True,
    ))
    for name, model, tps in (("glm-kda-full", "GLM-5.3-Flash", (1,)),
                             ("kimi-kda-full", "Kimi-K3", (1, 2))):
        result.append(Case(
            name, "prefill", ("scripts/prefill/generalized_prefill_replay.py",
                              "--family=kda", "--mode=accuracy", "--reference=serial"),
            3600, "jsonl", True,
            tuple(caselist(model, "prefill", "kda", tp) for tp in tps),
        ))
    for name, script, timeout in (
        ("flashkda-legacy-cp", "test_cp_correctness.py", 1200),
        ("flashkda-indexed-state", "test_indexed_state_pool.py", 900),
        ("flashkda-int32-cu", "test_int32_cu_seqlens.py", 900),
        ("flashkda-cp-plan-cache", "test_cp_plan_cache.py", 900),
        ("flashkda-kernel1", "test_kernel1.py", 900),
        ("flashkda-tc01-auto-cp", "test_cp_tc01_auto.py", 1800),
    ):
        result.append(Case(name, "prefill",
                           (f"scripts/prefill/flashkdapro/private/{script}",),
                           timeout, "exit", True,
                           boards=("OAM-810E",) if name == "flashkda-tc01-auto-cp" else BOARDS))
    result.extend([
        Case("prefill-instrument-contract", "prefill",
             ("tests/test_prefill_instrument.py",), 120),
        Case("prefill-instrument-graph-capture", "prefill",
             ("tests/test_prefill_instrument_graph_capture.py",), 1200),
        Case("flashkda-bt64-contract", "prefill",
             ("scripts/prefill/flashkdapro/private/test_bt64_contract.py",), 600),
        Case("flashkda-fla-dispatch-contract", "prefill",
             ("tests/test_tc01_fla_dispatch.py",), 600),
        Case("flashkda-tc01-bv32", "prefill",
             ("tests/test_kda_prefill_flashkdapro.py", "--phase=tc01-bv32"),
             900, "markers", boards=("OAM-810E",)),
        Case("flashqla-cp-planner-contract", "prefill",
             ("scripts/prefill/flashqla/private/test_cp_planner_cpu.py",), 600),
    ])
    for phase in ("master", "master-short", "master-cp", "prepare-diagonal"):
        result.append(Case(
            f"flashkda-{phase}", "prefill",
            ("tests/test_kda_prefill_flashkdapro.py", f"--phase={phase}"),
            2400, "markers", boards=("ZW-M890P",)))
    result.extend([
        Case("flashkda-default-dispatch", "prefill",
             ("tests/test_kda_prefill_flashkdapro.py", "--phase=dispatch"), 3600, "markers"),
        Case("flashkda-model-tp", "prefill", ("tests/test_kda_prefill_flashkdapro.py",
             "--phase=caselist", "--tp=1,2,4,8,16,32"), 1800, "markers"),
        Case("flashqla-canonical", "prefill",
             ("scripts/prefill/flashqla/e2e_acc_full.py",), 3600),
        Case("flashqla-model-tp", "prefill",
             ("tests/test_op_forge_prefill.py", "--state-dtype=both"), 2400, "markers",
             lists=model_lists("prefill", "gdn"), sample_rows=2),
        Case("real-gate-kimi-prefill", "prefill",
             ("test_kimi_k3_real_gate_prefill.py",), 1800, "pytest"),
        Case("real-gate-qwen-prefill", "prefill",
             ("test_qwen38_real_gate_prefill.py",), 1800, "pytest"),
    ])
    for mode, extra in (("device", ("--kda-exact-b1-cu",)),
                        ("trusted", ("--kda-trusted-host-offsets",))):
        result.append(Case(
            f"kda-model-tp-serving-{mode}", "prefill",
            ("scripts/prefill/generalized_prefill_replay.py", "--family=kda",
             "--mode=accuracy", "--reference=fla", "--kda-indexed-state", *extra),
            2400, "jsonl", lists=model_lists("prefill", "kda"), sample_rows=2))
    result.append(Case("kda-prefill-tc02", "prefill",
                       ("test_kda_prefill_tc02.py",), 1800, "pytest", boards=("ZW-M890P",)))
    result.append(Case("kda-prefill-tc02-conv", "prefill",
                       ("test_kda_prefill_tc02_conv_fwd.py",), 600, "pytest", boards=("ZW-M890P",)))
    return [case for case in result if board is None or board in case.boards]
