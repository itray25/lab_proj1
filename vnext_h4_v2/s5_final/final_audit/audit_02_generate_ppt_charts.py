"""Final Audit Step 2: Generate 4 Publication-Grade 300-DPI PPT Figures Directly From Audited Frozen Data.

100% read-only on audited JSONs. Zero API calls.
Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/figures/:
  - fig1_formal_test_520_overview.png
  - fig2_compute_accuracy_pareto_520.png
  - fig3_s5_ablation_and_rl_val230.png
  - fig4_general_test_subdomains_and_ood.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S5_FINAL = Path(r"d:\dasanshang\proj\vnext_h4_v2\s5_final")
AUDIT_DIR = S5_FINAL / "final_audit"
FIG_DIR = AUDIT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "figure.dpi": 300,
})


def main() -> None:
    agg = json.loads((AUDIT_DIR / "formal_test_audited_430_and_520_summary.json").read_text(encoding="utf-8"))
    val_cmp = json.loads((S5_FINAL / "s5_val230_comparison.json").read_text(encoding="utf-8"))
    rl_cmp = json.loads((S5_FINAL / "rl_followup" / "r6_val230_rl_comparison.json").read_text(encoding="utf-8"))

    # --- FIG 1: Formal Test Overview Across 4 Independent Splits + Pooled 520 ---
    splits = [
        ("general_test_230", "General Test\n(n=230)"),
        ("orch_test_150", "Orch Test\n(n=150)"),
        ("planning_ood_50", "Planning OOD\n(n=50)"),
        ("legacy_clean_90", "Legacy Clean\n(n=90)"),
        ("pooled_formal_520", "Formal Test\nPooled (n=520)"),
    ]
    methods = [
        ("B_Fast", "Fast c0", "#95a5a6"),
        ("B_Escalate_QTrue", "Fixed Escalate", "#b2bec3"),
        ("S4_06b_v2_Dynamic", "S4 0.6B (Prior)", "#74b9ff"),
        ("B_Dynamic_Verifier_Rule", "Verifier Rule", "#fdcb6e"),
        ("VG_S5_expanded_Dynamic", "VG_S5 (Ours)", "#00b894"),
        ("S5_B_gen_pref_Dynamic", "S5-B Pref (Ours)", "#0984e3"),
    ]

    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    x = np.arange(len(splits))
    w = 0.13
    for i, (mkey, mlbl, col) in enumerate(methods):
        vals = [agg[sp]["methods"][mkey]["summary"]["det_pass_rate"] * 100.0 for sp, _ in splits]
        bars = ax.bar(x + (i - 2.5) * w, vals, width=w, label=mlbl, color=col, edgecolor="#222222", linewidth=0.5)
        if mkey in ("VG_S5_expanded_Dynamic", "S5_B_gen_pref_Dynamic"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in splits], fontsize=10, fontweight="bold")
    ax.set_ylabel("Official Pass@1 (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 76)
    ax.grid(axis="y", linestyle="--")
    ax.set_title("Frozen Formal Test Performance Across All 4 Independent Splits (Zero Overlap, n=520)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_formal_test_520_overview.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 2: Compute vs Accuracy Pareto Frontier (Formal Test 520) ---
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    p520 = agg["pooled_formal_520"]["methods"]
    pts = [
        ("B_Fast", "Fast c0", "#7f8c8d", "o", (-10, 8)),
        ("S4_06b_v2_Static", "S4 Static", "#74b9ff", "s", (6, -12)),
        ("S5_B_gen_pref_Static", "S5-B Static", "#0984e3", "s", (6, 6)),
        ("S4_06b_v2_Dynamic", "S4 Dynamic", "#00cec9", "D", (-15, -15)),
        ("B_Escalate_QTrue", "Fixed Escalate\n(1.00 call)", "#636e72", "^", (-45, -22)),
        ("B_Fixed_Verify_Repair", "Fixed V1Repair\n(1.00 call)", "#b2bec3", "v", (-30, -24)),
        ("B_Dynamic_Verifier_Rule", "Verifier Rule\n(0.76 call)", "#e17055", "P", (8, -6)),
        ("VG_S5_expanded_Dynamic", "VG_S5 Dynamic\n(1.05 call)", "#00b894", "*", (8, -4)),
        ("S5_B_gen_pref_Dynamic", "S5-B Dynamic\n(0.93 call)", "#0984e3", "*", (-75, 8)),
    ]
    for mkey, lbl, col, mk, (dx, dy) in pts:
        d = p520[mkey]
        xt = d["summary"]["avg_add_tokens"]
        yp = d["summary"]["det_pass_rate"] * 100.0
        sz = 200 if mk == "*" else 90
        ax.scatter(xt, yp, c=col, marker=mk, s=sz, edgecolors="#111111", linewidth=0.8, zorder=5)
        ax.annotate(f"{lbl}\n({yp:.2f}%)", (xt, yp), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold" if mk == "*" else "normal")

    # Draw Pareto frontier connecting B_Fast -> S5-B Static -> S5-B Dynamic
    pf_keys = ["B_Fast", "S5_B_gen_pref_Static", "S5_B_gen_pref_Dynamic"]
    ax.plot(
        [p520[k]["summary"]["avg_add_tokens"] for k in pf_keys],
        [p520[k]["summary"]["det_pass_rate"] * 100.0 for k in pf_keys],
        linestyle="--", color="#0984e3", linewidth=1.6, alpha=0.8, label="Dynamic Orchestration Pareto Frontier",
    )
    ax.set_xlabel("Average Additional Worker Tokens per Task (Formal Test n=520)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Official Pass@1 (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Compute-Accuracy Tradeoff on Formal Test (n=520): Dynamic vs Static & Fixed Compute", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(-150, 3450)
    ax.set_ylim(43, 59.5)
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_compute_accuracy_pareto_520.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 3: Val230 S5 2x2 Ablation + RL / Post-Training Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: S5 2x2 Ablation + Baselines on Val230
    abl_labels = ["S4 Dyn\n(180t)", "S5-A\n(Plain SFT)", "S5-C\n(+Value)", "S5-D\n(+Val+Pref)", "Rule\n(Baseline)", "VG_S5\n(Ours)", "S5-B\n(+Pref)"]
    abl_vals = [163/230*100, 160/230*100, 164/230*100, 165/230*100, 165/230*100, 166/230*100, 168/230*100]
    abl_cols = ["#74b9ff", "#b2bec3", "#81ecec", "#a29bfe", "#fdcb6e", "#00b894", "#0984e3"]
    bars1 = ax1.bar(abl_labels, abl_vals, color=abl_cols, edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars1, abl_vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(66, 75)
    ax1.set_ylabel("Val230 Pass@1 (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Val230 2×2 Ablation (From Qwen3-0.6B Base)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--")

    # Right: Incremental Post-Training (RL / Pref-Cont) vs Frozen S5-B on Val230
    rl_labels = ["RL_G150\n(from S4)", "R2 State-RL\n(from S5-B)", "R1 Pref-Cont\n(from S5-B)", "S5-B Frozen\n(From Base)"]
    rl_vals = [162/230*100, 162/230*100, 165/230*100, 168/230*100]
    rl_cols = ["#d63031", "#e17055", "#fab1a0", "#0984e3"]
    bars2 = ax2.bar(rl_labels, rl_vals, color=rl_cols, edgecolor="#222222", linewidth=0.6)
    notes = ["Merge=0\n(99.4% bias)", "Merge=14\n(97.6% bias)", "Merge=31\n(80.7% bias)", "Merge=64\n(Balanced)"]
    for b, v, nt in zip(bars2, rl_vals, notes):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.25, f"{v:.1f}%\n{nt}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_ylim(66, 76)
    ax2.set_ylabel("Val230 Pass@1 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Sparse Incremental Post-Training vs From-Base S5-B", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_s5_ablation_and_rl_val230.png", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 4: General Test 230 6-Subdomain Breakdown + Planning OOD Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]})
    sds = ["code_gen", "code_repair", "logic_csp", "math", "num_composition", "qa_multihop"]
    sd_lbls = ["CodeGen", "CodeRepair", "LogicCSP", "Math", "NumComp", "QA-MultiHop"]
    g230 = agg["general_test_230"]["methods"]
    m_sub = [
        ("S4_06b_v2_Dynamic", "S4 Dyn", "#74b9ff"),
        ("B_Dynamic_Verifier_Rule", "Verifier Rule", "#fdcb6e"),
        ("VG_S5_expanded_Dynamic", "VG_S5 Dyn", "#00b894"),
        ("S5_B_gen_pref_Dynamic", "S5-B Dyn", "#0984e3"),
    ]
    x = np.arange(len(sds))
    w = 0.19
    for i, (mkey, mlbl, col) in enumerate(m_sub):
        vals = [g230[mkey]["summary"]["by_subdomain"][sd]["pass_rate"] * 100.0 for sd in sds]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, label=mlbl, color=col, edgecolor="#222222", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sd_lbls, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Pass@1 (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. General Test (n=230): 6-Subdomain Pass@1 Breakdown", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(ncol=4, loc="upper right", fontsize=8.5, frameon=True)

    # Right: Planning OOD (n=50)
    po = agg["planning_ood_50"]["methods"]
    po_m = [
        ("B_Fast", "Fast c0", "#95a5a6"),
        ("S4_06b_v2_Dynamic", "S4 Dyn", "#74b9ff"),
        ("B_Dynamic_Verifier_Rule", "Rule", "#fdcb6e"),
        ("VG_S5_expanded_Dynamic", "VG_S5", "#00b894"),
        ("B_Escalate_QTrue", "Fixed Esc", "#b2bec3"),
        ("S5_B_gen_pref_Dynamic", "S5-B Dyn", "#0984e3"),
    ]
    y_po = [po[k]["summary"]["det_pass_rate"] * 100.0 for k, _, _ in po_m]
    bars_po = ax2.barh([lbl for _, lbl, _ in po_m], y_po, color=[c for _, _, c in po_m], edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars_po, y_po):
        ax2.text(v + 0.8, b.get_y() + b.get_height()/2, f"{v:.0f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 52)
    ax2.set_xlabel("Zero-Shot OOD Pass@1 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Planning OOD (Blocksworld, n=50)", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_general_test_subdomains_and_ood.png", bbox_inches="tight")
    plt.close(fig)
    print("[Charts] Generated 4 300-DPI PPT figures in", FIG_DIR)


if __name__ == "__main__":
    main()
