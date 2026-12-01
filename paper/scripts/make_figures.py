"""Generate publication figures for the unlearning paper (no book text)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Academic styling
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "Run 2": "#1f77b4",
    "Run 4": "#d62728",
    "Run 5": "#2ca02c",
    "Run 6": "#9467bd",
    "Base": "#7f7f7f",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def step_forget_ce(history: list[dict]) -> tuple[list[int], list[float]]:
    steps, vals = [], []
    for h in history:
        if "checkpoint_eval" in h:
            continue
        if "forget_ce" in h and "step" in h:
            steps.append(int(h["step"]))
            vals.append(float(h["forget_ce"]))
    return steps, vals


def checkpoint_series(history: list[dict]) -> dict[str, list[float]]:
    steps, ce, ent, ppl = [], [], [], []
    for h in history:
        if "checkpoint_eval" not in h:
            continue
        cev = h["checkpoint_eval"]
        fe = cev.get("forget_eval") or {}
        steps.append(int(cev["global_step"]))
        ce.append(float(fe["mean_ce"]))
        ent.append(float(cev.get("mean_forget_entropy_sample", fe.get("mean_entropy"))))
        ppl.append(
            float(
                cev.get("abs_ppl_change_pct")
                or cev.get("heldout_retain_ppl_increase_pct")
                or 0.0
            )
        )
    return {"steps": steps, "ce": ce, "H": ent, "abs_ppl": ppl}


def build_trajectories() -> dict:
    run2 = load_json(ROOT / "outputs/run_3_archive/metrics/unlearn_history.json")
    run4 = load_json(ROOT / "outputs/run_4_archive/metrics/unlearn_history.json")
    run5 = load_json(ROOT / "outputs/run_5_archive/metrics/unlearn_history.json")
    run6 = load_json(ROOT / "outputs/metrics/unlearn_history.json")

    r2_steps, r2_ce = step_forget_ce(run2["history"])
    r4_steps, r4_ce = step_forget_ce(run4["history"])
    r5_steps, r5_ce = step_forget_ce(run5["history"])
    r5_ck = checkpoint_series(run5["history"])
    r6_ck = checkpoint_series(run6["history"])

    # Run 4 epoch-end full-split evals (map epoch -> step = 5*epoch)
    r4_epoch = run4.get("epoch_trajectory_summary") or []
    r4_e_steps = [int(e["epoch"]) * 5 for e in r4_epoch]
    r4_e_ce = [float(e["forget_ce"]) for e in r4_epoch]
    r4_e_H = [float(e["forget_entropy_sample"]) for e in r4_epoch]
    r4_e_ppl = [float(e["abs_ppl_change_pct"]) for e in r4_epoch]

    # Run 2 only has finals for H / |ΔPPL|
    r2_final_step = max(r2_steps) if r2_steps else 15
    r2_final_H = float(run2["final_forget"]["mean_entropy"])
    r2_final_ppl = abs(float(run2["stop_reason"]["heldout_retain_ppl_increase_pct"]))

    # Baseline CE from pre comparison
    base_ce = 2.608485605981615

    out = {
        "baseline_forget_ce": base_ce,
        "abort_entropy_floor": 1.85,
        "run2": {
            "step_ce": {"steps": r2_steps, "ce": r2_ce},
            "final": {
                "step": r2_final_step,
                "ce": float(run2["final_forget"]["mean_ce"]),
                "H": r2_final_H,
                "abs_ppl": r2_final_ppl,
            },
        },
        "run4": {
            "step_ce": {"steps": r4_steps, "ce": r4_ce},
            "epoch_eval": {
                "steps": r4_e_steps,
                "ce": r4_e_ce,
                "H": r4_e_H,
                "abs_ppl": r4_e_ppl,
            },
            "final": {
                "ce": float(run4["final_forget"]["mean_ce"]),
                "H": float(run4["final_forget"]["mean_entropy"]),
                "abs_ppl": 812.8589231424805,
            },
        },
        "run5": {
            "step_ce": {"steps": r5_steps, "ce": r5_ce},
            "checkpoint": r5_ck,
            "rollback": {"from_step": 21, "to_step": 20},
            "restored": run5.get("last_healthy_meta"),
        },
        "run6": {
            "checkpoint": r6_ck,
            "rollback": {"from_step": 24, "to_step": 20},
            "restored": run6.get("last_healthy_meta"),
        },
        "pareto": [
            {
                "label": "Base",
                "mia_delta": 1.6962066822581816,
                "abs_ppl": 0.0,
                "forget_H": 2.3931614690356784,
                "fluent": True,
                "trigram_rep": 0.0,
            },
            {
                "label": "Run 2",
                "mia_delta": 0.5644811259375677,
                "abs_ppl": 44.40529712480708,
                "forget_H": float(run2["final_forget"]["mean_entropy"]),
                "fluent": True,
                "trigram_rep": 0.004,
            },
            {
                "label": "Run 4",
                "mia_delta": -11.738836235470245,
                "abs_ppl": 812.8589231424805,
                "forget_H": float(run4["final_forget"]["mean_entropy"]),
                "fluent": False,
                "trigram_rep": 1.0,
            },
            {
                "label": "Run 5",
                "mia_delta": 0.8188905980851917,
                "abs_ppl": 15.622313124476221,
                "forget_H": float(run5["final_forget"]["mean_entropy"]),
                "fluent": True,
                "trigram_rep": 0.005,
            },
            {
                "label": "Run 6",
                "mia_delta": 2.113920225037469,
                "abs_ppl": 16.962052700374862,
                "forget_H": float(run6["final_forget"]["mean_entropy"]),
                "fluent": True,
                "trigram_rep": 0.0,
            },
        ],
    }
    (DATA_DIR / "figure_source.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    return out


def fig1_trajectories(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), constrained_layout=True)

    # --- (a) Forget CE ---
    ax = axes[0]
    ax.axhline(data["baseline_forget_ce"], color=COLORS["Base"], ls=":", lw=1.0, label="Base CE")
    ax.plot(
        data["run2"]["step_ce"]["steps"],
        data["run2"]["step_ce"]["ce"],
        color=COLORS["Run 2"],
        marker="o",
        ms=3.5,
        lw=1.3,
        label="Run 2",
    )
    ax.plot(
        data["run4"]["step_ce"]["steps"],
        data["run4"]["step_ce"]["ce"],
        color=COLORS["Run 4"],
        marker="s",
        ms=3.5,
        lw=1.3,
        label="Run 4",
    )
    ax.plot(
        data["run5"]["step_ce"]["steps"],
        data["run5"]["step_ce"]["ce"],
        color=COLORS["Run 5"],
        marker="^",
        ms=3.5,
        lw=1.3,
        label="Run 5",
    )
    ax.plot(
        data["run6"]["checkpoint"]["steps"],
        data["run6"]["checkpoint"]["ce"],
        color=COLORS["Run 6"],
        marker="D",
        ms=4.0,
        lw=1.3,
        label="Run 6 (eval)",
    )
    # Restored finals
    ax.scatter(
        [data["run5"]["rollback"]["to_step"]],
        [float(data["run5"]["restored"]["forget_ce"])],
        color=COLORS["Run 5"],
        s=55,
        zorder=5,
        edgecolors="black",
        linewidths=0.6,
    )
    ax.scatter(
        [data["run6"]["rollback"]["to_step"]],
        [float(data["run6"]["restored"]["forget_ce"])],
        color=COLORS["Run 6"],
        s=55,
        zorder=5,
        edgecolors="black",
        linewidths=0.6,
    )
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Forget cross-entropy")
    ax.set_title("(a) Forget CE")
    ax.set_ylim(0, 45)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)

    # Inset: zoom low-CE band so Runs 2/5/6 are readable
    axins = ax.inset_axes([0.38, 0.38, 0.58, 0.45])
    axins.axhline(data["baseline_forget_ce"], color=COLORS["Base"], ls=":", lw=0.9)
    axins.plot(
        data["run2"]["step_ce"]["steps"],
        data["run2"]["step_ce"]["ce"],
        color=COLORS["Run 2"],
        marker="o",
        ms=2.5,
        lw=1.1,
    )
    axins.plot(
        data["run5"]["step_ce"]["steps"],
        data["run5"]["step_ce"]["ce"],
        color=COLORS["Run 5"],
        marker="^",
        ms=2.5,
        lw=1.1,
    )
    axins.plot(
        data["run6"]["checkpoint"]["steps"],
        data["run6"]["checkpoint"]["ce"],
        color=COLORS["Run 6"],
        marker="D",
        ms=3.0,
        lw=1.1,
    )
    axins.set_xlim(0, 25)
    axins.set_ylim(2.3, 5.3)
    axins.set_xticks([0, 10, 20])
    axins.tick_params(labelsize=7)
    ax.indicate_inset_zoom(axins, edgecolor="0.4")

    # --- (b) Forget entropy H ---
    ax = axes[1]
    ax.axhline(1.85, color="#c0392b", ls="--", lw=1.2, label=r"Abort $H=1.85$")
    # Run 2 final only
    ax.scatter(
        [data["run2"]["final"]["step"]],
        [data["run2"]["final"]["H"]],
        color=COLORS["Run 2"],
        marker="o",
        s=45,
        zorder=4,
        label="Run 2 (final)",
    )
    ax.plot(
        data["run4"]["epoch_eval"]["steps"],
        data["run4"]["epoch_eval"]["H"],
        color=COLORS["Run 4"],
        marker="s",
        ms=4.5,
        lw=1.3,
        label="Run 4 (epoch)",
    )
    ax.plot(
        data["run5"]["checkpoint"]["steps"],
        data["run5"]["checkpoint"]["H"],
        color=COLORS["Run 5"],
        marker="^",
        ms=4.5,
        lw=1.3,
        label="Run 5",
    )
    ax.plot(
        data["run6"]["checkpoint"]["steps"],
        data["run6"]["checkpoint"]["H"],
        color=COLORS["Run 6"],
        marker="D",
        ms=4.5,
        lw=1.3,
        label="Run 6",
    )
    # Rollback markers
    r5_from, r5_to = data["run5"]["rollback"]["from_step"], data["run5"]["rollback"]["to_step"]
    r5_H_from = data["run5"]["checkpoint"]["H"][
        data["run5"]["checkpoint"]["steps"].index(r5_from)
    ]
    r5_H_to = float(data["run5"]["restored"]["mean_forget_entropy_sample"])
    ax.annotate(
        "",
        xy=(r5_to, r5_H_to),
        xytext=(r5_from, r5_H_from),
        arrowprops=dict(arrowstyle="->", color=COLORS["Run 5"], lw=1.4),
    )
    ax.text(
        r5_from + 0.3,
        r5_H_from - 0.12,
        r"R5: $21\!\to\!20$",
        color=COLORS["Run 5"],
        fontsize=7.5,
    )

    r6_from, r6_to = data["run6"]["rollback"]["from_step"], data["run6"]["rollback"]["to_step"]
    r6_H_from = data["run6"]["checkpoint"]["H"][
        data["run6"]["checkpoint"]["steps"].index(r6_from)
    ]
    r6_H_to = float(data["run6"]["restored"]["mean_forget_entropy_sample"])
    ax.annotate(
        "",
        xy=(r6_to, r6_H_to),
        xytext=(r6_from, r6_H_from),
        arrowprops=dict(arrowstyle="->", color=COLORS["Run 6"], lw=1.4),
    )
    ax.text(
        r6_from - 7.5,
        r6_H_from - 0.14,
        r"R6: $24\!\to\!20$",
        color=COLORS["Run 6"],
        fontsize=7.5,
    )

    ax.set_xlabel("Optimizer step")
    ax.set_ylabel(r"Forget token entropy $H$ (nats)")
    ax.set_title("(b) Forget entropy $H$")
    ax.set_ylim(0.9, 2.6)
    ax.legend(loc="lower left", frameon=False, handlelength=1.6)

    # --- (c) |ΔPPL|% ---
    ax = axes[2]
    ax.axhline(20.0, color="#c0392b", ls="--", lw=1.0, alpha=0.85, label=r"Soft band $20\%$")
    ax.scatter(
        [data["run2"]["final"]["step"]],
        [data["run2"]["final"]["abs_ppl"]],
        color=COLORS["Run 2"],
        marker="o",
        s=45,
        zorder=4,
        label="Run 2 (final)",
    )
    ax.plot(
        data["run4"]["epoch_eval"]["steps"],
        data["run4"]["epoch_eval"]["abs_ppl"],
        color=COLORS["Run 4"],
        marker="s",
        ms=4.5,
        lw=1.3,
        label="Run 4 (epoch)",
    )
    ax.plot(
        data["run5"]["checkpoint"]["steps"],
        data["run5"]["checkpoint"]["abs_ppl"],
        color=COLORS["Run 5"],
        marker="^",
        ms=4.5,
        lw=1.3,
        label="Run 5",
    )
    ax.plot(
        data["run6"]["checkpoint"]["steps"],
        data["run6"]["checkpoint"]["abs_ppl"],
        color=COLORS["Run 6"],
        marker="D",
        ms=4.5,
        lw=1.3,
        label="Run 6",
    )
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel(r"Retain $|\Delta\mathrm{PPL}|$ (%)")
    ax.set_title(r"(c) Held-out retain $|\Delta\mathrm{PPL}|\%$")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1200)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)

    out = FIG_DIR / "fig1_trajectories.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_trajectories.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig2_pareto(data: dict) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig, ax = plt.subplots(figsize=(6.0, 4.4), constrained_layout=True)

    # Safe calibration envelope
    safe = Rectangle(
        (-0.5, 0.0),
        3.2,
        20.0,
        facecolor="#2ca02c",
        alpha=0.10,
        edgecolor="#2ca02c",
        linewidth=1.0,
        linestyle="--",
        label=r"Safe band ($|\Delta\mathrm{PPL}|\leq 20\%$)",
        zorder=0,
    )
    ax.add_patch(safe)

    # Collapse region annotation (Run 4)
    collapse = FancyBboxPatch(
        (-13.5, 200),
        8.0,
        700,
        boxstyle="round,pad=0.02,rounding_size=20",
        facecolor="#d62728",
        alpha=0.08,
        edgecolor="#d62728",
        linewidth=1.0,
        linestyle=":",
        zorder=0,
    )
    ax.add_patch(collapse)
    ax.text(
        -11.7,
        500,
        "Run 4 collapse\n(token-loop failure)",
        color="#a01818",
        fontsize=8.5,
        ha="center",
        va="center",
    )

    markers = {"Base": "X", "Run 2": "o", "Run 4": "s", "Run 5": "^", "Run 6": "D"}
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=1.15, vmax=2.45)

    for pt in data["pareto"]:
        lab = pt["label"]
        y = 0.35 if pt["abs_ppl"] == 0 else pt["abs_ppl"]
        # Marker area: fluent points larger; collapse smaller + hollow edge weight
        size = 220 if pt["fluent"] else 140
        size = size * (0.55 + 0.45 * ((pt["forget_H"] - 1.15) / (2.45 - 1.15)))
        edge = "black" if pt["fluent"] else "#7f0000"
        lw = 0.6 if pt["fluent"] else 1.2
        ax.scatter(
            pt["mia_delta"],
            y,
            s=size,
            marker=markers[lab],
            c=[pt["forget_H"]],
            cmap=cmap,
            norm=norm,
            edgecolors=edge,
            linewidths=lw,
            zorder=3,
            label=lab,
        )
        offsets = {
            "Base": (10, -14),
            "Run 2": (10, 8),
            "Run 4": (10, -20),
            "Run 5": (10, -16),
            "Run 6": (10, 10),
        }
        dx, dy = offsets[lab]
        ax.annotate(
            lab,
            (pt["mia_delta"], y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            color="#222222",
        )

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Forget entropy $H$ (nats)")

    ax.axvline(0.0, color="#555555", ls=":", lw=0.9, alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlim(-14.5, 3.5)
    ax.set_ylim(0.3, 1500)
    ax.set_xlabel(r"Post-MIA $\Delta$ (Control CE $-$ Forget CE)")
    ax.set_ylabel(r"Retain $|\Delta\mathrm{PPL}|$ (%)")
    ax.set_title(r"Empirical Pareto frontier (marker size $\propto$ fluency/$H$)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    ax.text(
        0.98,
        0.08,
        r"Ideal: $\Delta\!\approx\!0$, $|\Delta\mathrm{PPL}|$ small",
        fontsize=7.5,
        color="#333333",
        ha="right",
        transform=ax.transAxes,
    )

    out = FIG_DIR / "fig2_pareto.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_pareto.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    data = build_trajectories()
    fig1_trajectories(data)
    fig2_pareto(data)


if __name__ == "__main__":
    main()
