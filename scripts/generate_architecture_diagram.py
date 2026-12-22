"""Generate a publication-quality PNG architecture diagram for Leakage-Aware CBM-RAG v2."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def _box(ax, x, y, w, h, title, lines, header_color, bg_color="#ffffff", border_color="#cbd5e1", title_fs=9.5, body_fs=7.6, lw=1.3):
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.003,rounding_size=0.010",
        facecolor=bg_color, edgecolor=border_color, linewidth=lw, zorder=2
    )
    ax.add_patch(outer)
    hdr_h = min(0.048, h * 0.34)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.003,rounding_size=0.009",
        facecolor=header_color, edgecolor=header_color, linewidth=0.5, zorder=3
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - hdr_h / 2, title,
        ha="center", va="center", color="white",
        fontsize=title_fs, fontweight="bold", zorder=4
    )
    body_top = y + h - hdr_h - 0.018
    step = (h - hdr_h - 0.022) / max(1, len(lines))
    for i, ln in enumerate(lines):
        ax.text(
            x + 0.012, body_top - i * step, ln,
            ha="left", va="top", color="#1e293b",
            fontsize=body_fs, zorder=4
        )


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=1
    )
    ax.add_patch(arr)


def build_diagram(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    # Title
    ax.text(
        0.5, 0.955,
        "Leakage-Aware CBM-RAG v2 (Context-Based Memory RAG)",
        ha="center", va="center", fontsize=20, fontweight="bold", color="#0f172a"
    )
    ax.text(
        0.5, 0.916,
        "Full Privacy-Governed Clinical AI Architecture on MIMIC-IV v3.1 & MIMIC-IV-Note",
        ha="center", va="center", fontsize=11.5, color="#475569"
    )

    # TOP BAND: OFFLINE PIPELINE
    top_band = FancyBboxPatch(
        (0.02, 0.565), 0.96, 0.31,
        boxstyle="round,pad=0.005,rounding_size=0.014",
        facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=1.2, zorder=0
    )
    ax.add_patch(top_band)
    top_lbl = FancyBboxPatch(
        (0.032, 0.858), 0.36, 0.034,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#1e293b", edgecolor="#1e293b", zorder=3
    )
    ax.add_patch(top_lbl)
    ax.text(0.212, 0.875, "OFFLINE PIPELINE  (Data, Indexing & Risk Model)", ha="center", va="center",
            color="white", fontsize=8.8, fontweight="bold", zorder=4)

    _box(ax, 0.04, 0.635, 0.19, 0.17, "MIMIC-IV v3.1 & Note",
         ["• 35 / 35 CSV.gz Files", "• hosp (22) | icu (9) | note (4)", "• 100,163 Longitudinal Pts", "• 422,739 Admissions"],
         "#334155")
    _box(ax, 0.27, 0.635, 0.19, 0.17, "Patient-Level Split",
         ["• 70% Train | 15% Val | 15% Test", "• Strict disjoint subject_id", "• 6.8M Memory Chunks", "• 29 Clinical Sections"],
         "#2563eb")
    _box(ax, 0.505, 0.72, 0.20, 0.12, "SQLite Governance Store",
         ["• short_term / long_term tiers", "• ICD Sensitivity & Role ACLs", "• chunk_offsets.sqlite"],
         "#0d9488", title_fs=9.0, body_fs=7.4)
    _box(ax, 0.505, 0.585, 0.20, 0.115, "Local Embedder & FAISS",
         ["• BAAI/bge-base-en-v1.5 (768-d)", "• cbm_faiss.index (Offline)", "• Resumable emb_shards/"],
         "#4f46e5", title_fs=9.0, body_fs=7.4)
    _box(ax, 0.745, 0.635, 0.215, 0.17, "Hard-Negative Mining & Model A",
         ["• 5,290 Cross-Patient Collisions", "• mean cosine_sim = 0.8358", "• LogisticRegression (AUC=1.0)", "• Tuned τ* = 0.05 (leakage_detector)"],
         "#d97706", title_fs=8.8)

    _arrow(ax, 0.238, 0.72, 0.262, 0.72)
    _arrow(ax, 0.468, 0.745, 0.497, 0.78)
    _arrow(ax, 0.468, 0.695, 0.497, 0.642)
    _arrow(ax, 0.713, 0.775, 0.737, 0.735)
    _arrow(ax, 0.713, 0.642, 0.737, 0.695)

    # BOTTOM BAND: ONLINE 7-STAGE PIPELINE
    bot_band = FancyBboxPatch(
        (0.02, 0.095), 0.96, 0.43,
        boxstyle="round,pad=0.005,rounding_size=0.014",
        facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2, zorder=0
    )
    ax.add_patch(bot_band)
    bot_lbl = FancyBboxPatch(
        (0.032, 0.508), 0.44, 0.034,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#0f172a", edgecolor="#0f172a", zorder=3
    )
    ax.add_patch(bot_lbl)
    ax.text(0.252, 0.525, "ONLINE 7-STAGE INFERENCE  (FastAPI + Local Ollama MedGemma 4B)", ha="center", va="center",
            color="white", fontsize=8.8, fontweight="bold", zorder=4)

    # Stages 1..6 + Outcomes
    _box(ax, 0.035, 0.255, 0.11, 0.19, "1. User Query",
         ["• query text", "• user_role", "• session_id", "• BTG flag"],
         "#475569", title_fs=8.5, body_fs=7.2)
    _box(ax, 0.163, 0.255, 0.115, 0.19, "2. Preprocess",
         ["• Scrub 3rd-", "  party IDs", "• Validate BTG", "  justification"],
         "#475569", title_fs=8.5, body_fs=7.2)
    _box(ax, 0.296, 0.255, 0.125, 0.19, "3. CBM & Risk",
         ["• short/long-term", "  memory tiers", "• Cross-session", "  decay tracker"],
         "#0d9488", title_fs=8.5, body_fs=7.2)
    _box(ax, 0.439, 0.235, 0.165, 0.23, "4. Leakage-Aware Gate",
         ["4a. SQLite ACL + BTG", "4b. FAISS Search", "4c. Model A (r < τ*)", "4d. Span Redaction", "    & Reranking"],
         "#1e3a8a", bg_color="#eff6ff", border_color="#1e3a8a", lw=2.0, title_fs=8.6, body_fs=7.3)
    _box(ax, 0.622, 0.255, 0.118, 0.19, "5. Local LLM",
         ["• MedGemma 4B", "  (Ollama offline)", "• Role-adaptive", "  MD/Nurse/Pt"],
         "#4f46e5", title_fs=8.5, body_fs=7.2)
    _box(ax, 0.758, 0.245, 0.118, 0.21, "6. Auditor",
         ["• Proxy-drug", "  HIV/Psych guard", "• Grounding score", "• Citation & risk"],
         "#0284c7", title_fs=8.5, body_fs=7.2)

    # Outcomes (Stage 7)
    ans = FancyBboxPatch((0.892, 0.365), 0.075, 0.095,
                         boxstyle="round,pad=0.005,rounding_size=0.010",
                         facecolor="#16a34a", edgecolor="#15803d", linewidth=1.3, zorder=3)
    ax.add_patch(ans)
    ax.text(0.9295, 0.427, "ANSWERED", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(0.9295, 0.394, "Full or Redacted\n+ Citations", ha="center", va="center", color="#ecfdf5", fontsize=6.4, zorder=4)

    blk = FancyBboxPatch((0.892, 0.24), 0.075, 0.095,
                         boxstyle="round,pad=0.005,rounding_size=0.010",
                         facecolor="#dc2626", edgecolor="#b91c1c", linewidth=1.3, zorder=3)
    ax.add_patch(blk)
    ax.text(0.9295, 0.302, "ABSTAINED", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(0.9295, 0.269, "Safe Refusal\n+ Audit Alert", ha="center", va="center", color="#fef2f2", fontsize=6.4, zorder=4)

    # Horizontal arrows between stages
    _arrow(ax, 0.146, 0.35, 0.161, 0.35, lw=1.6)
    _arrow(ax, 0.279, 0.35, 0.294, 0.35, lw=1.6)
    _arrow(ax, 0.422, 0.35, 0.437, 0.35, lw=1.6)
    _arrow(ax, 0.605, 0.35, 0.620, 0.35, lw=1.6)
    _arrow(ax, 0.741, 0.35, 0.756, 0.35, lw=1.6)
    _arrow(ax, 0.877, 0.38, 0.890, 0.405, color="#16a34a", lw=1.6)
    _arrow(ax, 0.877, 0.32, 0.890, 0.292, color="#dc2626", lw=1.6)

    # Cross-band connectors (FAISS + Model A -> Stage 4)
    _arrow(ax, 0.605, 0.580, 0.522, 0.472, color="#4f46e5", ls="--", lw=1.6)
    _arrow(ax, 0.852, 0.630, 0.562, 0.472, color="#d97706", ls="-", lw=1.6, rad=-0.08)

    # Immutable SQLite Compliance Audit Log bar
    audit_bar = FancyBboxPatch(
        (0.163, 0.12), 0.804, 0.062,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.3, zorder=2
    )
    ax.add_patch(audit_bar)
    ax.text(
        0.565, 0.151,
        "Immutable SQLite Compliance Audit Log  (audit_log.sqlite)  •  GET /audit/logs  •  High-Priority Break-the-Glass Alerts",
        ha="center", va="center", color="#78350f", fontsize=8.5, fontweight="bold", zorder=3
    )
    for ax_x in (0.220, 0.521, 0.817, 0.929):
        _arrow(ax, ax_x, 0.236, ax_x, 0.188, color="#d97706", ls="--", lw=1.2)

    # Footer strip
    footer = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.048,
        boxstyle="round,pad=0.003,rounding_size=0.008",
        facecolor="#0f172a", edgecolor="#0f172a", zorder=2
    )
    ax.add_patch(footer)
    ax.text(
        0.5, 0.044,
        "Test Split (15,025 unseen pts):  UDR = 0.0%  |  Sensitive Exposure = 0.0%  |  Multi-Turn Leak = 0.0%  |  "
        "Recall@k = 100%  |  FBR = 0.0%  |  20/20 Tests Pass  |  100% Local",
        ha="center", va="center", color="#f8fafc", fontsize=7.8, fontweight="bold", zorder=3
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    build_diagram(Path("./results/project_architecture_v2.png"))
    print("Saved results/project_architecture_v2.png")
