"""Generate publication-quality 300 DPI figures (Vietnamese labels) for the report."""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

from src.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR, SEED
from src.noise_engine import (
    add_blur_and_pixel_noise,
    add_promo_banner,
    add_random_occlusion,
    compute_image_quality_cues,
    make_missing_image,
)

# Clean academic styling with full Vietnamese Unicode support
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

MODEL_DISPLAY = {
    "M1_TFIDF_LogReg": "TF-IDF + LogReg",
    "M2_Text_Only": "CLIP Text-Only",
    "M3_Image_Only": "CLIP Image-Only",
    "M4_Naive_Fusion": "Naive Fusion (BCE)",
    "M4b_Naive_Fusion_NoiseAug": "Naive Fusion (+NoiseAug)",
    "M5_Abl_GateOnly": "Ablation: Gate-Only",
    "M6_Abl_NAM_NoSCE": "Ablation: NAM-PM (No SCE)",
    "M7_NAM_PM_Full": "NAM-PM (Đề xuất)",
}

MODEL_COLORS = {
    "M1_TFIDF_LogReg": "#8c8c8c",
    "M2_Text_Only": "#4c78a8",
    "M3_Image_Only": "#f58518",
    "M4_Naive_Fusion": "#e45756",
    "M4b_Naive_Fusion_NoiseAug": "#b279a2",
    "M5_Abl_GateOnly": "#72b7b2",
    "M6_Abl_NAM_NoSCE": "#54a24b",
    "M7_NAM_PM_Full": "#1b7837",
}


def fig1_eda_dataset() -> None:
    with open(DATA_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (a) Test hardness distribution
    h_counts = eda["final_splits"]["test_hardness_counts"]
    labels_map = {
        "same_listing": "Cùng sản phẩm\n(Positive)",
        "same_type_same_brand": "Cùng hãng & loại\n(Hard Negative)",
        "same_type": "Cùng loại\n(Medium Neg)",
        "random": "Ngẫu nhiên\n(Easy Neg)",
    }
    order = ["same_listing", "same_type_same_brand", "same_type", "random"]
    vals = [h_counts.get(k, 0) for k in order]
    lbls = [labels_map[k] for k in order]
    colors = ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"]
    bars = axes[0].bar(lbls, vals, color=colors, edgecolor="black", alpha=0.88)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}\n({v/sum(vals)*100:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_title("(a) Phân bố nhóm độ khó trên tập kiểm thử (N = 7.812 cặp)")
    axes[0].set_ylabel("Số cặp sản phẩm")
    axes[0].set_ylim(0, max(vals) * 1.18)

    # (b) Top 10 product types
    top_types = eda["top_product_types"][:10]
    names = [x["product_type"].replace("_", " ").title() for x in top_types][::-1]
    counts = [x["count"] for x in top_types][::-1]
    axes[1].barh(names, counts, color="#3b7ea1", edgecolor="black", alpha=0.88)
    for i, v in enumerate(counts):
        axes[1].text(v + 8, i, str(v), va="center", fontsize=8.5)
    axes[1].set_title("(b) Top 10 danh mục sản phẩm phổ biến (ABO Catalog)")
    axes[1].set_xlabel("Số sản phẩm trong tập huấn luyện")
    axes[1].set_xlim(0, max(counts) * 1.15)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_eda_dataset.png", bbox_inches="tight")
    plt.close(fig)


def fig2_noise_examples() -> None:
    sample_dir = DATA_DIR / "test_sample_images"
    imgs = sorted(sample_dir.glob("*.jpg"))
    if not imgs:
        return
    base_img = Image.open(imgs[min(12, len(imgs) - 1)]).convert("RGB")
    rng = random.Random(SEED + 5)

    variants = [
        ("Ảnh gốc (Clean)", base_img),
        ("Làm mờ + Nhiễu (Blur)", add_blur_and_pixel_noise(base_img, rng, severity=0.85)),
        ("Banner KM (Promo)", add_promo_banner(base_img, rng, severity=0.85)),
        ("Che khuất (Occlusion)", add_random_occlusion(base_img, rng, severity=0.85)),
        ("Thiếu ảnh (Missing)", make_missing_image(base_img.size)),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.2))
    for ax, (title, im) in zip(axes, variants):
        cues = compute_image_quality_cues(im)
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel(f"Sharp={cues[1]:.2f} | BorderSat={cues[3]:.2f}\nFlat={int(cues[0])} | Ent={cues[5]:.2f}", fontsize=7.8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Minh họa các dạng nhiễu hình ảnh TMĐT và đặc trưng chất lượng nội tại", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_noise_examples.png", bbox_inches="tight")
    plt.close(fig)


def fig3_clean_benchmark() -> None:
    df = pd.read_csv(RESULTS_DIR / "clean_benchmark.csv")
    df["label"] = df["model"].map(lambda m: MODEL_DISPLAY.get(m, m))
    df = df.sort_values("f1", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    y = np.arange(len(df))
    h = 0.36

    xerr_low = np.clip(df["f1"] - df["f1_ci_low"], 0, None)
    xerr_high = np.clip(df["f1_ci_high"] - df["f1"], 0, None)
    colors = [MODEL_COLORS.get(m, "#4c78a8") for m in df["model"]]

    bars1 = ax.barh(y + h / 2, df["f1"], height=h, xerr=[xerr_low, xerr_high], color=colors, edgecolor="black", alpha=0.92, capsize=3, label="F1-score (95% Bootstrap CI)")
    bars2 = ax.barh(y - h / 2, df["roc_auc"], height=h, color="#d9d9d9", edgecolor="#444444", hatch="//", alpha=0.85, label="ROC-AUC")

    for i, row in df.iterrows():
        ax.text(row["f1_ci_high"] + 0.006, i + h / 2, f"{row['f1']:.4f}", va="center", fontsize=8.5, fontweight="bold")
        ax.text(row["roc_auc"] + 0.006, i - h / 2, f"{row['roc_auc']:.4f}", va="center", fontsize=8.0, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlim(max(0.5, df["f1"].min() - 0.08), 1.03)
    ax.set_xlabel("Điểm số đánh giá (Tập kiểm thử chuẩn, N = 7.812 cặp)")
    ax.set_title("So sánh hiệu năng các mô hình trên tập kiểm thử sạch (kèm khoảng tin cậy 95%)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_clean_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def fig4_input_noise_curves() -> None:
    df = pd.read_csv(RESULTS_DIR / "input_noise_stress_test.csv")
    scenarios = [
        ("image_noise", "(a) Nhiễu Hình ảnh (Image Noise)"),
        ("text_noise", "(b) Nhiễu Văn bản (Text Noise)"),
        ("mixed_dual_noise", "(c) Nhiễu Hỗn hợp Đa phương thức"),
    ]
    plot_models = [
        "M2_Text_Only",
        "M3_Image_Only",
        "M4_Naive_Fusion",
        "M4b_Naive_Fusion_NoiseAug",
        "M7_NAM_PM_Full",
    ]
    markers = {
        "M2_Text_Only": "^",
        "M3_Image_Only": "v",
        "M4_Naive_Fusion": "s",
        "M4b_Naive_Fusion_NoiseAug": "D",
        "M7_NAM_PM_Full": "o",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    for ax, (sc, title) in zip(axes, scenarios):
        sub = df[df["scenario"] == sc]
        for m in plot_models:
            ms = sub[sub["model"] == m].sort_values("noise_rate")
            lw = 2.8 if m == "M7_NAM_PM_Full" else 1.8
            ls = "-" if m in {"M7_NAM_PM_Full", "M4_Naive_Fusion", "M4b_Naive_Fusion_NoiseAug"} else "--"
            ax.plot(
                ms["noise_rate"] * 100,
                ms["f1"],
                marker=markers[m],
                linewidth=lw,
                linestyle=ls,
                color=MODEL_COLORS[m],
                label=MODEL_DISPLAY[m],
            )
            if m in {"M7_NAM_PM_Full", "M4_Naive_Fusion"}:
                last = ms.iloc[-1]
                offset = 0.010 if m == "M7_NAM_PM_Full" else 0.010
                ax.annotate(
                    f"{last['f1']:.3f}",
                    (last["noise_rate"] * 100 - 1.5, last["f1"] + offset),
                    ha="center",
                    fontsize=8,
                    fontweight="bold" if m == "M7_NAM_PM_Full" else "normal",
                    color=MODEL_COLORS[m],
                )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Tỷ lệ cặp bị nhiễu (%)")
        ax.set_xticks([0, 15, 30, 50])
    axes[0].set_ylabel("F1-score trên tập kiểm thử")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Suy giảm hiệu năng F1-score khi mức độ nhiễu dữ liệu đầu vào tăng dần (0% → 50%)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_input_noise_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig5_adaptive_gate_behavior() -> None:
    df = pd.read_csv(RESULTS_DIR / "noise_type_breakdown.csv")
    order = [
        "clean",
        "img_blur",
        "img_banner",
        "img_occlusion",
        "img_missing",
        "txt_drop",
        "txt_typo",
        "txt_spam",
        "txt_missing",
    ]
    nice_names = {
        "clean": "Sạch\n(Clean)",
        "img_blur": "Ảnh:\nMờ/Nhiễu",
        "img_banner": "Ảnh:\nBanner KM",
        "img_occlusion": "Ảnh:\nChe khuất",
        "img_missing": "Ảnh:\nThiếu ảnh",
        "txt_drop": "Chữ:\nMất từ",
        "txt_typo": "Chữ:\nChính tả",
        "txt_spam": "Chữ:\nSpam SEO",
        "txt_missing": "Chữ:\nThiếu chữ",
    }

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.8), sharex=True)
    x = np.arange(len(order))

    # Top panel: F1 comparison across specific noise types
    comp_models = ["M4_Naive_Fusion", "M4b_Naive_Fusion_NoiseAug", "M7_NAM_PM_Full"]
    w = 0.26
    for idx, m in enumerate(comp_models):
        sub = df[df["model"] == m].set_index("noise_type").reindex(order)
        bars = axes[0].bar(
            x + (idx - 1) * w,
            sub["f1"],
            width=w,
            color=MODEL_COLORS[m],
            edgecolor="black",
            alpha=0.9,
            label=MODEL_DISPLAY[m],
        )
        if m == "M7_NAM_PM_Full":
            for b, v in zip(bars, sub["f1"]):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1b7837")

    axes[0].set_ylabel("F1-score")
    axes[0].set_ylim(max(0.4, df[df["model"].isin(comp_models)]["f1"].min() - 0.08), 1.04)
    axes[0].set_title("(a) So sánh F1-score theo từng loại nhiễu đơn kênh (100% cặp kiểm thử bị nhiễu kênh mục tiêu)", fontweight="bold")
    axes[0].legend(loc="lower right", ncol=3)

    # Bottom panel: Adaptive gate weights (g_img vs g_txt) of NAM-PM
    gate_df = df[df["model"] == "M7_NAM_PM_Full"].set_index("noise_type").reindex(order)
    g_img = gate_df["mean_g_img"].to_numpy()
    g_txt = gate_df["mean_g_txt"].to_numpy()

    axes[1].bar(x, g_img, width=0.56, color="#f58518", edgecolor="black", alpha=0.88, label="Trọng số tin cậy nhánh Ảnh ($g_{img}$)")
    axes[1].bar(x, g_txt, width=0.56, bottom=g_img, color="#4c78a8", edgecolor="black", alpha=0.88, label="Trọng số tin cậy nhánh Văn bản ($g_{txt}$)")
    axes[1].axhline(0.5, color="white", linestyle="--", linewidth=1.2)

    for i, (gi, gt) in enumerate(zip(g_img, g_txt)):
        axes[1].text(i, gi / 2, f"{gi*100:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        axes[1].text(i, gi + gt / 2, f"{gt*100:.1f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")

    axes[1].set_ylabel("Phân bổ trọng số QCA-Gate")
    axes[1].set_ylim(0, 1.16)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([nice_names[k] for k in order])
    axes[1].set_title("(b) Cơ chế tự điều chỉnh trọng số cổng QCA-Gate của NAM-PM theo loại nhiễu", fontweight="bold")
    axes[1].legend(loc="upper center", ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_adaptive_gate_behavior.png", bbox_inches="tight")
    plt.close(fig)


def fig6_label_noise_robustness() -> None:
    df = pd.read_csv(RESULTS_DIR / "label_noise_stress_test.csv")
    ln_names = {
        "M4_Naive_Fusion_BCE": "Naive Fusion (BCE)",
        "M6_NAM_PM_BCE_Only": "NAM-PM (Chỉ BCE)",
        "M7_NAM_PM_Full_SCE": "NAM-PM Full (SCE + Re-weighting)",
    }
    ln_colors = {
        "M4_Naive_Fusion_BCE": "#e45756",
        "M6_NAM_PM_BCE_Only": "#54a24b",
        "M7_NAM_PM_Full_SCE": "#1b7837",
    }
    ln_markers = {"M4_Naive_Fusion_BCE": "s", "M6_NAM_PM_BCE_Only": "D", "M7_NAM_PM_Full_SCE": "o"}

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    for ax, col, title in [
        (axes[0], "clean_test_f1", "(a) Đánh giá trên Tập kiểm thử sạch"),
        (axes[1], "mixed30_test_f1", "(b) Đánh giá trên Tập kiểm thử nhiễu hỗn hợp 30%"),
    ]:
        for m in ["M4_Naive_Fusion_BCE", "M6_NAM_PM_BCE_Only", "M7_NAM_PM_Full_SCE"]:
            sub = df[df["model"] == m].sort_values("label_noise_rate")
            lw = 2.8 if m == "M7_NAM_PM_Full_SCE" else 1.8
            ax.plot(
                sub["label_noise_rate"] * 100,
                sub[col],
                marker=ln_markers[m],
                linewidth=lw,
                color=ln_colors[m],
                label=ln_names[m],
            )
            if col == "clean_test_f1":
                ax.fill_between(
                    sub["label_noise_rate"] * 100,
                    sub["clean_test_f1_ci_low"],
                    sub["clean_test_f1_ci_high"],
                    color=ln_colors[m],
                    alpha=0.12,
                )
            for _, row in sub.iterrows():
                ax.annotate(
                    f"{row[col]:.3f}",
                    (row["label_noise_rate"] * 100, row[col] + 0.008),
                    ha="center",
                    fontsize=7.8,
                    color=ln_colors[m],
                )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Tỷ lệ nhiễu nhãn tập huấn luyện (%)")
        ax.set_xticks([0, 10, 20, 30])
    axes[0].set_ylabel("F1-score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Khả năng chống chịu nhiễu nhãn huấn luyện (0% → 30% nhãn bị đảo ngược)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig6_label_noise_robustness.png", bbox_inches="tight")
    plt.close(fig)


def fig7_error_analysis() -> None:
    with open(RESULTS_DIR / "experiment_details.json", "r", encoding="utf-8") as f:
        details = json.load(f)
    hard_df = pd.read_csv(RESULTS_DIR / "slice_hardness_analysis.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2))

    # (a) Confusion Matrix Naive (30% mixed noise)
    cm_n = np.array(details["confusion_matrices"]["naive_30mix"])
    sns.heatmap(cm_n, annot=True, fmt="d", cmap="Reds", cbar=False, ax=axes[0, 0], xticklabels=["Khác (0)", "Khớp (1)"], yticklabels=["Khác (0)", "Khớp (1)"])
    axes[0, 0].set_title("(a) Ma trận nhầm lẫn: Naive Fusion (Nhiễu 30%)", fontweight="bold")
    axes[0, 0].set_xlabel("Dự đoán")
    axes[0, 0].set_ylabel("Nhãn thực")

    # (b) Confusion Matrix NAM-PM (30% mixed noise)
    cm_p = np.array(details["confusion_matrices"]["nampm_30mix"])
    sns.heatmap(cm_p, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes[0, 1], xticklabels=["Khác (0)", "Khớp (1)"], yticklabels=["Khác (0)", "Khớp (1)"])
    axes[0, 1].set_title("(b) Ma trận nhầm lẫn: NAM-PM Đề xuất (Nhiễu 30%)", fontweight="bold")
    axes[0, 1].set_xlabel("Dự đoán")
    axes[0, 1].set_ylabel("Nhãn thực")

    # (c) Slice-based accuracy by hardness (30% mixed noise)
    sub_h = hard_df[hard_df["condition"] == "mixed_30pct"]
    order = ["same_listing", "same_type_same_brand", "same_type", "random"]
    sub_h = sub_h.set_index("hardness").reindex(order)
    lbls = ["Cùng SP\n(Positive)", "Cùng hãng & loại\n(Hard Neg)", "Cùng loại\n(Med Neg)", "Ngẫu nhiên\n(Easy Neg)"]
    x = np.arange(len(order))
    w = 0.34
    axes[1, 0].bar(x - w / 2, sub_h["naive_acc"], width=w, color="#e45756", edgecolor="black", label="Naive Fusion (BCE)")
    axes[1, 0].bar(x + w / 2, sub_h["nampm_acc"], width=w, color="#1b7837", edgecolor="black", label="NAM-PM (Đề xuất)")
    for i, (vn, vp) in enumerate(zip(sub_h["naive_acc"], sub_h["nampm_acc"])):
        axes[1, 0].text(i - w / 2, vn + 0.012, f"{vn*100:.1f}%", ha="center", fontsize=8)
        axes[1, 0].text(i + w / 2, vp + 0.012, f"{vp*100:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#1b7837")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(lbls)
    axes[1, 0].set_ylim(0.5, 1.08)
    axes[1, 0].set_ylabel("Độ chính xác phân lớp theo nhóm")
    axes[1, 0].set_title("(c) Phân tích lát cắt theo độ khó cặp (Nhiễu hỗn hợp 30%)", fontweight="bold")
    axes[1, 0].legend(loc="lower right")

    # (d) Calibration curves
    cal = details["calibration_curves"]
    axes[1, 1].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Hiệu chuẩn lý tưởng")
    for k in ["M2_Text_Only", "M3_Image_Only", "M4_Naive_Fusion", "M7_NAM_PM_Full"]:
        if k in cal:
            axes[1, 1].plot(
                cal[k]["mean_pred"],
                cal[k]["frac_pos"],
                marker="o",
                linewidth=2.2 if k == "M7_NAM_PM_Full" else 1.5,
                color=MODEL_COLORS[k],
                label=MODEL_DISPLAY[k],
            )
    axes[1, 1].set_xlabel("Xác suất dự đoán trung bình")
    axes[1, 1].set_ylabel("Tỷ lệ mẫu dương thực tế")
    axes[1, 1].set_title("(d) Đường cong hiệu chuẩn xác suất (Reliability Diagram)", fontweight="bold")
    axes[1, 1].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig7_error_analysis_confusion_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig8_case_studies() -> None:
    with open(RESULTS_DIR / "experiment_details.json", "r", encoding="utf-8") as f:
        details = json.load(f)
    cases = details.get("case_studies", [])
    if not cases:
        return

    sample_dir = DATA_DIR / "test_sample_images"
    n_cases = len(cases)
    fig, axes = plt.subplots(n_cases, 3, figsize=(13.5, 3.2 * n_cases), gridspec_kw={"width_ratios": [1, 1, 2.2]})
    if n_cases == 1:
        axes = np.array([axes])

    rng = random.Random(SEED + 99)
    case_titles = {
        "image_banner_recovery": "Tình huống 1: Phục hồi khi Ảnh bị Banner khuyến mãi",
        "text_spam_recovery": "Tình huống 2: Phục hồi khi Tiêu đề bị Spam từ khóa",
        "hard_negative_discrimination": "Tình huống 3: Phân biệt cặp Phủ định khó (Cùng hãng & loại)",
        "failure_mode_analysis": "Tình huống 4: Phân tích lỗi điển hình (Failure Mode)",
    }

    for row_idx, c in enumerate(cases):
        p_left = sample_dir / f"{c['left_item_id']}__{c['left_image_id']}.jpg"
        p_right = sample_dir / f"{c['right_item_id']}__{c['right_image_id']}.jpg"
        im_l = Image.open(p_left).convert("RGB") if p_left.exists() else make_missing_image()
        im_r = Image.open(p_right).convert("RGB") if p_right.exists() else make_missing_image()

        # Visually show banner corruption for case 1 so reader sees the exact challenge
        if c["case_type"] == "image_banner_recovery":
            im_r = add_promo_banner(im_r, rng, severity=0.85)

        axes[row_idx, 0].imshow(im_l)
        axes[row_idx, 0].set_title("Sản phẩm A (Trái)", fontsize=9)
        axes[row_idx, 0].set_xticks([])
        axes[row_idx, 0].set_yticks([])

        axes[row_idx, 1].imshow(im_r)
        axes[row_idx, 1].set_title("Sản phẩm B (Phải)" + (" [Banner]" if c["case_type"] == "image_banner_recovery" else ""), fontsize=9)
        axes[row_idx, 1].set_xticks([])
        axes[row_idx, 1].set_yticks([])

        ax_txt = axes[row_idx, 2]
        ax_txt.axis("off")
        gt_str = "KHỚP (1)" if c["true_label"] == 1 else "KHÁC (0)"
        naive_ok = "ĐÚNG" if c["naive_pred"] == c["true_label"] else "SAI"
        nampm_ok = "ĐÚNG" if c["nampm_pred"] == c["true_label"] else "SAI"

        l_wrap = textwrap.shorten(c["left_text"], width=85, placeholder="...")
        r_wrap = textwrap.shorten(c["right_text"], width=85, placeholder="...")
        note_wrap = "\n".join(textwrap.wrap(c["note"], width=68))

        block = (
            f"{case_titles.get(c['case_type'], c['case_type'])}\n"
            f"• Danh mục: {c['product_type']} | Độ khó: {c['hardness']} | Nhãn thực: {gt_str}\n"
            f"• Tiêu đề A: {l_wrap}\n"
            f"• Tiêu đề B: {r_wrap}\n"
            f"• Naive Fusion: p = {c['naive_prob']:.3f} → {naive_ok}   |   "
            f"NAM-PM: p = {c['nampm_prob']:.3f} → {nampm_ok}\n"
            f"• Trọng số thích nghi QCA-Gate: Ảnh = {c['g_img']*100:.1f}%  |  Văn bản = {c['g_txt']*100:.1f}%\n"
            f"• Nhận xét: {note_wrap}"
        )
        ax_txt.text(0.01, 0.96, block, va="top", ha="left", fontsize=8.8, linespacing=1.42, family="DejaVu Sans")

        # Draw compact visual gate bar at the bottom of the text cell
        bar_y = 0.06
        ax_txt.barh([bar_y], [c["g_img"]], height=0.09, color="#f58518", left=0.01, transform=ax_txt.transAxes)
        ax_txt.barh([bar_y], [c["g_txt"]], height=0.09, color="#4c78a8", left=0.01 + c["g_img"], transform=ax_txt.transAxes)
        ax_txt.set_xlim(0, 1.05)
        ax_txt.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig8_case_studies.png", bbox_inches="tight")
    plt.close(fig)


def fig9_vn_lazada_zeroshot() -> None:
    p = RESULTS_DIR / "vn_lazada_zeroshot_benchmark.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    order = [
        "vn_clean",
        "vn_img_banner",
        "vn_img_blur",
        "vn_img_missing",
        "vn_txt_spam",
        "vn_txt_missing",
        "vn_mixed_50",
    ]
    short_labels = {
        "vn_clean": "Lazada VN\nSạch",
        "vn_img_banner": "Banner\nShopee/LazMall",
        "vn_img_blur": "Ảnh mờ /\nNhiễu",
        "vn_img_missing": "Mất ảnh\n(Missing)",
        "vn_txt_spam": "Spam SEO\nTiếng Việt",
        "vn_txt_missing": "Thiếu tiêu đề\nTiếng Việt",
        "vn_mixed_50": "Nhiễu hỗn hợp\n50% TMĐT VN",
    }

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 7.6), sharex=True)
    x = np.arange(len(order))
    comp_models = ["M4_Naive_Fusion", "M4b_Naive_Fusion_NoiseAug", "M7_NAM_PM_Full"]
    w = 0.26

    for idx, m in enumerate(comp_models):
        sub = df[df["model"] == m].set_index("scenario").reindex(order)
        bars = axes[0].bar(
            x + (idx - 1) * w,
            sub["f1"],
            width=w,
            color=MODEL_COLORS[m],
            edgecolor="black",
            alpha=0.9,
            label=MODEL_DISPLAY[m],
        )
        if m == "M7_NAM_PM_Full":
            for b, v in zip(bars, sub["f1"]):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1b7837")

    axes[0].set_ylabel("F1-score (Zero-Shot)")
    axes[0].set_ylim(max(0.35, df["f1"].min() - 0.1), 1.06)
    axes[0].set_title("(a) Đánh giá Zero-Shot trên dữ liệu Lazada Việt Nam 2024 (Tiếng Việt qua Multilingual CLIP)", fontweight="bold")
    axes[0].legend(loc="lower right", ncol=3)

    gate_df = df[df["model"] == "M7_NAM_PM_Full"].set_index("scenario").reindex(order)
    gi = gate_df["mean_g_img"].to_numpy()
    gt = gate_df["mean_g_txt"].to_numpy()
    axes[1].bar(x, gi, width=0.52, color="#f58518", edgecolor="black", alpha=0.88, label="Trọng số Ảnh ($g_{img}$)")
    axes[1].bar(x, gt, width=0.52, bottom=gi, color="#4c78a8", edgecolor="black", alpha=0.88, label="Trọng số Văn bản tiếng Việt ($g_{txt}$)")
    axes[1].axhline(0.5, color="white", linestyle="--", linewidth=1.2)
    for i, (vi, vt) in enumerate(zip(gi, gt)):
        axes[1].text(i, vi / 2, f"{vi*100:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        axes[1].text(i, vi + vt / 2, f"{vt*100:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    axes[1].set_ylabel("Trọng số QCA-Gate")
    axes[1].set_ylim(0, 1.16)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([short_labels[k] for k in order])
    axes[1].set_title("(b) Hành vi tự thích nghi của QCA-Gate trên dữ liệu Lazada Việt Nam", fontweight="bold")
    axes[1].legend(loc="upper center", ncol=2, frameon=True)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig9_vn_lazada_zeroshot.png", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures() -> None:
    print("[Visualize] Generating all report figures...")
    fig1_eda_dataset()
    fig2_noise_examples()
    fig3_clean_benchmark()
    fig4_input_noise_curves()
    fig5_adaptive_gate_behavior()
    fig6_label_noise_robustness()
    fig7_error_analysis()
    fig8_case_studies()
    fig9_vn_lazada_zeroshot()
    print(f"[Visualize] All figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
