import json
import matplotlib.pyplot as plt
import numpy as np

def load_confidence(json_path):
    conf_all = []
    conf_fix = []
    conf_remove = []
    conf_skip = []

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for r in data:
        conf = r["model"]["confidence"]
        action = r["decision"]["action"]

        conf_all.append(conf)

        if action == "fix":
            conf_fix.append(conf)
        elif action == "remove":
            conf_remove.append(conf)
        elif action == "skip":
            conf_skip.append(conf)

    return {
        "all": conf_all,
        "fix": conf_fix,
        "remove": conf_remove,
        "skip": conf_skip
    }


def plot_histogram(swin_conf, tiny_conf, title):
    bins = np.linspace(0, 1, 50)

    plt.figure(figsize=(8, 5))
    plt.hist(
        swin_conf,
        bins=bins,
        alpha=0.6,
        label="Swin",
        density=True
    )
    plt.hist(
        tiny_conf,
        bins=bins,
        alpha=0.6,
        label="Tiny",
        density=True
    )

    plt.axvline(0.8, linestyle="--", linewidth=2)
    plt.text(0.81, plt.ylim()[1]*0.9, "conf = 0.8", fontsize=10)

    plt.xlabel("Confidence")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    swin_json = "output_ThaiNguyen/2025_06_23_09_02_IMG_0060/audit_swin_results.json"
    tiny_json = "output_ThaiNguyen/2025_06_23_09_02_IMG_0060/audit_tiny_results.json"

    swin = load_confidence(swin_json)
    tiny = load_confidence(tiny_json)

    # ===== Overall =====
    plot_histogram(
        swin["all"],
        tiny["all"],
        "Confidence Distribution (All Instances)"
    )

    # # ===== Fix only =====
    # plot_histogram(
    #     swin["fix"],
    #     tiny["fix"],
    #     "Confidence Distribution (Fix only)"
    # )

    # # ===== Remove only =====
    # plot_histogram(
    #     swin["remove"],
    #     tiny["remove"],
    #     "Confidence Distribution (Remove only)"
    # )
