"""Reproduce the three-model Cora comparison from fixed predictions on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT / "results/next-edge-deep-score-966529"
CONFIRM = ROOT / "results/next-edge-deep-confirm-retry-966307"
MODELS = ("gcn", "appnp", "reconstruct")
LABELS = {"gcn": "GCN", "appnp": "APPNP", "reconstruct": "GCNII + edge reconstruction"}
# Degree is undirected, excludes self-loops, and uses all known citation edges.
DEGREE_BINS = (("0–1", 0, 2), ("2–3", 2, 4), ("4–7", 4, 8), ("8+", 8, None))
PAIRS = (("appnp", "gcn"), ("reconstruct", "gcn"), ("reconstruct", "appnp"))
PAIR_LABELS = ("APPNP − GCN", "GCNII + edges − GCN", "GCNII + edges − APPNP")
COLORS = ("#1B658B", "#C45127", "#6B579C")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_validated_pickle(data_root: Path, name: str):
    entries = (ROOT / "inputs/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    manifest = {path: digest for digest, path in (row.split() for row in entries if row.strip())}
    rel = f"Cora/raw/ind.cora.{name}"
    data = (data_root / rel).read_bytes()
    if sha256(data) != manifest[rel]:
        raise ValueError(f"Frozen Cora source does not match the recorded SHA-256: {rel}")
    # Deserialize only the pinned Cora data after its exact bytes pass the manifest.
    return pickle.loads(data, encoding="latin1")


def load_inputs(data_root: Path):
    score = json.loads((SCORE / "heldout.json").read_bytes())
    freeze_bytes = (CONFIRM / "freeze.json").read_bytes()
    assert sha256(freeze_bytes) == score["freeze_sha256"]
    freeze = json.loads(freeze_bytes)
    mask_bytes = (SCORE / "next_masks.json").read_bytes()
    assert sha256(mask_bytes) == freeze["masks_sha"]
    cohorts = json.loads(mask_bytes)
    validation_ids = torch.arange(140, 640)
    assert score["cohort"] == "B"
    assert len(set(cohorts["B"])) == len(cohorts["B"]) == score["n"] == 468
    assert set(validation_ids.tolist()).isdisjoint(cohorts["A"] + cohorts["B"])

    # Only public validation labels are selected. B uses archived correct counts and label-free disagreement.
    one_hot = torch.as_tensor(read_validated_pickle(data_root, "ally"))[validation_ids]
    assert one_hot.shape == (500, 7) and bool((one_hot.sum(dim=1) == 1).all())
    val_labels = one_hot.argmax(dim=1)
    graph = read_validated_pickle(data_root, "graph")
    edges = {(min(u, v), max(u, v)) for u, neighbors in graph.items() for v in neighbors if u != v}
    assert len(edges) == 5278
    degree = torch.bincount(torch.tensor(sorted(edges)).flatten(), minlength=2708)

    assert [record["seed"] for record in freeze["records"]] == score["seeds"]
    predictions = {model: [] for model in MODELS}
    for record in freeze["records"]:
        path = CONFIRM / record["path"]
        assert sha256(path.read_bytes()) == record["sha"]
        rows = torch.load(path, map_location="cpu", weights_only=True)
        for model in MODELS:
            pred = rows[model]
            assert pred.shape == (2708,) and pred.dtype == torch.long
            assert bool(((0 <= pred) & (pred < 7)).all())
            correct = int((pred[validation_ids] == val_labels).sum())
            assert correct == record["stats"][model]["val_correct"]
            predictions[model].append(pred)
    predictions = {model: torch.stack(rows) for model, rows in predictions.items()}
    return score, freeze, validation_ids, val_labels, degree[validation_ids], cohorts["B"], predictions


def main_results(score, freeze, validation_ids, val_labels, b_ids, predictions):
    seeds = score["seeds"]
    n = score["n"]
    accuracy = {}
    for model in MODELS:
        ckpt = freeze["records"][0]["checkpoints"][model]
        path = CONFIRM / ckpt["path"]
        assert sha256(path.read_bytes()) == ckpt["sha"]
        state = torch.load(path, map_location="cpu", weights_only=True)
        counts = score["counts"][model]
        acc = 100 * mean(counts) / n
        sd = 100 * stdev(counts) / n
        assert math.isclose(acc, score["metrics"][model]["mean_pct"])
        assert math.isclose(sd, score["metrics"][model]["sd_pp"])
        val_count = (predictions[model][:, validation_ids] == val_labels).sum(dim=1).tolist()
        accuracy[model] = dict(
            mean_pct=acc, seed_sd_pp=sd, correct_counts=counts,
            validation_mean_pct=100 * mean(val_count) / len(validation_ids),
            parameters=sum(t.numel() for t in state.values()), config=freeze["configs"][model],
        )
    contrasts = []
    for candidate, reference in PAIRS:
        net = [a - b for a, b in zip(score["counts"][candidate], score["counts"][reference], strict=True)]
        disagreement = (predictions[candidate][:, b_ids] != predictions[reference][:, b_ids]).sum(dim=1)
        contrasts.append(dict(
            candidate=candidate, reference=reference, seed_delta_correct=net,
            seed_deltas_pp=[100 * count / n for count in net],
            mean_pp=100 * mean(net) / n, net_correct=sum(net),
            wins=sum(x > 0 for x in net), ties=net.count(0), losses=sum(x < 0 for x in net),
            prediction_disagreement_count=disagreement.tolist(),
            prediction_disagreement_pct=100 * int(disagreement.sum()) / (len(seeds) * n),
        ))
    assert math.isclose(contrasts[1]["mean_pp"], score["gain_pp"])

    public = json.loads((ROOT / "results/r1-score-963541/heldout.json").read_bytes())
    controls = {
        control: 100 * (sum(score["counts"]["reconstruct"]) - sum(score["counts"][control])) / (n * len(seeds))
        for control in ("none", "rewired")
    }
    return dict(cohort="B", node_count=n, seeds=seeds, models=accuracy, contrasts=contrasts,
                public_context={"gcn_pct": public["table"]["gcn"]["mean_pct"],
                                "appnp_pct": public["table"]["appnp"]["mean_pct"],
                                "delta_pp": public["mean_gain_pp"]},
                reconstruction_minus_archived_control_pp=controls)


def error_analysis(validation_ids, labels, degree, predictions, seeds):
    correct = {model: predictions[model][:, validation_ids] == labels for model in MODELS}
    assert sum(len(row) for row in correct["gcn"]) == len(validation_ids) * len(seeds)

    def summarize(name, mask):
        nodes = int(mask.sum())
        assert nodes > 0
        observations = nodes * len(seeds)
        counts = {model: int(c[:, mask].sum()) for model, c in correct.items()}
        contrasts = []
        for candidate, reference in PAIRS:
            c, r = correct[candidate][:, mask], correct[reference][:, mask]
            rescued_by_seed = (c & ~r).sum(dim=1).tolist()
            regressed_by_seed = (~c & r).sum(dim=1).tolist()
            rescued, regressed = sum(rescued_by_seed), sum(regressed_by_seed)
            net = rescued - regressed
            assert net == counts[candidate] - counts[reference]
            contrasts.append(dict(candidate=candidate, reference=reference, rescued=rescued,
                                  regressed=regressed, rescued_by_seed=rescued_by_seed,
                                  regressed_by_seed=regressed_by_seed, net_correct=net,
                                  delta_pp=100 * net / observations))
        return dict(group=name, nodes=nodes, node_seed_pairs=observations, correct_counts=counts,
                    mean_accuracy_pct={model: 100 * count / observations for model, count in counts.items()},
                    contrasts=contrasts)

    pooled = summarize("All", torch.ones_like(labels, dtype=torch.bool))
    by_degree = []
    for name, lo, hi in DEGREE_BINS:
        mask = degree >= lo
        if hi is not None:
            mask &= degree < hi
        by_degree.append(summarize(name, mask))
    by_class = [summarize(str(class_id), labels == class_id) for class_id in range(7)]
    gcn, appnp, edge = (correct[model] for model in MODELS)
    rescued_from_gcn = {"both": int((~gcn & appnp & edge).sum()),
                        "appnp_only": int((~gcn & appnp & ~edge).sum()),
                        "edge_only": int((~gcn & ~appnp & edge).sum()),
                        "neither": int((~gcn & ~appnp & ~edge).sum())}
    regressed_from_gcn = {"both": int((gcn & ~appnp & ~edge).sum()),
                          "appnp_only": int((gcn & ~appnp & edge).sum()),
                          "edge_only": int((gcn & appnp & ~edge).sum()),
                          "neither": int((gcn & appnp & edge).sum())}
    assert sum(rescued_from_gcn.values()) + sum(regressed_from_gcn.values()) == pooled["node_seed_pairs"]
    for groups in (by_degree, by_class):
        assert sum(group["nodes"] for group in groups) == pooled["nodes"]
        for model in MODELS:
            assert sum(group["correct_counts"][model] for group in groups) == pooled["correct_counts"][model]
        for index, total in enumerate(pooled["contrasts"]):
            for field in ("rescued", "regressed"):
                assert sum(group["contrasts"][index][field] for group in groups) == total[field]
    return dict(cohort="Public development validation", seeds=seeds, pooled=pooled, by_degree=by_degree,
                by_class_id=by_class, rescued_from_gcn=rescued_from_gcn, regressed_from_gcn=regressed_from_gcn)


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=210, facecolor="white")
    fig.savefig(output / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)


def plot_main(result, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.6), sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.16, top=.72, wspace=.12)
    fig.text(.09, .94, "Paired accuracy differences on Cora test B", fontsize=18, weight="bold")
    fig.text(.09, .865, "468 nodes · 5 matched training seeds · same frozen test set", fontsize=10.5, color="#465364")
    seeds = result["seeds"]
    for ax, contrast, label, color in zip(axes, result["contrasts"], PAIR_LABELS, COLORS, strict=True):
        y = list(range(len(seeds)))
        delta = contrast["seed_deltas_pp"]
        ax.axvline(0, color="#758190", linewidth=1.2)
        ax.axvline(contrast["mean_pp"], color=color, alpha=.55, linewidth=1.6, linestyle="--")
        ax.hlines(y, [0] * len(y), delta, color=color, alpha=.32, linewidth=2)
        ax.scatter(delta, y, color=color, s=42, zorder=3)
        ax.set_title(label, fontsize=11, weight="bold", pad=13)
        ax.set_yticks(y, [str(seed) for seed in seeds])
        ax.set_ylim(-.5, len(y) - .5)
        ax.set_xlim(-.9, 1.9)
        ax.set_xticks([-.5, 0, .5, 1, 1.5])
        ax.set_xlabel(f"Mean {contrast['mean_pp']:+.2f} pp", color=color, labelpad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.grid(axis="y", color="#E5EAF0", linewidth=.85)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Training seed", labelpad=8)
    fig.text(.095, .03, "Points show seed-level changes in percentage points. Dashed lines mark the paired means.",
             fontsize=9, color="#465364")
    save_figure(fig, output, "test-b-paired-gains")


def plot_errors(result, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    fig.subplots_adjust(left=.163, right=.975, bottom=.18, top=.72, wspace=.14)
    fig.text(.087, .94, "Which GCN errors did each model change?", fontsize=18, weight="bold")
    fig.text(.087, .865, "Cora development validation · 500 nodes · 5 training seeds", fontsize=10.5, color="#465364")
    groups = result["by_degree"]
    positions = list(range(len(groups)))
    scale = max(
        100 * row["contrasts"][index][field] / row["node_seed_pairs"]
        for row in groups for index in range(2) for field in ("rescued", "regressed")
    )
    xmax = math.ceil((scale + .35) / 2) * 2
    for index, ax in enumerate(axes):
        rescued_pct = [100 * row["contrasts"][index]["rescued"] / row["node_seed_pairs"] for row in groups]
        regressed_pct = [-100 * row["contrasts"][index]["regressed"] / row["node_seed_pairs"] for row in groups]
        net = [row["contrasts"][index]["delta_pp"] for row in groups]
        ax.barh(positions, regressed_pct, height=.48, color="#C26750", label="Introduced error")
        ax.barh(positions, rescued_pct, height=.48, color="#48899C", label="Fixed GCN error")
        ax.axvline(0, color="#344252", linewidth=.9)
        ax.scatter(net, positions, s=36, marker="D", facecolor="white", edgecolor="#182535",
                   linewidth=1.1, zorder=4, label="Net change")
        ax.set_title(LABELS[PAIRS[index][0]], fontsize=11, weight="bold", pad=13)
        ax.set_yticks(positions, [f"{row['group']}   (n={row['nodes']})" for row in groups])
        ax.set_xlim(-xmax, xmax)
        ax.set_xticks(list(range(-xmax, xmax + 1, 2)))
        ax.set_xlabel("Share of each degree group (pp)", labelpad=7)
        ax.tick_params(axis="both", length=0, labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#E5EAF0", linewidth=.85)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Citation degree", labelpad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.57, .017), fontsize=9)
    save_figure(fig, output, "validation-errors-by-degree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis_three_models")
    args = parser.parse_args()
    score, freeze, validation_ids, labels, degree, b_ids, predictions = load_inputs(args.data_root)
    result = main_results(score, freeze, validation_ids, labels, b_ids, predictions)
    errors = error_analysis(validation_ids, labels, degree, predictions, score["seeds"])
    for model in MODELS:
        assert math.isclose(result["models"][model]["validation_mean_pct"],
                            errors["pooled"]["mean_accuracy_pct"][model])

    args.out.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                                "svg.hashsalt": "cora-three-models-2026"})
    for name, payload in (("test-b-summary", result), ("validation-error-summary", errors)):
        (args.out / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_main(result, args.out)
    plot_errors(errors, args.out)
    print("Verified archived predictions and validation counts. Wrote 2 JSON summaries and 4 figure files.")


if __name__ == "__main__":
    main()
