"""Generate LaTeX table bodies from evidence files (numbers are never typed by hand).

Writes evidence/tex/<name>.tex; each file is a table body used in the paper or its supplement.
Usage: make_tables.py [name ...]   (default: all available)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common.paths import EVIDENCE  # noqa: E402

TEX = EVIDENCE / "tex"
NAMES = {"cifar10_dvs": "CIFAR10-DVS", "dvs_gesture": "DVS-Gesture", "hardvs": "HARDVS"}


def f2(x):
    return f"{x:.2f}"


def sgn(x):
    return f"{x:+.2f}"


def ci(c):
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def p4(x):
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"


def native_lengths() -> str:
    rows = json.loads((EVIDENCE / "statistics_native.json").read_text())["rows"]
    out = []
    for ds, Ts in (("cifar10_dvs", (8, 16, 32, 64)), ("dvs_gesture", (8, 16, 32, 64)), ("hardvs", (16,))):
        for T in Ts:
            a1 = next(r for r in rows if r["dataset"] == ds and r["T"] == T and r["model"] == "A1")
            a2 = next(r for r in rows if r["dataset"] == ds and r["T"] == T and r["model"] == "A2")
            out.append(" & ".join([NAMES[ds], str(T), f2(a1["macro_f1_psn_mean"]), f2(a1["macro_f1_model_mean"]), f2(a2["macro_f1_model_mean"]),
                                   f"${sgn(a1['macro_f1_delta'])}\\;{ci(a1['macro_f1_delta_seed_ci'])}$",
                                   f"${sgn(a2['macro_f1_delta'])}\\;{ci(a2['macro_f1_delta_seed_ci'])}$",
                                   str(a1['macro_f1_seeds_positive']), str(a2['macro_f1_seeds_positive']),
                                   p4(a1['macro_f1_t_p_holm']), p4(a2['macro_f1_t_p_holm']),
                                   f"${a1['macro_f1_dz']:.2f}$", f"${a2['macro_f1_dz']:.2f}$"]) + r"\\")
    return "\n".join(out)


def native_supplement() -> str:
    rows = json.loads((EVIDENCE / "statistics_native.json").read_text())["rows"]
    out = []
    for r in rows:
        mc = r["mcnemar"]
        out.append(" & ".join([NAMES[r["dataset"]], str(r["T"]), r["model"],
                               f"${sgn(r['accuracy_delta'])}$", f"${ci(r['accuracy_delta_crossed_ci'])}$",
                               f"${sgn(r['macro_f1_delta'])}$", f"${ci(r['macro_f1_delta_crossed_ci'])}$",
                               f"${r['macro_f1_dz']:.2f}\\;[{r['macro_f1_dz_ci'][0]:.2f}, {r['macro_f1_dz_ci'][1]:.2f}]$",
                               p4(r["accuracy_t_p_holm"]), p4(r["macro_f1_wilcoxon_p_holm"]),
                               f"{r['mcnemar_seeds_p_below_0_05_favoring_model']}/{r['mcnemar_seeds_p_below_0_05_favoring_psn']}"]) + r"\\")
    return "\n".join(out)


def primary_family_summary() -> str:
    s = json.loads((EVIDENCE / "statistics_primary_families.json").read_text())["summary"]
    labels = {"temporal_native_clean_models_vs_psn": "Native clean", "sensor_corruption_models_vs_psn": "Sensor corruptions",
              "temporal_diagnostic_models_vs_psn": "Temporal diagnostics", "density_sparsity_models_vs_psn": "Density/sparsity retraining",
              "hardvs_main_models_vs_psn": "HARDVS comparators"}
    rows = json.loads((EVIDENCE / "statistics_primary_families.json").read_text())["rows"]
    repeats = ("amplitude_scale", "event_thin", "event_thin_renorm", "temporal_sparse", "causal_prefix")
    out = []
    for fam, label in labels.items():
        a, m = s[f"{fam}/accuracy"], s[f"{fam}/macro_f1"]
        distinct = [r for r in rows if r["family"] == fam and not (r["condition"] in repeats and r["severity"] == 1.0)]
        out.append(" & ".join([label, str(m["contrasts"]), str(len(distinct)), f"{m['positive_mean_delta']}", f"{m['t_holm_below_0_05']}",
                               str(sum(r["macro_f1_t_p_holm"] < 0.05 for r in distinct)),
                               f"{a['positive_mean_delta']}", f"{a['t_holm_below_0_05']}", "0"]) + r"\\")
    return "\n".join(out)


def architecture_family() -> str:
    rows = json.loads((EVIDENCE / "statistics_architecture_families.json").read_text())["rows"]
    lab = {"lpsn_a1_lif_init": "A1", "lpsn_a2_soft": "A2", "psn": "PSN", "fixed_diagonal": "Diagonal", "fixed_causal_uniform": "Uniform",
           "lpsn_a3_kernel": "A3", "lpsn_fixed_kernel_residual": "$K+R$", "lpsn_a4a_frozen_bias": "$K_{\\rm learned}+R$"}
    arch = {"vgg_small": "VGG", "vgg_small_half": "Half VGG", "spiking_resnet18": "ResNet-18"}
    out = []
    for r in rows:
        out.append(" & ".join([NAMES[r["dataset"]], arch[r["architecture"]], f"{lab[r['left']]} minus {lab[r['right']]}",
                               f"${sgn(r['macro_f1_delta'])}\\;{ci(r['macro_f1_t_ci'])}$",
                               f"${r['macro_f1_dz']:.2f}\\;[{r['macro_f1_dz_ci'][0]:.2f}, {r['macro_f1_dz_ci'][1]:.2f}]$",
                               p4(r["macro_f1_t_p_two_sided"]), p4(r["macro_f1_t_p_holm"])]) + r"\\")
    return "\n".join(out)


def learned_operators() -> str:
    s = json.loads((EVIDENCE / "temporal_matrices.json").read_text())["summary"]
    arch = {"vgg_small": "VGG", "vgg_small_half": "Half VGG", "spiking_resnet18": "ResNet-18"}
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for a in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            e = s[f"psn/{ds}/{a}"]
            out.append(" & ".join([NAMES[ds], arch[a], f"{100 * e['hidden_trained_anticausal_abs_share']:.1f}",
                                   f"{100 * e['hidden_trained_diagonal_abs_share']:.1f}", f"{100 * e['hidden_trained_non_toeplitz_var_share']:.1f}",
                                   f"{100 * e['hidden_delta_anticausal_abs_share']:.1f}", f"{100 * e['hidden_delta_non_toeplitz_var_share']:.1f}",
                                   f"{100 * e['hidden_trained_recent_lag_share_causal']:.1f}",
                                   f"{e['hidden_corr_trained_init']:.2f}", f"{e['hidden_relative_change']:.2f}"]) + r"\\")
    return "\n".join(out)


def learned_kernels() -> str:
    s = json.loads((EVIDENCE / "temporal_matrices.json").read_text())["summary"]
    lab = {"lpsn_a3_kernel": "A3", "lpsn_a4a_frozen_bias": "$K_{\\rm learned}+R$", "lpsn_fixed_kernel_residual": "$K+R$"}
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for c in ("lpsn_a3_kernel", "lpsn_a4a_frozen_bias", "lpsn_fixed_kernel_residual"):
            e = s[f"{c}/{ds}"]
            res = (f"{100 * e['residual_rel_norm_median']:.1f}", f"{100 * e['kernel_diagonal_abs_share_mean']:.1f}",
                   f"{100 * e['effective_diagonal_abs_share_mean']:.1f}") if "residual_rel_norm_median" in e else ("--", "--", "--")
            out.append(" & ".join([NAMES[ds], lab[c], f"{e['conv_tau_median']:.2f}",
                                   f"{e['conv_tau_range'][0]:.2f}--{e['conv_tau_range'][1]:.2f}",
                                   f"{e['conv_tau_at_lower_bound']}/{e['conv_layers']}",
                                   f"{e['conv_alpha_median']:.2f}", f"{e['conv_row_sum_median']:.2f}",
                                   f"{e['hidden_fc_tau_range'][0]:.2f}--{e['hidden_fc_tau_range'][1]:.2f}",
                                   f"{e['output_tau_range'][0]:.2f}--{e['output_tau_range'][1]:.2f}",
                                   f"{e['output_alpha_range'][0]:.2f}--{e['output_alpha_range'][1]:.2f}", *res]) + r"\\")
    return "\n".join(out)


def hardvs_fit() -> str:
    d = json.loads((EVIDENCE / "fit_diagnostics.json").read_text())["summary"]
    lab = {"lif": "LIF", "psn": "PSN", "sliding_psn": "Sliding PSN", "rpsu": "RPSU", "lpsn_a1_lif_init": "LP-SN A1", "lpsn_a2_soft": "LP-SN A2"}
    out = []
    for m in ("lif", "psn", "sliding_psn", "rpsu", "lpsn_a1_lif_init", "lpsn_a2_soft"):
        e = d[f"hardvs/vgg_small/{m}"]
        out.append(" & ".join([lab[m], f"{e['online_train_accuracy']:.2f}", f"{e['online_train_loss']:.3f}",
                               f"{e['validation_accuracy']:.2f}", f"{e['train_minus_validation_accuracy']:.2f}",
                               f"{e['selected_epoch']:.1f}", f"{e['cap_hits']}/{e['n']}", f"{e['test_macro_f1']:.2f}"]) + r"\\")
    return "\n".join(out)


def fit_all() -> str:
    d = json.loads((EVIDENCE / "fit_diagnostics.json").read_text())["summary"]
    lab = {"psn": "PSN", "lpsn_a1_lif_init": "A1", "lpsn_a2_soft": "A2"}
    arch = {"vgg_small": "VGG", "vgg_small_half": "Half VGG", "spiking_resnet18": "ResNet-18"}
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for a in ("vgg_small", "vgg_small_half", "spiking_resnet18"):
            for m in ("psn", "lpsn_a1_lif_init", "lpsn_a2_soft"):
                e = d[f"{ds}/{a}/{m}"]
                out.append(" & ".join([NAMES[ds], arch[a], lab[m], f"{e['online_train_accuracy']:.2f}", f"{e['validation_accuracy']:.2f}",
                                       f"{e['train_minus_validation_accuracy']:.2f}", f"{e['selected_epoch']:.1f}",
                                       f"{e['executed_epochs']:.1f}", f"{e['test_macro_f1']:.2f}"]) + r"\\")
    return "\n".join(out)


def temporal_stats() -> str:
    d = json.loads((EVIDENCE / "dataset_temporal_stats.json").read_text())
    out = []
    for key in ("cifar10_dvs/T16", "cifar10_dvs/T32", "dvs_gesture/T16", "dvs_gesture/T32", "hardvs/T16"):
        e = d[key]
        ds, T = key.split("/")
        out.append(" & ".join([NAMES[ds], T[1:], str(e["classes"]), f"{e['mean_duration_ms']:.0f}", f"{e['mean_bin_duration_ms']:.1f}",
                               f"{e['mean_events_per_recording']:.0f}", f"{e['mean_events_per_bin']:.0f}",
                               f"{e['mean_active_bin_fraction']:.3f}"]) + r"\\")
    return "\n".join(out)


BUILDERS = {"native_lengths": native_lengths, "native_supplement": native_supplement,
            "primary_family_summary": primary_family_summary, "architecture_family": architecture_family,
            "learned_operators": learned_operators, "learned_kernels": learned_kernels, "hardvs_fit": hardvs_fit,
            "fit_all": fit_all, "temporal_stats": temporal_stats}


def equivalence_neuron() -> str:
    d = json.loads((EVIDENCE / "equivalence" / "neuron_level.json").read_text())["records"]
    groups = {}
    for r in d:
        key = (r["dtype"], r["reference"], r["implementation"])
        groups.setdefault(key, []).append(r)
    label = {"a2_retained": "A2 retained correction", "lif_soft_detached_train": "LIF detached soft reset (training path)",
             "lif_soft_detached_eval_path": "LIF detached soft reset (inference path)",
             "recurrent_reference_detached": "Explicit recurrent reference",
             "lif_soft_not_detached_negative_control": "LIF non-detached reset (negative control)",
             "recurrent_no_reset_reference": "Recurrent LIF without reset (vs A1)"}
    out = []
    for (dtype, ref, impl), rows in sorted(groups.items(), key=lambda kv: (kv[0][0] != "float64", kv[0][2])):
        grads = [r for r in rows if r.get("gradient_within_tolerance") is not None]
        rel = max((r["input_gradient"]["relative_l2"] for r in rows if "input_gradient" in r), default=None)
        out.append(" & ".join([dtype, label[impl], str(len(rows)), f"{sum(r['spikes_exact'] for r in rows)}/{len(rows)}",
                               f"{sum(r['gradient_within_tolerance'] for r in grads)}/{len(grads)}" if grads else "--",
                               f"{rel:.1e}" if rel is not None else "--"]) + r"\\")
    return "\n".join(out)


def equivalence_network() -> str:
    d = json.loads((EVIDENCE / "equivalence" / "network_level.json").read_text())["records"]
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        for T in (16, 32):
            for dtype in ("float32", "float64"):
                rows = [r for r in d if r["dataset"] == ds and r["T"] == T and r["dtype"] == dtype]
                if not rows:
                    continue
                spikes = sum(sum(r["spikes_per_layer"]) for r in rows)
                out.append(" & ".join([NAMES[ds], str(T), dtype, str(len({r['seed'] for r in rows})), str(sum(r["examples"] for r in rows)),
                                       f"{spikes}", str(sum(sum(r["propagated_spike_mismatches_per_layer"]) for r in rows)),
                                       str(sum(sum(r["isolated_spike_mismatches_per_layer"]) for r in rows)),
                                       f"{max(r['input_frame_gradient']['relative_l2'] for r in rows):.1e}",
                                       f"{max(r['neuron_input_gradient_max_relative_l2'] for r in rows):.1e}",
                                       f"{max(r['parameter_gradient']['relative_l2'] for r in rows):.1e}"]) + r"\\")
    return "\n".join(out)


def reset_switch_test() -> str:
    d = json.loads((EVIDENCE / "reset_switch_test" / "per_checkpoint.json").read_text())["records"]
    out = []
    for r in d:
        out.append(" & ".join([NAMES[r["dataset"]], "A1" if r["trained_model"] == "lpsn_a1_lif_init" else "A2", str(r["seed"]),
                               f"{100 * r['baseline']['macro_f1']:.2f}", f"{100 * r['switched']['macro_f1']:.2f}",
                               f"${100 * r['delta_accuracy']:+.2f}$", f"${100 * r['delta_macro_f1']:+.2f}$",
                               f"{100 * r['replay_agreement_with_stored_test_predictions']:.1f}"]) + r"\\")
    return "\n".join(out)

BUILDERS.update({"equivalence_neuron": equivalence_neuron, "equivalence_network": equivalence_network,
                 "reset_switch_test": reset_switch_test})

KINIT_LAYERS = ["Conv 1", "Conv 2", "Conv 3", "Conv 4", "Conv 5", "FC", "Out"]


def kernel_init_operators() -> str:
    """Trained operators of kernel-initialized PSN per neuron layer (five-seed means) and the hidden-layer mean
    (evidence/kernel_init_psn_operators.json; learned change = trained matrix minus K)."""
    layers = json.loads((EVIDENCE / "kernel_init_psn_operators.json").read_text())["layers"]
    keys = ("trained_anticausal_abs_share", "trained_diagonal_abs_share", "trained_non_toeplitz_var_share",
            "delta_anticausal_abs_share", "delta_non_toeplitz_var_share", "trained_recent_lag_share_causal")

    def cells(rows):
        mean = lambda k: sum(r[k] for r in rows) / len(rows)
        return ([f"{100 * mean(k):.1f}" for k in keys] + [f"{mean('corr_W_K'):.3f}", f"{100 * mean('relative_deviation'):.1f}",
                                                          f"{mean('mean_abs_bias_shift'):.3f}"])
    out = []
    for i, ds in enumerate(("cifar10_dvs", "dvs_gesture")):
        rows = [r for r in layers if r["dataset"] == ds]
        n = {r["n_layers"] for r in rows}
        if n != {len(KINIT_LAYERS)} or len({r["seed"] for r in rows}) != 5:
            raise RuntimeError(f"{ds}: unexpected layer or seed count")
        if i:
            out.append("\\midrule")
        for j, name in enumerate(KINIT_LAYERS):
            sel = [r for r in rows if r["layer_index"] == j]
            out.append(" & ".join([NAMES[ds] if j == 0 else "", name] + cells(sel)) + r"\\")
        out.append(" & ".join(["", "Hidden"] + cells([r for r in rows if r["layer_index"] < len(KINIT_LAYERS) - 1])) + r"\\")
    return "\n".join(out)


def weight_substitution() -> str:
    """Validation-split substitutions: PSN matrices to their initial values, residuals to zero
    (evidence/weight_substitution.json), and kernel-initialized PSN back to K and -V_th (kernel_init_psn_operators.json)."""
    s = json.loads((EVIDENCE / "weight_substitution.json").read_text())["summary"]
    k = json.loads((EVIDENCE / "kernel_init_psn_operators.json").read_text())["summary"]

    def row(ds, model, sub, trained, substituted, delta, rng):
        return (f"{NAMES[ds]} & {model} & {sub} & {trained:.2f} & {substituted:.2f} & ${delta:+.2f}$ & "
                f"${rng[0]:+.2f}$ to ${rng[1]:+.2f}$" + r"\\")
    out = []
    for ds in ("cifar10_dvs", "dvs_gesture"):
        p = s[f"psn_W_to_W0/{ds}"]
        out.append(row(ds, "PSN", "$W\\to W_0$, learned $b$", p["trained_macro_f1"], p["W0_learned_bias_macro_f1"],
                       p["W0_learned_bias_delta"], p["W0_learned_bias_delta_range"]))
        out.append(row(ds, "PSN", "$W\\to W_0$, $b\\to b_0$", p["trained_macro_f1"], p["W0_b0_macro_f1"], p["W0_b0_delta"],
                       p["W0_b0_delta_range"]))
        for cond, lab in (("lpsn_fixed_kernel_residual", "$K+R$"), ("lpsn_a4a_frozen_bias", "$K_{\\rm learned}+R$")):
            e = s[f"{cond}_residual_to_zero/{ds}"]
            out.append(row(ds, lab, "$\\Delta W\\to 0$", e["trained_macro_f1"], e["residual_zero_macro_f1"], e["residual_zero_delta"],
                           e["residual_zero_delta_range"]))
        e = k[ds]
        out.append(row(ds, "Kernel-init.\\ PSN", "$W\\to K$, $b\\to -V_{\\rm th}$", e["trained_val_macro_f1"], e["reverted_val_macro_f1"],
                       e["revert_delta"], e["revert_delta_range"]))
    return "\n".join(out)


BUILDERS.update({"kernel_init_operators": kernel_init_operators, "weight_substitution": weight_substitution})


def main() -> None:
    TEX.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(BUILDERS)
    for name in names:
        try:
            body = BUILDERS[name]()
        except FileNotFoundError as exc:
            print("skip", name, exc)
            continue
        (TEX / f"{name}.tex").write_text(body + "\n")
        print(f"== {name}\n{body}\n")


if __name__ == "__main__":
    main()
