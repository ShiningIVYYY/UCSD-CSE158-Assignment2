from pathlib import Path
cost = pd.DataFrame(train_log).set_index("model")[["train minutes", "best epoch", "epochs run"]]
cost["parameters"] = [sum(p.numel() for p in models[m].params.values()) for m in cost.index]
p4_fit_files = sorted(Path("results/p4").glob("*/*_fit.csv")) if Path("results/p4").exists() else []
if p4_fit_files:
    p4_cost = pd.concat([pd.read_csv(f) for f in p4_fit_files]).set_index("name")
    p4_cost = p4_cost[p4_cost.parameters.notna()]
    cost = pd.concat([cost, pd.DataFrame({"train minutes": p4_cost.fit_seconds / 60, "best epoch": p4_cost.best_epoch,
                                          "epochs run": p4_cost.epochs_run, "parameters": p4_cost.parameters})])
cost["parameters"] = cost.parameters.map(lambda x: f"{x / 1e6:.2f}M")
cost.style.format({"train minutes": "{:.1f}", "best epoch": "{:.0f}", "epochs run": "{:.0f}"})
