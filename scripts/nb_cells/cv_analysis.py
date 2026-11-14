# 4.2 CV ANALYSIS — Train-internal validation folds only; independent Test is not accessed.
cv_mae = cv_results.pivot_table(index=["Missing rate", "Fold"], columns="Model", values="MAE")
rows = []
for rate in MISSING_RATES:
    folds = cv_mae.loc[rate]
    hist = learning_history[learning_history["Missing rate"] == rate]
    at_final = hist[hist["Epoch"] == selected_epochs[rate]]["Validation MAE"]
    assert len(at_final) == N_FOLDS
    sel = training_results[training_results["Missing rate"] == rate]["Selected epoch"].tolist()
    mean_b, median_b = folds["Mean baseline"].mean(), folds["Median baseline"].mean()
    best_b = min(mean_b, median_b)
    rows.append({"Missing rate (%)": int(rate * 100), "Selected epochs (5 folds)": sel,
                 "Refit epochs E*": selected_epochs[rate],
                 "GRAPE MAE (checkpoint)": folds["GRAPE"].mean(), "SD": folds["GRAPE"].std(ddof=1),
                 "GRAPE MAE at E*": at_final.mean(),
                 "Mean MAE": mean_b, "Median MAE": median_b,
                 "Best baseline": "Mean" if mean_b < median_b else "Median",
                 "CV gain % (checkpoint)": 100 * (best_b - folds["GRAPE"].mean()) / best_b,
                 "CV gain % (at E*)": 100 * (best_b - at_final.mean()) / best_b})
cv_gain_table = pd.DataFrame(rows)
display(cv_gain_table.round(4))
print(f"Average CV gain: checkpoint {cv_gain_table['CV gain % (checkpoint)'].mean():+.2f}% | "
      f"at refit length E* {cv_gain_table['CV gain % (at E*)'].mean():+.2f}%  (Validation only)")
cv_gain_table.to_csv(OUTPUT_ROOT / "cv_gain_table.csv", index=False)

fig, axes = plt.subplots(1, 5, figsize=(20, 3.6))
for ax, rate in zip(axes, MISSING_RATES):
    hist = learning_history[learning_history["Missing rate"] == rate]
    curve = hist.groupby("Epoch")["Validation MAE"].agg(["mean", "min", "max"])
    ax.fill_between(curve.index, curve["min"], curve["max"], alpha=0.25, label="fold range")
    ax.plot(curve.index, curve["mean"], lw=1, label="GRAPE (fold mean)")
    folds = cv_mae.loc[rate]
    ax.axhline(folds["Mean baseline"].mean(), color="tab:orange", ls="--", lw=1, label="Mean")
    ax.axhline(folds["Median baseline"].mean(), color="tab:green", ls="--", lw=1, label="Median")
    ax.axvline(selected_epochs[rate], color="k", ls=":", lw=1, label="E*")
    ax.set(title=f"Missing {rate:.0%}", xlabel="Epoch", xscale="log",
           ylim=(curve["mean"].min() * 0.9, max(folds["Mean baseline"].mean(), folds["Median baseline"].mean()) * 1.25))
axes[0].set_ylabel("Validation MAE (normalized)")
axes[0].legend(fontsize=7)
plt.suptitle("Train-only 5-fold CV learning curves (Validation MAE)")
plt.tight_layout()
plt.show()
