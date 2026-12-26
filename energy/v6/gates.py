"""Application checks follow the pre-registered V6 thresholds."""

SCHEMES = ("time", "group")


def diary_gate(gain, baseline, candidate):
    return dict(
        ranking=gain["time"]["auc_gain"] >= 0.010,
        paired=gain["time"]["auc_lo"] > 0,
        unseen=gain["group"]["auc_gain"] > 0,
        brier=all(gain[k]["brier_cost"] <= 0.001 for k in SCHEMES),
        onset=candidate["new_recall"] >= baseline["new_recall"],
        budget=candidate["budget_recall"] >= baseline["budget_recall"],
    )


def device_gate(diary, available, all_rows, baseline, candidate, worst):
    return dict(
        ranking_vs_diary=all(diary[k]["auc_gain"] > 0 for k in SCHEMES),
        ranking_vs_availability=all(available[k]["auc_gain"] > 0 for k in SCHEMES),
        paired=available["time"]["auc_lo"] > 0,
        brier_on_matched=all(
            x[k]["brier_cost"] <= 0.0005 for x in (diary, available) for k in SCHEMES
        ),
        ranking_on_all=all(all_rows[k]["auc_gain"] >= 0 for k in SCHEMES),
        brier_on_all=all(all_rows[k]["brier_cost"] <= 0.0005 for k in SCHEMES),
        onset=candidate["new_recall"] >= baseline["new_recall"],
        budget=candidate["budget_recall"] > baseline["budget_recall"],
        fallback=worst == 0.0,
    )
