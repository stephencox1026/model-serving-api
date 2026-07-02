"""Train a small demo rebound model and save it to model.pkl.

In a real deployment you'd load your actual trained artifact; this makes the
service self-contained and runnable for reviewers.
"""
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

FEATURES = ["minutes", "team_pace", "opp_fg_pct", "last10_reb", "height_adv"]


def synthetic_data(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    minutes = rng.uniform(8, 40, n)
    pace = rng.uniform(95, 105, n)
    opp_fg = rng.uniform(0.42, 0.50, n)
    last10 = rng.uniform(2, 14, n)
    height_adv = rng.normal(0, 2.5, n)
    # Rebounds roughly scale with minutes, misses (1-fg%), pace, recent form, size.
    reb = (
        0.18 * minutes
        + 20 * (1 - opp_fg)
        + 0.04 * pace
        + 0.5 * last10
        + 0.25 * height_adv
        + rng.normal(0, 1.5, n)
    )
    X = np.column_stack([minutes, pace, opp_fg, last10, height_adv])
    return X, np.clip(reb, 0, None)


def main():
    X, y = synthetic_data()
    model = GradientBoostingRegressor(random_state=7)
    model.fit(X, y)
    joblib.dump({"model": model, "features": FEATURES}, "model.pkl")
    print("Saved model.pkl")


if __name__ == "__main__":
    main()
