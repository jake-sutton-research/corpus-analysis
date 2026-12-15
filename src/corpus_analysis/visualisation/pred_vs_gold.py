"""Scatter plot of model scores against human scores.

Moved unchanged from review_analyser.py.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression



def plot_pred_vs_gold(y_true, y_pred, title="Model vs Human Scores"):
    """
    Scatter plot of model predictions vs human gold scores, with best-fit line.
    Both y_true and y_pred should already be scaled to [-1, 1].
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Fit simple linear regression for best-fit line
    model = LinearRegression()
    model.fit(y_pred.reshape(-1, 1), y_true)
    line_x = np.linspace(-1, 1, 200).reshape(-1, 1)
    line_y = model.predict(line_x)

    # Plot scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(y_pred, y_true, alpha=0.6, edgecolor="k", s=40)
    plt.plot(line_x, line_y, color="red", linewidth=2, label="Best fit")

    # Axes formatting
    plt.axhline(0, color="grey", linewidth=1, linestyle="--")
    plt.axvline(0, color="grey", linewidth=1, linestyle="--")
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    plt.xlabel("Model scores (compound)")
    plt.ylabel("Human gold scores (scaled)")
    plt.title(title)
    plt.legend()
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()
