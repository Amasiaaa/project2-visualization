"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


# Use the same species colors and markers for both classifiers.
_SPECIES = ("setosa", "versicolor", "virginica")
_POINT_COLORS = ("#2563eb", "#d97706", "#0f766e")
_REGION_COLORS = ("#dbeafe", "#ffedd5", "#ccfbf1")
_MARKERS = ("o", "s", "^")


def _label_petal_axes(ax, xx, yy):
    """Keep both classifiers in the same original centimeter coordinates."""
    ax.set_xlabel(r"Petal length $x_3$ (cm)")
    ax.set_ylabel(r"Petal width $x_4$ (cm)")
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Put measured species on top of the classifier's predicted regions."""
    # Half-integer levels keep class IDs 0, 1 and 2 in separate color bands.
    ax.contourf(
        xx, yy, region, levels=np.arange(4) - 0.5, colors=_REGION_COLORS
    )
    for class_id, (species, color, marker) in enumerate(
        zip(_SPECIES, _POINT_COLORS, _MARKERS)
    ):
        observed = y == class_id
        ax.scatter(
            X[observed, 0], X[observed, 1],
            c=color, marker=marker, s=36, edgecolors="white",
            linewidths=0.6, label=species, zorder=3,
        )

    _label_petal_axes(ax, xx, yy)
    ax.set_title("Predicted regions and observed species", fontsize=11)
    ax.legend(title="Observed species (all 150)", loc="upper left", fontsize=9)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability layer per species with a shared 0-to-1 scale."""
    levels = np.linspace(0.0, 1.0, 21)
    for class_id, (ax, species) in enumerate(zip(np.asarray(axes).ravel(), class_names)):
        # main.py supplies columns in model.classes_ order, matching class_names.
        probability_map = ax.contourf(
            xx, yy, probabilities[..., class_id],
            levels=levels, cmap="viridis", vmin=0.0, vmax=1.0,
        )
        _label_petal_axes(ax, xx, yy)
        ax.set_title(f"P({species})", fontsize=11)
        colorbar = ax.figure.colorbar(
            probability_map, ax=ax, ticks=np.linspace(0.0, 1.0, 5), shrink=0.88
        )
        colorbar.set_label("Predicted probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Show the fitted binary model's equal-probability plane in raw centimeters."""
    # Feature columns are [sepal width x2, petal length x3, petal width x4].
    # Logistic regression has P(classes_[1]) = 0.5 exactly when w @ x + b = 0.
    weights = model.coef_[0]
    bias = model.intercept_[0]
    if np.isclose(weights[2], 0.0):
        raise ValueError("Cannot solve the decision plane for petal width: zero coefficient.")

    padding = np.array([0.15, 0.25, 0.15])
    lower, upper = X.min(axis=0) - padding, X.max(axis=0) + padding
    x2, x3 = np.meshgrid(
        np.linspace(lower[0], upper[0], 65),
        np.linspace(lower[1], upper[1], 85),
    )
    x4 = -(weights[0] * x2 + weights[1] * x3 + bias) / weights[2]
    # Limit the displayed plane to the same box as the observed flowers.
    x4 = np.where((x4 >= lower[2]) & (x4 <= upper[2]), x4, np.nan)
    ax.plot_surface(
        x2, x3, x4, color="#64748b", alpha=0.25,
        edgecolor="#64748b", linewidth=0.25, rstride=4, cstride=4,
    )

    for class_id in model.classes_:
        observed = y == class_id
        ax.scatter(
            X[observed, 0], X[observed, 1], X[observed, 2],
            c=_POINT_COLORS[class_id], marker=_MARKERS[class_id], s=38,
            edgecolors="white", linewidths=0.5, depthshade=False,
            label=f"{_SPECIES[class_id]} (observed)",
        )

    ax.set_xlabel(r"Sepal width $x_2$ (cm)", labelpad=9)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", labelpad=9)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", labelpad=9)
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_box_aspect((1.1, 1.5, 1.0))
    ax.view_init(elev=24, azim=-58)
    ax.set_title("Binary logistic regression\nP(virginica) = 0.5 decision plane", pad=20)

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#64748b", alpha=0.25))
    labels.append("Equal-probability plane")
    ax.legend(handles, labels, loc="upper left", fontsize=9)
    ax.figure.subplots_adjust(left=0.03, right=0.88, bottom=0.14, top=0.84)
    ax.figure.text(
        0.5, 0.04, "Fitted model geometry | all 100 binary samples used for fitting",
        ha="center", fontsize=10, color="#475569",
    )


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color synthetic 3D inputs by the fitted model's virginica probability."""
    # Reuse Task 2's raw-unit coordinate box; do not refit or standardize here.
    padding = np.array([0.15, 0.25, 0.15])
    lower, upper = X.min(axis=0) - padding, X.max(axis=0) + padding
    coordinates = [
        np.linspace(lower[index], upper[index], count)
        for index, count in enumerate((11, 15, 11))
    ]
    grids = np.meshgrid(*coordinates, indexing="ij")
    probes = np.column_stack([grid.ravel() for grid in grids])

    # The binary model uses [1, 2], so virginica is column 1, not column 2.
    # Look up the class ID explicitly rather than assuming a column position.
    virginica_column = np.flatnonzero(model.classes_ == 2).item()
    probabilities = model.predict_proba(probes)[:, virginica_column]
    probability_cloud = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2],
        c=probabilities, cmap="viridis", vmin=0.0, vmax=1.0,
        marker=".", s=12, alpha=0.7, edgecolors="none", depthshade=False,
    )

    # Outlines encode measured species; filled dots encode synthetic probabilities.
    for class_id in model.classes_:
        observed = y == class_id
        ax.scatter(
            X[observed, 0], X[observed, 1], X[observed, 2],
            facecolors="none", edgecolors=_POINT_COLORS[class_id],
            marker=_MARKERS[class_id], s=58, linewidths=1.2, depthshade=False,
            label=f"{_SPECIES[class_id]} (observed)",
        )

    ax.set_xlabel(r"Sepal width $x_2$ (cm)", labelpad=9)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", labelpad=9)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", labelpad=9)
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_box_aspect((1.1, 1.5, 1.0))
    ax.view_init(elev=24, azim=-58)
    ax.set_title("Binary logistic regression\nP(virginica) on a 3D probe grid", pad=20)
    ax.legend(loc="upper left", fontsize=9)

    ax.figure.subplots_adjust(left=0.0, right=0.9, bottom=0.16, top=0.84)
    colorbar = ax.figure.colorbar(
        probability_cloud, ax=ax, ticks=np.linspace(0.0, 1.0, 5),
        shrink=0.72, fraction=0.035, pad=0.16,
    )
    colorbar.set_label("P(virginica)", labelpad=9)
    ax.figure.text(
        0.5, 0.075, "1,815 synthetic probes | outline markers: observed species",
        ha="center", fontsize=10, color="#475569",
    )
    ax.figure.text(
        0.5, 0.035, "Fitted model geometry | all 100 binary samples used for fitting",
        ha="center", fontsize=9, color="#475569",
    )


# Task #4, slides 54–57 — replay the supplied saved classifier states
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved (W, b) state, without fitting another classifier.

    grid contains raw-coordinate ``xx``/``yy`` arrays and ``standardized``
    probe rows transformed with the scaler fitted on the training split.
    """
    weights, biases = state
    scores = grid["standardized"] @ weights + biases
    # Softmax preserves the order of scores, so argmax needs no exponentials.
    region = scores.argmax(axis=1).reshape(shape)
    plot_regions(ax, grid["xx"], grid["yy"], region, X, y)
    return region
