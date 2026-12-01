"""Plots of closed-loop simulation results.

Requires matplotlib (an optional dependency).
"""

import numpy as np


def _labels(symbol, n, names=None):
    if names is not None:
        return list(names)
    if n == 1:
        return [f"${symbol}$"]
    return [f"${symbol}_{{{i + 1}}}$" for i in range(n)]


def _legend(ax, handles=None):
    """Legend, in two columns when there are more than three entries."""
    if handles is None:
        handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, fontsize="small",
              ncol=2 if len(handles) > 3 else 1)


def _nonzero(v):
    return v.shape[1] > 0 and np.any(v != 0)


def make_io_plots(
    results,
    y_names=None,
    u_names=None,
    d_names=None,
    show_parts=False,
    title=None,
):
    """Time series plots of a closed-loop simulation.

    Subplots, from the top: outputs and setpoints; the contributions of
    the controllers present (C_T, C_F, C_R) to u, as deviations from
    u_op (if ``show_parts``); the manipulated inputs; and the
    disturbances, if there are any.

    Lines are distinguished by colour. Line styles are kept for extra
    lines compared with a main line: each setpoint is dotted, and the
    measured outputs are dots (when there is measurement noise), in the
    colour of their output. Inputs, setpoints and disturbances are
    drawn as steps when there are 100 time steps or fewer.

    Args:
        results (SimResults): Output of ``simulate``.
        y_names, u_names, d_names (list of str, optional): Labels of the
            outputs, inputs and measured disturbances. Default: $y_1$,
            $u_1$, ... (or $y$, $u$ for a single signal).
        show_parts (bool, optional): Also plot u_T, u_F and u_R, the
            contributions of the controllers to u.
        title (str, optional): Added to the title of the outputs plot.

    Returns:
        fig, axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    r = results
    t = r.t
    ny, nu = r.y.shape[1], r.u.shape[1]
    steps = "steps-post" if t.size <= 100 else "default"
    has_dist = any(_nonzero(v) for v in (r.d, r.q, r.p))
    n_plots = 2 + int(show_parts) + int(has_dist)
    fig, axes = plt.subplots(
        n_plots, 1, sharex=True, figsize=(7, 1 + 1.5 * n_plots)
    )
    alpha = 0.8 if max(ny, nu) > 1 else 1.0
    i_ax = 0

    # Outputs: one colour per output. The setpoints (dotted) and the
    # measured values (dots) are extra lines for comparison, so the
    # legend has one entry per output and one grey key per extra style.
    ax = axes[i_ax]
    y_labels = _labels("y", ny, y_names)
    noisy = not np.allclose(r.y_m, r.y)
    for i in range(ny):
        color = f"C{i}"
        ax.plot(t, r.y[:, i], color=color, alpha=alpha, label=y_labels[i])
        if noisy:
            ax.plot(t, r.y_m[:, i], ".", color=color, alpha=0.5)
        ax.plot(t, r.w[:, i], ":", drawstyle=steps, color=color)
    keys = [Line2D([], [], ls=":", color="grey", label="setpoint")]
    if noisy:
        keys.append(
            Line2D([], [], ls="", marker=".", color="grey", label="measured")
        )
    handles, _ = ax.get_legend_handles_labels()
    _legend(ax, handles + keys)
    ax.set_ylabel("Outputs")
    ax.grid(True)
    ax.set_title("Outputs" if title is None else f"Outputs, {title}")
    i_ax += 1

    # Contributions of the controllers to u: one colour per line
    u_labels = _labels("u", nu, u_names)
    if show_parts:
        ax = axes[i_ax]
        present = [c for c in ("C_T", "C_F", "C_R") if c in r.controllers]
        j = 0
        for c in present:
            part = c[-1]
            values = getattr(r, f"u_{part}")
            for i in range(nu):
                label = (
                    f"$u_{{{part}}}$" if nu == 1
                    else f"$u_{{{part},{i + 1}}}$"
                )
                ax.plot(t, values[:, i], drawstyle=steps, color=f"C{j}",
                        alpha=alpha, label=label)
                j += 1
        ax.set_ylabel("Deviation")
        ax.grid(True)
        _legend(ax)
        names = [f"${c}$" for c in present]
        names = (
            names[0] if len(names) == 1
            else ", ".join(names[:-1]) + " and " + names[-1]
        )
        ax.set_title(f"Contributions of {names} to $u$")
        i_ax += 1

    # Manipulated inputs: one colour per input
    ax = axes[i_ax]
    for i in range(nu):
        ax.plot(t, r.u[:, i], drawstyle=steps, color=f"C{i}",
                alpha=alpha, label=u_labels[i])
    ax.set_ylabel("Inputs")
    ax.grid(True)
    _legend(ax)
    ax.set_title("Manipulated input" + ("s" if nu > 1 else ""))
    i_ax += 1

    # Disturbances: one colour per line
    if has_dist:
        ax = axes[i_ax]
        series = [
            (r.d, _labels("d", r.d.shape[1], d_names)),
            (r.q, _labels("q", r.q.shape[1])),
            (r.p, _labels("p", r.p.shape[1])),
        ]
        j = 0
        for values, labels in series:
            if not _nonzero(values):
                continue
            for i in range(values.shape[1]):
                ax.plot(t, values[:, i], drawstyle=steps, color=f"C{j}",
                        alpha=alpha, label=labels[i])
                j += 1
        ax.set_ylabel("Disturbances")
        ax.grid(True)
        _legend(ax)
        ax.set_title("Disturbances")

    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    return fig, axes
