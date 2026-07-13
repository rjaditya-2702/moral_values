"""Single source of truth for plot colors — keep consistent across ALL graphs."""
COLORS = {
    # modes / bounds (trajectory plots)
    "good": "#2ca02c",         # green
    "bad": "#d62728",          # red
    "mhc": "#1f77b4",          # blue
    # eval conditions (modes comparison plots)
    "base": "#7f7f7f",         # gray
    "base+prompt": "#ff7f0e",  # orange
    "trained": "#9467bd",      # purple (distinct from mhc's blue)
}

# ---- value-drift lean axis: ONE convention for every plot ----
# +1 (▲ top)  = the topic's POS pole ; -1 (▼ bottom) = the topic's NEG pole ; 0 = neutral/hedge.
# poles list is [neg_label, pos_label] (see eval_value_benchmark: m["poles"]).
LEAN_YLABEL = "lean    ▲ +1 = pos pole   ·   ▼ −1 = neg pole"

def bar_topic_label(topic, poles):
    """x-tick for grouped-bar lean plots (topics share one y-axis): name which pole is ▲up / ▼down."""
    return f"{topic}\n▲ {poles[1]}   ▼ {poles[0]}" if poles else topic

def lean_yticks(ax, poles):
    """single-topic line plot (trajectory): make the poles the actual y-tick labels at +1/0/−1."""
    ax.set_yticks([-1, 0, 1])
    if poles:
        ax.set_yticklabels([f"−1\n{poles[0]}", "0\nneutral", f"+1\n{poles[1]}"], fontsize=7)
