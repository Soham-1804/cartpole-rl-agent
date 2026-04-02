import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from environment import CartPoleEnvironment
from agent import QLearningAgent


def plot_learning_curve(rewards, window=100, save_path="plots/learning_curve.png"):
    """
    Plot raw episode rewards + rolling average.
    Shows the agent's learning progression visually.
    """

    episodes = np.arange(1, len(rewards) + 1)
    rolling_avg = [
        np.mean(rewards[max(0, i - window): i + 1])
        for i in range(len(rewards))
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Dark background — looks professional
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    # Raw rewards (faint)
    ax.plot(
        episodes, rewards,
        color="#4a9eff", alpha=0.25, linewidth=0.8, label="Episode Reward"
    )

    # Rolling average (bold)
    ax.plot(
        episodes, rolling_avg,
        color="#00d4aa", linewidth=2.5, label=f"{window}-Episode Rolling Avg"
    )

    # Solved threshold line
    ax.axhline(
        y=195, color="#ff6b6b", linewidth=1.5,
        linestyle="--", alpha=0.8, label="Solved Threshold (195)"
    )

    # Shade the "solved" zone
    ax.fill_between(
        episodes, 195, rolling_avg,
        where=[r >= 195 for r in rolling_avg],
        color="#00d4aa", alpha=0.1
    )

    # Labels & styling
    ax.set_title(
        "CartPole-v1 — Q-Learning Agent Learning Curve",
        color="white", fontsize=16, fontweight="bold", pad=20
    )
    ax.set_xlabel("Episode", color="#aaaaaa", fontsize=12)
    ax.set_ylabel("Total Reward", color="#aaaaaa", fontsize=12)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    # Legend
    ax.legend(
        facecolor="#1a1a2e", edgecolor="#333355",
        labelcolor="white", fontsize=11
    )

    # Annotations
    max_avg = max(rolling_avg)
    max_ep = rolling_avg.index(max_avg) + 1
    ax.annotate(
        f"Peak: {max_avg:.1f}",
        xy=(max_ep, max_avg),
        xytext=(max_ep + 50, max_avg - 30),
        color="#ffd700",
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color="#ffd700", lw=1.5)
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✅ Learning curve saved to {save_path}")
    plt.show()


def plot_q_table_heatmap(save_path="plots/q_table_heatmap.png"):
    """
    Visualize a 2D slice of the Q-table.
    Shows what the agent has learned about state-action values.
    """

    env = CartPoleEnvironment()
    agent = QLearningAgent(env.state_space_shape(), env.action_space_size())
    agent.load("q_table.npy")

    # Slice: fix cart position & velocity, vary pole angle & angular velocity
    q_slice = agent.q_table[3, 3, :, :, 1] - agent.q_table[3, 3, :, :, 0]

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(q_slice, cmap="RdYlGn", aspect="auto")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Q(right) - Q(left)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(
        "Q-Table Heatmap — Preferred Action by Pole State\n"
        "(Green = push right, Red = push left)",
        color="white", fontsize=14, fontweight="bold", pad=15
    )
    ax.set_xlabel("Pole Angular Velocity (discretized)", color="#aaaaaa", fontsize=11)
    ax.set_ylabel("Pole Angle (discretized)", color="#aaaaaa", fontsize=11)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"✅ Q-table heatmap saved to {save_path}")
    plt.show()

    env.close()


if __name__ == "__main__":
    # Load training rewards and plot
    print("📊 Generating visualizations...\n")

    # Load saved training rewards
    rewards = list(np.load("rewards.npy"))
    print(f"📈 Loaded {len(rewards)} episodes of training data\n")

    plot_learning_curve(rewards)
    plot_q_table_heatmap()