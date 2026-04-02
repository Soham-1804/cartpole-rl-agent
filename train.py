import numpy as np
from environment import CartPoleEnvironment
from agent import QLearningAgent


def train(episodes=3000, log_interval=200):
    """
    Main training loop.
    Agent plays CartPole repeatedly, learning from each episode.
    """

    env = CartPoleEnvironment()
    agent = QLearningAgent(
        state_space_shape=env.state_space_shape(),
        action_space_size=env.action_space_size(),
        learning_rate=0.15,       # slightly higher = learns faster
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.998,      # slower decay = more exploration time
    )

    rewards_per_episode = []
    best_avg_reward = 0

    print("🚀 Training started...\n")
    print(f"{'Episode':<12} {'Avg Reward':<18} {'Epsilon':<12} {'Best Avg':<12}")
    print("-" * 55)

    for episode in range(1, episodes + 1):

        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.learn(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.decay_epsilon()
        rewards_per_episode.append(total_reward)

        # Log progress every N episodes
        if episode % log_interval == 0:
            avg_reward = np.mean(rewards_per_episode[-log_interval:])
            best_avg_reward = max(best_avg_reward, avg_reward)
            print(
                f"Ep {episode:<9} "
                f"Avg: {avg_reward:<13.1f} "
                f"ε: {agent.epsilon:<9.3f} "
                f"Best: {best_avg_reward:<10.1f}"
            )

            # Early stop if consistently solved
            if avg_reward >= 195 and episode >= 1000:
                print(f"\n🎯 Solved at episode {episode}! Stopping early.")
                break

    print("\n" + "=" * 55)
    print(f"✅ Training complete!")
    print(f"🏆 Best average reward : {best_avg_reward:.1f}")
    print(f"📈 Final avg reward    : {np.mean(rewards_per_episode[-200:]):.1f}")
    print(f"📊 Total episodes      : {len(rewards_per_episode)}")

    # Save Q-table and rewards
    agent.save("q_table.npy")
    np.save("rewards.npy", np.array(rewards_per_episode))
    print("📊 Rewards saved to rewards.npy")

    env.close()
    return rewards_per_episode


if __name__ == "__main__":
    rewards = train(episodes=3000, log_interval=200)