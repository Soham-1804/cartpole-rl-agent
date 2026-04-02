import numpy as np


class QLearningAgent:
    """
    Q-Learning agent with epsilon-greedy exploration.
    Learns to balance the pole by updating a Q-table.
    """

    def __init__(
        self,
        state_space_shape,
        action_space_size,
        learning_rate=0.1,
        discount_factor=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
    ):
        self.action_space_size = action_space_size
        self.learning_rate = learning_rate       # alpha — how fast we learn
        self.discount_factor = discount_factor   # gamma — how much we value future rewards
        self.epsilon = epsilon                   # exploration rate
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: shape = (buckets per dim..., num_actions)
        self.q_table = np.zeros(state_space_shape + (action_space_size,))

    def choose_action(self, state):
        """
        Epsilon-greedy: explore randomly or exploit best known action.
        Early training = lots of exploration.
        Later training = mostly exploitation.
        """
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_space_size)  # explore
        return np.argmax(self.q_table[state])                 # exploit

    def learn(self, state, action, reward, next_state, done):
        """
        Q-Learning update rule:
        Q(s,a) = Q(s,a) + alpha * [reward + gamma * max(Q(s',a')) - Q(s,a)]
        """
        current_q = self.q_table[state][action]

        if done:
            target = reward  # no future reward if episode ended
        else:
            target = reward + self.discount_factor * np.max(self.q_table[next_state])

        # Update Q-value
        self.q_table[state][action] += self.learning_rate * (target - current_q)

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filepath="q_table.npy"):
        """Save trained Q-table to disk."""
        np.save(filepath, self.q_table)
        print(f"✅ Q-table saved to {filepath}")

    def load(self, filepath="q_table.npy"):
        """Load a previously trained Q-table."""
        self.q_table = np.load(filepath)
        self.epsilon = self.epsilon_min  # no exploration when loading
        print(f"✅ Q-table loaded from {filepath}")