import gymnasium as gym
import numpy as np


class CartPoleEnvironment:
    """
    Wrapper around OpenAI Gymnasium's CartPole-v1.
    Handles state discretization for Q-Learning.
    """

    def __init__(self, buckets=(6, 6, 12, 12)):
        self.env = gym.make("CartPole-v1")
        self.buckets = buckets  # how many bins per state dimension

        # Bounds for each observation dimension
        # [cart position, cart velocity, pole angle, pole angular velocity]
        self.lower_bounds = [
            self.env.observation_space.low[0],   # cart position
            -3.0,                                 # cart velocity (clipped)
            self.env.observation_space.low[2],   # pole angle
            -3.5                                  # pole angular velocity (clipped)
        ]
        self.upper_bounds = [
            self.env.observation_space.high[0],
            3.0,
            self.env.observation_space.high[2],
            3.5
        ]

    def discretize(self, state):
        """Convert continuous state into discrete bucket indices."""
        discretized = []
        for i in range(len(state)):
            scaling = (state[i] - self.lower_bounds[i]) / (
                self.upper_bounds[i] - self.lower_bounds[i]
            )
            bucket_index = int(round(scaling * (self.buckets[i] - 1)))
            bucket_index = min(self.buckets[i] - 1, max(0, bucket_index))
            discretized.append(bucket_index)
        return tuple(discretized)

    def reset(self):
        """Reset environment and return discretized initial state."""
        state, _ = self.env.reset()
        return self.discretize(state)

    def step(self, action):
        """Take action, return discretized next state, reward, done flag."""
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated
        return self.discretize(next_state), reward, done

    def action_space_size(self):
        return self.env.action_space.n

    def state_space_shape(self):
        return self.buckets

    def close(self):
        self.env.close()