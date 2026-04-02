# 🤖 CartPole-v1 — Q-Learning Agent from Scratch

> A Reinforcement Learning agent that teaches itself to balance a pole on a cart,
> implemented from scratch using Q-Learning — no high-level RL libraries.

![Learning Curve](plots/learning_curve.png)

---

## 🧠 What is this?

This project implements a **Q-Learning agent** that solves the classic CartPole-v1
control problem. The agent starts with zero knowledge and learns purely through
trial and error — receiving +1 reward for every timestep the pole stays balanced.

**CartPole is considered "solved" when the agent achieves an average reward of 195+
over 100 consecutive episodes.**

---

## 📐 How Q-Learning Works

Q-Learning is a **model-free reinforcement learning** algorithm. The agent maintains
a Q-table — a lookup table mapping (state, action) pairs to expected future rewards.

**The core update rule:**
```
Q(s, a) ← Q(s, a) + α · [r + γ · max Q(s', a') - Q(s, a)]
```

Where:
- `α` (alpha) = learning rate — how fast we update beliefs
- `γ` (gamma) = discount factor — how much we value future rewards
- `r` = reward received after taking action `a` in state `s`
- `s'` = next state after the action

**Exploration vs Exploitation** is handled via **epsilon-greedy** strategy:
- Early training: high epsilon → agent explores randomly
- Later training: low epsilon → agent exploits what it has learned
- Epsilon decays by 0.5% every episode

---

## 🏗️ Project Structure
```
cartpole-rl-agent/
│
├── environment.py     # CartPole wrapper with state discretization
├── agent.py           # Q-Learning agent (epsilon-greedy + Q-table)
├── train.py           # Training loop with logging
├── visualize.py       # Learning curve + Q-table heatmap
├── requirements.txt   # Dependencies
├── plots/
│   ├── learning_curve.png    # Reward progression over training
│   └── q_table_heatmap.png   # Learned Q-values visualization
└── README.md
```

---

## ⚙️ Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Learning Rate (α) | 0.1 | Step size for Q-value updates |
| Discount Factor (γ) | 0.99 | Weight given to future rewards |
| Epsilon (start) | 1.0 | Initial exploration rate |
| Epsilon (min) | 0.01 | Minimum exploration rate |
| Epsilon Decay | 0.995 | Decay rate per episode |
| State Buckets | (6,6,12,12) | Discretization bins per dimension |
| Training Episodes | 2000 | Total episodes trained |

---

## 📊 Results

| Metric | Value |
|---|---|
| Best Avg Reward (100 ep) | 209.1 |
| Final Avg Reward (100 ep) | 209.1 |
| Solved Threshold | 195.0 |
| Status | ✅ Solved |

**The agent consistently surpasses the 195 reward threshold after ~600 episodes,
demonstrating successful convergence of the Q-Learning algorithm.**

---

## 🚀 Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/Soham-1804/cartpole-rl-agent.git
cd cartpole-rl-agent
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the agent**
```bash
python train.py
```

**4. Visualize results**
```bash
python visualize.py
```

---

## 🔬 Key Implementation Details

**State Discretization:** CartPole has a continuous observation space
(cart position, cart velocity, pole angle, pole angular velocity). Since
Q-Learning requires a discrete state space, each dimension is bucketed
into bins — converting the infinite continuous space into a finite
(6 × 6 × 12 × 12) = 5,184 state Q-table.

**Why Q-Learning over Deep RL?**
Q-Learning from scratch forces a deep understanding of the fundamentals —
the Bellman equation, exploration-exploitation tradeoff, and convergence
behavior — without hiding the math behind neural network abstractions.

---

## 🛣️ What's Next

- [ ] Implement Deep Q-Network (DQN) with neural function approximation
- [ ] Add Double DQN to reduce Q-value overestimation
- [ ] Extend to LunarLander-v2 environment
- [ ] Compare Q-Learning vs DQN performance curves

---

## 👤 Author

**Sohamgiri Gosai**
B.Tech Information Technology — Dharmsinh Desai University (2024–2028)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/sohamgiri-gosai-470a71345/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Soham-1804)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-green)](https://sohamgirigosai-portfolio.netlify.app/)

---

*Built from scratch as part of my journey into AI/ML research —
targeting MS/PhD admission at NYU Courant/CDS, Fall 2028.*
