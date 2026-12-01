# Module 13 Assessment — Reinforcement Learning

1. **Bellman Expectation vs Optimality (20 pts)**: Write both the Bellman Expectation Equation for $V^\\pi(s)$ and the Bellman Optimality Equation for $Q^*(s, a)$, explaining how Value Iteration solves the non-linear optimality operator.
2. **SARSA vs Q-Learning on CliffWalking (20 pts)**: Why does $\\epsilon$-greedy **SARSA** learn a safer path away from a cliff edge while $\\epsilon$-greedy **Q-Learning** hugs the cliff edge during training?
3. **Why DQN Needs Replay Buffer + Target Network (20 pts)**: Explain the two deadly-triad instabilities solved by Experience Replay and frozen/Polyak Target Networks in DQN.
4. **REINFORCE Baseline Variance Reduction (20 pts)**: Prove that subtracting any state-only baseline $b(s_t)$ from return $G_t$ in $\\nabla_\\theta J = \\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a_t|s_t)(G_t - b(s_t))]$ introduces **zero bias** while reducing gradient variance.
5. **PPO Clipped Surrogate Objective (20 pts)**: Explain how $r_t(\\theta) = \\frac{\\pi_\\theta(a_t|s_t)}{\\pi_{\\theta_{\\text{old}}}(a_t|s_t)}$ and `clip(r_t, 1 - eps, 1 + eps)` prevent destructive policy collapses during updates.
