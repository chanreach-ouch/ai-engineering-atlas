# Module 13 Assessment Solutions

1. **Bellman Equations**:
   - $V^\\pi(s) = \\sum_a \\pi(a|s) \\sum_{s', r} P(s', r | s, a)[r + \\gamma V^\\pi(s')]$.
   - $Q^*(s, a) = \\sum_{s', r} P(s', r | s, a)[r + \\gamma \\max_{a'} Q^*(s', a')]$.
   - Value Iteration applies the Bellman Optimality operator repeatedly as a $\\gamma$-contraction mapping until convergence.
2. **SARSA vs Q-Learning**: SARSA is **on-policy** (bootstraps using $Q(s', a')$ for the actual exploratory action $a'$ including random $\\epsilon$-slips off the cliff), so it avoids the cliff edge; Q-Learning is **off-policy** (bootstraps using $\\max_{a'} Q(s', a')$, assuming optimal future play), so it learns the shortest cliff-hugging optimal policy while taking occasional $\\epsilon$ falls during exploration.
3. **DQN Stability**: (a) **Experience Replay** breaks strong temporal correlations between consecutive frames and reuses rare transitions across IID mini-batches; (b) **Target Network** freezes TD bootstrap targets $r + \\gamma \\max_{a'} Q_{\\theta^-}(s', a')$ for $C$ steps so the target isn't shifting at every single gradient update.
4. **Zero-Bias Baseline**: $\\mathbb{E}_{a \\sim \\pi}[\\nabla_\\theta \\log \\pi_\\theta(a|s) b(s)] = b(s) \\sum_a \\pi_\\theta(a|s) \\frac{\\nabla_\\theta \\pi_\\theta(a|s)}{\\pi_\\theta(a|s)} = b(s) \\nabla_\\theta \\sum_a \\pi_\\theta(a|s) = b(s) \\nabla_\\theta 1 = 0$.
5. **PPO Clipping**: When advantage $A_t > 0$, clipping stops $r_t$ from exceeding $1 + \\epsilon$ (removing incentive to make overly large probability jumps); when $A_t < 0$, clipping stops $r_t$ below $1 - \\epsilon$, keeping policy updates within a safe trust region without needing expensive second-order Fisher matrices.
