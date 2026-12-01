# Module 13 Exercise Solutions — Reinforcement Learning

> Reference solutions for Beginner, Intermediate, and Advanced exercises across Lessons 01–09 in `13_Reinforcement_Learning/`.

---

## Lesson 01 — RL Fundamentals: Agents, Environments, MDPs
1. **Episodic Return ($G_0 = \sum_{t=0}^{T-1} \gamma^t r_{t+1}$)**:
   ```python
   def discounted_return(rewards: list[float], gamma: float = 0.95) -> float:
       G = 0.0
       for r in reversed(rewards):
           G = r + gamma * G
       return float(G)
   ```
   For `[-1, -1, 10]` and `gamma=0.9`: $G_0 = -1 + 0.9(-1) + 0.81(10) = 6.20$.
2. **Stochastic Slippery Transition**: With probability $0.8$ move in intended direction and $0.1$ each perpendicular direction, `step(action)` samples outcome via `rng.choice` and logs updated transition empirical frequencies.
3. **Horizon Discounting Sensitivity**: Sweeping $\gamma \in \{0.5, 0.9, 0.99\}$ shifts agent preference from nearest small reward (myopic) to distant large goal reward (far-sighted).

---

## Lesson 02 — Policies, Value Functions, and Bellman Equations
1. **Analytical 2-State Linear Solver**: Solve $(I - \gamma P^\pi) V^\pi = r^\pi$ via `np.linalg.solve(np.eye(nS) - gamma * P_pi, r_pi)` and verify exact parity with iterative policy evaluation (`max_diff < 1e-10`).
2. **Q-from-V Extraction**: Compute $Q^\pi(s, a) = \sum_{s'} P(s'|s,a)\bigl[R(s,a,s') + \gamma V^\pi(s')\bigr]$ for all `(s, a)` pairs.
3. **Optimality Gap Check**: Compare $V^*(s) - V^{\pi_{\text{rand}}}(s)$ across states and verify $\max_a Q^*(s, a) = V^*(s)$ up to tolerance `1e-8`.

---

## Lesson 03 — Dynamic Programming: Policy Iteration and Value Iteration
1. **Sweep Counter**: Count outer sweep iterations until `delta < 1e-8`; Value Iteration takes ~15–25 cheap sweeps vs Policy Iteration taking ~3–5 policy-improvement steps.
2. **Asynchronous In-Place Gauss-Seidel VI**: Update `V[s]` immediately inside the loop (`V[s] = max_a ...`) rather than writing to a separate `V_new` array; converges in ~30–40% fewer sweeps!
3. **Modified Policy Iteration**: Cap policy-evaluation inner loops at `k_eval = 3` sweeps per improvement step, bridging Value Iteration (`k=1`) and exact Policy Iteration (`k=inf`).

---

## Lesson 04 — Multi-Armed Bandits: Exploration vs Exploitation
1. **Incremental Sample-Average Update**: Update $Q_{n+1} = Q_n + \frac{1}{n}(R_n - Q_n)$ in $O(1)$ memory instead of storing all historical rewards.
2. **Optimistic Initial Values ($Q_0 = +5.0$ with greedy $\varepsilon=0$)**: Early disappointing draws pull overestimated arms downward, forcing systematic exploration of all arms during early pulls!
3. **UCB1 Confidence Tuning (`c in [0.5, 2.0, 4.0]`)**: `c=4.0` over-explores suboptimal arms, inflating cumulative regret; `c=2.0` balances exploration smoothly.

---

## Lesson 05 — Monte Carlo Methods for RL
1. **Every-Visit vs First-Visit MC**: Track `seen` per episode; Every-Visit updates on all occurrences of `s` within an episode while First-Visit updates only on the first time `s` appears (unbiased estimator).
2. **Off-Policy Weighted Importance Sampling**: Maintain numerator `C_num` and denominator `W_den` weighting returns by $\prod_{t} \frac{\pi(a_t|s_t)}{b(a_t|s_t)}$; Weighted IS dramatically reduces variance relative to Ordinary IS.
3. **Constant-$\alpha$ Non-Stationary MC**: Replace `1/N(s,a)` with fixed learning rate $\alpha = 0.05$ (`Q[s,a] += 0.05 * (G - Q[s,a])`) so non-stationary drift adapts smoothly.

---

## Lesson 06 — Temporal Difference Learning: SARSA and Q-Learning
1. **TD(0) Prediction MSE vs MC**: Track RMS error against exact DP $V^\pi$ over episodes; TD(0) exhibits lower variance and faster early drop.
2. **Double Q-Learning**: Maintain `Q1, Q2`; with prob 0.5 update `Q1(s,a) += alpha * (r + gamma * Q2(s', argmax_a' Q1(s', a')) - Q1(s,a))` to eliminate maximization bias on noisy rewards.
3. **Expected SARSA CliffWalk**: Compute target $\sum_{a'} \pi_\varepsilon(a'|s') Q(s', a')$, taking safer paths than Q-Learning (like SARSA) with lower update variance!

---

## Lesson 07 — Deep Q-Networks (DQN), Experience Replay, and Target Networks
1. **Polyak Soft Target Update**: Instead of periodic hard copy every $N$ steps, update $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$ with $\tau = 0.02$ every training batch.
2. **Huber / SmoothL1 Loss**: Replace `nn.MSELoss()` with `nn.SmoothL1Loss()` to clip outlier TD errors linearly and stabilize deep Q-value gradients.
3. **Double DQN Target**: Select `a_star = online_net(next_s).argmax(dim=1)` and evaluate value using `target_net(next_s).gather(1, a_star.unsqueeze(1))`, curbing Q-value overestimation.

---

## Lesson 08 — Policy Gradients and REINFORCE
1. **Entropy Regularization**: Subtract `beta * dist.entropy().mean()` (`beta=0.01`) from policy gradient loss to preserve stochastic exploration and prevent premature deterministic collapse.
2. **Learned Value Baseline $V_\phi(s)$**: Train a linear/MLP baseline via MSE against $G_t$ and multiply log-probs by standardized advantage `(G_t - V(s_t))` instead of raw $G_t$.
3. **Variance Audit**: Compute standard deviation of mini-episode parameter gradient norms with vs without baseline; baseline cuts variance sharply without biasing $\mathbb{E}[\nabla_\theta J]$.

---

## Lesson 09 — Actor-Critic, PPO Fundamentals, and Reward Design
1. **GAE($\lambda$) Advantage Estimator**: Compute $\delta_t = r_t + \gamma V(s_{t+1})(1-d_t) - V(s_t)$ and recurse $A_t = \delta_t + \gamma \lambda (1-d_t) A_{t+1}$ (`lambda=0.95`).
2. **PPO Clipped Loss Verification**: Verify numerically that when $A_t > 0$ and ratio $r_t(\theta) > 1 + \varepsilon$, objective hits flat ceiling $(1+\varepsilon)A_t$ giving zero gradient push beyond trust region!
3. **Potential-Based Reward Shaping**: Add $F(s, s') = \gamma \Phi(s') - \Phi(s)$ (e.g., $-\text{distance}(s', \text{goal})$); prove cyclic trajectories accumulate zero artificial positive loop reward!
