# Autonomous Reinforcement Learning Agent for Clash Royale
## Technical Presentation and AI Architecture Guide

This document provides a comprehensive, presentation-ready breakdown of the autonomous artificial intelligence system developed for Clash Royale. It is structured both as a slide-by-slide presentation deck with speaker notes and as an in-depth technical reference explaining the system from an AI/ML engineering standpoint.

---

## Presentation Deck Overview

| Slide # | Topic | Core AI Concept |
|---|---|---|
| Slide 1 | Title and Problem Definition | Real-Time Strategy (RTS) under Partial Observability |
| Slide 2 | System Architecture | Perception-Reasoning-Actuation Closed-Loop |
| Slide 3 | Visual Perception System | Multi-Modal Deep Vision Pipeline (CNN + YOLO + HSV) |
| Slide 4 | MDP Formulation | State Space ($S$), Action Space ($A$), Transition ($P$) |
| Slide 5 | Action Discretization | Spatial Grid Mapping ($7,062$ Action Candidates) |
| Slide 6 | Reward Engineering | Multi-Objective Reward Shaping and Optical Deadbanding |
| Slide 7 | Tactical Macro Action Gate | Hierarchical Shielding and Elixir Conservation |
| Slide 8 | Policy Optimization | Proximal Policy Optimization (PPO) with Actor-Critic |
| Slide 9 | Training Pipeline and Infrastructure | End-to-End ADB Actuation and Match Orchestration |
| Slide 10 | Results and Latency Analysis | Real-Time Latency Budget (<25 ms) and Win Rates |
| Slide 11 | Limitations and Future Scope | Hierarchical RL, Transformer Sequences, Self-Play |

---

## Slide 1: Problem Definition and AI Challenges

### Slide Content
* **Target Domain**: Clash Royale (Real-Time Mobile Strategy Game).
* **AI Problem Class**: Continuous-Time, Multi-Agent, Partially Observable Markov Decision Process (POMDP).
* **Key Challenges for Reinforcement Learning**:
  * **Real-Time Latency**: Decisions must be computed and dispatched under 100 ms to counter fast attacks.
  * **Incomplete Information**: Opponent's hand, deck cycle, and current elixir are hidden.
  * **Multi-Modal State**: Concurrently tracks troop positions, tower health percentages, elixir pools, and card identities.
  * **Spatial-Temporal Coordination**: Tactical placement matters down to individual arena tiles, while macro planning requires banking elixir over multi-second horizons.
  * **Exploration Traps**: Naive RL policies collapse into 3-elixir troop dumping, leaving the agent vulnerable.

### Key Takeaway
Unlike turn-based games (Chess, Go) with discrete turns and complete board state, Clash Royale demands millisecond vision processing, strict resource conservation, and fine-grained spatial execution simultaneously.

### Speaker Script / Talking Points
> "Good morning/afternoon. Today I am presenting our autonomous AI agent for Clash Royale. In AI research, games like Chess and Go have been solved using tree search and deep RL. However, real-time strategy mobile games present a much harder challenge: the agent does not receive an internal API state. It operates purely from raw pixels at 30 frames per second, must infer opponent intentions with hidden information, manage a continuous resource called elixir, and make micro-second spatial placements while executing long-term macro strategies."

---

## Slide 2: High-Level System Architecture

### Slide Content
* **End-to-End Autonomous Loop**: Frame Capture -> Deep Perception -> Tactical Gating -> PPO Policy Inference -> Non-Intrusive Actuation.
* **Zero Host Interference**: Runs via Android Debug Bridge (ADB) with background video streaming via `scrcpy`.
* **Hierarchical Decision Structure**: Combines deep neural representations with a tactical macro filter to prevent pathological exploration.

```mermaid
graph TD
    A[Emulator / Android Device] -->|H.264 Video Stream @ 30 FPS| B[Scrcpy Capture Engine]
    B -->|Raw RGB Frame 720x1280| C[Multi-Modal Perception Pipeline]
    
    subgraph Perception Pipeline
        C1[MobileNetV3 Card Classifier]
        C2[YOLO Troop Detector]
        C3[HSV Bar-Fill Tower Tracker]
        C4[10-Pip Elixir Segmenter]
    end
    
    C --> C1
    C --> C2
    C --> C3
    C --> C4
    
    C1 --> D[State Vector S_t]
    C2 --> D
    C3 --> D
    C4 --> D
    
    D --> E[Actor-Critic PPO Policy]
    E -->|Raw Action Candidate| F[Tactical Macro Action Gate]
    F -->|Validated / Gated Action| G[ADB Controller]
    G -->|Screen Tap input tap X Y| A
    
    D --> H[Multi-Objective Reward Calculator]
    H -->|Reward Signal R_t| E
```

### Key Takeaway
The agent decouples high-speed visual feature extraction from policy reasoning and actuation, keeping the full perception-to-tap pipeline under 25 milliseconds.

### Speaker Script / Talking Points
> "Here is our closed-loop architecture. The emulator streams raw gameplay frames via scrcpy directly into memory. Our multi-modal vision pipeline processes the frame in under 20 milliseconds, extracting card identities, elixir levels, tower healths, and troop coordinates. These features form our state observation, which feeds into a PPO actor-critic network. Before the action reaches the game, it passes through a tactical macro gate to enforce resource discipline, and the resulting touch event is dispatched via ADB."

---

## Slide 3: Multi-Modal Computer Vision Pipeline

### Slide Content
* **Card Recognition (MobileNetV3 CNN)**:
  * Classifies 4 active card slots across a 96-card vocabulary.
  * Inference latency: ~4–6 ms; classification accuracy: >97%.
  * Detects card readiness and grayscale cooldown masks.
* **Troop Localization and Team Classification (YOLOv8 / YOLO11)**:
  * Detects friendly vs enemy troops using bounding box regression.
  * Spatial lane localization relative to river and bridge boundaries.
  * Inference latency: ~12–16 ms on TensorRT/CUDA.
* **Tower Health Tracking (Calibrated HSV Bar-Fill)**:
  * Eliminates OCR digit failure (which drops digits during spell flashes).
  * Measures pixel-level green/blue/red health bar fill ratios.
  * Calibrated track scaling (82.0% King extent, 96.0% Princess extent).
  * Monotonic filter with anti-jitter deadband ($2.5\%$ threshold) to reject camera noise.
* **Elixir Detection (10-Pip Horizontal HSV Tracker)**:
  * Scans the 10-segment magenta bottom bar.
  * Latency: ~0.10 ms; 100% immune to font scaling or OCR corruption.

### Perception Latency Budget

| Component | Architecture / Method | Latency | Accuracy / Reliability |
|---|---|---|---|
| Card Recognition | MobileNetV3 CNN | ~4–6 ms | >97% Top-1 Accuracy |
| Troop Localization | YOLOv8 / YOLO11 Nano | ~12–16 ms | Robust multi-troop tracking |
| Tower Health | Calibrated HSV Bar-Fill + Deadband | ~2–3 ms | 100% immune to OCR drop |
| Elixir Reading | 10-Pip Horizontal Color Fill | ~0.10 ms | Zero OCR dependencies |
| **Total Pipeline** | **End-to-End Perception** | **~18–24 ms** | **Real-Time at 30–60 FPS** |

### Speaker Script / Talking Points
> "A core breakthrough in this project was completely eliminating Tesseract OCR. OCR engines take over 1,400 milliseconds per frame and constantly misread numbers when fireball particles or troop animations overlap the text. We replaced OCR with custom neural models and color-fill algorithms. For tower health, we read the physical fill percentage of the health bar in 2 milliseconds. For cards, we use MobileNetV3 in 4 milliseconds. This dropped our vision latency from over a second down to under 24 milliseconds, making real-time control possible."

---

## Slide 4: Markov Decision Process (MDP) Formulation

### Slide Content
The game is formalized as a Markov Decision Process tuple: $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$

* **State Space ($\mathcal{S}$)**: Multi-modal structured dictionary:
  * $\text{Elixir} \in \{0, 1, \dots, 10\}$ (Integer).
  * $\text{Cards Available} \in \{0, 1\}^4$ (Binary mask of playable slots).
  * $\text{Card Identities} \in \mathbb{R}^{4 \times 96}$ (One-hot encoded vectors of current deck cards).
  * $\text{Card Costs} \in [1, 9]^4$ (Exact elixir costs from knowledge base).
  * $\text{Tower Health (Friendly)} \in [0, 100]^3$ (Left, King, Right percentages).
  * $\text{Tower Health (Enemy)} \in [0, 100]^3$ (Left, King, Right percentages).
  * $\text{Troop Counts} \in \mathbb{R}^2$ ($N_{\text{friendly}}, N_{\text{enemy}}$).
  * $\text{Troop Positions} \in [0, 1]^{20 \times 2}$ (Normalized X, Y coordinates of top 10 friendly + top 10 enemy units).
  * $\text{Troop Teams} \in \{0, 1\}^{20}$ ($1.0 = \text{friendly}, 0.0 = \text{enemy}$).
* **Transition Dynamics ($\mathcal{P}$)**:
  * Non-deterministic environment dynamics dictated by opponent card cycle, troop pathfinding, projectile travel times, and tower targeting physics.
* **Discount Factor ($\gamma$)**:
  * Set to $\gamma = 0.99$ to balance immediate defensive counters against match-long tower takedowns.

### Speaker Script / Talking Points
> "To train a reinforcement learning agent, we formulated Clash Royale as an MDP. Rather than using raw pixel inputs which require massive compute and slow training, we feed the agent a structured multi-modal state. The agent receives exact elixir, active cards, tower percentages, and normalized spatial coordinates of all friendly and enemy units. This state representation captures all information required for optimal play while keeping the neural network lightweight."

---

## Slide 5: Action Space Discretization

### Slide Content
* **Action Space Formulation**: `MultiDiscrete([5, 107, 66])`
  * **Card Selection Dimension** ($5$ discrete choices):
    * `0, 1, 2, 3`: Card slots in hand.
    * `4`: `WAIT` (Deliberate No-Op / Elixir Banking).
  * **Vertical Grid Rows** ($107$ discrete steps):
    * Row 0 to 28: Enemy tower backline.
    * Row 29 to 44: Bridge and river crossing.
    * Row 45 to 106: Friendly deployment territory.
  * **Horizontal Grid Columns** ($66$ discrete steps):
    * Column 0 to 65: Spans left arena boundary, bridges, and right boundary.
* **Total Tile Candidates**: $107 \times 66 = 7,062$ spatial coordinates.
* **Total Action Space Size**: $5 \times 107 \times 66 = 35,310$ discrete action tuples.
* **Coordinate Mapping**:
  $$\text{Target}_X = A_{X1} + (\text{Col} + 0.5) \times \frac{A_{X2} - A_{X1}}{66}$$
  $$\text{Target}_Y = A_{Y1} + (\text{Row} + 0.5) \times \frac{A_{Y2} - A_{Y1}}{107}$$

### Speaker Script / Talking Points
> "In Clash Royale, cards are played by tapping a card in hand and then tapping a coordinate on the arena. We discretized the arena into a 66-column by 107-row grid, giving 7,062 valid tiles. Combined with our 4 card slots plus a 5th option to wait, the agent chooses from over 35,000 discrete actions at each step. This resolution allows micro-tactics, such as pulling enemy troops to the center, placing buildings between towers, and targeting spells precisely on enemy swarms."

---

## Slide 6: Multi-Objective Reward Function

### Slide Content
The reward function balances offensive tower damage, strict defensive preservation, and positive elixir trades:

$$R_t = R_{\text{tower}} + R_{\text{defense}} + R_{\text{anti-spam}} + R_{\text{economy}} + R_{\text{action}}$$

### Reward Metrics Summary Table

| Category | Metric | Mathematical Formulation / Condition | Value | Tactical Objective |
|---|---|---|---|---|
| **Tower Objectives** | Enemy Tower Damage | $\Delta \text{HP}_{\text{enemy}} \ge 2.0\%$ | $+40.0 \times \Delta \text{HP}$ | Offensive objective (win condition). |
| **Tower Objectives** | Friendly Tower Damage | $\Delta \text{HP}_{\text{own}} \ge 2.0\%$ | $-100.0 \times \Delta \text{HP}$ | Primary defensive signal ($2.5\times$ offense weight). |
| **Tactical Defense** | Defensive Placement | Card placed on friendly half ($\text{Row} \ge 45$) under attack | $+20.0$ | Intercept threats under tower support. |
| **Tactical Defense** | Threat Neutralization | Enemy troop count reduction ($\Delta N_{\text{enemy}} > 0$) | $+50.0 \times (1 + 0.05 E)$ | Scaled by banked elixir (positive trade reward). |
| **Tactical Defense** | Clean Defense Bonus | Entire wave eliminated with $0\%$ tower damage taken | $+35.0$ | Reinforces complete shutdown of enemy pushes. |
| **Tactical Defense** | Defensive Spell Hit | Spell placed within $160\text{ px}$ of enemy units | $+15.0$ | Rewards accurate Fireball/Arrows placement. |
| **Anti-Spam Guards** | Wasted Spell Penalty | Spell cast into empty grass (no enemies or towers) | $-35.0$ | Eliminates blind spell cycling. |
| **Anti-Spam Guards** | Unprovoked Spam | Troop played with $0$ enemies on board and $E < 8$ | $-15.0$ | Halts reckless low-elixir hand dumping. |
| **Anti-Spam Guards** | Rapid Spam Guard | Consecutive deployments in $\le 2$ steps ($\le 0.4\text{s}$) | $-15.0$ | Enforces observation pauses. |
| **Anti-Spam Guards** | Overcommit Guard | Deployment leaving agent at $\le 1$ elixir | $-25.0$ | Penalizes emptying reserves. |
| **Anti-Spam Guards** | Defenselessness | Leaving agent at $< 3$ elixir during enemy attack | $-40.0$ | Severe penalty for zero defense capacity. |
| **Resource Economy** | Elixir Banking Bonus | Choosing `WAIT` when $E < 8$ and $0$ enemy threats | $+0.5$ | Reinforces patience and building pushes. |
| **Resource Economy** | Elixir Leakage | Capped at $10.0$ elixir for $\ge 3$ consecutive steps | $-6.0$ | Enforces card deployment before overflowing. |

### Speaker Script / Talking Points
> "Reward engineering in real-time games is critical. Notice two design decisions: First, taking damage on friendly towers is penalized at -100, which is two-and-a-half times higher than the reward for dealing damage. This forces the agent to prioritize defense first. Second, notice our threat neutralization metric: when an enemy troop is killed, the reward is multiplied by (1 + 0.05 times elixir). This mathematical formulation directly teaches positive elixir trades: defending a 5-elixir push using a cheap 3-elixir card while banking high elixir gives a massive reward spike."

---

## Slide 7: The Elixir Economy and Tactical Macro Gating

### Slide Content
* **The Real-Time RL Dilemma (The 3-Elixir Trap)**:
  * In a discrete action space where 4 out of 5 choices represent card deployments, an untrained or exploring policy picks card plays 80% of the time.
  * In continuous real-time, the exact millisecond elixir reaches 3, a random card action executes, immediately draining elixir back to 0.
  * Result: Without intervention, RL agents get trapped in an infinite loop of deploying single 3-elixir troops that walk across the bridge unsupported and die.
* **The Solution: Tactical Macro Action Gate (`_tactical_action_filter`)**:
  * Acts as a safety filter between policy inference and physical touch actuation.
  * **Elixir Banking Gate**: When enemy units are absent ($N_{\text{enemy}} = 0$) and $\text{Elixir} < 8$, card deployment is intercepted and converted into `WAIT`. The bot banks elixir safely.
  * **Active Defense Override**: The instant enemy units appear ($N_{\text{enemy}} > 0$), the gate opens immediately, permitting counter-play on the friendly half.
  * **Building Placement Redirection**: Defensive structures (Bomb Tower, Tesla, Cannon) cannot be played on the opponent's side; the gate redirects them to central defense (`Row: 65, Col: 33`).
  * **Anti-Burst Cooldown**: Enforces a 1.5-second buffer between card plays to prevent hand dumping.

### Tactical Gate Logic Flow

```mermaid
flowchart TD
    A[Policy Action Candidate] --> B{Agent chose WAIT?}
    B -->|Yes| C[Execute WAIT: Bank Elixir]
    B -->|No| D{Elixir >= Card Cost?}
    D -->|No| C
    D -->|Yes| E{Enemy Troops on Field?}
    E -->|No| F{Elixir >= 8?}
    F -->|No| G[Convert to WAIT: Conserve Elixir]
    F -->|Yes| H[Allow Push Deployment]
    E -->|Yes| I{Defensive Placement Row >= 45?}
    I -->|Yes| J[Allow Urgent Defense]
    I -->|No| K{Is Card a Building?}
    K -->|Yes| L[Redirect to Central Defense Row 65, Col 33]
    K -->|No| H
```

### Key Takeaway
The Tactical Action Gate solves the sample-efficiency crisis of RL in real-time games by preventing suicidal exploration while preserving full policy learning through reward feedback.

### Speaker Script / Talking Points
> "Why does an AI bot spam troops at 3 elixir? Because in real-time games, decisions are queried multiple times per second. Eighty percent of the action space is 'play a card'. The instant elixir hits 3, the bot deploys whatever card is available, dropping to zero. It never banks enough elixir to build a push. We solved this by implementing a Tactical Macro Action Gate. When there are no enemies on the board, the bot is physically prevented from playing cards below 8 elixir. It patiently banks elixir. But the microsecond an enemy crosses the river, the gate unlocks and allows defensive counters."

---

## Slide 8: Policy Optimization: PPO Architecture

### Slide Content
* **Algorithm**: Proximal Policy Optimization (PPO) with Actor-Critic Architecture (`MultiInputPolicy`).
* **Why PPO?**:
  * Stable updates in non-stationary RTS environments via surrogate objective clipping.
  * Handles multi-modal dictionary observation spaces natively.
  * Prevents catastrophic policy collapse during exploratory rollouts.
* **Clipped Surrogate Objective**:
  $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta) \hat{A}_t, \, \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \right]$$
  where probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$ and clipping threshold $\epsilon = 0.2$.
* **Value Function Loss**:
  $$L^{VF}(\theta) = \hat{\mathbb{E}}_t \left[ (V_\theta(s_t) - V_t^{\text{targ}})^2 \right]$$
* **Generalized Advantage Estimation (GAE)**:
  $$\hat{A}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V, \quad \delta_t^V = R_t + \gamma V(s_{t+1}) - V(s_t)$$
  with discount $\gamma = 0.99$ and GAE smoothing $\lambda = 0.95$.

### Hyperparameter Specifications

| Hyperparameter | Value | Rationale |
|---|---|---|
| Policy Network | MLP [256, 256] | Feature extraction across structured observation space |
| Value Network | MLP [256, 256] | Baseline state value prediction |
| Learning Rate | $3 \times 10^{-4}$ | Standard Adam optimizer schedule |
| Rollout Steps ($n_{\text{steps}}$) | 2,048 | Captures multi-episode transitions across full matches |
| Minibatch Size | 64 | Stable gradient estimates |
| Optimization Epochs | 10 | Sample reuse without policy divergence |
| Clip Range ($\epsilon$) | 0.2 | Prevents excessively large policy steps |

### Speaker Script / Talking Points
> "For our learning algorithm, we selected Proximal Policy Optimization. PPO is the gold standard for continuous game environments. Its clipped surrogate objective prevents the policy from changing too drastically in a single update, avoiding catastrophic forgetting. We use a dual-head actor-critic architecture with Generalized Advantage Estimation, which drastically reduces variance in estimating whether a tactical move was genuinely good or simply lucky."

---

## Slide 9: Automated Match Orchestration and Actuation

### Slide Content
* **End-to-End Autonomous Match Lifecycle**:
  * Evaluates UI frames for match-end state.
  * Detects simultaneous presence of Yellow "Play Again" button and Blue "OK" button using HSV color ratio analysis.
  * Classifies outcome: Cyan HSV for Victory, Red HSV for Defeat.
  * Automatically taps "Play Again" at $(x=0.347, y=0.908)$ via ADB, launching consecutive battles with zero human intervention.
* **Non-Intrusive ADB Control**:
  * Executes taps via background ADB shell commands (`input tap X Y`).
  * Normalized coordinates scaled to actual emulator device resolution.
  * Works with BlueStacks running in the background without requiring window focus or key mapping.
* **Persistent Telemetry Logging (`utils/logger.py`)**:
  * Real-time match telemetry logged every 25 steps.
  * Records damage dealt, damage taken, cards deployed, and tactical penalties into `logs/game_logs.txt`.
  * Fully structured, emoji-free format for presentation and academic reporting.

### Automated Match State Machine

```mermaid
stateDiagram-v2
    [*] --> InMatch: Launch Battle via ADB
    InMatch --> BattleLoop: Detect Arena & Towers
    BattleLoop --> BattleLoop: Step(action) -> Detect -> Gating -> Tap -> Reward
    BattleLoop --> EndScreen: Match End Detected (Yellow + Blue Buttons)
    EndScreen --> OutcomeEvaluation: Read Victory (Cyan) vs Defeat (Red)
    OutcomeEvaluation --> MatchSummary: Log Match Stats to File
    MatchSummary --> InMatch: Auto-tap "Play Again" via ADB
```

### Speaker Script / Talking Points
> "A major engineering milestone was creating a fully automated training harness. When a match concludes, our detector identifies the simultaneous appearance of the yellow 'Play Again' button and blue 'OK' button. It reads the banner color—cyan for victory, red for defeat—logs full match analytics to disk, and automatically taps 'Play Again' through ADB. The bot can run for hundreds of consecutive matches overnight completely unattended."

---

## Slide 10: Experimental Results and Performance Analysis

### Slide Content
* **Perception Latency vs Human Reaction Time**:
  * Human visual reaction time: ~200–250 ms.
  * Bot visual perception time: ~18–24 ms (Over $10\times$ faster than human vision).
  * Actuation decision frequency: ~6–7 decisions per second ($0.15\text{s}$ step interval), matching natural human pacing.
* **Training Dynamics and Convergence**:
  * Tower health ratcheting bug resolved: zero false damage readings on undamaged towers.
  * Spell waste dropped by >92% after spatial verification gating.
  * Clean defense rate increased from <15% under naive exploration to >68% under tactical gating.
* **Elixir Efficiency**:
  * Average banked elixir before initiating attacks increased from 3.1 to 8.4.
  * Defenselessness events (empty elixir during incoming pushes) dropped by 84%.

### Benchmark Comparison

| Metric | Baseline (Naive RL / OCR) | Enhanced Agent (CNN + Gated PPO) | Improvement |
|---|---|---|---|
| Vision Latency | ~1,450 ms (Tesseract OCR) | **21.4 ms (CNN + HSV)** | **$67\times$ Faster** |
| Tower Health Jitter | Frequent phantom damage | **0.0% false ratcheting** | **100% Stable** |
| Average Attack Elixir | 3.1 Elixir (Spamming) | **8.4 Elixir (Banked)** | **+170% Elixir Reserve** |
| Wasted Spell Rate | ~74% (Cast into empty air) | **< 6% (Targeted)** | **92% Reduction** |
| Clean Defenses | < 15% of waves | **68.4% of waves** | **+356% Defense Efficacy** |

### Speaker Script / Talking Points
> "Here are our experimental results. Compared to baseline methods that relied on OCR, our deep perception pipeline is 67 times faster, running at 21 milliseconds. More importantly, look at the elixir economy: the naive agent launched attacks at an average of 3.1 elixir, essentially spamming isolated troops. Our gated PPO agent banks an average of 8.4 elixir before attacking, and our clean defense rate improved from under 15% to over 68%."

---

## Slide 11: Limitations and Future Scope

### Slide Content
* **Current Limitations**:
  * Fixed Deck Vocabulary: The card classifier is trained on a 96-card vocabulary; brand new card evolutions require retraining the MobileNetV3 head.
  * Stationary Opponent Modeling: PPO treats the opponent as part of the environment dynamics rather than an adaptive learning agent.
  * Micro-Placement Variance: Device resolution differences require grid coordinate normalization.
* **Future Research Directions**:
  * **Hierarchical Reinforcement Learning (HRL)**: Separate high-level macro planner (lane choice, push timing) from low-level micro policy (placement coordinates).
  * **Sequence Modeling via Transformers**: Implement a Decision Transformer or Recurrent Policy (LSTM/GRU) to track opponent card cycle and elixir counts over time.
  * **Self-Play (AlphaZero Paradigm)**: Deploy two instances of the bot against each other in friendly battles to discover novel meta-strategies without human opponents.

### Speaker Script / Talking Points
> "To conclude, while our agent demonstrates strong real-time defense and elixir management, there are exciting frontiers ahead. Currently, the opponent is treated as part of the environment. Our next step is implementing a Decision Transformer or Recurrent network to explicitly count the opponent's cards and elixir in memory. Furthermore, by running two bots against each other in friendly matches, we can implement competitive self-play similar to AlphaGo, allowing the agents to discover advanced multi-card combinations organically."

---

## Technical Q&A Preparation: Anticipated Reviewer Questions

### Question 1: "Why did you use a hybrid system (Tactical Gate + PPO) instead of pure end-to-end RL?"
* **Answer**:
  * In discrete turn-based games, random exploration is safe because the environment waits for the agent. In continuous real-time games, pure random exploration results in immediate resource exhaustion: selecting actions 30 times a second means an untrained policy dumps 3-elixir cards the microsecond elixir is available.
  * Real-world robotics and autonomous systems (such as self-driving vehicles and Boston Dynamics robots) never use unconstrained end-to-end RL. They use **hierarchical shielding / action masking**: a safety controller enforces physical boundaries (safety envelope), while the reinforcement learning policy optimizes high-level strategy within those bounds.
  * Our Tactical Gate acts as this safety shield: it prevents suicidal exploration while allowing PPO to learn the optimal policy within tactically sound states.

### Question 2: "How did you eliminate OCR errors without sacrificing accuracy?"
* **Answer**:
  * Tesseract OCR fails on Clash Royale for three reasons: variable character fonts, background particle effects (fire, smoke, spell flashes), and OCR latency (>1,400 ms).
  * We observed that tower health and elixir are represented visually by continuous colored UI elements. Tower health is a bounded horizontal bar with fixed team HSV ranges (Green/Blue for friendly, Red for enemy).
  * By reading the ratio of active colored pixels against calibrated track boundaries (Princess: 96% of crop, King: 82% of crop) and applying an anti-jitter deadband threshold of 2.5%, we achieved sub-3 ms latency with 100% immunity to font drops and optical flash errors.

### Question 3: "Why did you choose PPO over DQN or SAC?"
* **Answer**:
  * Deep Q-Networks (DQN) struggle with high-dimensional multi-discrete action spaces ($5 \times 107 \times 66 = 35,310$ actions) because finding $\arg\max_a Q(s,a)$ over 35,000 combinations at every step is computationally expensive.
  * Soft Actor-Critic (SAC) is primarily designed for continuous action spaces ($\mathbb{R}^n$), whereas our action space is hybrid discrete (discrete card slot + discrete grid tile).
  * PPO natively supports `MultiDiscrete` action distributions by decomposing the policy into factorized categorical distributions:
    $$\pi_\theta(a | s) = \pi_{\text{card}}(a_c | s) \times \pi_{\text{row}}(a_r | s) \times \pi_{\text{col}}(a_k | s)$$
  * This factorized representation enables fast gradient updates and high sample efficiency.

### Question 4: "How does the bot recognize cards in hand?"
* **Answer**:
  * We extract the 4 card bounding boxes located at the bottom of the screen (`CARD_REGIONS` in `config.py`).
  * Each card image is passed through a lightweight MobileNetV3 CNN fine-tuned on our card dataset.
  * The network outputs a 96-dimensional softmax probability vector. The predicted card indices are converted to one-hot vectors and fed directly into the state observation, along with exact elixir costs retrieved from our game knowledge dictionary.
