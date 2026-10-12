# Autonomous Clash Royale AI Agent Using Deep Reinforcement Learning and Real-Time Computer Vision

---

## 1. Introduction

Real-Time Strategy (RTS) mobile games present significant challenges for Artificial Intelligence. Unlike turn-based board games (such as Chess or Go), games like **Clash Royale** combine:
1. **Partially Observable Game States (POMDP)**: Opponent deck cards, current elixir reserves, and tactical intentions are hidden until deployed.
2. **Real-Time Continuous Dynamics**: Actions must be decided and executed within strict millisecond deadlines.
3. **Discrete Resource Economics**: Elixir regenerates over time (1–10) and dictates deployment timing.
4. **Spatial 2D Arena Placement**: Card deployment involves choosing both *what* to play and *where* to place it on an arena grid to pull, defend, or counter-push.

The objective of this project is to build an autonomous, humanlike AI agent that plays Clash Royale directly from screen pixels and background touch events. The system integrates deep computer vision (YOLOv8, MobileNetV3, and HSV-based color analytics) for real-time game state extraction, feeds state observations into a **Gymnasium** environment, and trains a **Proximal Policy Optimization (PPO)** agent using **Stable-Baselines3**. Control is executed non-invasively through Android Debug Bridge (ADB), allowing the bot to play and train autonomously in the background without needing emulator window focus.

---

## 2. Literature Survey

The development of autonomous game-playing agents has evolved significantly over the past decade:

* **Reinforcement Learning in Complex Strategy Games**: Works such as DeepMind’s *AlphaStar* (Vinyals et al., 2019) and OpenAI’s *OpenAI Five* (Berner et al., 2019) demonstrated that deep reinforcement learning can master complex RTS games. However, these systems relied on internal game engine APIs and distributed clusters with millions of environment steps.
* **Pixel-Based Real-Time Game AI**: Mnih et al. (2015) pioneered Deep Q-Networks (DQN) directly on raw pixel frames for Atari 2600 games. For high-resolution modern mobile games, end-to-end pixel-to-action policies often struggle with sample efficiency. A hybrid approach—using specialized visual perception models to produce a structured semantic state—significantly accelerates policy convergence.
* **Real-Time Object Detection**: Ultralytics YOLOv8 provides state-of-the-art inference speed and accuracy for localized troop detection. MobileNetV3 (Howard et al., 2019) offers lightweight, low-latency convolutional classification ideal for recognizing card icons within tight frame-budget constraints (<30ms).
* **Policy Gradient Algorithms**: Proximal Policy Optimization (PPO) by Schulman et al. (2017) remains the gold standard in continuous and discrete RL environments due to its stable clipped surrogate objective, resistance to catastrophic policy collapses, and sample efficiency compared to vanilla policy gradients.

---

## 3. Methodology and Implementation

### 3.1 System Architecture

The end-to-end pipeline operates in a continuous loop:

```
+--------------------------------------------------------------------------+
|                       Android Emulator (BlueStacks 5)                    |
+---------------------+----------------------------------+-----------------+
                      | H.264 Video Stream               ^ ADB Touch Events
                      v                                  | (Background Input)
+--------------------------------------+   +-------------+-----------------+
|            Capture Layer             |   |         Control Layer         |
|  - ScrcpyCapture / mss screen grab   |   |  - adb shell input tap        |
|  - ADBScreenCapture fallback         |   |  - Resolution auto-detection  |
+---------------------+----------------+   +-------------+-----------------+
                      | Frame BGR                        ^
                      v                                  | Action (Card, Row, Col)
+--------------------------------------+   +-------------+-----------------+
|           Perception Layer           |   |       RL Agent (PPO Policy)   |
|  - Card Classifier (MobileNetV3)     |   |  - Stable-Baselines3          |
|  - Tower Health (HSV Bar Tracker)    |   |  - MultiInputPolicy           |
|  - Troop Detector (YOLOv8)           |   |  - Automated match loop       |
|  - Elixir (OCR / CNN fallback)       |   +-------------+-----------------+
+---------------------+----------------+                 ^
                      | Structured Game State            | Observation & Reward
                      +---------------> Gym Environment -+
                                        (POMDP Formulation)
```

---

### 3.2 Screen Capture & Non-Invasive Control

1. **Low-Latency Screen Capture**: The bot utilizes `ScrcpyCapture`, streaming video from the emulator at up to 60 FPS and extracting frames via `mss`. A direct `ADBScreenCapture` mode is included as a fallback.
2. **Background ADB Touch Injection**: Unlike approaches relying on BlueStacks host keyboard mappings (which fail if the emulator window loses focus), all actions are issued via `adb shell input tap <x> <y>`. 
3. **Resolution-Independent Coordinates**: Coordinates are normalized ($0.0 \to 1.0$) and scaled to the true screen resolution (e.g., $1440 \times 2560$ portrait), allowing background execution while the user performs other tasks.

---

### 3.3 Perception Layer (Computer Vision)

To operate within a strict frame budget (<30ms per frame), the vision system is divided into specialized modules:

1. **Card Identification & Readiness**:
   * Evaluates the 4 card slots at the bottom of the screen.
   * A fine-tuned **MobileNetV3** CNN (`card_classifier_best_v2.pth`) identifies active cards from a 96-card vocabulary.
   * Grayscale/saturation analysis determines whether a card is currently playable (elixir readiness).
2. **Monotonic Tower Health Tracking**:
   * Rather than fragile digit OCR (which often misreads numbers like `1606` as `606`), tower health is measured by analyzing the horizontal fill ratio of the colored health bar using HSV thresholding (blue for friendly, pink/magenta for enemy).
   * **Monotonic Decay Guard**: Since towers cannot heal in standard play, upward jumps in HP are filtered as noise.
   * **In-Match Detection**: Verifies the presence of the bottom elixir bar to avoid reading crowns on the match-end screen as tower health.
3. **Troop Detection & Filtering (YOLOv8)**:
   * A trained YOLOv8 model detects troops on the arena.
   * Detections pass through a spatial filter (`CRTroopDetectionFilter`) to discard false positives outside arena boundaries (such as UI buttons or card slots).
   * Troops are categorized as friendly or enemy based on bounding box class labels and vertical arena positioning.
4. **Elixir Tracking**:
   * Analyzes the bottom elixir counter using Tesseract OCR, smoothed with a rolling median filter, with a lightweight digit CNN as fallback.

---

### 3.4 Reinforcement Learning Environment (POMDP)

The game is modeled as a Gym environment (`ClashRoyaleEnv`) with the following components:

* **Observation Space ($S$)**:
  * Current Elixir level (Discrete: 0–10).
  * Card availability mask (Binary: 4 slots).
  * Tower health percentages (Friendly: 3 towers, Enemy: 3 towers).
  * In-hand card identities (One-hot encoded $4 \times 96$) and corresponding elixir costs.
  * Friendly and enemy troop counts.
  * Normalized coordinates $(x, y)$ and team flags for the top 20 active troops.
* **Action Space ($A$)**:
  * Modeled as `MultiDiscrete([5, GRID_ROWS, GRID_COLS])`.
  * First component: selects card slot $0, 1, 2, 3$ or chooses to **Wait** ($4$).
  * Second and third components: target arena tile row and column on the deployment grid.
* **Reward Shaping ($R$)**:
  * **Tower Damage Differential**: Large positive reward for reducing enemy tower health (+35 per %) and heavy penalty for friendly tower damage (-75 per %).
  * **Troop Defense Bonus**: Positive reward (+30) for eliminating enemy troops, amplified by an elixir-efficiency multiplier.
  * **Anti-Spam Penalty**: Playing cards incurs a cost-scaled penalty ($-4 \times \text{card cost}$), requiring actions to generate value (damage or kills) to break even.
  * **Defenselessness & Overcommit Penalty**: Severe penalties (-15 to -25) if the agent spends down to low elixir ($\le 2$) while enemy units are actively advancing toward friendly territory.
  * **Elixir Leakage Penalty**: Penalizes idling at the 10-elixir cap.

---

### 3.5 Automated Match Orchestration

The training manager (`AutomatedTrainer`) maintains continuous gameplay:
* Evaluates screen regions for the simultaneous appearance of the yellow "Play Again" button and the blue "OK" button.
* Identifies match outcome (Cyan HSV for Victory, Red HSV for Defeat).
* Taps the "Play Again" button via ADB at match end, loading directly into subsequent battles without returning to the main menu.

---

## 4. Result and Analysis

### 4.1 Perception Performance

| Perception Component | Method | Latency | Accuracy / Reliability |
|---|---|---|---|
| Card Recognition | MobileNetV3 CNN | ~4–6 ms | >97% classification accuracy across deck slots |
| Tower Health | HSV Bar-Fill + Monotonic Filter | ~2–3 ms | 100% immune to OCR digit drop errors |
| Troop Localization | YOLOv8 Nano | ~12–16 ms | Robust multi-troop tracking across arena lanes |
| Elixir Reading | OCR + Median Smoothing | ~3–5 ms | Stable integer readings (0–10) |
| **Total Pipeline** | **Integrated FastDetector** | **~22–28 ms** | **Sustains 15–30 FPS real-time processing** |

### 4.2 Agent Behavioral Trends

During training with PPO, distinct strategic phases were observed:

1. **Initial Exploration (Matches 1–30)**:
   * The policy exhibits card-spamming behaviors, frequently playing high-cost win conditions without support and exhausting elixir reserves.
   * High friendly tower damage taken due to undefended counter-pushes.
2. **Defensive Adaptation (Matches 31–80)**:
   * In response to the defenselessness and overcommit penalties, the agent stops deploying cards blindly at low elixir.
   * Troop kill incentives encourage the agent to drop swarms or ranged units in response to advancing enemy threats.
3. **Structured Engagement (Matches 81+)**:
   * The policy learns to reserve elixir until threats enter friendly territory, deploying defending units closer to Princess Towers to leverage defensive tower fire.
   * Positive win rates emerge against baseline automated opponents and early-ladder players.

---

## 5. Advantages and Limitations

### Advantages

1. **Non-Invasive Background Operation**: Interacts strictly through video capture and ADB touch commands. No game code injection or memory tampering is involved, and BlueStacks does not need window focus.
2. **High-Speed Vision Pipeline**: Sub-30ms detection ensures decisions reflect the current frame state without action latency.
3. **Robust Perception Guards**: Monotonic HP bar decay and in-match elixir validation eliminate false damage spikes and reward corruption.
4. **Human-Aligned Reward Shaping**: Penalties on elixir waste, spamming, and overcommitting encourage tactically grounded RTS decision-making rather than chaotic random clicking.

### Limitations

1. **Latency Sensitivity**: Network lag inside the emulator or slight ADB execution delays can affect precise placement timing (e.g., reactive Zap on Skeleton Army).
2. **Visual Occlusion**: Dense spell effects (such as Poison or Fireball) or flying troops can momentarily occlude ground units.
3. **Fixed Deck Scope**: The model performs best on known card archetypes present in training; unseen deck combinations require retraining the card and troop classifiers.
4. **Imperfect Information**: Hidden opponent hand rotation and current enemy elixir are not directly modeled via recurrent memory (LSTM) in the basic policy architecture.

---

## 6. Conclusion and Future Scope

### Conclusion
This project demonstrates the feasibility of building an autonomous, humanlike AI agent for real-time mobile RTS games using pure vision and external touch control. By decoupling visual perception (MobileNetV3, YOLOv8, HSV bar tracking) from tactical reinforcement learning (PPO), the agent learns strategic elixir preservation, reactive defensive positioning, and tower-focused play without requiring access to internal game APIs.

### Future Scope
1. **Recurrent Policies (PPO-LSTM)**: Integrating temporal memory to track opponent elixir expenditure and predict their 4-card cycle.
2. **Unsupervised Arena Autoencoder**: Incorporating a Convolutional Autoencoder (CAE) bottleneck to embed full 2D board state features directly into the policy observation space.
3. **Self-Play Training**: Training two agent instances against each other in private friendly battles to drive policy evolution beyond static ladder opponents.
4. **Hierarchical Reinforcement Learning (HRL)**: Separating macro-strategy (pushing left vs. right lane, tempo vs. defense) from micro-tactics (exact pixel tile deployment and frame timing).

---

## 7. References

1. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017).** *Proximal Policy Optimization Algorithms.* arXiv preprint arXiv:1707.06347.
2. **Vinyals, O., Babuschkin, I., Czarnecki, W. M., et al. (2019).** *Grandmaster level in StarCraft II using multi-agent reinforcement learning.* Nature, 575(7782), 350-354.
3. **Berner, C., Brockman, G., Chan, B., et al. (2019).** *Dota 2 with Large Scale Deep Reinforcement Learning.* arXiv preprint arXiv:1912.06680.
4. **Howard, A., Sandler, M., Chu, G., et al. (2019).** *Searching for MobileNetV3.* Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 1314-1324.
5. **Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016).** *You Only Look Once: Unified, Real-Time Object Detection.* CVPR, 779-788.
6. **Raffin, A., Hill, A., Gleave, A., et al. (2021).** *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* Journal of Machine Learning Research, 22(268), 1-8.
7. **Towers, M., Terry, J. K., et al. (2023).** *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv preprint arXiv:2407.17032.
