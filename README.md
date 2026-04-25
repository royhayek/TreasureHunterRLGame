# Treasure Hunter RL Game

A 2D grid-based game that demonstrates **reinforcement learning** using the REINFORCE (policy gradient) algorithm. Watch a trained AI agent navigate a 12x12 grid to collect treasures and avoid hidden traps, or take control yourself.

Built as a course project for _Emerging Technologies in AI_ at ECE.

---

![Main Menu](images/game_main_menu.png)

---

## Features

- **AI Mode**: watch the trained REINFORCE agent play in real time, with live action-probability visualization
- **Human Mode**: play yourself with arrow keys
- Adjustable AI playback speed (1×, 2×, 4×, 8×, 16×)
- Session statistics: wins, trap hits, average treasures collected
- Auto-trains a fresh agent if no saved model is found (~60 seconds)

---

## Demo

|          AI Agent Playing           |                Training Curves                 |
| :---------------------------------: | :--------------------------------------------: |
| ![AI Mode](images/game_ai_mode.png) | ![Training Curves](images/training_curves.png) |

|                 Trained vs Random                  |                 Final Performance                  |
| :------------------------------------------------: | :------------------------------------------------: |
| ![Trained vs Random](images/trained_vs_random.png) | ![Final Performance](images/final_performance.png) |

---

## How It Works

The agent learns via the **REINFORCE** policy gradient algorithm:

- **State**: 14-dimensional feature vector (player position, nearest treasure/trap distances, adjacent cell contents, treasures remaining, time remaining)
- **Policy network**: 2-layer MLP (14 -> 128 -> 4, ReLU activations)
- **Actions**: Up, Down, Left, Right
- **Rewards**: −1 per step · +10 per treasure · −50 trap hit · +100 bonus for clearing all 8 treasures
- **Training**: 5,000 episodes with Adam optimizer (lr = 0.001) and entropy regularization

---

## Requirements

Python 3.8 or higher.

```bash
pip install -r requirements.txt
```

---

## Quick Start

### Option 1 - Run the game directly (pre-trained model included)

```bash
python game.py
```

> If `trained_policy.pth` is missing, the game trains a fresh agent automatically with a live progress screen (~60 seconds).

### Option 2 - Reproduce training from scratch

1. Open the notebook:
   ```bash
   jupyter notebook treasure_hunter.ipynb
   ```
2. Run all cells top to bottom (**Kernel → Restart & Run All**).
3. The notebook saves `trained_policy.pth` and generates all training charts.
4. Then run `python game.py`.

> **Google Colab**: Run the notebook on Colab, download `trained_policy.pth` from the file browser, place it next to `game.py`, then run the game locally.

---

## Controls

### Menu

| Key | Action            |
| --- | ----------------- |
| `A` | Watch the AI play |
| `H` | Play yourself     |
| `Q` | Quit              |

### AI Mode

| Key       | Action                    |
| --------- | ------------------------- |
| `Space`   | Pause / Resume            |
| `+` / `-` | Increase / decrease speed |
| `R`       | New episode               |
| `Q`       | Back to menu              |

### Human Mode

| Key        | Action       |
| ---------- | ------------ |
| Arrow keys | Move         |
| `R`        | New episode  |
| `Q`        | Back to menu |

---

## Project Structure

```
TreasureHunterRLGame/
├── game.py                    # Playable game - run this
├── treasure_hunter.ipynb      # Training notebook (REINFORCE implementation)
├── trained_policy.pth         # Pre-trained model weights
├── hp_search_results.json     # Cached hyperparameter search results
├── requirements.txt
├── HOW_TO_RUN.md              # Detailed setup instructions
└── images/                    # Training charts and screenshots
    ├── game_main_menu.png
    ├── game_ai_mode.png
    ├── training_curves.png
    ├── final_performance.png
    ├── baseline_comparison.png
    ├── baseline_random_policy.png
    ├── ablation_study.png
    ├── hyperparameter_search.png
    ├── trained_vs_random.png
    ├── policy_network_initial.png
    └── diagnostic_final.png
```

---

## License

MIT License - see [LICENSE](LICENSE).
