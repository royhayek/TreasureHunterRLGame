# Treasure Hunter - How to Run

## Requirements

Install the required Python packages before running anything:

```bash
pip install pygame torch numpy matplotlib jupyter
```

Python 3.8 or higher is recommended.

---

## Option 1 - Run the Notebook First (Recommended)

The notebook (`treasure_hunter.ipynb`) trains the REINFORCE agent, runs evaluations, and generates all the charts used in the report. If you want to reproduce the full training process:

1. Open the notebook:
   ```bash
   jupyter notebook treasure_hunter.ipynb
   ```
   Or open it directly in VS Code / JupyterLab.

2. Run all cells from top to bottom (**Kernel → Restart & Run All**).

3. The notebook will save the trained model as `trained_policy.pth` in the same folder.

4. Once `trained_policy.pth` exists, proceed to run the game below.

> **Google Colab:** If you ran the notebook on Colab, download `trained_policy.pth` from the Colab file browser and place it in the same folder as `game.py` before launching the game.

---

## Option 2 - Run the Game Directly

If `trained_policy.pth` is already present in the folder (included in the zip), you can skip the notebook entirely and launch the game right away:

```bash
python game.py
```

> If no model file is found, the game will train a fresh agent automatically with a live progress screen (~60 seconds). You do not need to do anything - just wait for it to finish.

---

## Game Controls

### Menu
| Key | Action |
|-----|--------|
| `A` | Watch the AI play |
| `H` | Play yourself |
| `Q` | Quit |

### AI Mode
| Key | Action |
|-----|--------|
| `Space` | Pause / Resume |
| `+` / `-` | Increase / decrease speed |
| `R` | Start a new episode |
| `Q` | Back to menu |

### Human Mode
| Key | Action |
|-----|--------|
| Arrow keys | Move the agent |
| `R` | Start a new episode |
| `Q` | Back to menu |

---

## Project Structure

```
Game/
├── game.py                      # Main game - run this
├── treasure_hunter.ipynb        # Training notebook
├── trained_policy.pth           # Saved model weights
├── hp_search_results.json       # Pre-computed hyperparameter search results (required by notebook)
├── HOW_TO_RUN.md                # This file
├── Treasure_Hunter_Report.pdf
└── images/
    ├── game_main_menu.png           # Screenshot of the main menu screen
    ├── game_ai_mode.png             # Screenshot of the AI agent playing
    ├── training_curves.png          # Reward, treasures, length and entropy over 5000 training episodes
    ├── final_performance.png        # 4-panel performance summary of the best trained agent
    ├── baseline_comparison.png      # Training curves with vs without running mean baseline
    ├── baseline_random_policy.png   # Random policy baseline over 200 episodes
    ├── ablation_study.png           # Contribution of each bug fix in isolation
    ├── hyperparameter_search.png    # Grid search heatmap and best curves per learning rate
    ├── trained_vs_random.png        # Side-by-side comparison of trained agent vs random policy
    ├── policy_network_initial.png   # Action sampling analysis of the untrained policy network
    └── diagnostic_final.png         # Diagnostic training curves from standalone training script
```
