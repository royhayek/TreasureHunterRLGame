"""
Treasure Hunter - Reinforcement Learning Game
==============================================
A 2D grid game where a trained REINFORCE agent collects treasures
while avoiding traps.  Watch the AI play or try it yourself!

Usage:
    python game.py

Controls:
    MENU     [A] Watch AI   [H] Play yourself   [Q] Quit
    AI MODE  [SPACE] Pause  [+/-] Speed  [R] New episode  [Q] Menu
    HUMAN    Arrow keys to move  [R] New episode  [Q] Menu

Requirements:
    pip install pygame torch numpy
"""

import sys, os, math, random
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

try:
    import pygame
except ImportError:
    print("pygame is not installed.  Run:  pip install pygame")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
#  Layout constants
# ─────────────────────────────────────────────────────────────────────────────
SEED       = 42
GRID_SIZE  = 12
CELL_SIZE  = 52          # px per grid cell
MARGIN     = 14          # px around the grid
SIDEBAR_W  = 320         # width of the right panel
TOPBAR_H   = 56          # height of the title bar

GRID_PX    = GRID_SIZE * CELL_SIZE          # 624
WIN_W      = GRID_PX + 2 * MARGIN + SIDEBAR_W   # 976
WIN_H      = GRID_PX + 2 * MARGIN + TOPBAR_H + 140  # 848 - extra height prevents AI sidebar overlap

FPS             = 60
AI_STEP_RATES   = [1, 2, 4, 8, 16]          # actions per second, cycled with +/-
MODEL_PATH      = os.path.join(os.path.dirname(__file__), "trained_policy.pth")

# ─────────────────────────────────────────────────────────────────────────────
#  Colour palette
# ─────────────────────────────────────────────────────────────────────────────
C_BG        = ( 15,  15,  25)
C_TOPBAR    = ( 20,  20,  35)
C_SIDEBAR   = ( 18,  18,  32)
C_CELL      = ( 32,  32,  48)
C_WALL_DK   = ( 38,  38,  52)
C_WALL      = ( 65,  65,  82)
C_PLAYER    = ( 80, 180, 255)
C_PLAYER_G  = ( 30,  80, 160)
C_TREASURE  = (255, 200,  40)
C_TREASURE2 = (180, 130,   0)
C_TRAP      = (220,  50,  50)
C_TRAP_DK   = (120,  20,  20)
C_GRID_LN   = ( 25,  25,  38)
C_WHITE     = (230, 230, 240)
C_GRAY      = (130, 130, 155)
C_DKGRAY    = ( 55,  55,  75)
C_GOLD      = (255, 200,  40)
C_GREEN     = ( 60, 200, 100)
C_RED       = (220,  70,  70)
C_ORANGE    = (255, 145,  40)
C_CYAN      = ( 80, 200, 240)
C_BORDER    = ( 48,  48,  68)
C_BUTTON    = ( 38,  38,  62)


# ─────────────────────────────────────────────────────────────────────────────
#  Environment  (exact same config as training)
# ─────────────────────────────────────────────────────────────────────────────
class TreasureHunterEnv:
    EMPTY = 0; PLAYER = 1; TREASURE = 2; TRAP = 3; WALL = 4
    ACTION_DELTAS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, grid_size=GRID_SIZE, n_treasures=8, n_traps=4, n_walls=12,
                 max_steps=300, gamma=0.95,
                 reward_trap=-50.0, reward_treasure=10.0,
                 reward_step=-1.0,  reward_all=100.0):
        self.grid_size    = grid_size
        self.n_treasures  = n_treasures
        self.n_traps      = n_traps
        self.n_walls      = n_walls
        self.max_steps    = max_steps
        self.gamma        = gamma
        self.R_TRAP       = reward_trap
        self.R_TREASURE   = reward_treasure
        self.R_STEP       = reward_step
        self.R_ALL        = reward_all
        self.state_dim    = 14
        self.action_dim   = 4
        self.max_dist     = (grid_size - 1) * 2
        self.grid         = None
        self.player_pos   = None
        self.treasures_left = None
        self.step_count   = None
        self.total_reward = 0.0
        self.collected    = 0

    def reset(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.step_count     = 0
        self.treasures_left = self.n_treasures
        self.total_reward   = 0.0
        self.collected      = 0
        cells = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size)]
        random.shuffle(cells)
        idx = 0
        for _ in range(self.n_walls):
            r, c = cells[idx]; self.grid[r, c] = self.WALL; idx += 1
        for _ in range(self.n_traps):
            r, c = cells[idx]; self.grid[r, c] = self.TRAP; idx += 1
        for _ in range(self.n_treasures):
            r, c = cells[idx]; self.grid[r, c] = self.TREASURE; idx += 1
        self.player_pos = cells[idx]
        r, c = self.player_pos; self.grid[r, c] = self.PLAYER
        return self._get_state()

    def step(self, action):
        dr, dc = self.ACTION_DELTAS[action]
        r, c   = self.player_pos
        nr, nc = r + dr, c + dc
        reward = self.R_STEP
        done   = False
        info   = {"collected": False, "trap_hit": False,
                  "all_collected": False, "timeout": False}
        in_bounds = 0 <= nr < self.grid_size and 0 <= nc < self.grid_size
        is_wall   = in_bounds and self.grid[nr, nc] == self.WALL
        if in_bounds and not is_wall:
            t = self.grid[nr, nc]; self.grid[r, c] = self.EMPTY
            if t == self.TRAP:
                reward += self.R_TRAP; done = True; info["trap_hit"] = True
            elif t == self.TREASURE:
                reward += self.R_TREASURE
                self.treasures_left -= 1; self.collected += 1
                info["collected"] = True
                if self.treasures_left == 0:
                    reward += self.R_ALL; done = True; info["all_collected"] = True
            self.player_pos = (nr, nc); self.grid[nr, nc] = self.PLAYER
        self.step_count   += 1
        self.total_reward += reward
        if not done and self.step_count >= self.max_steps:
            done = True; info["timeout"] = True
        return self._get_state(), reward, done, info

    # ── State encoding ────────────────────────────────────────────────────────
    def _cell_code(self, r, c):
        if not (0 <= r < self.grid_size and 0 <= c < self.grid_size): return 1.0
        v = self.grid[r, c]; return 0.0 if v == self.PLAYER else v / 4.0

    def _nearest(self, cell_type):
        pr, pc = self.player_pos
        pos = np.argwhere(self.grid == cell_type)
        if len(pos) == 0: return 0.0, 0.0, 1.0
        diffs = pos - np.array([pr, pc])
        dists = np.abs(diffs).sum(axis=1); i = dists.argmin()
        dr, dc = diffs[i]
        return (float(dr) / self.grid_size,
                float(dc) / self.grid_size,
                float(dists[i]) / self.max_dist)

    def _get_state(self):
        pr, pc = self.player_pos
        t_dr,  t_dc,  t_d  = self._nearest(self.TREASURE)
        tr_dr, tr_dc, tr_d = self._nearest(self.TRAP)
        return np.array([
            pr / (self.grid_size - 1), pc / (self.grid_size - 1),
            t_dr, t_dc, t_d,
            tr_dr, tr_dc, tr_d,
            self._cell_code(pr - 1, pc), self._cell_code(pr + 1, pc),
            self._cell_code(pr, pc - 1), self._cell_code(pr, pc + 1),
            self.treasures_left / self.n_treasures,
            (self.max_steps - self.step_count) / self.max_steps,
        ], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Policy network  (same architecture as training)
# ─────────────────────────────────────────────────────────────────────────────
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim=14, action_dim=4, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x): return self.net(x)

    @torch.no_grad()
    def get_action(self, state):
        s = torch.FloatTensor(state).unsqueeze(0)
        return Categorical(logits=self.forward(s)).sample().item()

    @torch.no_grad()
    def get_probs(self, state):
        s = torch.FloatTensor(state).unsqueeze(0)
        return torch.softmax(self.forward(s), dim=-1).squeeze(0).numpy()


def load_or_train(surf, fonts, clock):
    """Load saved model or train a fresh one with a loading screen."""
    policy = PolicyNetwork()

    if os.path.exists(MODEL_PATH):
        policy.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        print(f"[game] Loaded policy from {MODEL_PATH}")
        policy.eval()
        return policy

    # ── No saved model - train with live progress screen ─────────────────────
    print("[game] No saved model found - training for 3000 episodes (~60 s)…")

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    env = TreasureHunterEnv()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)

    def compute_returns(rewards, gamma=0.95):
        T = len(rewards); G = torch.zeros(T); g = 0.0
        for t in reversed(range(T)):
            g = rewards[t] + gamma * g; G[t] = g
        return G

    N = 3000
    policy.train()
    for ep in range(1, N + 1):
        state = env.reset(); done = False
        lps, rews, ents = [], [], []
        while not done:
            s = torch.FloatTensor(state).unsqueeze(0)
            d = Categorical(logits=policy(s)); a = d.sample()
            state, reward, done, _ = env.step(a.item())
            lps.append(d.log_prob(a)); rews.append(reward); ents.append(d.entropy())
        G = compute_returns(rews)
        G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)
        loss = -(torch.stack(lps).squeeze(-1) * G).sum() - 0.01 * torch.stack(ents).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0); opt.step()

        # Draw loading screen every 50 episodes
        if ep % 50 == 0:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: pygame.quit(); sys.exit()
            surf.fill(C_BG)
            cx, cy = WIN_W // 2, WIN_H // 2
            _draw_text(surf, "Training AI Agent...", fonts["big2"], C_GOLD, cx, cy - 60, center=True)
            _draw_text(surf, f"Episode {ep} / {N}", fonts["med"], C_WHITE, cx, cy, center=True)
            # Progress bar
            bw = 400; bh = 20
            bx = cx - bw // 2; by = cy + 40
            pygame.draw.rect(surf, C_DKGRAY, (bx, by, bw, bh), border_radius=8)
            pygame.draw.rect(surf, C_CYAN, (bx, by, int(bw * ep / N), bh), border_radius=8)
            _draw_text(surf, "This only happens once - model will be saved afterwards.",
                       fonts["sm"], C_GRAY, cx, cy + 80, center=True)
            pygame.display.flip(); clock.tick(FPS)

    torch.save(policy.state_dict(), MODEL_PATH)
    print(f"[game] Model saved to {MODEL_PATH}")
    policy.eval()
    return policy


# ─────────────────────────────────────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────
def _draw_text(surf, text, font, color, x, y, center=False, right=False):
    img = font.render(text, True, color)
    r = img.get_rect()
    if center: r.center = (x, y)
    elif right: r.right = x; r.top = y
    else:       r.topleft = (x, y)
    surf.blit(img, r)
    return r


def _draw_star(surf, cx, cy, radius, color):
    pts = []
    for i in range(10):
        ang = math.radians(-90 + i * 36)
        rad = radius if i % 2 == 0 else radius * 0.42
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    pygame.draw.polygon(surf, color, pts)


def _draw_cell(surf, row, col, cell_type, ox, oy, t, reveal_traps=False):
    x  = ox + col * CELL_SIZE
    y  = oy + row * CELL_SIZE
    cx = x + CELL_SIZE // 2
    cy = y + CELL_SIZE // 2
    p  = 3   # inner padding

    # Base
    pygame.draw.rect(surf, C_CELL,
                     (x + p, y + p, CELL_SIZE - 2*p, CELL_SIZE - 2*p), border_radius=5)

    if cell_type == TreasureHunterEnv.WALL:
        pygame.draw.rect(surf, C_WALL_DK,
                         (x + p, y + p, CELL_SIZE - 2*p, CELL_SIZE - 2*p), border_radius=5)
        pygame.draw.rect(surf, C_WALL,
                         (x + p, y + p, CELL_SIZE - 2*p, CELL_SIZE - 2*p), 2, border_radius=5)

    elif cell_type == TreasureHunterEnv.TREASURE:
        # Animated shimmer
        shine = int(math.sin(t * 2.8 + row * 0.7 + col * 1.1) * 22)
        col_t = (min(255, C_TREASURE[0] + shine),
                 min(255, C_TREASURE[1] + shine // 2),
                 C_TREASURE[2])
        r = CELL_SIZE // 2 - 9
        _draw_star(surf, cx, cy, r, C_TREASURE2)
        _draw_star(surf, cx, cy - 1, r - 1, col_t)

    elif cell_type == TreasureHunterEnv.TRAP:
        if reveal_traps:
            pygame.draw.rect(surf, (55, 12, 12),
                             (x + p, y + p, CELL_SIZE - 2*p, CELL_SIZE - 2*p), border_radius=5)
            r = CELL_SIZE // 2 - 9
            d = int(r * 0.75); th = max(3, r // 4)
            pygame.draw.line(surf, C_TRAP_DK, (cx-d, cy-d), (cx+d, cy+d), th + 2)
            pygame.draw.line(surf, C_TRAP_DK, (cx+d, cy-d), (cx-d, cy+d), th + 2)
            pygame.draw.line(surf, C_TRAP,    (cx-d, cy-d), (cx+d, cy+d), th)
            pygame.draw.line(surf, C_TRAP,    (cx+d, cy-d), (cx-d, cy+d), th)
        # else: invisible during play

    elif cell_type == TreasureHunterEnv.PLAYER:
        r  = CELL_SIZE // 2 - 8
        pulse = int(math.sin(t * 5) * 3)
        pygame.draw.circle(surf, C_PLAYER_G, (cx, cy), r + pulse + 7)
        pygame.draw.circle(surf, C_PLAYER,   (cx, cy), r + pulse)
        pygame.draw.circle(surf, C_BG,       (cx, cy), r // 3)


def _draw_grid(surf, env, ox, oy, t, reveal_traps=False):
    pygame.draw.rect(surf, C_BG, (ox, oy, GRID_PX, GRID_PX))
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            _draw_cell(surf, row, col, env.grid[row, col], ox, oy, t, reveal_traps=reveal_traps)
    # Grid lines
    for i in range(GRID_SIZE + 1):
        pygame.draw.line(surf, C_GRID_LN, (ox, oy + i*CELL_SIZE), (ox + GRID_PX, oy + i*CELL_SIZE))
        pygame.draw.line(surf, C_GRID_LN, (ox + i*CELL_SIZE, oy), (ox + i*CELL_SIZE, oy + GRID_PX))
    pygame.draw.rect(surf, C_BORDER, (ox, oy, GRID_PX, GRID_PX), 2)


def _draw_topbar(surf, fonts, title):
    pygame.draw.rect(surf, C_TOPBAR, (0, 0, WIN_W, TOPBAR_H))
    pygame.draw.line(surf, C_BORDER, (0, TOPBAR_H - 1), (WIN_W, TOPBAR_H - 1))
    _draw_text(surf, title, fonts["title"], C_GOLD, WIN_W // 2, TOPBAR_H // 2, center=True)


def _draw_sidebar(surf, env, mode, fonts, ai_probs, ai_action,
                  episode, all_stats, speed_idx, paused):
    sx = GRID_PX + 2 * MARGIN
    sy = TOPBAR_H
    sw = SIDEBAR_W - 4
    sh = WIN_H - TOPBAR_H

    pygame.draw.rect(surf, C_SIDEBAR, (sx, sy, sw + 4, sh))
    pygame.draw.line(surf, C_BORDER, (sx, sy), (sx, sy + sh), 2)

    y = sy + 14

    # Mode label
    label  = "AI MODE" if mode == "ai" else "HUMAN MODE"
    lcolor = C_CYAN    if mode == "ai" else C_GREEN
    _draw_text(surf, label, fonts["big"], lcolor, sx + sw // 2, y, center=True)
    y += 32

    pygame.draw.line(surf, C_DKGRAY, (sx + 8, y), (sx + sw - 8, y)); y += 12

    _draw_text(surf, f"Episode  {episode}", fonts["med"], C_WHITE, sx + 12, y); y += 28

    # ── Stat box helper ───────────────────────────────────────────────────────
    def stat_box(lbl, val, col):
        nonlocal y
        pygame.draw.rect(surf, C_BUTTON, (sx + 8, y, sw - 16, 38), border_radius=6)
        _draw_text(surf, lbl, fonts["sm"],  C_GRAY, sx + 16, y + 4)
        _draw_text(surf, str(val), fonts["med"], col, sx + sw - 20, y + 9, right=True)
        y += 46

    stat_box("Treasures", f"{env.collected} / {env.n_treasures}", C_GOLD)
    stat_box("Steps",     f"{env.step_count} / {env.max_steps}",  C_WHITE)
    score_col = C_GREEN if env.total_reward >= 0 else C_RED
    stat_box("Score",     f"{env.total_reward:+.0f}", score_col)

    # Treasure progress bar
    bar_w = sw - 16
    frac_t = env.collected / env.n_treasures
    pygame.draw.rect(surf, C_DKGRAY, (sx + 8, y, bar_w, 10), border_radius=5)
    if frac_t > 0:
        pygame.draw.rect(surf, C_GOLD,   (sx + 8, y, int(bar_w * frac_t), 10), border_radius=5)
    y += 16

    # Time progress bar
    frac_s = env.step_count / env.max_steps
    tc = C_GREEN if frac_s < 0.6 else C_ORANGE if frac_s < 0.85 else C_RED
    pygame.draw.rect(surf, C_DKGRAY, (sx + 8, y, bar_w, 10), border_radius=5)
    if frac_s > 0:
        pygame.draw.rect(surf, tc, (sx + 8, y, int(bar_w * frac_s), 10), border_radius=5)
    _draw_text(surf, "Time", fonts["tiny"], C_GRAY, sx + 8, y + 12)
    y += 28

    pygame.draw.line(surf, C_DKGRAY, (sx + 8, y), (sx + sw - 8, y)); y += 12

    # ── AI: action probability bars ───────────────────────────────────────────
    if mode == "ai":
        if ai_probs is not None:
            _draw_text(surf, "Action Probabilities", fonts["sm"], C_GRAY, sx + 12, y); y += 20
            names = ["Up", "Down", "Left", "Right"]
            bar_max = sw - 110
            for i, (prob, name) in enumerate(zip(ai_probs, names)):
                is_chosen = (ai_action == i)
                lc = C_WHITE if is_chosen else C_GRAY
                bc = C_CYAN  if is_chosen else C_DKGRAY
                _draw_text(surf, name, fonts["tiny"], lc, sx + 12, y + 2)
                bw = int(prob * bar_max)
                pygame.draw.rect(surf, (28, 28, 48), (sx + 68, y, bar_max, 16), border_radius=3)
                if bw > 0:
                    pygame.draw.rect(surf, bc, (sx + 68, y, bw, 16), border_radius=3)
                _draw_text(surf, f"{prob:.0%}", fonts["tiny"], lc,
                           sx + 68 + bar_max + 6, y + 2)
                y += 22
            y += 6

        spd_str = "PAUSED" if paused else f"Speed: {AI_STEP_RATES[speed_idx]}x"
        spd_col = C_ORANGE if paused else C_WHITE
        _draw_text(surf, spd_str, fonts["sm"], spd_col, sx + 12, y); y += 26

        pygame.draw.line(surf, C_DKGRAY, (sx + 8, y), (sx + sw - 8, y)); y += 12

    # ── Session stats ─────────────────────────────────────────────────────────
    if all_stats["episodes"] > 0:
        _draw_text(surf, "Session Stats", fonts["sm"], C_GRAY, sx + 12, y); y += 22
        n = all_stats["episodes"]
        stat_box("Episodes",      n,                                C_WHITE)
        stat_box("Wins (all 8)",  f"{all_stats['wins']} ({100*all_stats['wins']//n}%)",  C_GREEN)
        stat_box("Traps hit",     f"{all_stats['traps']} ({100*all_stats['traps']//n}%)", C_RED)
        avg = all_stats["total_treasures"] / n
        stat_box("Avg treasures", f"{avg:.1f}",                    C_GOLD)

    # ── Controls ──────────────────────────────────────────────────────────────
    y = sy + sh - 130
    pygame.draw.line(surf, C_DKGRAY, (sx + 8, y), (sx + sw - 8, y)); y += 10
    _draw_text(surf, "Controls", fonts["sm"], C_GRAY, sx + 12, y); y += 22
    if mode == "ai":
        ctrls = ["SPACE  pause / resume", "+/-    change speed",
                 "R      new episode",    "Q      back to menu"]
    else:
        ctrls = ["Arrow keys  move",  "R           new episode",
                 "Q           back to menu"]
    for c in ctrls:
        _draw_text(surf, c, fonts["tiny"], C_GRAY, sx + 16, y); y += 18


def _draw_result_overlay(surf, fonts, title, subtitle, color):
    ov = pygame.Surface((GRID_PX, GRID_PX), pygame.SRCALPHA)
    ov.fill((0, 0, 0, 170))
    surf.blit(ov, (MARGIN, TOPBAR_H))
    cx = MARGIN + GRID_PX // 2
    cy = TOPBAR_H + GRID_PX // 2
    _draw_text(surf, title,    fonts["big2"], color,   cx, cy - 36, center=True)
    _draw_text(surf, subtitle, fonts["med"],  C_WHITE, cx, cy + 20, center=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Main menu screen  - returns "ai", "human", or exits
# ─────────────────────────────────────────────────────────────────────────────
def menu_screen(surf, fonts, clock):
    t = 0.0
    while True:
        dt = clock.tick(FPS) / 1000.0
        t += dt

        surf.fill(C_BG)
        cx, cy = WIN_W // 2, WIN_H // 2

        # Title
        _draw_text(surf, "TREASURE HUNTER", fonts["title2"], C_GOLD,
                   cx, cy - 215, center=True)
        _draw_text(surf, "Reinforcement Learning Game",
                   fonts["med"], C_GRAY, cx, cy - 162, center=True)

        # Small animated preview grid (5x5 squares)
        preview_ox = cx - 130
        preview_oy = cy - 132
        icons = [
            (0,0,"w"),(0,4,"w"),(1,2,"t"),(2,0,"t"),(2,4,"r"),
            (3,1,"g"),(3,3,"g"),(4,0,"g"),(4,2,"w"),(4,4,"g"),
        ]
        for pr in range(5):
            for pc in range(5):
                px = preview_ox + pc * 52
                py = preview_oy + pr * 52
                pygame.draw.rect(surf, C_CELL, (px+2, py+2, 48, 48), border_radius=4)
        for pr, pc, kind in icons:
            px = preview_ox + pc * 52 + 2
            py = preview_oy + pr * 52 + 2
            if kind == "w":
                pygame.draw.rect(surf, C_WALL_DK, (px, py, 48, 48), border_radius=4)
                pygame.draw.rect(surf, C_WALL,    (px, py, 48, 48), 2, border_radius=4)
            elif kind == "t":
                pass  # invisible trap in preview
            elif kind == "g":
                shine = int(math.sin(t * 2.5 + pr + pc) * 22)
                col_g = (min(255, C_TREASURE[0]+shine),
                         min(255, C_TREASURE[1]+shine//2), C_TREASURE[2])
                _draw_star(surf, px+24, py+24, 14, C_TREASURE2)
                _draw_star(surf, px+24, py+23, 13, col_g)
        # Animated player in bottom-right cell
        pulse = int(math.sin(t * 5) * 3)
        ppx = preview_ox + 4 * 52 + 2 + 24
        ppy = preview_oy + 2 * 52 + 2 + 24
        pygame.draw.circle(surf, C_PLAYER_G, (ppx, ppy), 16 + pulse + 5)
        pygame.draw.circle(surf, C_PLAYER,   (ppx, ppy), 16 + pulse)
        pygame.draw.circle(surf, C_BG,       (ppx, ppy), 5)

        # Buttons
        btn_data = [
            ("[A]  Watch AI Play",  "ai",    C_CYAN),
            ("[H]  Play Yourself",  "human", C_GREEN),
            ("[Q]  Quit",           "quit",  C_RED),
        ]
        for k, (lbl, key, col) in enumerate(btn_data):
            bx = cx - 160; by = cy + 148 + k * 64
            pygame.draw.rect(surf, C_BUTTON, (bx, by, 320, 50), border_radius=10)
            pygame.draw.rect(surf, C_BORDER, (bx, by, 320, 50), 2, border_radius=10)
            _draw_text(surf, lbl, fonts["med"], col, cx, by + 25, center=True)

        _draw_text(surf,
                   "REINFORCE Policy Gradient  |  Course: Emerging Technologies in AI",
                   fonts["tiny"], C_DKGRAY, cx, WIN_H - 22, center=True)

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_a: return "ai"
                if event.key == pygame.K_h: return "human"
                if event.key == pygame.K_q:
                    pygame.quit(); sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                for k, (lbl, key, col) in enumerate(btn_data):
                    bx = cx - 160; by = cy + 148 + k * 64
                    if bx <= mx <= bx + 320 and by <= my <= by + 50:
                        if key == "quit": pygame.quit(); sys.exit()
                        return key


# ─────────────────────────────────────────────────────────────────────────────
#  Game loop
# ─────────────────────────────────────────────────────────────────────────────
def run_game(surf, fonts, clock, mode, policy=None):
    env = TreasureHunterEnv()
    env.reset()
    state = env._get_state()

    episode   = 1
    all_stats = {"episodes": 0, "wins": 0, "traps": 0, "total_treasures": 0}

    speed_idx = 2          # default: 4 actions/sec
    paused    = False
    ai_probs  = None
    ai_action = None

    done          = False
    result        = None   # None / "win" / "trap" / "timeout"
    result_timer  = 0.0
    RESULT_HOLD   = 2.2    # s before AI auto-resets

    ai_acc = 0.0           # accumulated time since last AI step
    t_anim = 0.0

    title = ("TREASURE HUNTER - AI Agent"
             if mode == "ai" else "TREASURE HUNTER - Human Mode")

    while True:
        dt = clock.tick(FPS) / 1000.0
        t_anim += dt

        # ── Events ────────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if event.type == pygame.KEYDOWN:
                k = event.key

                if k == pygame.K_q:
                    return   # back to menu

                if k == pygame.K_r and done:
                    env.reset(); state = env._get_state()
                    done = False; result = None; episode += 1
                    ai_probs = ai_action = None; ai_acc = 0.0

                if mode == "ai":
                    if k == pygame.K_SPACE:
                        paused = not paused
                    if k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        speed_idx = min(speed_idx + 1, len(AI_STEP_RATES) - 1)
                    if k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        speed_idx = max(speed_idx - 1, 0)

                if mode == "human" and not done:
                    action = {pygame.K_UP: 0, pygame.K_DOWN: 1,
                              pygame.K_LEFT: 2, pygame.K_RIGHT: 3}.get(k)
                    if action is not None:
                        state, _, done, info = env.step(action)
                        if done:
                            result = ("win"     if info["all_collected"] else
                                      "trap"    if info["trap_hit"]      else "timeout")
                            result_timer = 0.0
                            all_stats["episodes"]        += 1
                            all_stats["total_treasures"] += env.collected
                            if info["all_collected"]: all_stats["wins"]  += 1
                            if info["trap_hit"]:      all_stats["traps"] += 1

        # ── AI steps ──────────────────────────────────────────────────────────
        if mode == "ai" and not done and not paused and policy is not None:
            ai_acc += dt
            interval = 1.0 / AI_STEP_RATES[speed_idx]
            while ai_acc >= interval and not done:
                raw_probs = policy.get_probs(state)
                # Mask walls/boundaries: state[8:12] = adjacent cell codes; 1.0 = wall or OOB
                mask = (state[8:12] < 1.0).astype(np.float32)
                if mask.sum() > 0:
                    masked = raw_probs * mask
                    masked /= masked.sum()
                else:
                    masked = raw_probs
                ai_probs  = masked
                ai_action = int(np.random.choice(4, p=masked))
                state, _, done, info = env.step(ai_action)
                ai_acc -= interval
                if done:
                    result = ("win"     if info["all_collected"] else
                              "trap"    if info["trap_hit"]      else "timeout")
                    result_timer = 0.0
                    all_stats["episodes"]        += 1
                    all_stats["total_treasures"] += env.collected
                    if info["all_collected"]: all_stats["wins"]  += 1
                    if info["trap_hit"]:      all_stats["traps"] += 1

        # ── AI auto-reset ─────────────────────────────────────────────────────
        if mode == "ai" and done:
            result_timer += dt
            if result_timer >= RESULT_HOLD:
                env.reset(); state = env._get_state()
                done = False; result = None; episode += 1
                ai_probs = ai_action = None; ai_acc = 0.0

        # ── Render ────────────────────────────────────────────────────────────
        surf.fill(C_BG)
        _draw_topbar(surf, fonts, title)
        _draw_grid(surf, env, MARGIN, TOPBAR_H, t_anim, reveal_traps=(result is not None))
        _draw_sidebar(surf, env, mode, fonts,
                      ai_probs=ai_probs, ai_action=ai_action,
                      episode=episode, all_stats=all_stats,
                      speed_idx=speed_idx, paused=paused)

        if result == "win":
            _draw_result_overlay(surf, fonts,
                                 "YOU WIN!" if mode == "human" else "AI WINS!",
                                 "All 8 treasures collected!", C_GREEN)
        elif result == "trap":
            _draw_result_overlay(surf, fonts,
                                 "TRAP HIT!",
                                 "Stepped on a trap - game over.", C_RED)
        elif result == "timeout":
            _draw_result_overlay(surf, fonts,
                                 "TIME OUT",
                                 "Ran out of steps.", C_ORANGE)

        if result and mode == "human":
            _draw_text(surf, "Press R to play again",
                       fonts["sm"], C_GRAY,
                       MARGIN + GRID_PX // 2,
                       TOPBAR_H + GRID_PX // 2 + 75, center=True)

        pygame.display.flip()


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    surf  = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Treasure Hunter - RL Game")
    clock = pygame.time.Clock()
    pygame.display.set_icon(pygame.Surface((32, 32)))   # blank icon (avoids macOS warning)

    def mf(size):
        return pygame.font.SysFont("segoeui,sfprodisplay,arial,helvetica", size, bold=False)

    fonts = {
        "title2": mf(44),
        "title":  mf(22),
        "big2":   mf(40),
        "big":    mf(20),
        "med":    mf(17),
        "sm":     mf(14),
        "tiny":   mf(12),
    }

    # Load / train policy (shows loading screen if training needed)
    policy = load_or_train(surf, fonts, clock)

    while True:
        choice = menu_screen(surf, fonts, clock)
        if choice == "ai":
            run_game(surf, fonts, clock, "ai",   policy=policy)
        elif choice == "human":
            run_game(surf, fonts, clock, "human", policy=None)


if __name__ == "__main__":
    main()
