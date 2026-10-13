"""Build the self-contained Google Colab notebook from the tested RL modules."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOCAL_MODULES = {"schemas", "env", "models", "replay_buffer"}


def standalone_source(path: Path, remove_main: bool = False) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    kept_nodes = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in LOCAL_MODULES:
            continue
        if (
            remove_main
            and isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and ast.unparse(node.test) == "__name__ == '__main__'"
        ):
            continue
        kept_nodes.append(node)
    tree.body = kept_nodes
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def build_notebook() -> dict:
    validation = '''\
def make_piece(piece_type: str = "O") -> CurrentPiece:
    shape = TETROMINOES[piece_type]["shape"]
    return CurrentPiece(
        type=piece_type,
        shape=[row[:] for row in shape],
        x=(BOARD_WIDTH - len(shape[0])) // 2,
        y=0,
    )

normal = TetrisEnv()
normal.current_piece, normal.next_piece = make_piece("O"), make_piece("T")
normal_result = normal.step("drop", 0, 0, current_step=19)
assert normal_result.reward == SURVIVAL_REWARD
assert normal_result.info["episode_score"] == 19

invalid = TetrisEnv()
invalid.current_piece, invalid.next_piece = make_piece("O"), make_piece("T")
invalid_result = invalid.step("drop", 0, 10, current_step=19)
assert invalid_result.reward == TERMINAL_PENALTY and invalid_result.done

spawn = TetrisEnv()
spawn.board[0][0] = 1
spawn.current_piece, spawn.next_piece = make_piece("O"), make_piece("T")
assert _simulate_placement(spawn.board, spawn.current_piece, 0, 0) is None
spawn_result = spawn.step("drop", 0, 0, current_step=19)
assert spawn_result.reward == TERMINAL_PENALTY and spawn_result.done

o_actions = legal_action_indices([[0] * 10 for _ in range(24)], make_piece("O"))
assert o_actions == list(range(9))

i_actions = legal_action_indices([[0] * 10 for _ in range(24)], make_piece("I"))
assert all(any(action // 10 == rotation for action in i_actions) for rotation in range(4))

print("Environment, reward, DTET-action, and terminal checks passed.")
'''

    training = '''\
# For persistent Colab storage, mount Drive and use a path under MyDrive:
# from google.colab import drive
# drive.mount("/content/drive")

model, history = train_tetris_agent(
    episodes=30_000,
    batch_size=256,
    checkpoint_path=Path("/content/tetris_checkpoint.pth"),
    # checkpoint_path=Path("/content/drive/MyDrive/tetris_checkpoint.pth"),
    max_steps_per_episode=5_000,
    replay_capacity=50_000,
    learning_starts=5_000,
    train_frequency=4,
    checkpoint_every=250,
    log_every=25,
)
'''

    plotting = '''\
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 4))
axes[0].plot(history["pieces"], linewidth=0.8)
axes[0].set(title="Pieces per episode", xlabel="Episode", ylabel="Pieces")
axes[1].plot(history["episode_return"], linewidth=0.8)
axes[1].set(title="Training return", xlabel="Episode", ylabel="Return")
axes[2].plot(history["lines"], linewidth=0.8)
axes[2].set(title="Lines cleared", xlabel="Episode", ylabel="Lines")
plt.tight_layout()
plt.show()

print("Checkpoint: /content/tetris_checkpoint.pth")
# from google.colab import files
# files.download("/content/tetris_checkpoint.pth")
'''

    module_cells = [
        standalone_source(ROOT / "schemas.py"),
        standalone_source(ROOT / "env.py"),
        standalone_source(ROOT / "models.py"),
        standalone_source(ROOT / "replay_buffer.py"),
        standalone_source(ROOT / "train.py", remove_main=True),
    ]

    return {
        "cells": [
            markdown(
                "# Optimized Tetris DQN training (Google Colab)\n\n"
                "This self-contained notebook is generated from the tested `rl-app` "
                "modules. Select **Runtime → Change runtime type → T4 GPU**, then run "
                "the cells from top to bottom. It uses cached placements and action "
                "masks, tensor replay memory, vectorized Bellman targets, stationary "
                "survival rewards, periodic checkpoints, and interrupt-safe saving.\n"
            ),
            code(
                "import torch\n"
                "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
                "print(f'PyTorch: {torch.__version__}')\n"
                "print(f'Training device: {DEVICE}')\n"
                "if DEVICE.type == 'cuda':\n"
                "    print(f'GPU: {torch.cuda.get_device_name(0)}')\n"
            ),
            markdown("## Data models\n"),
            code(module_cells[0]),
            markdown("## Cached DTET rotation states and environment\n"),
            code(module_cells[1]),
            markdown("## State encoder and network\n"),
            code(module_cells[2]),
            markdown("## Tensor replay buffer\n"),
            code(module_cells[3]),
            markdown("## Vectorized DQN training\n"),
            code(module_cells[4]),
            markdown("## Validate behavior before training\n"),
            code(validation),
            markdown("## Train\n"),
            code(training),
            markdown("## Plot results and optionally download the checkpoint\n"),
            code(plotting),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"name": "rl-app-notebook.ipynb", "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    destination = ROOT / "rl-app-notebook.ipynb"
    destination.write_text(
        json.dumps(build_notebook(), indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {destination}")
