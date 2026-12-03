"""Behavioral Cloning (BC) pretraining for TetrisGridCNN on saved heuristic games.

Why this is needed:
Standard DQN only updates Q(s, a_chosen). When expert heuristic games are loaded
into a replay buffer, the buffer contains only good moves on clean boards and no
negative examples for the other 39 moves, causing Q-overestimation and bad play.
Supervised CrossEntropyLoss explicitly pushes the heuristic's chosen action up
and all other legal actions down.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from env import TetrisEnv, legal_placements
from heuristics import HEURISTIC_DATA_DIR
from models import STATE_FEATURES, TetrisGridCNN, encode_state_tensor
from train import get_best_action


def load_bc_dataset(data_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay saved heuristic games into (states, actions) tensors."""
    game_files = sorted(Path(data_dir).rglob("game_*.json"))
    if not game_files:
        raise FileNotFoundError(f"No game_*.json files found under {data_dir}")

    # Load all JSON records up front so we can preallocate exact-size tensors.
    records = []
    total_steps = 0
    for game_file in game_files:
        record = json.loads(game_file.read_text())
        records.append(record)
        total_steps += len(record["actions"])

    states = torch.empty((total_steps, STATE_FEATURES), dtype=torch.uint8)
    actions = torch.empty(total_steps, dtype=torch.long)

    cursor = 0
    for game_file, record in zip(game_files, records):
        piece_queue = iter(record["pieces"])
        env = TetrisEnv()

        # Override piece generation so replay follows the exact saved piece sequence.
        def draw_saved_piece():
            next_piece_type = next(piece_queue)
            return TetrisEnv.make_piece(next_piece_type)

        env._get_random_piece = draw_saved_piece

        state = env.reset()
        env.current_piece = env._get_random_piece()
        env.next_piece = env._get_random_piece()

        for action_index in record["actions"]:
            state_tuple = (state, env.current_piece, env.next_piece)
            states[cursor] = encode_state_tensor(state_tuple)
            actions[cursor] = action_index
            cursor += 1

            board_width = len(state[0])
            rotation, column = divmod(action_index, board_width)
            result = env.step("drop", rotation, column)

            if result.info.get("reason") in ("invalid_column", "spawn_collision"):
                raise ValueError(
                    f"{game_file.name}: recorded action {action_index} failed during replay"
                )

            state = result.board

    return states, actions


def evaluate_greedy(
    model: nn.Module,
    num_games: int = 10,
    max_steps: int = 2_000,
    seed: int | None = 0,
) -> dict[str, float]:
    """Evaluate a model greedily (epsilon = 0) with zero lookahead."""
    was_training = model.training
    model.eval()

    if seed is not None:
        random.seed(seed)

    piece_counts: list[int] = []
    line_counts: list[int] = []

    for _ in range(num_games):
        env = TetrisEnv()
        state = env.reset()
        env.current_piece = env._get_random_piece()
        env.next_piece = env._get_random_piece()
        placements = legal_placements(state, env.current_piece)

        steps = 0
        lines = 0

        while placements and steps < max_steps:
            state_tuple = (state, env.current_piece, env.next_piece)
            encoded = encode_state_tensor(state_tuple)
            legal_actions = list(placements)

            action, rotation, column = get_best_action(
                state_tuple, model, legal_actions, encoded
            )
            action_index = rotation * len(state[0]) + column

            result = env.step(
                action, rotation, column, placement_result=placements[action_index]
            )
            state = result.board
            lines += result.info["lines_cleared"]
            steps += 1

            if result.done:
                placements = {}
            else:
                placements = legal_placements(state, env.current_piece)

        piece_counts.append(steps)
        line_counts.append(lines)

    if was_training:
        model.train()

    return {
        "avg_pieces": sum(piece_counts) / len(piece_counts),
        "max_pieces": float(max(piece_counts)),
        "avg_lines": sum(line_counts) / len(line_counts),
        "max_lines": float(max(line_counts)),
    }


def pretrain_behavioral_cloning(
    data_dir: Path | str,
    checkpoint_path: Path | None = None,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    val_fraction: float = 0.1,
    eval_games: int = 10,
) -> tuple[nn.Module, Path]:
    """Pretrain TetrisGridCNN via supervised classification on heuristic demos."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if checkpoint_path is None:
        checkpoint_path = (
            Path(__file__).resolve().parent / "models" / "tetris_bc_checkpoint.pth"
        )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading heuristic demonstrations from {data_dir}...", flush=True)
    states, actions = load_bc_dataset(Path(data_dir))
    total = len(actions)
    print(f"Loaded {total:,} state-action pairs. Using device: {device}", flush=True)

    # Shuffle indices once and split into validation and training sets.
    perm = torch.randperm(total)
    val_size = max(1, int(total * val_fraction))
    val_idx = perm[:val_size]
    train_idx = perm[val_size:]

    train_dataset = TensorDataset(states[train_idx], actions[train_idx])
    val_dataset = TensorDataset(states[val_idx], actions[val_idx])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = TetrisGridCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0

        for batch_states, batch_actions in train_loader:
            batch_states = batch_states.to(device=device, dtype=torch.float32)
            batch_actions = batch_actions.to(device=device)

            logits = model(batch_states)
            loss = criterion(logits, batch_actions)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_n = batch_actions.size(0)
            predictions = logits.argmax(dim=1)
            matches = predictions == batch_actions

            train_loss_sum += loss.item() * batch_n
            train_correct += int(matches.sum().item())
            train_count += batch_n

        model.eval()
        val_correct = 0
        val_count = 0

        with torch.no_grad():
            for batch_states, batch_actions in val_loader:
                batch_states = batch_states.to(device=device, dtype=torch.float32)
                batch_actions = batch_actions.to(device=device)

                logits = model(batch_states)
                predictions = logits.argmax(dim=1)
                matches = predictions == batch_actions

                val_correct += int(matches.sum().item())
                val_count += batch_actions.size(0)

        avg_train_loss = train_loss_sum / train_count
        train_acc = train_correct / train_count
        val_acc = val_correct / val_count

        print(
            f"Epoch {epoch:2d}/{epochs} | train_loss={avg_train_loss:.4f} "
            f"| train_acc={train_acc:.3f} | val_acc={val_acc:.3f}",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)

    best_weights = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_weights)
    print(f"Saved best BC checkpoint (val_acc={best_val_acc:.3f}) to {checkpoint_path}")

    if eval_games > 0:
        stats = evaluate_greedy(model, num_games=eval_games)
        print(
            f"Greedy eval ({eval_games} games, model-free): "
            f"avg_pieces={stats['avg_pieces']:.1f} (max={stats['max_pieces']:.0f}) | "
            f"avg_lines={stats['avg_lines']:.1f} (max={stats['max_lines']:.0f})"
        )

    return model, checkpoint_path


def _latest_run_dir() -> Path:
    runs = []
    for entry in HEURISTIC_DATA_DIR.iterdir():
        if entry.is_dir():
            runs.append(entry)

    runs.sort()
    if not runs:
        raise FileNotFoundError(f"No run directories found in {HEURISTIC_DATA_DIR}")

    return runs[-1]


if __name__ == "__main__":
    pretrain_behavioral_cloning(data_dir=_latest_run_dir(), epochs=10)
