"""Load player demonstrations and behavior-clone the placement policy.

The web client exports one example per locked piece.  This intentionally matches
the agent's grouped action space: an action is a final (rotation, column), not an
individual key press or rendered frame.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from env import TETROMINOES, legal_action_indices
from models import AgentState, TetrisMLP, encode_state
from schemas import BOARD_TOTAL_HEIGHT, BOARD_WIDTH, CurrentPiece


@dataclass(frozen=True)
class Demonstration:
    state: AgentState
    action_index: int


def _canonical_piece(value: Any, field: str) -> CurrentPiece:
    if not isinstance(value, dict) or value.get("type") not in TETROMINOES:
        raise ValueError(f"{field}.type must be one of {', '.join(TETROMINOES)}")
    piece_type = value["type"]
    shape = TETROMINOES[piece_type]["shape"]
    return CurrentPiece(
        type=piece_type,
        shape=[row[:] for row in shape],
        x=(BOARD_WIDTH - len(shape[0])) // 2,
        y=0,
    )


def _validate_board(value: Any) -> list[list[int]]:
    if not isinstance(value, list) or len(value) != BOARD_TOTAL_HEIGHT:
        raise ValueError(f"grid must have {BOARD_TOTAL_HEIGHT} rows")
    board: list[list[int]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != BOARD_WIDTH:
            raise ValueError(f"each grid row must have {BOARD_WIDTH} cells")
        if any(not isinstance(cell, int) or isinstance(cell, bool) for cell in row):
            raise ValueError("grid cells must be integers")
        board.append(row[:])
    return board


def load_demonstrations(path: Path) -> list[Demonstration]:
    """Read and validate a web-client demonstration export."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(samples, list):
        raise ValueError("demonstration file must be a list or contain a samples list")

    demonstrations: list[Demonstration] = []
    for index, sample in enumerate(samples):
        try:
            if not isinstance(sample, dict):
                raise ValueError("sample must be an object")
            board = _validate_board(sample.get("grid"))
            current_piece = _canonical_piece(sample.get("currentPiece"), "currentPiece")
            next_piece = _canonical_piece(sample.get("nextPiece"), "nextPiece")
            rotation = sample.get("rotation")
            column = sample.get("column")
            if not isinstance(rotation, int) or isinstance(rotation, bool) or rotation not in range(4):
                raise ValueError("rotation must be an integer from 0 to 3")
            if not isinstance(column, int) or isinstance(column, bool):
                raise ValueError("column must be an integer")
            action_index = rotation * BOARD_WIDTH + column
            if action_index not in legal_action_indices(board, current_piece):
                raise ValueError("placement is not legal for this board and piece")
            demonstrations.append(
                Demonstration((board, current_piece, next_piece), action_index)
            )
        except ValueError as error:
            raise ValueError(f"invalid sample {index}: {error}") from error

    if not demonstrations:
        raise ValueError("demonstration file contains no samples")
    return demonstrations


def train_from_demonstrations(
    data_path: Path,
    checkpoint_path: Path,
    *,
    initial_checkpoint_path: Path | None = None,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, float | int]:
    """Fit the existing 40-action network to human final placements."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    random.seed(seed)
    torch.manual_seed(seed)
    demonstrations = load_demonstrations(data_path)
    inputs = torch.tensor(
        [encode_state(example.state) for example in demonstrations],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [example.action_index for example in demonstrations], dtype=torch.long
    )
    dataset = TensorDataset(inputs, targets)

    validation_size = int(len(dataset) * validation_fraction)
    if validation_size == len(dataset):
        validation_size -= 1
    training_size = len(dataset) - validation_size
    training_data, validation_data = random_split(
        dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TetrisMLP().to(device)
    if initial_checkpoint_path is not None:
        model.load_state_dict(
            torch.load(initial_checkpoint_path, map_location=device, weights_only=True)
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    training_loader = DataLoader(
        training_data, batch_size=min(batch_size, training_size), shuffle=True
    )

    final_loss = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        examples_seen = 0
        for batch_inputs, batch_targets in training_loader:
            batch_inputs = batch_inputs.to(device)
            batch_targets = batch_targets.to(device)
            logits = model(batch_inputs)
            loss = loss_function(logits, batch_targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_targets)
            examples_seen += len(batch_targets)
        final_loss = total_loss / examples_seen
        print(f"Epoch {epoch + 1}/{epochs} | loss={final_loss:.4f}")

    def accuracy(data: torch.utils.data.Dataset) -> float:
        if len(data) == 0:
            return 0.0
        loader = DataLoader(data, batch_size=min(batch_size, len(data)))
        correct = 0
        with torch.no_grad():
            model.eval()
            for batch_inputs, batch_targets in loader:
                predictions = model(batch_inputs.to(device)).argmax(dim=1).cpu()
                correct += int((predictions == batch_targets).sum().item())
        return correct / len(data)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    metrics: dict[str, float | int] = {
        "samples": len(dataset),
        "training_samples": training_size,
        "validation_samples": validation_size,
        "loss": final_loss,
        "training_accuracy": accuracy(training_data),
        "validation_accuracy": accuracy(validation_data),
    }
    print(f"Saved behavior-cloned checkpoint to {checkpoint_path}")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TetrisRL on player demonstrations")
    parser.add_argument("data", type=Path, help="JSON file downloaded from player mode")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "models" / "tetris_checkpoint.pth",
    )
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_from_demonstrations(
        args.data,
        args.checkpoint,
        initial_checkpoint_path=args.initial_checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
