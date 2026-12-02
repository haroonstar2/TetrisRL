import json

import pytest
import torch

from demonstrations import load_demonstrations, train_from_demonstrations
from env import TETROMINOES


def piece(piece_type: str) -> dict:
    shape = TETROMINOES[piece_type]["shape"]
    return {"type": piece_type, "shape": shape, "x": 3, "y": 0}


def sample(column: int = 0) -> dict:
    return {
        "grid": [[0] * 10 for _ in range(24)],
        "currentPiece": piece("O"),
        "nextPiece": piece("T"),
        "rotation": 0,
        "column": column,
    }


def test_loads_web_export_and_encodes_action(tmp_path):
    data = tmp_path / "demonstrations.json"
    data.write_text(json.dumps({"version": 1, "samples": [sample(3)]}))

    demonstrations = load_demonstrations(data)

    assert len(demonstrations) == 1
    assert demonstrations[0].action_index == 3
    assert demonstrations[0].state[1].type == "O"


def test_rejects_illegal_player_placement(tmp_path):
    data = tmp_path / "demonstrations.json"
    data.write_text(json.dumps({"samples": [sample(9)]}))

    with pytest.raises(ValueError, match="not legal"):
        load_demonstrations(data)


def test_behavior_cloning_writes_compatible_checkpoint(tmp_path):
    data = tmp_path / "demonstrations.json"
    examples = [sample(column) for column in (0, 1, 2, 3, 4, 5, 6, 7)]
    data.write_text(json.dumps({"samples": examples}))
    checkpoint = tmp_path / "checkpoint.pth"

    metrics = train_from_demonstrations(
        data,
        checkpoint,
        epochs=1,
        batch_size=4,
        validation_fraction=0.25,
    )

    assert metrics["samples"] == 8
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state_dict["layers.4.weight"].shape == (40, 64)
