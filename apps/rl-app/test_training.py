import torch
import torch.nn as nn

from env import (
    SURVIVAL_REWARD,
    TERMINAL_PENALTY,
    ROTATION_FRAMES,
    TETROMINOES,
    TetrisEnv,
    _rotate_shape,
    _simulate_placement,
    legal_action_indices,
    legal_action_mask,
    legal_placements,
)
from models import STATE_FEATURES, TetrisGridCNN, TetrisMLP, encode_state, encode_state_tensor
from replay_buffer import ReplayBuffer
from schemas import BOARD_WIDTH, CurrentPiece
from train import compute_loss, get_best_action, get_random_action, train_tetris_agent


def make_piece(piece_type: str = "O") -> CurrentPiece:
    shape = TETROMINOES[piece_type]["shape"]
    return CurrentPiece(
        type=piece_type,
        shape=[row[:] for row in shape],
        x=(BOARD_WIDTH - len(shape[0])) // 2,
        y=0,
    )


class ConstantValueNetwork(nn.Module):
    def __init__(self, value: float = 0.0):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(value))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.value.expand(inputs.size(0), 40)


class PreferHighActionIndexNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return (
            torch.arange(40, device=inputs.device).expand(inputs.size(0), -1)
            * self.scale
        )


def test_model_outputs_one_value_per_action_from_full_state():
    board = [[0] * 10 for _ in range(24)]
    state = (board, make_piece("O"), make_piece("T"))
    encoded = torch.tensor([encode_state(state)])

    assert encoded.shape == (1, STATE_FEATURES)
    assert TetrisMLP()(encoded).shape == (1, 40)


def test_state_encoding_uses_board_and_piece_types():
    board = [[0] * 10 for _ in range(24)]
    board[-1][0] = 1
    board[-1][1] = 7

    encoded = encode_state((board, make_piece("O"), make_piece("T")))

    assert encoded[230] == 1.0
    assert encoded[231] == 1.0
    assert encoded[240:247] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert encoded[247:] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_policies_reuse_supplied_legal_actions():
    board = [[0] * 10 for _ in range(24)]
    state = (board, make_piece("O"), make_piece("T"))
    legal_actions = legal_action_indices(board, state[1])
    model = PreferHighActionIndexNetwork()

    assert get_best_action(state, model, legal_actions) == ("drop", 0, 8)
    for _ in range(50):
        _, rotation, column = get_random_action(state, legal_actions)
        assert rotation == 0
        assert 0 <= column <= 8


def test_tensor_replay_buffer_stores_immutable_snapshots_and_masks():
    state = torch.zeros(STATE_FEATURES, dtype=torch.uint8)
    next_state = state.clone()
    next_mask = torch.zeros(40, dtype=torch.bool)
    next_mask[7] = True
    memory = ReplayBuffer(capacity=1, state_features=STATE_FEATURES)
    memory.push((state, next_state, 1.0, 7, False, next_mask))

    state[0] = 1
    next_mask[7] = False
    sampled = memory.sample(1)

    assert sampled[0][0, 0] == 0
    assert sampled[5][0, 7]


def test_loss_trains_selected_action_with_cached_terminal_mask():
    state = torch.zeros(STATE_FEATURES, dtype=torch.uint8)
    terminal_mask = torch.zeros(40, dtype=torch.bool)
    memory = ReplayBuffer(capacity=1, state_features=STATE_FEATURES)
    memory.push((state, state, 1.0, 7, True, terminal_mask))
    batch = memory.sample(1)
    model = ConstantValueNetwork()
    target_model = ConstantValueNetwork()

    initial_loss = compute_loss(batch, model, target_model, 0.9)
    # SmoothL1Loss(beta=1.0) at |error| = 1.0 equals 0.5 * 1.0^2 = 0.5
    assert torch.isclose(initial_loss, torch.tensor(0.5))

    with torch.no_grad():
        model.value.fill_(1.0)
    selected_loss = compute_loss(batch, model, target_model, 0.9)
    assert torch.isclose(selected_loss, torch.tensor(0.0))


def test_environment_uses_stationary_survival_reward_and_reports_score():
    env = TetrisEnv()
    env.current_piece = make_piece("O")
    env.next_piece = make_piece("T")

    result = env.step("drop", 0, 0, current_step=19)

    assert result.reward == SURVIVAL_REWARD
    assert result.info["episode_score"] == 19
    assert not result.done


def test_invalid_column_ends_game_with_terminal_penalty():
    env = TetrisEnv()
    env.current_piece = make_piece("O")
    env.next_piece = make_piece("T")

    result = env.step("drop", 0, 10, current_step=19)

    assert result.reward == TERMINAL_PENALTY
    assert result.done
    assert result.info["reason"] == "invalid_column"


def test_spawn_overlap_returns_none_and_terminal_penalty():
    env = TetrisEnv()
    env.board[0][0] = 1
    env.current_piece = make_piece("O")
    env.next_piece = make_piece("T")

    placement = _simulate_placement(env.board, env.current_piece, 0, 0)
    result = env.step("drop", 0, 0, current_step=19)

    assert placement is None
    assert result.reward == TERMINAL_PENALTY
    assert result.done
    assert result.info["reason"] == "spawn_collision"


def test_next_piece_spawn_overlap_overrides_survival_reward():
    env = TetrisEnv()
    env.current_piece = make_piece("O")
    env.next_piece = make_piece("O")
    env.board[0][env.next_piece.x] = 1

    result = env.step("drop", 0, 8, current_step=19)

    assert result.reward == TERMINAL_PENALTY
    assert result.done


def test_cached_placement_matches_direct_simulation():
    board = [[0] * 10 for _ in range(24)]
    piece = make_piece("T")
    placements = legal_placements(board, piece)
    action_index = 7

    env = TetrisEnv()
    env.board = [row[:] for row in board]
    env.current_piece = piece
    env.next_piece = make_piece("O")
    result = env.step(
        "drop",
        0,
        7,
        placement_result=placements[action_index],
    )

    assert result.board == placements[action_index].cleared_board


def test_o_uses_one_canonical_rotation_and_mask():
    board = [[0] * 10 for _ in range(24)]
    placements = legal_placements(board, make_piece("O"))
    mask = legal_action_mask(placements)

    assert list(placements) == list(range(9))
    assert sum(mask) == 9
    assert not any(mask[10:])


def test_dtet_non_o_pieces_keep_four_rotation_action_states():
    board = [[0] * 10 for _ in range(24)]
    actions = legal_action_indices(board, make_piece("I"))

    assert _rotate_shape(make_piece("I").shape, 1) == [[1], [1], [1], [1]]
    assert all(any(action // 10 == rotation for action in actions) for rotation in range(4))
    assert 10 in actions
    assert 19 in actions
    assert 30 in actions
    assert 39 in actions

    for piece_type in ("I", "J", "L", "S", "T", "Z"):
        serialized_frames = {
            tuple(tuple(row) for row in frame)
            for frame in ROTATION_FRAMES[piece_type]
        }
        assert len(serialized_frames) == 4


def test_one_episode_training_saves_compatible_checkpoint(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"

    _, history = train_tetris_agent(
        episodes=1,
        batch_size=4,
        checkpoint_path=checkpoint,
        max_steps_per_episode=25,
        replay_capacity=100,
        learning_starts=4,
        train_frequency=1,
        checkpoint_every=0,
        log_every=1,
    )

    assert checkpoint.exists()
    assert len(history["episode_score"]) == 1
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    loaded = TetrisGridCNN()
    loaded.load_state_dict(state_dict)


def test_tetris_grid_cnn_dueling_shapes_and_gradients():
    model = TetrisGridCNN()
    inputs = torch.zeros((3, STATE_FEATURES), dtype=torch.float32)
    outputs = model(inputs)

    assert outputs.shape == (3, 40)
    outputs.sum().backward()
    assert model.value_head[0].weight.grad is not None
    assert model.advantage_head.weight.grad is not None


def test_double_dqn_uses_online_action_selection_and_target_evaluation():
    class FixedQNetwork(nn.Module):
        def __init__(self, values: list[float]):
            super().__init__()
            self.q = nn.Parameter(torch.tensor(values, dtype=torch.float32))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.q.unsqueeze(0).expand(inputs.size(0), -1)

    online_vals = [0.0] * 40
    online_vals[2] = 10.0  # online network prefers action 2
    online_vals[5] = 1.0

    target_vals = [0.0] * 40
    target_vals[2] = 3.0   # target values action 2 at 3.0
    target_vals[5] = 9.0   # target values action 5 higher, but online won't pick it

    model = FixedQNetwork(online_vals)
    target_model = FixedQNetwork(target_vals)

    state = torch.zeros(STATE_FEATURES, dtype=torch.uint8)
    next_mask = torch.zeros(40, dtype=torch.bool)
    next_mask[2] = True
    next_mask[5] = True

    memory = ReplayBuffer(capacity=1, state_features=STATE_FEATURES)
    # Action 0 has online Q = 0.0; reward = 1.0; gamma = 0.5 -> Double DQN target = 1.0 + 0.5 * 3.0 = 2.5
    memory.push((state, state, 1.0, 0, False, next_mask))
    batch = memory.sample(1)

    loss = compute_loss(batch, model, target_model, gamma=0.5)
    expected = nn.SmoothL1Loss()(torch.tensor([0.0]), torch.tensor([2.5]))
    assert torch.isclose(loss, expected)
