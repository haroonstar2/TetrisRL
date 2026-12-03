"""
Neural network architectures for the Tetris RL agent.
Includes both a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN) for processing the Tetris board state.
"""
import torch
import torch.nn as nn
from schemas import CurrentPiece

BOARD_CELLS = 24 * 10
PIECE_TYPES = ("I", "J", "L", "O", "S", "T", "Z")
NUM_ACTIONS = 4 * 10
STATE_FEATURES = BOARD_CELLS + 2 * len(PIECE_TYPES)

AgentState = tuple[list[list[int]], CurrentPiece, CurrentPiece]


def encode_state(state: AgentState) -> list[float]:
    """Encode the board plus one-hot current and next piece types."""
    board, current_piece, next_piece = state

    flattened_board = []
    for row in board:
        for cell in row:
            flattened_board.append(1.0 if cell != 0 else 0.0)

    if len(flattened_board) != BOARD_CELLS:
        raise ValueError(f"Expected {BOARD_CELLS} board cells, got {len(flattened_board)}")

    try:
        current_index = PIECE_TYPES.index(current_piece.type)
        next_index = PIECE_TYPES.index(next_piece.type)
    except ValueError as error:
        raise ValueError("Piece type must be one of I, J, L, O, S, T, or Z") from error

    current_encoding = [0.0] * len(PIECE_TYPES)
    next_encoding = [0.0] * len(PIECE_TYPES)
    current_encoding[current_index] = 1.0
    next_encoding[next_index] = 1.0
    return flattened_board + current_encoding + next_encoding


def encode_state_tensor(state: AgentState) -> torch.Tensor:
    """Encode a state once as compact uint8 replay-buffer storage."""
    return torch.tensor(encode_state(state), dtype=torch.uint8)


# VERY IMPORTANT
# The networks take binary board occupancy plus one-hot encodings for the
# current and next pieces, and output one Q-value for each rotation/column pair.

class TetrisMLP(nn.Module):
    def __init__(self):
        super(TetrisMLP, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(STATE_FEATURES, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_ACTIONS)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class TetrisGridCNN(nn.Module):
    def __init__(self):
        super(TetrisGridCNN, self).__init__()

        # 1 board occupancy channel + 14 broadcasted piece one-hot channels (7 current + 7 next).
        in_channels = 1 + 2 * len(PIECE_TYPES)

        self.spatial_convs = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Spans all 24 rows per column so each column feature sees full height, roofs, and holes.
        self.vertical_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=(24, 1)),
            nn.ReLU(),
        )

        # Two 1D convs across the 10 columns give a 5-column neighborhood with shared weights.
        self.column_convs = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Dueling heads: per-column advantages (4 rotations x 10 cols) + global board value.
        self.advantage_head = nn.Conv1d(64, 4, kernel_size=1)
        self.value_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)

        # Reshape the flat board back into a 2D grid and broadcast piece one-hots across every cell
        # so the conv layers know which piece is falling while scanning the board.
        board = x[:, :BOARD_CELLS].reshape(batch_size, 1, 24, 10)
        pieces_flat = x[:, BOARD_CELLS:]
        pieces_grid = pieces_flat.unsqueeze(-1).unsqueeze(-1)
        pieces_planes = pieces_grid.expand(-1, -1, 24, 10)
        spatial_input = torch.cat((board, pieces_planes), dim=1)

        spatial_features = self.spatial_convs(spatial_input)

        # Vertical conv outputs shape (B, 64, 1, 10); remove the collapsed row dim -> (B, 64, 10).
        vertical_features = self.vertical_conv(spatial_features)
        column_features = vertical_features.squeeze(2)
        column_features = self.column_convs(column_features)

        # Advantage conv outputs (B, 4, 10); flattening matches action_index = rotation * 10 + col.
        advantage_grid = self.advantage_head(column_features)
        advantage = advantage_grid.reshape(batch_size, NUM_ACTIONS)

        # Pool across all 10 columns so V(s) captures whole-board danger (e.g. near top-out).
        avg_pool = column_features.mean(dim=2)
        max_pool = column_features.max(dim=2).values
        global_features = torch.cat((avg_pool, max_pool), dim=1)
        value = self.value_head(global_features)

        # Subtract mean advantage so V(s) learns baseline board quality and A(s, a) stays centered.
        mean_advantage = advantage.mean(dim=1, keepdim=True)
        return value + (advantage - mean_advantage)
