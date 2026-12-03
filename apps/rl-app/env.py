"""Tetris environment and grouped hard-drop placement helpers."""

from __future__ import annotations

import random
import heuristics
from typing import Optional

from schemas import (
    BOARD_TOTAL_HEIGHT,
    BOARD_WIDTH,
    CurrentPiece,
    PlacementResult,
    StepResult,
)

SURVIVAL_REWARD = 1.0
TERMINAL_PENALTY = -100.0
NUM_ACTIONS = 4 * BOARD_WIDTH

TETROMINOES: dict[str, dict[str, list[list[int]] | int]] = {
    "I": {
        "shape": [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        "color": 1,
    },
    "J": {"shape": [[2, 0, 0], [2, 2, 2], [0, 0, 0]], "color": 2},
    "L": {"shape": [[0, 0, 3], [3, 3, 3], [0, 0, 0]], "color": 3},
    "O": {"shape": [[4, 4], [4, 4]], "color": 4},
    "S": {"shape": [[0, 5, 5], [5, 5, 0], [0, 0, 0]], "color": 5},
    "T": {"shape": [[0, 6, 0], [6, 6, 6], [0, 0, 0]], "color": 6},
    "Z": {"shape": [[7, 7, 0], [0, 7, 7], [0, 0, 0]], "color": 7},
}


def _rotate_matrix(shape: list[list[int]]) -> list[list[int]]:
    size = len(shape)

    res = [[0] * size for _ in range(size)]
    for row in range(size):
        for column in range(size):
            res[column][size - 1 - row] = shape[row][column]
    return res



def _trim_shape(shape: list[list[int]]) -> list[list[int]]:
    """Trim empty borders while keeping action columns tied to occupied cells."""
    occupied_rows = [index for index, row in enumerate(shape) if any(row)]

    occupied_columns = []
    for column in range(len(shape[0])):
        if any(row[column] for row in shape):
            occupied_columns.append(column)

    occupied_columns = [
        column
        for column in range(len(shape[0]))
        if any(row[column] for row in shape)
    ]
    if not occupied_rows or not occupied_columns:
        return [row[:] for row in shape]

    top, bottom = min(occupied_rows), max(occupied_rows)
    left, right = min(occupied_columns), max(occupied_columns)
    return [row[left : right + 1] for row in shape[top : bottom + 1]]


def _build_rotation_frames(piece_shape: list[list[int]]) -> tuple[list[list[int]], ...]:
    """Build four full DTET frames."""
    # List of all four rotations, each a list of lists of ints. The first frame is the original shape.
    rotations: list[list[list[int]]] = []
    rotated = [row[:] for row in piece_shape]
    for _ in range(4):
        rotations.append([row[:] for row in rotated])
        rotated = _rotate_matrix(rotated)
    return tuple(rotations)


# DTET exposes four offset-distinct frames for every piece except O.
ROTATION_FRAMES = {
    piece_type: _build_rotation_frames(piece["shape"])
    for piece_type, piece in TETROMINOES.items()
}
ROTATION_SHAPES = {
    piece_type: tuple(_trim_shape(frame) for frame in frames)
    for piece_type, frames in ROTATION_FRAMES.items()
}


def valid_rotation_indices(piece_type: str) -> range:

    if piece_type == "O":
        return range(1)

    return range(4)


def _rotate_shape(piece_shape: list[list[int]], rotations: int) -> list[list[int]]:
    rotated = [row[:] for row in piece_shape]
    for _ in range(rotations % 4):
        rotated = _rotate_matrix(rotated)
    return _trim_shape(rotated)


def _piece_rotation_shape(piece: CurrentPiece, rotation: int) -> list[list[int]]:
    """Return the shape of a piece after applying the specified rotation"""
    cached = ROTATION_SHAPES.get(piece.type)
    if cached is None:
        return _rotate_shape(piece.shape, rotation)
    if piece.type == "O":
        return cached[0]
    return cached[rotation % 4]


def _shape_collides(
    board: list[list[int]], shape: list[list[int]], column: int, row: int
) -> bool:
    """Check if a shape collides with the board at the specified position."""
    for row_offset, shape_row in enumerate(shape):
        for column_offset, cell in enumerate(shape_row):
            if cell == 0:
                continue
            target_x = column + column_offset
            target_y = row + row_offset
            
            if target_x < 0 or target_x >= BOARD_WIDTH or target_y >= BOARD_TOTAL_HEIGHT:
                return True
            if target_y >= 0 and board[target_y][target_x] != 0:
                return True
    return False


def _simulate_placement(
    board: list[list[int]], piece: CurrentPiece, rotation: int, column: int
) -> Optional[PlacementResult]:
    """Return the result of a grouped hard drop, or None if spawn collides."""
    
    shape = _piece_rotation_shape(piece, rotation)
    if _shape_collides(board, shape, column, 0):
        return None

    landing_row = 0
    while not _shape_collides(board, shape, column, landing_row + 1):
        landing_row += 1

    board_before_clear = [row[:] for row in board]
    for row_offset, shape_row in enumerate(shape):
        for column_offset, cell in enumerate(shape_row):
            if cell:
                board_before_clear[landing_row + row_offset][column + column_offset] = cell

    remaining_rows = []
    for row in board_before_clear:
        if any(cell == 0 for cell in row):
            remaining_rows.append(row[:])

    lines_cleared = BOARD_TOTAL_HEIGHT - len(remaining_rows)
    cleared_board = [[0] * BOARD_WIDTH for _ in range(lines_cleared)] + remaining_rows
    
    return PlacementResult(
        cleared_board=cleared_board,
        lines_cleared=lines_cleared,
    )


def legal_placements(
    board: list[list[int]], piece: CurrentPiece
) -> dict[int, PlacementResult]:
    """Simulate every legal action once and retain its placement result."""

    placements: dict[int, PlacementResult] = {}

    for rotation in valid_rotation_indices(piece.type):
        for column in range(BOARD_WIDTH):

            result = _simulate_placement(board, piece, rotation, column)
            if result is not None:
                placements[rotation * BOARD_WIDTH + column] = result

    return placements


def legal_action_indices(board: list[list[int]], piece: CurrentPiece) -> list[int]:
    return list(legal_placements(board, piece))

def legal_action_mask(placements: dict[int, PlacementResult]) -> list[bool]:
    mask = [False] * NUM_ACTIONS
    for action_index in placements:
        mask[action_index] = True
    return mask


def board_potential(board: list[list[int]]) -> float:
    """Shaping potential Phi(s): the heuristic score of a board, excluding lines."""
    return heuristics.evaluate_board(board, lines_cleared=0)


class TetrisEnv:
    def __init__(
        self,
        reward_shaping: bool = False,
        shaping_scale: float = 1.0,
        gamma: float = 0.99,
    ):
        """Create an environment.

        When reward_shaping is enabled, each step adds the potential-based
        shaping term based on the heuristic board score.
        """
        self.reward_shaping = reward_shaping
        self.shaping_scale = shaping_scale
        self.gamma = gamma
        self.reset()

    @staticmethod
    def make_piece(piece_type: str) -> CurrentPiece:
        shape = TETROMINOES[piece_type]["shape"]
        return CurrentPiece(
            type=piece_type,
            shape=[row[:] for row in shape],
            x=(BOARD_WIDTH - len(shape[0])) // 2,
            y=0,
        )

    def _get_random_piece(self) -> CurrentPiece:
        piece_type = random.choice(list(TETROMINOES))
        shape = TETROMINOES[piece_type]["shape"]
        return CurrentPiece(
            type=piece_type,
            shape=[row[:] for row in shape],
            x=(BOARD_WIDTH - len(shape[0])) // 2,
            y=0,
        )

    def reset(self) -> list[list[int]]:
        self.board = [[0] * BOARD_WIDTH for _ in range(BOARD_TOTAL_HEIGHT)]
        self.current_piece: Optional[CurrentPiece] = None
        self.next_piece: Optional[CurrentPiece] = None
        self.score = 0
        self.done = False
        return self.board

    def step(
        self,
        action: str,
        rotation: int,
        column: int,
        current_step: int = 0,
        placement_result: Optional[PlacementResult] = None,
    ) -> StepResult:
        """Apply a grouped hard drop using a cached result when supplied."""

        if self.done:
            return StepResult(
                board=self.board,
                reward=0.0,
                done=True,
                info={"lines_cleared": 0, "reason": "already_done"},
            )

        if self.current_piece is None:
            self.current_piece = self._get_random_piece()
        if self.next_piece is None:
            self.next_piece = self._get_random_piece()

        if action != "drop":
            return StepResult(
                board=self.board,
                reward=0.0,
                done=False,
                info={"lines_cleared": 0, "reason": "unsupported_action"},
            )

        if column < 0 or column >= BOARD_WIDTH:
            self.done = True
            return StepResult(
                board=self.board,
                reward=TERMINAL_PENALTY,
                done=True,
                info={"lines_cleared": 0, "reason": "invalid_column"},
            )

        rotation = 0 if self.current_piece.type == "O" else rotation % 4

        result = placement_result or _simulate_placement(
            self.board, self.current_piece, rotation, column
        )

        if result is None:
            self.done = True
            return StepResult(
                board=self.board,
                reward=TERMINAL_PENALTY,
                done=True,
                info={"lines_cleared": 0, "reason": "spawn_collision"},
            )

        previous_board = self.board
        self.board = result.cleared_board
        self.current_piece = self.next_piece
        self.next_piece = self._get_random_piece()

        spawn_shape = _piece_rotation_shape(self.current_piece, 0)

        self.done = _shape_collides(
            self.board,
            spawn_shape,
            self.current_piece.x,
            self.current_piece.y,
        )
        
        base_reward = TERMINAL_PENALTY if self.done else SURVIVAL_REWARD
        shaping_bonus = 0.0
        if self.reward_shaping:
            # Phi is evaluated on the actual terminal board too (rather than 0),
            # so dying on a bad board is not offset by a large positive bonus.
            shaping_bonus = self.shaping_scale * (
                self.gamma * board_potential(self.board)
                - board_potential(previous_board)
            )
        reward = base_reward + shaping_bonus + (result.lines_cleared * 10)
        

        return StepResult(
            board=self.board,
            reward=reward,
            done=self.done,
            info={
                "lines_cleared": result.lines_cleared,
                "reward": reward,
                "base_reward": base_reward,
                "shaping_bonus": shaping_bonus,
                "episode_score": current_step,
            },
        )

    def render(self) -> None:
        for row in self.board:
            print(" ".join(str(cell) for cell in row))
        print(f"Score: {self.score}")
