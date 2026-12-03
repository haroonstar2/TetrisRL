"""
Heuristic evaluation functions for the Tetris RL agent.
Includes board evaluation, piece rotation, and drop simulation.


"""
import json
import random
from datetime import datetime
from pathlib import Path

def evaluate_board(board: list[list[int]], lines_cleared: int = 0) -> float:
    """
    Computes a heuristic score based on aggregate height, lines, holes, and bumpiness.
    Formula reference from Stevens & Pradhan / Yiyuan.
    """
    # Calculate column heights
    heights = []
    num_cols = len(board[0])
    num_rows = len(board)
    
    for c in range(num_cols):
        col_height = 0
        for r in range(num_rows):
            if board[r][c] != 0:
                col_height = num_rows - r
                break
        heights.append(col_height)
        
    aggregate_height = sum(heights)
    
    holes = 0
    for c in range(num_cols):
        block_found = False
        for r in range(num_rows):
            if board[r][c] != 0:
                block_found = True
            elif board[r][c] == 0 and block_found:
                holes += 1
                
    bumpiness = sum(abs(heights[i] - heights[i+1]) for i in range(len(heights) - 1))

    score = (-0.51 * aggregate_height) + (0.76 * lines_cleared) + (-0.36 * holes) + (-0.18 * bumpiness)
    return score

def rotate_matrix(matrix: list[list[int]]) -> list[list[int]]:
    size = len(matrix)
    return [
        [matrix[size - 1 - row][column] for row in range(size)]
        for column in range(size)
    ]


def rotate_piece(piece: list[list[int]], rotation: int) -> list[list[int]]:
    rotated_piece = [row[:] for row in piece]
    for _ in range(rotation % 4):
        rotated_piece = rotate_matrix(rotated_piece)
    return rotated_piece


def simulate_drop(
    board: list[list[int]],
    current_piece: list[list[int]],
    rotation: int,
    column: int,
) -> list[list[int]] | None:
    """
    Simulates dropping the current piece onto the board at the given rotation and column.
    Returns the new board state after the drop.
    """
    current_piece = rotate_piece(current_piece, rotation)
    piece_height = len(current_piece)
    piece_width = len(current_piece[0])

    if column < 0 or column + piece_width > len(board[0]):
        return None

    new_board = [row[:] for row in board]

    landing_row = len(new_board) - piece_height
    for r in range(landing_row + 1):
        collision = False
        for i in range(piece_height):
            for j in range(piece_width):

                if current_piece[i][j] != 0 and new_board[r + i][column + j] != 0:
                    collision = True
                    break
            if collision:
                break
        if collision:
            landing_row = r - 1
            break

    if landing_row < 0:
        return None

    for i in range(piece_height):
        for j in range(piece_width):
            if current_piece[i][j] != 0:
                new_board[landing_row + i][column + j] = current_piece[i][j]
    return new_board


# Heuristic agent demonstrations
# Games are stored as JSON: the sequence of piece types the environment drew
# plus the action index chosen for each placement. Rewards and encoded states
# are not stored

HEURISTIC_DATA_DIR = Path(__file__).resolve().parent / "heuristic_game_data"

def choose_heuristic_action(placements: dict) -> int:
    """Pick the legal action whose resulting board has the best heuristic score."""
    best_action = None
    best_score = float("-inf")

    for action_index, placement in placements.items():
        score = evaluate_board(placement.cleared_board, placement.lines_cleared)
        if score > best_score:
            best_score = score
            best_action = action_index

    return best_action


def play_heuristic_agent(
    num_games: int = 50,
    max_steps_per_game: int = 5_000,
    output_dir: Path | None = None,
    run_name: str | None = None,
    seed: int | None = None,
) -> Path:
    """Play games purely by the heuristic rules and save every action.

    Each game is written to ``<output_dir>/<run_name>/game_XXXX.json``.
    Returns the run subdirectory path.
    """
    from env import TetrisEnv, legal_placements 

    if seed is not None:
        random.seed(seed)

    if output_dir is not None:
        output_dir = Path(output_dir)
    else:
        output_dir = HEURISTIC_DATA_DIR

    run_name = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    for game_index in range(num_games):
        env = TetrisEnv()
        pieces: list[str] = []
        draw_random_piece = env._get_random_piece

        def recording_draw():
            piece = draw_random_piece()
            pieces.append(piece.type)
            return piece

        env._get_random_piece = recording_draw

        state = env.reset()
        env.current_piece = env._get_random_piece()
        env.next_piece = env._get_random_piece()
        placements = legal_placements(state, env.current_piece)

        actions: list[int] = []
        lines = 0
        while placements and len(actions) < max_steps_per_game:
            action_index = choose_heuristic_action(placements)
            rotation, column = divmod(action_index, len(state[0]))
            result = env.step(
                "drop", rotation, column, placement_result=placements[action_index]
            )
            actions.append(action_index)
            lines += result.info["lines_cleared"]
            state = result.board

            if result.done:
                placements = {}
            else:
                placements = legal_placements(state, env.current_piece)

        record = {
            "pieces": pieces,
            "actions": actions,
            "lines_cleared": lines,
            "game_over": bool(env.done or not placements),
        }
        (run_dir / f"game_{game_index:04d}.json").write_text(json.dumps(record))
        print(
            f"Heuristic game {game_index + 1}/{num_games}: "
            f"pieces={len(actions)} lines={lines}"
        )

    return run_dir


def iter_heuristic_transitions(
    data_dir: Path,
    reward_shaping: bool = False,
    shaping_scale: float = 1.0,
    gamma: float = 0.99,
):
    """Replay saved games and yield replay-buffer transitions.

    ``data_dir`` may be a single run folder or a parent folder; all
    ``game_*.json`` files beneath it are loaded. Yields tuples of
    (state, next_state, reward, action, done, next_legal_mask).
    """
    from env import TetrisEnv, legal_action_mask, legal_placements
    from models import encode_state_tensor

    game_files = sorted(Path(data_dir).rglob("game_*.json"))
    if not game_files:
        raise FileNotFoundError(f"No game_*.json files found under {data_dir}")

    for game_file in game_files:
        record = json.loads(game_file.read_text())
        piece_queue = iter(record["pieces"])

        env = TetrisEnv(
            reward_shaping=reward_shaping, shaping_scale=shaping_scale, gamma=gamma
        )

        # Override piece generation so replay follows the exact saved piece sequence.
        def draw_saved_piece():
            next_piece_type = next(piece_queue)
            return TetrisEnv.make_piece(next_piece_type)

        env._get_random_piece = draw_saved_piece

        state = env.reset()
        env.current_piece = env._get_random_piece()
        env.next_piece = env._get_random_piece()
        placements = legal_placements(state, env.current_piece)

        for action_index in record["actions"]:
            if action_index not in placements:
                raise ValueError(
                    f"{game_file.name}: recorded action {action_index} is illegal "
                    "during replay (data may be from an incompatible env version)"
                )

            encoded_state = encode_state_tensor((state, env.current_piece, env.next_piece))
            rotation, column = divmod(action_index, len(state[0]))
            result = env.step(
                "drop", rotation, column, placement_result=placements[action_index]
            )
            state = result.board

            encoded_next_state = encode_state_tensor(
                (state, env.current_piece, env.next_piece)
            )

            if result.done:
                placements = {}
            else:
                placements = legal_placements(state, env.current_piece)

            yield (
                encoded_state,
                encoded_next_state,
                result.reward,
                action_index,
                result.done,
                legal_action_mask(placements),
            )

if __name__ == "__main__":
    play_heuristic_agent()