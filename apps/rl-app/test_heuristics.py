import heuristics


def test_simulate_drop_applies_rotation():
    piece = [
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    board = [[0] * 10 for _ in range(6)]

    rotated_board = heuristics.simulate_drop(board, piece, 1, 4)

    assert rotated_board is not None
    assert sum(cell != 0 for row in rotated_board for cell in row) == 4
    assert [sum(cell != 0 for cell in row) for row in rotated_board] == [0, 0, 1, 1, 1, 1]


def test_simulate_drop_rejects_piece_blocked_at_spawn():
    board = [[0] * 10 for _ in range(6)]
    board[0][0] = 9

    result = heuristics.simulate_drop(board, [[1]], 0, 0)

    assert result is None


def test_reward_shaping_matches_potential_difference():
    from env import SURVIVAL_REWARD, TetrisEnv, board_potential, legal_placements

    env = TetrisEnv(reward_shaping=True, shaping_scale=0.5, gamma=0.95)
    board = env.reset()
    env.current_piece = env.make_piece("O")
    env.next_piece = env.make_piece("I")
    placements = legal_placements(board, env.current_piece)
    action_index = next(iter(placements))
    rotation, column = divmod(action_index, 10)

    prev_phi = board_potential(board)
    step_result = env.step(
        "drop", rotation, column, placement_result=placements[action_index]
    )
    next_phi = board_potential(step_result.board)
    expected_shaping = 0.5 * (0.95 * next_phi - prev_phi)

    assert abs(step_result.info["shaping_bonus"] - expected_shaping) < 1e-6
    assert abs(step_result.reward - (SURVIVAL_REWARD + expected_shaping)) < 1e-6


def test_play_heuristic_agent_and_preload_replay_buffer(tmp_path):
    from train import train_tetris_agent

    run_dir = heuristics.play_heuristic_agent(
        num_games=2,
        max_steps_per_game=15,
        output_dir=tmp_path,
        run_name="sample_run",
        seed=42,
    )
    assert run_dir == tmp_path / "sample_run"
    game_files = sorted(run_dir.glob("game_*.json"))
    assert len(game_files) == 2

    transitions = list(heuristics.iter_heuristic_transitions(run_dir, reward_shaping=True))
    assert len(transitions) > 0

    checkpoint = tmp_path / "ckpt.pth"
    _, history = train_tetris_agent(
        episodes=1,
        batch_size=4,
        checkpoint_path=checkpoint,
        max_steps_per_episode=5,
        replay_capacity=200,
        learning_starts=4,
        train_frequency=1,
        checkpoint_every=0,
        log_every=1,
        reward_shaping=True,
        heuristic_data_dir=run_dir,
    )
    assert checkpoint.exists()
    assert len(history["episode_score"]) == 1