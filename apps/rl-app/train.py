"""Optimized DQN training loop for the Tetris environment."""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from env import (
    TetrisEnv,
    legal_action_indices,
    legal_action_mask,
    legal_placements,
)
from models import (
    NUM_ACTIONS,
    STATE_FEATURES,
    AgentState,
    TetrisMLP,
    TetrisGridCNN,
    encode_state,
    encode_state_tensor,
)
from replay_buffer import ReplayBuffer
from heuristics import iter_heuristic_transitions
from schemas import BOARD_WIDTH


def decode_action(action_index: int) -> tuple[str, int, int]:
    rotation, column = divmod(action_index, BOARD_WIDTH)
    return "drop", rotation, column


def get_random_action(
    state: AgentState,
    legal_actions: list[int] | None = None,
) -> tuple[str, int, int]:
    
    if legal_actions is None:
        legal_actions = legal_action_indices(state[0], state[1])
    if not legal_actions:
        return "drop", 0, -1
    return decode_action(random.choice(legal_actions))


def get_best_action(
    state: AgentState,
    model: nn.Module,
    legal_actions: list[int] | None = None,
    encoded_state: torch.Tensor | None = None,
) -> tuple[str, int, int]:
    """Choose the highest-valued legal rotation/column action."""
    
    if legal_actions is None:
        legal_actions = legal_action_indices(state[0], state[1])
    if not legal_actions:
        return "drop", 0, -1

    device = next(model.parameters()).device
    if encoded_state is None:
        state_tensor = torch.tensor(
            [encode_state(state)], dtype=torch.float32, device=device
        )
    else:
        state_tensor = encoded_state.to(device=device, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        q_values = model(state_tensor).squeeze(0)
        masked_q_values = torch.full_like(q_values, float("-inf"))
        masked_q_values[legal_actions] = q_values[legal_actions]
        action_index = int(masked_q_values.argmax().item())

    return decode_action(action_index)


def compute_loss(
    batch: tuple[torch.Tensor, ...],
    model: nn.Module,
    target_model: nn.Module,
    gamma: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute vectorized Bellman loss using cached next-action masks."""
    del device  # The replay buffer has already placed the tensors on the device.
    
    (
        state_tensors,
        next_state_tensors,
        reward_tensors,
        action_tensors,
        done_tensors,
        next_legal_masks,
    ) = batch

    selected_q_values = (
        model(state_tensors)
        .gather(1, action_tensors.unsqueeze(1))
        .squeeze(1)
    )

    with torch.no_grad():
        online_next_q_values = model(next_state_tensors)
        masked_online_next_q = online_next_q_values.masked_fill(
            ~next_legal_masks, float("-inf")
        )
        has_legal_action = next_legal_masks.any(dim=1)
        best_next_actions = masked_online_next_q.argmax(dim=1)

        target_next_q_values = target_model(next_state_tensors)
        selected_next_q_values = target_next_q_values.gather(
            1, best_next_actions.unsqueeze(1)
        ).squeeze(1)
        selected_next_q_values = torch.where(
            done_tensors | ~has_legal_action,
            torch.zeros_like(selected_next_q_values),
            selected_next_q_values,
        )
        target_q_values = reward_tensors + gamma * selected_next_q_values

    return nn.SmoothL1Loss()(selected_q_values, target_q_values)


def _save_weights(model: nn.Module, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)


def train_tetris_agent(
    episodes: int = 30_000,
    batch_size: int = 256,
    checkpoint_path: Path | None = None,
    initial_checkpoint_path: Path | None = None,
    max_steps_per_episode: int = 5_000,
    epsilon_min: float = 0.01,
    epsilon_decay: float = 0.99995,
    replay_capacity: int = 50_000,
    learning_starts: int = 5_000,
    train_frequency: int = 4,
    checkpoint_every: int = 250,
    log_every: int = 25,
    reward_shaping: bool = False, # Adds reward based on heuristic function 
    shaping_scale: float = 1.0, # Controls how strong the rward is from heuristic
    heuristic_data_dir: Path | str | None = None, # Loads preplayed games using heuristic data
) -> tuple[nn.Module, dict[str, list[float]]]:
    """Train the DQN and save periodic model checkpoints.

    reward_shaping: add potential-based shaping from the heuristic board score.
    heuristic_data_dir: folder of saved heuristic games (see
        ``heuristics.play_heuristic_agent``) to preload into the replay buffer.
        If None, the replay buffer starts empty.
    """
    if not 0.0 <= epsilon_min <= 1.0:
        raise ValueError("epsilon_min must be between 0 and 1")
    if not 0.0 < epsilon_decay <= 1.0:
        raise ValueError("epsilon_decay must be greater than 0 and at most 1")
    if train_frequency < 1 or learning_starts < 0:
        raise ValueError("train_frequency must be positive and learning_starts non-negative")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = checkpoint_path or (
        Path(__file__).resolve().parent / "models" / "tetris_checkpoint.pth"
    )

    print(f"Using device: {device}")
    print(
        "Parameters:\n"
        f"  Episodes: {episodes}\n"
        f"  Batch Size: {batch_size}\n"
        f"  Replay Capacity: {replay_capacity}\n"
        f"  Learning Starts: {learning_starts}\n"
        f"  Train Frequency: {train_frequency}\n"
        f"  Checkpoint Every: {checkpoint_every} episodes\n"
        f"  Max Steps per Episode: {max_steps_per_episode}\n"
        f"  Epsilon Min: {epsilon_min}\n"
        f"  Epsilon Decay: {epsilon_decay}\n"
        f"  Reward Shaping: {reward_shaping} (scale={shaping_scale})\n"
        f"  Heuristic Data: {heuristic_data_dir}"
    )

    # model = TetrisMLP().to(device)
    model = TetrisGridCNN().to(device)

    if initial_checkpoint_path is not None:
        model.load_state_dict(
            torch.load(initial_checkpoint_path, map_location=device, weights_only=True)
        )

    # target_model = TetrisMLP().to(device)
    target_model = TetrisGridCNN().to(device)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    memory = ReplayBuffer(
        capacity=replay_capacity,
        state_features=STATE_FEATURES,
        num_actions=NUM_ACTIONS,
    )

    gamma = 0.99
    target_update_steps = 1_000

    if heuristic_data_dir is not None:
        loaded = 0
        for transition in iter_heuristic_transitions(
            Path(heuristic_data_dir),
            reward_shaping=reward_shaping,
            shaping_scale=shaping_scale,
            gamma=gamma,
        ):
            memory.push(transition)
            loaded += 1
        print(f"Preloaded {loaded} heuristic transitions into the replay buffer.")
        if loaded > replay_capacity:
            print(
                f"  Warning: only the last {replay_capacity} were kept "
                "(replay_capacity is smaller than the dataset)."
            )
    epsilon = 1.0
    environment_steps = 0
    optimization_steps = 0
    recent_piece_counts: deque[int] = deque(maxlen=100)
    history: dict[str, list[float]] = {
        "episode_score": [],
        "episode_return": [],
        "pieces": [],
        "lines": [],
        "loss": [],
    }

    print("Starting training loop...")
    try:
        for episode in range(episodes):
            env = TetrisEnv(
                reward_shaping=reward_shaping, shaping_scale=shaping_scale, gamma=gamma
            )
            state = env.reset()
            env.current_piece = env._get_random_piece()
            env.next_piece = env._get_random_piece()
            placements = legal_placements(state, env.current_piece)

            episode_losses: list[float] = []
            episode_return = 0.0
            episode_lines = 0
            episode_steps = 0

            while placements and episode_steps < max_steps_per_episode:
                state_tuple: AgentState = (state, env.current_piece, env.next_piece)
                encoded_state = encode_state_tensor(state_tuple)
                legal_actions = list(placements)

                if random.random() < epsilon:
                    action, rotation, column = get_random_action(
                        state_tuple, legal_actions
                    )
                else:
                    action, rotation, column = get_best_action(
                        state_tuple,
                        model,
                        legal_actions,
                        encoded_state,
                    )

                action_index = rotation * BOARD_WIDTH + column
                result = env.step(
                    action,
                    rotation,
                    column,
                    current_step=episode_steps,
                    placement_result=placements[action_index],
                )
                state = result.board
                next_state_tuple: AgentState = (
                    state,
                    env.current_piece,
                    env.next_piece,
                )
                encoded_next_state = encode_state_tensor(next_state_tuple)

                next_placements = (
                    {} if result.done else legal_placements(state, env.current_piece)
                )
                next_mask = legal_action_mask(next_placements)
                memory.push(
                    (
                        encoded_state,
                        encoded_next_state,
                        result.reward,
                        action_index,
                        result.done,
                        next_mask,
                    )
                )

                placements = next_placements
                episode_return += result.reward
                episode_lines += result.info["lines_cleared"]
                episode_steps += 1
                environment_steps += 1

                if (
                    len(memory) >= max(batch_size, learning_starts)
                    and environment_steps % train_frequency == 0
                ):
                    batch = memory.sample(batch_size, device)
                    loss = compute_loss(batch, model, target_model, gamma)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                    optimizer.step()

                    optimization_steps += 1
                    episode_losses.append(loss.item())
                    if optimization_steps % target_update_steps == 0:
                        target_model.load_state_dict(model.state_dict())

            episode_score = max(0, episode_steps - 1)
            average_loss = (
                sum(episode_losses) / len(episode_losses)
                if episode_losses
                else float("nan")
            )
            recent_piece_counts.append(episode_steps)
            history["episode_score"].append(float(episode_score))
            history["episode_return"].append(episode_return)
            history["pieces"].append(float(episode_steps))
            history["lines"].append(float(episode_lines))
            history["loss"].append(average_loss)

            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            if episode == 0 or (episode + 1) % log_every == 0:
                rolling_pieces = sum(recent_piece_counts) / len(recent_piece_counts)
                loss_display = (
                    f"{average_loss:.4f}" if episode_losses else "warming up"
                )
                print(
                    f"Episode {episode + 1}/{episodes} | epsilon={epsilon:.4f} "
                    f"| avg_loss={loss_display} | return={episode_return:.1f} "
                    f"| score={episode_score} | lines={episode_lines} "
                    f"| pieces={episode_steps} | rolling_pieces={rolling_pieces:.1f}"
                )

            if checkpoint_every and (episode + 1) % checkpoint_every == 0:
                _save_weights(model, checkpoint_path)
                print(f"Checkpoint saved at episode {episode + 1}: {checkpoint_path}")
    except KeyboardInterrupt:
        print("Training interrupted; saving the latest model weights...")
    finally:
        _save_weights(model, checkpoint_path)

    print(f"Training completed. Saved checkpoint to {checkpoint_path}.")
    return model, history


if __name__ == "__main__":
    # train_tetris_agent()

    train_tetris_agent(
        checkpoint_path=Path("models/dueling_cnn_ddqn.pth"),
        epsilon_decay=0.9995,
        reward_shaping=True,
        shaping_scale=0.5,
        replay_capacity=500_000,
        heuristic_data_dir="C:\\Users\\haroo\\Documents\\CS Work\\TetrisRL\\apps\\rl-app\\heuristic_game_data\\run_20261202_154330",
    )
