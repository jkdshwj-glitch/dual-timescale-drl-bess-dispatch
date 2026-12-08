"""SB3 1.7 DQN with Double-DQN's online-select/target-evaluate backup."""
import numpy as np
import torch as th
from torch.nn import functional as F
from stable_baselines3 import DQN


def double_q_target(online_next, target_next, rewards, dones, gamma):
    actions = online_next.argmax(dim=1, keepdim=True)
    values = target_next.gather(1, actions).squeeze(1)
    return rewards.flatten() + (1 - dones.flatten()) * gamma * values


class DoubleDQN(DQN):
    """Only the bootstrap target differs from stable_baselines3.dqn.DQN."""
    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with th.no_grad():
                target_q_values = double_q_target(
                    self.q_net(replay_data.next_observations),
                    self.q_net_target(replay_data.next_observations),
                    replay_data.rewards, replay_data.dones, self.gamma).reshape(-1, 1)
            current_q_values = th.gather(self.q_net(replay_data.observations),
                                         dim=1, index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/loss', np.mean(losses))
