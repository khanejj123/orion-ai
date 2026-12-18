"""Reinforcement learning with verifiable rewards: GRPO / Dr.GRPO / RLOO objectives,
simplified policy gradient, local trainer, reward-hacking monitors and Tinker helpers."""

from orion.reinforcement.grpo import LossOutput, group_advantages, policy_loss
from orion.reinforcement.hacking import HackingMonitor, repetition_ratio

__all__ = ["HackingMonitor", "LossOutput", "group_advantages", "policy_loss", "repetition_ratio"]
