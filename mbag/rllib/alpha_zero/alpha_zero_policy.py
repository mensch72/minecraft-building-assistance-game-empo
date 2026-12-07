import contextlib
import copy
import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Type, Union, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from gymnasium import spaces
from ray.rllib.algorithms.alpha_zero.alpha_zero_policy import AlphaZeroPolicy
from ray.rllib.evaluation import SampleBatch
from ray.rllib.evaluation.episode import Episode
from ray.rllib.evaluation.postprocessing import Postprocessing, discount_cumsum
from ray.rllib.models import ActionDistribution, ModelV2
from ray.rllib.models.modelv2 import restore_original_dimensions
from ray.rllib.models.torch.torch_action_dist import TorchCategorical
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.policy.torch_mixins import EntropyCoeffSchedule, LearningRateSchedule
from ray.rllib.policy.torch_policy import TorchPolicy
from ray.rllib.policy.view_requirement import ViewRequirement
from ray.rllib.utils import force_list
from ray.rllib.utils.metrics.learner_info import LEARNER_STATS_KEY
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.schedules import ConstantSchedule, PiecewiseSchedule, Schedule
from ray.rllib.utils.torch_utils import (
    apply_grad_clipping,
    explained_variance,
    sequence_mask,
)
from ray.rllib.utils.typing import AgentID, PolicyID, TensorStructType, TensorType
from ray.tune.registry import ENV_CREATOR, _global_registry
from torch import nn

from mbag.agents.action_distributions import MbagActionDistribution
from mbag.environment.blocks import MinecraftBlocks
from mbag.environment.config import MbagConfigDict
from mbag.environment.goals import ALL_GOAL_GENERATORS
from mbag.environment.goals.embedding import embed_goal, get_goal_size
from mbag.environment.goals.fixed_pool import FixedPoolGoalGenerator
from mbag.environment.goals.possible_goals import (
    MinecraftStructureGoal,
    RandomStructurePossibleGoalSampler,
)
from mbag.environment.mbag_env import MbagEnv
from mbag.environment.state import MbagStateDict
from mbag.environment.types import (
    CURRENT_BLOCK_STATES,
    CURRENT_BLOCKS,
    GOAL_BLOCK_STATES,
    GOAL_BLOCKS,
    MbagInfoDict,
    WorldSize,
)

from ..kl_regularization import ANCHOR_POLICY_ACTION_DIST_INPUTS
from ..rllib_env import unwrap_mbag_env
from ..torch_models import (
    ACTION_MASK,
    MbagTorchModel,
    OptimizerMixin,
    OtherAgentActionPredictorMixin,
)
from .mcts import MbagMCTS, MbagMCTSNode, MbagRootParentNode
from .planning import MbagEnvModel
from .power.formulas import human_goal_ability_monte_carlo_targets
from .power.planning import get_power_reward
from .power.human_policy_prior import HeuristicMbagHumanPolicyPrior
from .power.progress import ProgressReference, StepsToGoalReference
from .power.simulated_targets import SimulatedGoalAbility

ENV_STATES = "env_states"
PRIOR_POLICIES = "prior_policies"
MCTS_POLICIES = "mcts_policies"
OTHER_AGENT_ACTION_DIST_INPUTS = "other_agent_action_dist_inputs"
OWN_REWARDS = "own_rewards"
EXPECTED_REWARDS = "expected_rewards"
EXPECTED_OWN_REWARDS = "expected_own_rewards"
VALUE_ESTIMATES = "value_estimates"
GOAL_LOGITS = "goal_logits"
PREV_GOAL_KL_COEFF = "prev_goal_kl_coeff"
POSSIBLE_GOAL_BLOCKS = "possible_goal_blocks"
HUMAN_GOAL_ABILITY_TARGETS = "human_goal_ability_targets"
AGGREGATE_GOAL_ABILITY_TARGETS = "aggregate_goal_ability_targets"
# 1 where AGGREGATE_GOAL_ABILITY_TARGETS should be used in the X_h loss.
AGGREGATE_GOAL_ABILITY_MASK = "aggregate_goal_ability_mask"
# Simulated V_h^e(s, g) for every goal in the pool (see power_x_from_v).
SIMULATED_GOAL_ABILITIES = "simulated_goal_abilities"
# Extra power-network examples from states inside the simulated human rollouts (see
# power_rollout_state_targets): observation, V_h^e for every pool goal, and a mask.
ROLLOUT_STATE_OBS = "rollout_state_obs"
ROLLOUT_STATE_ABILITIES = "rollout_state_abilities"
ROLLOUT_STATE_MASK = "rollout_state_mask"
# power_robot_policy="q_learning": U_r(s') for the state after each step, and whether
# the episode ended there (no bootstrapping past it).
POWER_NEXT_REWARDS = "power_next_rewards"
POWER_NEXT_DONES = "power_next_dones"
# power_q_human_model="prior": the Q_r target, computed in postprocessing.
POWER_Q_TARGETS = "power_q_targets"
# power_q_extra_actions: other robot actions trained per state, their Q_r targets, and
# which entries are used.
POWER_Q_EXTRA_ACTIONS = "power_q_extra_actions"
POWER_Q_EXTRA_TARGETS = "power_q_extra_targets"
POWER_Q_EXTRA_MASK = "power_q_extra_mask"
# With power_q_recompute_targets, per (step, slot) with slot 0 the action taken and
# slot 1 + k the k-th extra action: the target's simulated reward part, the state it
# bootstraps from (flattened), the robot action that led there, and the bootstrap's
# discount (0 where there is no bootstrap). target = reward + discount * E_pi_r Q_r.
POWER_Q_REWARDS = "power_q_rewards"
POWER_Q_BOOT_OBS = "power_q_boot_obs"
POWER_Q_BOOT_PREV_ACTIONS = "power_q_boot_prev_actions"
POWER_Q_BOOT_DISCOUNTS = "power_q_boot_discounts"
# With power_q_recompute_rewards, per (step, slot) and path step k: the k-th state
# along the target's simulated path (flattened), the robot action into it, and the
# discount its U_r gets in the target (0 past the path's end).
POWER_Q_PATH_OBS = "power_q_path_obs"
POWER_Q_PATH_PREV_ACTIONS = "power_q_path_prev_actions"
POWER_Q_PATH_DISCOUNTS = "power_q_path_discounts"
FORCE_NOOP = "force_noop"
C_PUCT = "c_puct"
PREV_C_PUCT = "prev_c_puct"
FOR_TRAINING_MODEL = "for_training_model"


logger = logging.getLogger(__name__)


def soft_power_policy_torch(
    q_values: torch.Tensor, mask: torch.Tensor, beta_r: float
) -> torch.Tensor:
    """
    Batched torch version of power.formulas.soft_power_policy over the valid
    actions: pi_r(a) propto (-Q_r(a))^-beta_r, 0 for invalid actions.
    """
    log_powers = -beta_r * torch.log(-q_values)
    log_powers = log_powers.masked_fill(~mask, float("-inf"))
    return torch.softmax(log_powers, dim=-1)


class MbagAlphaZeroPolicy(
    EntropyCoeffSchedule, LearningRateSchedule, OptimizerMixin, AlphaZeroPolicy
):
    mcts: MbagMCTS
    envs: List[MbagEnvModel]
    config: Dict[str, Any]

    def __init__(
        self,
        observation_space,
        action_space,
        config,
        **kwargs,
    ):
        TorchPolicy.__init__(
            self,
            observation_space,
            action_space,
            config,
            **kwargs,
        )

        self.set_training(False)
        # We default to setting policies as not training and only update this when
        # train() is actually called. This ensures that if policies are loaded for
        # evaluation then the shaped reward annealing is not used.

        model = self.model
        assert isinstance(model, MbagTorchModel)
        line_of_sight_masking = model.line_of_sight_masking

        self.use_power_reward: bool = config.get("use_power_reward", False)
        mcts_config = dict(config["mcts_config"])
        mcts_config.setdefault("power_xi", config.get("power_xi", 1.0))
        mcts_config.setdefault("power_eta", config.get("power_eta", 1.0))
        mcts_config.setdefault("power_x_epsilon", config.get("power_x_epsilon", 0.0))
        self.mcts = MbagMCTS(
            self.model,
            mcts_config,
            config["gamma"],
            use_critic=config["use_critic"],
            use_goal_predictor=config["use_goal_predictor"],
            use_power_reward=self.use_power_reward,
            use_other_agent_action_predictor=config.get(
                "use_other_agent_action_predictor", True
            ),
            _strict_mode=config.get("_strict_mode", False),
        )

        def env_creator():
            env_creator = _global_registry.get(ENV_CREATOR, config["env"])
            # We should never use Malmo in the env model.
            env_config: MbagConfigDict = copy.deepcopy(config["env_config"])
            env_config["malmo"]["use_malmo"] = False
            # Don't waste time generating goals in the env model.
            env_config["goal_generator"] = "basic"
            env_config["goal_generator_config"] = {}
            # Don't plan based on truncating early.
            env_config["truncate_on_no_progress_timesteps"] = None
            # If we're using a goal predictor, then we shouldn't end the episode when
            # the goal is completed because that leaks information about the goal.
            if self.mcts.use_goal_predictor:
                env_config["terminate_on_goal_completion"] = False
            # In case we're being fed observations from Malmo or from human data where
            # players might be overlapping.
            env_config["_check_for_overlapping_players"] = False
            env = env_creator(env_config)
            env_model = MbagEnvModel(
                env,
                env_config,
                line_of_sight_masking=line_of_sight_masking,
                expected_own_reward_scale=config.get("expected_own_reward_scale", 1.0),
                expected_reward_shift=config.get("expected_reward_shift", 0.0),
            )
            unwrap_mbag_env(env_model).update_global_timestep(
                self.global_timestep_for_envs
            )
            return env_model

        self.env_creator = env_creator
        self.envs = []
        self.obs_space = observation_space

        original_obs_space = self.obs_space
        if hasattr(original_obs_space, "original_space"):
            original_obs_space = original_obs_space.original_space
        assert isinstance(original_obs_space, spaces.Tuple)
        world_obs_space = original_obs_space.spaces[0]
        assert world_obs_space.shape is not None
        world_size = cast(WorldSize, world_obs_space.shape[1:])

        self.view_requirements[ACTION_MASK] = ViewRequirement(
            space=spaces.MultiBinary(action_space.n)
        )
        self.view_requirements[MCTS_POLICIES] = ViewRequirement(
            space=spaces.Box(low=0, high=1, shape=(action_space.n,))
        )
        self.view_requirements[PRIOR_POLICIES] = ViewRequirement(
            space=spaces.Box(low=0, high=1, shape=(action_space.n,))
        )
        self.view_requirements[SampleBatch.ACTION_DIST_INPUTS] = ViewRequirement(
            space=spaces.Box(low=-np.inf, high=np.inf, shape=(action_space.n,))
        )
        self.view_requirements[EXPECTED_REWARDS] = ViewRequirement(
            space=spaces.Box(low=-np.inf, high=np.inf, shape=())
        )
        self.view_requirements[EXPECTED_OWN_REWARDS] = ViewRequirement(
            space=spaces.Box(low=-np.inf, high=np.inf, shape=())
        )
        self.view_requirements[VALUE_ESTIMATES] = ViewRequirement(
            space=spaces.Box(low=-np.inf, high=np.inf, shape=())
        )
        if self.mcts.use_goal_predictor:
            self.view_requirements[GOAL_LOGITS] = ViewRequirement(
                space=spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(MinecraftBlocks.NUM_BLOCKS,) + world_size,
                )
            )

        # Defaults so loss() can reference these unconditionally; overridden
        # below (to nonzero defaults) only when the power objective is active.
        self.human_goal_ability_loss_coeff: float = 0.0
        self.aggregate_goal_ability_loss_coeff: float = 0.0
        self.power_q_learning = False

        if self.use_power_reward:
            env_config = config["env_config"]
            goal_generator_cls = env_config["goal_generator"]
            if isinstance(goal_generator_cls, str):
                goal_generator_cls = ALL_GOAL_GENERATORS[goal_generator_cls]
            goal_generator = goal_generator_cls(
                env_config.get("goal_generator_config", {})
            )
            # One possible goal g_h is sampled per trajectory fragment (not per
            # timestep), independently of the true goal, so that V_h^e(s_t, g_h)
            # forms a valid TD sequence across the fragment (see
            # postprocess_trajectory).
            self.power_goal_lenient: bool = (
                config.get("power_goal_predicate", "exact") == "lenient"
            )
            self.power_possible_goal_sampler = RandomStructurePossibleGoalSampler(
                goal_generator,
                world_size,
                inf_blocks=MbagEnv.get_config(env_config)["abilities"]["inf_blocks"],
                lenient=self.power_goal_lenient,
            )
            if config.get("power_value_transform", False):
                exponent = float(config.get("power_eta", 1.0)) * float(
                    config.get("power_xi", 1.0)
                )
                models = getattr(self, "model_gpu_towers", None) or [self.model]
                for model in models:
                    model.set_value_transform(exponent)
            if config.get("power_separate_network", False):
                # The paper uses separate networks for the robot's values and the
                # human's quantities (App. F.1). A full copy of the model (its own
                # embedding, backbone and heads) is used only for V_h^e and X_h, so
                # the robot's value loss can't reshape the features they rely on.
                if config.get("power_progress_baseline", False):
                    raise ValueError(
                        "power_separate_network is not supported together with "
                        "power_progress_baseline"
                    )
                if self.model.get_initial_state():
                    raise ValueError(
                        "power_separate_network requires a non-recurrent model"
                    )
                power_model = copy.deepcopy(self.model)
                self.model.power_model = power_model
                # Rebuild the optimizer so the power network has its own parameter
                # group (and therefore its own gradient clipping).
                self._optimizers = force_list(self.optimizer())
            self.power_buffer_size: int = int(config.get("power_buffer_size", 0))
            if self.power_buffer_size > 0:
                if not (
                    config.get("power_separate_network", False)
                    and config.get("power_x_from_v", False)
                ):
                    raise ValueError(
                        "power_buffer_size requires power_separate_network and "
                        "power_x_from_v"
                    )
                # Simulated (observation, V_h^e for every pool goal) examples, kept
                # across iterations; the power network is trained on minibatches
                # from it with its own optimizer (see _train_power_network).
                self.power_buffer_obs: Optional[np.ndarray] = None
                self.power_buffer_targets: Optional[np.ndarray] = None
                self.power_buffer_count = 0
                self.power_buffer_next = 0
                self.power_buffer_updates = int(config.get("power_buffer_updates", 5))
                self.power_buffer_batch_size = int(
                    config.get("power_buffer_batch_size", 64)
                )
                self.power_buffer_balance = bool(
                    config.get("power_buffer_balance", False)
                )
                self.power_optimizer = torch.optim.Adam(
                    self.model.power_model.parameters(),
                    lr=config["lr"] * float(config.get("power_lr_scale", 1.0)),
                )
            self.power_value_from_ur: bool = config.get("power_value_from_ur", False)
            self.power_rollout_goal: bool = config.get("power_rollout_goal", False)
            self.power_num_goals: float = float(config.get("power_num_goals", 1))
            if config.get("power_progress_baseline", False):
                self._set_up_power_progress_baseline(
                    goal_generator, world_size, env_config, config
                )
            self.power_gamma_h: float = config.get("power_gamma_h", config["gamma"])
            self.power_zeta: float = config.get("power_zeta", 2.0)
            self.human_goal_ability_loss_coeff = config.get(
                "human_goal_ability_loss_coeff", 1.0
            )
            self.aggregate_goal_ability_loss_coeff = config.get(
                "aggregate_goal_ability_loss_coeff", 1.0
            )
            prior_respects_abilities = config.get(
                "power_prior_respects_abilities", False
            )
            self.power_human_policy_prior = HeuristicMbagHumanPolicyPrior(
                config["env_config"],
                beta_h=config.get("power_beta_h", 10.0),
                human_cannot_break_bedrock=prior_respects_abilities
                and bool(MbagEnv.get_config(env_config)["players"][0]["is_human"]),
                lenient=prior_respects_abilities and self.power_goal_lenient,
            )
            self.power_simulated_x_targets: int = int(
                config.get("power_simulated_x_targets", 0)
            )
            self.power_goal_simulator: Optional[SimulatedGoalAbility] = None
            self.power_x_from_v: bool = bool(config.get("power_x_from_v", False))
            self.power_simulation_time_aware: bool = bool(
                config.get("power_simulation_time_aware", False)
            )
            self.power_simulation_with_robot: bool = bool(
                config.get("power_simulation_with_robot", False)
            )
            if self.power_simulation_with_robot and (
                config.get("power_robot_policy") != "q_learning"
                or int(config.get("power_simulated_x_targets", 0)) <= 0
            ):
                raise ValueError(
                    "power_simulation_with_robot needs power_robot_policy=q_learning "
                    "and power_simulated_x_targets > 0"
                )
            self.power_rollout_state_targets: bool = bool(
                config.get("power_rollout_state_targets", False)
            )
            self.power_simulated_label_samples: int = max(
                1, int(config.get("power_simulated_label_samples", 1))
            )
            self.power_episode_horizon: int = int(
                MbagEnv.get_config(env_config)["horizon"]
            )
            if self.power_x_from_v and self.power_simulated_x_targets <= 0:
                raise ValueError(
                    "power_x_from_v requires power_simulated_x_targets > 0"
                )
            if self.power_simulated_x_targets > 0:
                pool_goals = self._pool_goals(goal_generator, world_size, env_config)
                if self.power_x_from_v:
                    # X_h(s) = sum_g V_h^e(s, g) ** zeta over the pool (paper eq. 7),
                    # computed from the goal-conditioned V_h^e head everywhere
                    # (search, loss and logging) instead of the aggregate head.
                    goal_set = torch.from_numpy(
                        np.stack([goal.blocks for goal in pool_goals]).astype(np.int64)
                    )
                    models = getattr(self, "model_gpu_towers", None) or [self.model]
                    for model in models:
                        power_net = getattr(model, "power_model", None) or model
                        power_net.set_goal_set(goal_set, self.power_zeta)
                    self.view_requirements[SIMULATED_GOAL_ABILITIES] = ViewRequirement(
                        space=spaces.Box(low=0, high=1, shape=(len(pool_goals),)),
                        used_for_compute_actions=False,
                    )
                    if self.power_rollout_state_targets:
                        self.view_requirements[ROLLOUT_STATE_OBS] = ViewRequirement(
                            space=self.observation_space,
                            used_for_compute_actions=False,
                        )
                        self.view_requirements[ROLLOUT_STATE_ABILITIES] = (
                            ViewRequirement(
                                space=spaces.Box(
                                    low=0, high=1, shape=(len(pool_goals),)
                                ),
                                used_for_compute_actions=False,
                            )
                        )
                        self.view_requirements[ROLLOUT_STATE_MASK] = ViewRequirement(
                            used_for_compute_actions=False
                        )
                self.power_goal_simulator = SimulatedGoalAbility(
                    env_config,
                    [
                        MinecraftStructureGoal(goal, lenient=self.power_goal_lenient)
                        for goal in pool_goals
                    ],
                    self.power_human_policy_prior,
                    gamma_h=self.power_gamma_h,
                    zeta=self.power_zeta,
                    horizon=int(config.get("power_simulation_horizon", 80)),
                    seed=int(config.get("seed") or 0),
                )
            # MbagMCTS was constructed above (before world_size/env_config were
            # available here); attach the human policy prior and possible-goal
            # sampler it needs to simulate the human during tree search.
            self.mcts.power_human_policy_prior = self.power_human_policy_prior
            self.mcts.power_possible_goal_sampler = self.power_possible_goal_sampler

            self._set_up_q_learning(config)

            # These three columns are only ever written in
            # _add_power_training_columns (called from postprocess_trajectory,
            # after a full trajectory fragment is collected) -- never per-step
            # during compute_actions_from_input_dict, unlike e.g. GOAL_LOGITS.
            # used_for_compute_actions=False stops RLlib's action-time
            # connector from expecting a per-step buffered value for them.
            self.view_requirements[POSSIBLE_GOAL_BLOCKS] = ViewRequirement(
                space=spaces.Box(low=0, high=255, shape=world_size, dtype=np.uint8),
                used_for_compute_actions=False,
            )
            self.view_requirements[HUMAN_GOAL_ABILITY_TARGETS] = ViewRequirement(
                space=spaces.Box(low=0, high=1, shape=()),
                used_for_compute_actions=False,
            )
            self.view_requirements[AGGREGATE_GOAL_ABILITY_TARGETS] = ViewRequirement(
                space=spaces.Box(low=0, high=np.inf, shape=()),
                used_for_compute_actions=False,
            )
            self.view_requirements[AGGREGATE_GOAL_ABILITY_MASK] = ViewRequirement(
                space=spaces.Box(low=0, high=1, shape=()),
                used_for_compute_actions=False,
            )

        self.view_requirements[C_PUCT] = ViewRequirement(
            space=np.nan,  # type: ignore
        )
        self.view_requirements[PREV_C_PUCT] = ViewRequirement(
            C_PUCT,
            space=spaces.Box(low=-np.inf, high=np.inf, shape=()),
            shift=-1,
            used_for_compute_actions=True,
            used_for_training=False,
            batch_repeat_value=self.config.get("model", {}).get("max_seq_len", 1),
        )

        EntropyCoeffSchedule.__init__(
            self, config["entropy_coeff"], config["entropy_coeff_schedule"]
        )
        LearningRateSchedule.__init__(
            self,
            config["lr"],
            config["lr_schedule"],
        )

        self._prev_goal_kl_coeff_schedule: Schedule
        prev_goal_kl_coeff_schedule = config.get("prev_goal_kl_coeff_schedule")
        if isinstance(prev_goal_kl_coeff_schedule, list):
            self._prev_goal_kl_coeff_schedule = PiecewiseSchedule(
                prev_goal_kl_coeff_schedule,
                outside_value=prev_goal_kl_coeff_schedule[-1][-1],
                framework=None,
            )
        else:
            self._prev_goal_kl_coeff_schedule = ConstantSchedule(
                config["prev_goal_kl_coeff"]
            )
        self.prev_goal_kl_coeff = self._prev_goal_kl_coeff_schedule.value(0)

    def set_training(self, training: bool):
        self._training = training

        if not self._training:
            # Set global timestep to a huge value so that we get whatever the reward
            # shaping schedule is at the end of training.
            self.global_timestep_for_envs = 2**63 - 1
        else:
            self.global_timestep_for_envs = getattr(self, "global_timestep", 0)

    def compute_actions(
        self,
        obs_batch: Union[List[TensorStructType], TensorStructType],
        state_batches: Optional[List[TensorType]] = None,
        prev_action_batch: Optional[
            Union[List[TensorStructType], TensorStructType]
        ] = None,
        prev_reward_batch: Optional[
            Union[List[TensorStructType], TensorStructType]
        ] = None,
        info_batch: Optional[Dict[str, list]] = None,
        episodes: Optional[List[Episode]] = None,
        explore: Optional[bool] = None,
        timestep: Optional[int] = None,
        *,
        force_noop=False,
        prev_c_puct: Optional[np.ndarray] = None,
        env_states: Optional[List[MbagStateDict]] = None,
        **kwargs,
    ):
        input_dict: Dict[str, Any] = {"obs": obs_batch}
        if prev_action_batch is not None:
            input_dict[SampleBatch.PREV_ACTIONS] = prev_action_batch
        if prev_reward_batch is not None:
            input_dict[SampleBatch.PREV_REWARDS] = prev_reward_batch
        for state_index, state_batch in enumerate(state_batches or []):
            input_dict[f"state_in_{state_index}"] = state_batch
        if prev_c_puct is not None:
            input_dict[PREV_C_PUCT] = prev_c_puct
        if env_states is not None:
            input_dict[ENV_STATES] = env_states

        return self.compute_actions_from_input_dict(
            input_dict=input_dict,
            episodes=episodes,
            state_batches=state_batches,
            force_noop=force_noop,
        )

    def _run_model_on_input_dict(self, input_dict):
        input_dict = self._lazy_tensor_dict(input_dict)
        state_batches = [
            input_dict[k] for k in input_dict.keys() if k[:8] == "state_in"
        ]
        seq_lens = (
            torch.tensor(
                [1] * len(state_batches[0]),
                dtype=torch.long,
                device=state_batches[0].device,
            )
            if state_batches
            else None
        )
        assert self.model is not None
        state_out: List[torch.Tensor]
        model_out, state_out = self.model(
            input_dict,
            state_batches,
            cast(torch.Tensor, seq_lens),
        )
        return model_out, state_out

    def _ensure_enough_envs(self, num_envs: int):
        while len(self.envs) < num_envs:
            env = self.env_creator()
            env.reset()
            self.envs.append(env)

    def _compute_actions_with_mcts(
        self,
        input_dict,
        obs,
    ) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, np.ndarray]]:
        num_envs = obs[0].shape[0]
        model_state_len = sum(k.startswith("state_in") for k in input_dict.keys())

        if self.config.get("player_index") is not None:
            for env in self.envs:
                env.set_player_index(self.config["player_index"])
        else:
            for env_index, player_index in enumerate(
                input_dict[SampleBatch.AGENT_INDEX]
            ):
                self.envs[env_index].set_player_index(player_index)

        nodes: List[MbagMCTSNode] = []
        for env_index in range(num_envs):
            env_obs = tuple(obs_piece[env_index] for obs_piece in obs)
            if ENV_STATES in input_dict:
                env_state = input_dict[ENV_STATES][env_index]
                env_obs = self.envs[env_index].set_state(env_state)
            else:
                env_state, env_obs = self.envs[env_index].set_state_from_obs(env_obs)
            prev_action: Optional[int] = None
            if SampleBatch.PREV_ACTIONS in input_dict:
                prev_action = input_dict[SampleBatch.PREV_ACTIONS][env_index]
            model_state = [
                input_dict[f"state_in_{state_index}"][env_index]
                for state_index in range(model_state_len)
            ]
            nodes.append(
                MbagMCTSNode(
                    state=env_state,
                    obs=tuple(obs_piece[env_index] for obs_piece in obs),
                    obs_for_computing_valid_actions=env_obs,
                    reward=0,
                    done=False,
                    info=None,
                    action=None,
                    parent=MbagRootParentNode(env=self.envs[env_index]),
                    model_state_in=model_state,
                    mcts=self.mcts,
                    c_puct=(
                        input_dict[PREV_C_PUCT][env_index]
                        if PREV_C_PUCT in input_dict
                        else np.nan
                    ),
                    prev_action=prev_action,
                )
            )

        expected_rewards_list: List[float] = []
        expected_own_rewards_list: List[float] = []
        nodes_state_out: List[List[np.ndarray]] = []
        action_masks: List[np.ndarray] = []
        value_estimates_list: List[float] = []
        c_puct_list: List[float] = []
        goal_logits_list: List[Optional[np.ndarray]] = []
        prior_policies_list: List[np.ndarray] = []

        mcts_batch_size = self.config.get("mcts_batch_size")
        if mcts_batch_size is None:
            mcts_policies, actions = self.mcts.compute_actions(nodes)

            for node, action in zip(nodes, actions):
                if self.mcts.num_sims > 1:
                    expected_reward, expected_own_reward = node.get_expected_rewards(
                        action
                    )
                else:
                    expected_reward, expected_own_reward = 0, 0
                expected_rewards_list.append(expected_reward)
                expected_own_rewards_list.append(expected_own_reward)

                nodes_state_out.append(
                    [convert_to_numpy(state) for state in node.model_state_out]
                )
                action_masks.append(node.valid_actions)
                value_estimates_list.append(node.value_estimate)
                c_puct_list.append(node.c_puct)
                goal_logits_list.append(node.goal_logits)
                prior_policies_list.append(node.child_priors)
        else:
            mcts_policies_batches: List[np.ndarray] = []
            actions_batches: List[np.ndarray] = []
            while len(nodes) > 0:
                batch_nodes, nodes = nodes[:mcts_batch_size], nodes[mcts_batch_size:]
                mcts_policies_batch, actions_batch = self.mcts.compute_actions(
                    batch_nodes
                )

                mcts_policies_batches.append(mcts_policies_batch)
                actions_batches.append(actions_batch)

                for node, action in zip(batch_nodes, actions_batch):
                    if self.mcts.num_sims > 1:
                        expected_reward, expected_own_reward = (
                            node.get_expected_rewards(action)
                        )
                    else:
                        expected_reward, expected_own_reward = 0, 0
                    expected_rewards_list.append(expected_reward)
                    expected_own_rewards_list.append(expected_own_reward)

                    nodes_state_out.append(
                        [convert_to_numpy(state) for state in node.model_state_out]
                    )
                    action_masks.append(node.valid_actions)
                    value_estimates_list.append(node.value_estimate)
                    c_puct_list.append(node.c_puct)
                    goal_logits_list.append(node.goal_logits)
                    prior_policies_list.append(node.child_priors)

            mcts_policies = np.concatenate(mcts_policies_batches, axis=0)
            actions = np.concatenate(actions_batches, axis=0)

        del nodes

        expected_rewards = np.array(expected_rewards_list)
        expected_own_rewards = np.array(expected_own_rewards_list)

        state_out = []
        for state_index in range(model_state_len):
            state_out.append(
                np.stack(
                    [state_out[state_index] for state_out in nodes_state_out],
                    axis=0,
                )
            )

        action_mask = np.stack(action_masks, axis=0)
        prior_policies = np.stack(prior_policies_list, axis=0)
        value_estimates = np.array(value_estimates_list)
        c_puct = np.array(c_puct_list)

        extra_out = {
            ACTION_MASK: action_mask,
            PRIOR_POLICIES: prior_policies,
            MCTS_POLICIES: mcts_policies,
            EXPECTED_REWARDS: expected_rewards,
            EXPECTED_OWN_REWARDS: expected_own_rewards,
            VALUE_ESTIMATES: value_estimates,
            C_PUCT: c_puct,
        }

        if self.mcts.use_goal_predictor:

            def enforce_not_none(goal_logits: Optional[np.ndarray]) -> np.ndarray:
                assert goal_logits is not None
                return goal_logits

            extra_out[GOAL_LOGITS] = np.stack(
                [enforce_not_none(goal_logits) for goal_logits in goal_logits_list],
                axis=0,
            )

        return actions, state_out, extra_out

    def _compute_actions_noop(
        self,
        input_dict,
        obs,
    ) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, np.ndarray]]:
        assert isinstance(self.action_space, spaces.Discrete)
        num_envs = obs[0].shape[0]

        actions = np.zeros(num_envs, dtype=int)
        expected_rewards = np.zeros(num_envs)
        expected_own_rewards = np.zeros(num_envs)
        mcts_policies = np.zeros((num_envs, self.action_space.n))
        mcts_policies[:, 0] = 1

        # Get action mask.
        assert isinstance(self.model, MbagTorchModel)
        action_mask = self.envs[0].get_valid_actions(obs, is_batch=True)
        input_dict[ACTION_MASK] = action_mask

        # Run inputs through the model to get state_out and value function.
        logits, state_out_torch = self._run_model_on_input_dict(input_dict)
        state_out = convert_to_numpy(state_out_torch)
        value_estimates = convert_to_numpy(self.model.value_function())

        extra_out = {
            ACTION_MASK: action_mask,
            MCTS_POLICIES: mcts_policies,
            PRIOR_POLICIES: convert_to_numpy(torch.softmax(logits, dim=1)),
            EXPECTED_REWARDS: expected_rewards,
            EXPECTED_OWN_REWARDS: expected_own_rewards,
            VALUE_ESTIMATES: value_estimates,
            C_PUCT: np.array([np.nan for _ in range(num_envs)]),
        }

        if self.mcts.use_goal_predictor:
            extra_out[GOAL_LOGITS] = convert_to_numpy(self.model.goal_predictor())

        return (
            actions,
            state_out,
            extra_out,
        )

    def _set_up_q_learning(self, config) -> None:
        """
        power_robot_policy="q_learning": the paper's robot (empo's learning-based
        Phase 2). The action head is read as Q_r(s, a) (see
        MbagTorchModel.q_values), trained by TD toward
        gamma_r * (U_r(s') + sum_a' pi_r(a'|s') Q_r(s', a')), and the robot acts by
        sampling the soft power-law policy pi_r(a) propto (-Q_r(s, a))^-beta_r.
        Does nothing for the default power_robot_policy="mcts".
        """
        robot_policy = config.get("power_robot_policy", "mcts")
        if robot_policy not in ["mcts", "q_learning"]:
            raise ValueError(f"unknown power_robot_policy {robot_policy!r}")
        self.power_q_learning = robot_policy == "q_learning"
        if not self.power_q_learning:
            return
        if self.model.get_initial_state():
            raise ValueError(
                "power_robot_policy=q_learning requires a non-recurrent model"
            )
        self.power_beta_r = float(config.get("power_beta_r", 10.0))
        self.power_beta_r_warmup_steps = int(config.get("power_beta_r_warmup_steps", 0))
        self.power_beta_r_rampup_steps = int(config.get("power_beta_r_rampup_steps", 0))
        self.power_q_start_steps = int(config.get("power_q_start_steps", 0))
        self.power_epsilon_r_start = float(config.get("power_epsilon_r_start", 1.0))
        self.power_epsilon_r_end = float(config.get("power_epsilon_r_end", 0.01))
        self.power_epsilon_r_decay_steps = int(
            config.get("power_epsilon_r_decay_steps", 10000)
        )
        self.power_q_target_update_interval = int(
            config.get("power_q_target_update_interval", 100)
        )
        self.power_q_learner_steps = 0
        self.power_q_human_model = config.get("power_q_human_model", "prior")
        if self.power_q_human_model not in ["prior", "real"]:
            raise ValueError(
                f"unknown power_q_human_model {self.power_q_human_model!r}"
            )
        self.power_q_prior_mass = float(config.get("power_q_prior_mass", 0.99))
        if self.power_q_human_model == "prior":
            if self.power_goal_simulator is None:
                raise ValueError(
                    "power_q_human_model=prior needs the goal pool "
                    "(power_simulated_x_targets > 0)"
                )
            self.view_requirements[POWER_Q_TARGETS] = ViewRequirement(
                space=spaces.Box(low=-np.inf, high=np.inf, shape=()),
                used_for_compute_actions=False,
            )
        self._set_up_q_targets_and_buffer(config)
        models = getattr(self, "model_gpu_towers", None) or [self.model]
        if config.get("power_q_init") is not None:
            if config.get("power_q_z_space", False):
                raise ValueError("power_q_init doesn't work with power_q_z_space")
            for model in models:
                model.set_q_init(
                    float(config.get("power_q_scale", 1.0)),
                    float(config["power_q_init"]),
                )
        if config.get("power_q_relative_margin") is not None:
            for model in models:
                model.set_q_relative(float(config["power_q_relative_margin"]))
        self.power_q_z_loss = False
        if config.get("power_q_z_space", False):
            exponent = float(config.get("power_eta", 1.0)) * float(
                config.get("power_xi", 1.0)
            )
            for model in models:
                model.set_q_transform(exponent)
            self.power_q_z_loss = bool(config.get("power_q_z_loss", False))
        self._add_q_power_feature_layers(config, models)
        if getattr(self, "power_q_clipped", False):
            self._set_up_second_q_network()
        # Frozen copy for the TD targets, synced in learn_on_batch. The separate power
        # network isn't part of it: U_r comes from the live power network. With
        # power_q_clipped, its q2_model is the frozen copy of the second Q_r network.
        self.q_target_model = copy.deepcopy(self.model)
        if getattr(self.q_target_model, "power_model", None) is not None:
            self.q_target_model.power_model = None
        for param in self.q_target_model.parameters():
            param.requires_grad_(False)
        self.q_target_model.eval()
        self._set_up_slow_power_network(config)
        self._connect_q_power_features(models)

        self.view_requirements[SampleBatch.NEXT_OBS] = ViewRequirement(
            SampleBatch.OBS,
            space=self.observation_space,
            shift=1,
            used_for_compute_actions=False,
        )
        for column in [POWER_NEXT_REWARDS, POWER_NEXT_DONES]:
            self.view_requirements[column] = ViewRequirement(
                space=spaces.Box(low=-np.inf, high=np.inf, shape=()),
                used_for_compute_actions=False,
            )

    def _add_q_power_feature_layers(self, config, models) -> None:
        """
        power_q_power_features: Q_r also sees the power network's V_h^e for every pool
        goal, so it can tell states where a goal has become impossible from ones
        where it hasn't. Adds the input layers before the other Q_r networks are
        copied from the model.
        """
        self.power_q_power_features = bool(config.get("power_q_power_features", False))
        if not self.power_q_power_features:
            return
        power_model = getattr(self.model, "power_model", None)
        if power_model is None or power_model.goal_set_blocks is None:
            raise ValueError(
                "power_q_power_features needs power_separate_network and "
                "power_x_from_v"
            )
        for model in models:
            model.add_q_power_feature_layer(len(power_model.goal_set_blocks))
        self._optimizers = force_list(self.optimizer())

    def _set_up_slow_power_network(self, config) -> None:
        """
        power_slow_power_tau > 0: a slowly trailing copy of the power network
        (self.model.power_model_slow), which Q_r uses for U_r and for its V_h^e
        input features, so Q_r isn't chasing every change of the live power network.
        It is a submodule of self.model, so rollout workers receive it with the
        other weights, but it gets no gradients: it only moves by soft updates in
        learn_on_batch.
        """
        self.power_slow_power_tau = float(config.get("power_slow_power_tau", 0.0))
        if self.power_slow_power_tau <= 0:
            return
        power_model = getattr(self.model, "power_model", None)
        if power_model is None:
            raise ValueError("power_slow_power_tau needs power_separate_network")
        slow = copy.deepcopy(power_model)
        for param in slow.parameters():
            param.requires_grad_(False)
        setattr(self.model, "power_model_slow", slow)

    def _q_power_net(self) -> MbagTorchModel:
        """The power network Q_r reads U_r and V_h^e from: the slow copy if there is
        one, else the live power network (or the model itself without one)."""
        model = cast(MbagTorchModel, self.model)
        for name in ["power_model_slow", "power_model"]:
            net = getattr(model, name, None)
            if net is not None:
                return cast(MbagTorchModel, net)
        return model

    @staticmethod
    @torch.no_grad()
    def _soft_update(
        target: nn.Module, source_state: Dict[str, torch.Tensor], tau: float
    ) -> None:
        """Move target's weights (and BatchNorm statistics) tau of the way toward
        source_state (Polyak averaging); integer buffers are copied."""
        for key, value in target.state_dict().items():
            new = source_state[key].to(value.device)
            if value.dtype.is_floating_point:
                value.mul_(1 - tau).add_(new.to(value.dtype), alpha=tau)
            else:
                value.copy_(new)

    def _connect_q_power_features(self, models) -> None:
        """Every Q_r network (live, frozen, and the second ones) reads V_h^e from the
        power network Q_r uses (see _q_power_net)."""
        if not self.power_q_power_features:
            return
        q_models = [*models, self.q_target_model]
        q_models += [
            q2 for q2 in (getattr(m, "q2_model", None) for m in q_models) if q2
        ]
        for model in q_models:
            model.set_q_power_features(self._q_power_net())

    def _set_up_second_q_network(self) -> None:
        """
        Clipped double Q-learning: a second Q_r network, initialized independently,
        trained on the same targets as the first (see _robot_value_loss and
        _train_q_from_buffer). It is a submodule of self.model so that rollout workers
        receive its weights; it only gets gradients from its own TD loss.
        """
        assert isinstance(self.model, MbagTorchModel)
        q2_model = copy.deepcopy(self.model)
        if getattr(q2_model, "power_model", None) is not None:
            q2_model.power_model = None
        for module in q2_model.modules():
            if module is not q2_model and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self.model.q2_model = q2_model
        self._optimizers = force_list(self.optimizer())

    def _set_up_q_targets_and_buffer(self, config) -> None:
        """Settings for n-step targets, extra trained actions and the Q_r buffer."""
        self.power_q_n_step = int(config.get("power_q_n_step", 1))
        self.power_q_n_step_extras = bool(config.get("power_q_n_step_extras", False))
        if self.power_q_n_step > 1 and self.power_q_human_model != "prior":
            raise ValueError("power_q_n_step > 1 needs power_q_human_model=prior")
        self.power_q_extra_actions = int(config.get("power_q_extra_actions", 0))
        self.power_q_extra_fraction = float(config.get("power_q_extra_fraction", 1.0))
        self.power_q_extra_by_type = bool(config.get("power_q_extra_by_type", False))
        self.power_q_action_types: Optional[np.ndarray] = None
        if self.power_q_extra_by_type:
            self.power_q_action_types = MbagActionDistribution.get_action_mapping(
                MbagEnv.get_config(config["env_config"])
            )[:, 0]
        if self.power_q_extra_actions > 0:
            if self.power_q_human_model != "prior":
                raise ValueError(
                    "power_q_extra_actions needs power_q_human_model=prior"
                )
            for column in [POWER_Q_EXTRA_ACTIONS, POWER_Q_EXTRA_TARGETS]:
                self.view_requirements[column] = ViewRequirement(
                    space=spaces.Box(
                        low=-np.inf, high=np.inf, shape=(self.power_q_extra_actions,)
                    ),
                    used_for_compute_actions=False,
                )
            self.view_requirements[POWER_Q_EXTRA_MASK] = ViewRequirement(
                space=spaces.Box(low=0, high=1, shape=(self.power_q_extra_actions,)),
                used_for_compute_actions=False,
            )
        self.power_q_buffer_size = int(config.get("power_q_buffer_size", 0))
        self.power_q_buffer_updates = int(config.get("power_q_buffer_updates", 0))
        self.power_q_buffer_batch_size = int(
            config.get("power_q_buffer_batch_size", 256)
        )
        self.power_q_recompute_targets = bool(
            config.get("power_q_recompute_targets", False)
        )
        self.power_q_recompute_rewards = bool(
            config.get("power_q_recompute_rewards", False)
        )
        if self.power_q_recompute_rewards and not self.power_q_recompute_targets:
            raise ValueError(
                "power_q_recompute_rewards needs power_q_recompute_targets"
            )
        if self.power_q_recompute_targets:
            self._set_up_recomputed_targets()
        self.power_q_target_tau = float(config.get("power_q_target_tau", 0.0))
        if self.power_q_target_tau > 0 and not self.power_q_recompute_targets:
            raise ValueError("power_q_target_tau needs power_q_recompute_targets")
        # Set on the learner once it starts soft-updating q_target_model; from then
        # on _prior_target_model returns that copy as it is.
        self.power_q_soft_target_active = False
        self.power_q_prior_target_sync_steps = int(
            config.get("power_q_prior_target_sync_steps", 0)
        )
        self.power_q_prior_target_version: Optional[int] = None
        self.power_q_double = bool(config.get("power_q_double", False))
        if self.power_q_double and self.power_q_prior_target_sync_steps <= 0:
            raise ValueError("power_q_double needs power_q_prior_target_sync_steps > 0")
        self.power_q_prior_target_snapshot: Optional[Dict[str, torch.Tensor]] = None
        self.power_q_clipped = bool(config.get("power_q_clipped", False))
        if self.power_q_clipped and self.power_q_human_model != "prior":
            raise ValueError("power_q_clipped needs power_q_human_model=prior")
        self.power_q_clipped_policy = bool(config.get("power_q_clipped_policy", False))
        if self.power_q_clipped_policy and not self.power_q_clipped:
            raise ValueError("power_q_clipped_policy needs power_q_clipped")
        self.power_q_buffer: Optional[Dict[str, np.ndarray]] = None
        self.power_q_buffer_count = 0
        self.power_q_buffer_next = 0

    def _flat_obs_shape(self) -> Tuple[int, ...]:
        shape = self.observation_space.shape
        assert shape is not None
        return tuple(shape)

    def _set_up_recomputed_targets(self) -> None:
        if self.power_q_buffer_size <= 0 or self.power_q_human_model != "prior":
            raise ValueError(
                "power_q_recompute_targets needs power_q_buffer_size > 0 and "
                "power_q_human_model=prior"
            )
        slots = 1 + self.power_q_extra_actions
        path = self.power_q_n_step
        for column, shape in [
            (POWER_Q_REWARDS, (slots,)),
            (POWER_Q_BOOT_PREV_ACTIONS, (slots,)),
            (POWER_Q_BOOT_DISCOUNTS, (slots,)),
            (POWER_Q_BOOT_OBS, (slots,) + self._flat_obs_shape()),
        ] + (
            [
                (POWER_Q_PATH_OBS, (slots, path) + self._flat_obs_shape()),
                (POWER_Q_PATH_PREV_ACTIONS, (slots, path)),
                (POWER_Q_PATH_DISCOUNTS, (slots, path)),
            ]
            if self.power_q_recompute_rewards
            else []
        ):
            self.view_requirements[column] = ViewRequirement(
                space=spaces.Box(low=-np.inf, high=np.inf, shape=shape),
                used_for_compute_actions=False,
            )

    def _q_learning_schedule(self) -> Tuple[float, float]:
        """Current (beta_r, epsilon_r); the final values outside of training."""
        timestep = self.global_timestep_for_envs
        beta_r = self.power_beta_r
        if timestep < self.power_beta_r_warmup_steps:
            beta_r = 0.0
        elif self.power_beta_r_rampup_steps > 0:
            # empo's sigmoid ramp, rescaled to go from 0 to 1 over the ramp-up.
            fraction = (
                timestep - self.power_beta_r_warmup_steps
            ) / self.power_beta_r_rampup_steps
            low, high = 1 / (1 + math.exp(3)), 1 / (1 + math.exp(-3))
            sigmoid = 1 / (1 + math.exp(-6 * (min(fraction, 1.0) - 0.5)))
            beta_r *= min(1.0, max(0.0, (sigmoid - low) / (high - low)))
        fraction = min(1.0, timestep / max(1, self.power_epsilon_r_decay_steps))
        epsilon_r = self.power_epsilon_r_start + fraction * (
            self.power_epsilon_r_end - self.power_epsilon_r_start
        )
        return beta_r, epsilon_r

    def _q_state_dict(self) -> Dict[str, torch.Tensor]:
        """The model's weights without the power networks (what the Q_r copies
        hold)."""
        return {
            key: value
            for key, value in self.model.state_dict().items()
            if key.split(".")[0] not in ("power_model", "power_model_slow")
        }

    def _sync_q_target_model(self) -> None:
        self.q_target_model.load_state_dict(self._q_state_dict())

    def _compute_actions_with_q_r(
        self,
        input_dict,
        obs,
    ) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, np.ndarray]]:
        """
        Sample from the soft power-law policy over the model's Q_r, mixed with a
        uniformly random valid action with probability epsilon_r (as empo). Acts with
        the current network rather than the target network, since rollout workers
        only receive the current weights.
        """
        assert isinstance(self.model, MbagTorchModel)
        num_envs = obs[0].shape[0]

        action_mask = self.envs[0].get_valid_actions(obs, is_batch=True)
        input_dict[ACTION_MASK] = action_mask
        _, state_out_torch = self._run_model_on_input_dict(input_dict)
        state_out = convert_to_numpy(state_out_torch)

        beta_r, epsilon_r = self._q_learning_schedule()
        mask = torch.as_tensor(action_mask, device=self.model.device).bool()
        q_values = self.model.q_values()
        if getattr(self, "power_q_clipped_policy", False):
            # Act on the smaller of the two networks' Q_r, so a move that only one
            # network overrates by chance isn't picked.
            q2_model = cast(MbagTorchModel, self.model.q2_model)
            q2_model(self._lazy_tensor_dict(input_dict), [], None)
            q_values = torch.minimum(q_values, q2_model.q_values())
        pi_r = convert_to_numpy(soft_power_policy_torch(q_values, mask, beta_r))
        uniform = action_mask / action_mask.sum(axis=1, keepdims=True)
        policies = (1 - epsilon_r) * pi_r + epsilon_r * uniform
        policies /= policies.sum(axis=1, keepdims=True)
        actions = np.array(
            [np.random.choice(len(policy), p=policy) for policy in policies]
        )

        extra_out = {
            ACTION_MASK: action_mask,
            MCTS_POLICIES: policies,
            PRIOR_POLICIES: pi_r,
            EXPECTED_REWARDS: np.zeros(num_envs),
            EXPECTED_OWN_REWARDS: np.zeros(num_envs),
            VALUE_ESTIMATES: convert_to_numpy(
                (torch.as_tensor(pi_r, device=q_values.device) * q_values)
                .masked_fill(~mask, 0)
                .sum(dim=1)
            ),
            C_PUCT: np.array([np.nan for _ in range(num_envs)]),
        }
        return actions, state_out, extra_out

    def _power_rewards(self, x_h: np.ndarray) -> np.ndarray:
        return np.array(
            [
                get_power_reward(
                    float(x),
                    xi=self.mcts.power_xi,
                    eta=self.mcts.power_eta,
                    epsilon_x=self.mcts.power_x_epsilon,
                )
                for x in x_h
            ],
            dtype=np.float32,
        )

    def _human_prior_moves(self, obs) -> Tuple[np.ndarray, np.ndarray]:
        """
        The human's possible next moves and their probabilities: the human prior
        averaged over the pool goals (equal weights), keeping the most likely moves
        that cover power_q_prior_mass of the probability, renormalized.
        """
        env_config = cast(MbagTorchModel, self.model).env_config
        goals = self.power_goal_simulator.goals
        probs = np.zeros(self.action_space.n)
        for goal in goals:
            probs += MbagActionDistribution.to_flat(
                env_config,
                self.power_human_policy_prior.action_distribution(obs, goal)[None],
            )[0]
        probs /= len(goals)
        order = np.argsort(-probs)
        num_moves = 1 + int(
            np.searchsorted(np.cumsum(probs[order]), self.power_q_prior_mass)
        )
        moves = order[:num_moves]
        return moves, probs[moves] / probs[moves].sum()

    def _add_prior_q_r_targets(self, sample_batch: SampleBatch) -> None:
        """
        The paper's Q_r target, Q_r(s, a) = gamma_r * E_g E_{a_h ~ pi_h(s, g)}
        [V_r(s')] with V_r(s') = U_r(s') + sum_a' pi_r(a'|s') Q_r(s', a'), for each
        step's robot action and any power_q_extra_actions (see _prior_q_r_targets).
        """
        actions = convert_to_numpy(sample_batch[SampleBatch.ACTIONS]).astype(int)
        num_steps = len(actions)
        pair_steps, pair_actions = np.arange(num_steps), actions
        if self.power_q_extra_actions > 0:
            extra_actions, extra_mask = self._extra_q_actions(
                convert_to_numpy(sample_batch[ACTION_MASK]).astype(bool),
                convert_to_numpy(sample_batch[PRIOR_POLICIES]),
                actions,
            )
            pair_steps = np.concatenate([pair_steps, np.nonzero(extra_mask)[0]])
            pair_actions = np.concatenate([pair_actions, extra_actions[extra_mask]])
        targets, expected_u_r, expected_dones, parts = self._prior_q_r_targets(
            sample_batch, pair_steps, pair_actions
        )
        sample_batch[POWER_Q_TARGETS] = targets[:num_steps]
        sample_batch[POWER_NEXT_REWARDS] = expected_u_r[:num_steps]
        sample_batch[POWER_NEXT_DONES] = expected_dones[:num_steps]
        if self.power_q_extra_actions > 0:
            extra_targets = np.zeros(extra_mask.shape, dtype=np.float32)
            extra_targets[extra_mask] = targets[num_steps:]
            sample_batch[POWER_Q_EXTRA_ACTIONS] = extra_actions.astype(np.float32)
            sample_batch[POWER_Q_EXTRA_TARGETS] = extra_targets
            sample_batch[POWER_Q_EXTRA_MASK] = extra_mask.astype(np.float32)
        if parts is not None:
            self._add_target_part_columns(sample_batch, pair_steps, parts)

    def _add_target_part_columns(
        self, sample_batch: SampleBatch, pair_steps: np.ndarray, parts: tuple
    ) -> None:
        """Store the parts of each pair's target (see POWER_Q_REWARDS) by (step,
        slot): the action taken in slot 0, the extra actions in slots 1, 2, ..."""
        rewards, boot_obs, boot_prev, boot_discounts, path = parts
        num_steps = len(sample_batch)
        slots = np.zeros(len(pair_steps), dtype=int)
        if len(pair_steps) > num_steps:
            extra_mask = convert_to_numpy(sample_batch[POWER_Q_EXTRA_MASK]) > 0
            slots[num_steps:] = 1 + np.nonzero(extra_mask)[1]
        shape = (num_steps, 1 + self.power_q_extra_actions)
        columns = {
            POWER_Q_REWARDS: (rewards, np.zeros(shape, np.float32)),
            POWER_Q_BOOT_PREV_ACTIONS: (boot_prev, np.zeros(shape, np.float32)),
            POWER_Q_BOOT_DISCOUNTS: (boot_discounts, np.zeros(shape, np.float32)),
        }
        for name, (values, column) in columns.items():
            column[pair_steps, slots] = values
            sample_batch[name] = column
        preprocessor = cast(MbagTorchModel, self.model).preprocessor
        flat_obs = np.zeros(shape + self._flat_obs_shape(), np.float32)
        flat_obs[pair_steps, slots] = np.stack(
            [preprocessor.transform(obs) for obs in boot_obs]
        )
        sample_batch[POWER_Q_BOOT_OBS] = flat_obs
        if path is not None:
            path_obs, path_prev, path_discounts = path
            n = self.power_q_n_step
            path_flat = np.zeros(shape + (n,) + self._flat_obs_shape(), np.float16)
            for pair, states in enumerate(path_obs):
                for k, state in enumerate(states):
                    if state is not None:
                        path_flat[pair_steps[pair], slots[pair], k] = (
                            preprocessor.transform(state)
                        )
            sample_batch[POWER_Q_PATH_OBS] = path_flat
            for name, values in [
                (POWER_Q_PATH_PREV_ACTIONS, path_prev),
                (POWER_Q_PATH_DISCOUNTS, path_discounts),
            ]:
                column = np.zeros(shape + (n,), np.float32)
                column[pair_steps, slots] = values
                sample_batch[name] = column

    def _extra_q_actions(
        self, action_mask: np.ndarray, pi_r: np.ndarray, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        For a power_q_extra_fraction of the steps, up to power_q_extra_actions valid
        robot actions other than the one taken: NOOP, then the actions pi_r rates
        highest (the ones it would pick if they were overrated), then random ones.
        """
        num_extra = self.power_q_extra_actions
        extra_actions = np.zeros((len(actions), num_extra), dtype=int)
        extra_mask = np.zeros((len(actions), num_extra), dtype=bool)
        use_step = np.random.rand(len(actions)) < self.power_q_extra_fraction
        for t in np.nonzero(use_step)[0]:
            valid = np.flatnonzero(action_mask[t])
            valid = valid[valid != actions[t]]
            if self.power_q_extra_by_type:
                chosen = self._extra_q_actions_by_type(valid, pi_r[t])
                extra_actions[t, : len(chosen)] = chosen
                extra_mask[t, : len(chosen)] = True
                continue
            chosen = [0] if 0 in valid else []  # Flat action 0 is NOOP.
            for action in valid[np.argsort(-pi_r[t][valid])]:
                if len(chosen) >= 1 + num_extra // 2:
                    break
                if action != 0:
                    chosen.append(action)
            rest = np.setdiff1d(valid, chosen)
            num_random = min(len(rest), num_extra - len(chosen))
            chosen.extend(np.random.choice(rest, num_random, replace=False))
            chosen = chosen[:num_extra]
            extra_actions[t, : len(chosen)] = chosen
            extra_mask[t, : len(chosen)] = True
        return extra_actions, extra_mask

    def _extra_q_actions_by_type(self, valid: np.ndarray, pi_r: np.ndarray) -> list:
        """
        Up to power_q_extra_actions of the valid actions, taking one per action type
        in turn: within a type, the action pi_r rates highest first, then random ones.
        """
        assert self.power_q_action_types is not None
        queues = []
        for action_type in np.unique(self.power_q_action_types[valid]):
            of_type = valid[self.power_q_action_types[valid] == action_type]
            best = of_type[np.argmax(pi_r[of_type])]
            rest = np.random.permutation(of_type[of_type != best])
            queues.append([best, *rest[: self.power_q_extra_actions]])
        chosen: list = []
        while len(chosen) < self.power_q_extra_actions and any(queues):
            for queue in queues:
                if queue and len(chosen) < self.power_q_extra_actions:
                    chosen.append(queue.pop(0))
        return chosen

    def _prior_q_r_targets(
        self,
        sample_batch: SampleBatch,
        pair_steps: np.ndarray,
        pair_actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[tuple]]:
        """
        Q_r targets for (step, robot action) pairs: each robot action is replayed in
        the env model against every likely human move under the prior (see
        _human_prior_moves), rather than the move the real human made. Uses this
        worker's copy of the network, so the target network is the one from the
        start of the iteration. Returns the targets, E[U_r(s')], E[done] and, with
        power_q_recompute_targets, the targets' parts (see _recomputable_target_parts).

        With power_q_n_step > 1, the target for each step's own action (the first
        len(sample_batch) pairs), or for every pair with power_q_n_step_extras,
        continues past s' for n - 1 more simulated steps (see
        _prior_n_step_continuation).
        """
        assert isinstance(self.model, MbagTorchModel)
        self._ensure_enough_envs(1)
        env = self.envs[0]
        env.set_player_index(int(sample_batch[SampleBatch.AGENT_INDEX][0]))
        obs = restore_original_dimensions(
            convert_to_numpy(sample_batch[SampleBatch.OBS]), self.obs_space, "numpy"
        )

        human_moves: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        next_obs_list, weights, dones, pairs = [], [], [], []
        for pair, (t, action) in enumerate(zip(pair_steps, pair_actions)):
            obs_t = tuple(piece[t] for piece in obs)
            if t not in human_moves:
                human_moves[t] = self._human_prior_moves(obs_t)
            for move, prob in zip(*human_moves[t]):
                env.set_state_from_obs(obs_t)
                next_obs, _, terminated, truncated, _ = env.step(
                    int(action), other_player_actions=[int(move)]
                )
                next_obs_list.append(next_obs)
                weights.append(prob)
                dones.append(terminated or truncated)
                pairs.append(pair)

        pair_arr = np.array(pairs)
        prev_actions = pair_actions[pair_arr]
        done_arr = np.array(dones, dtype=np.float32)
        power_v = self._power_abilities_batch(next_obs_list, prev_actions)
        u_r = self._u_r_batch(next_obs_list, prev_actions, power_v)
        weight_arr = np.array(weights, dtype=np.float32)

        def expectation(values: np.ndarray) -> np.ndarray:
            return np.bincount(
                pair_arr, weights=weight_arr * values, minlength=len(pair_steps)
            ).astype(np.float32)

        expected_u_r = expectation(u_r)
        if self.power_q_recompute_targets:
            parts = self._recomputable_target_parts(
                sample_batch,
                next_obs_list,
                pair_arr,
                weight_arr,
                prev_actions,
                done_arr,
                power_v,
                expected_u_r,
            )
            rewards, boot_obs, boot_prev, boot_discounts, _ = parts
            targets = rewards + boot_discounts * self._bootstrap_values(
                boot_obs, boot_prev, boot_discounts
            )
            return targets, expected_u_r, expectation(done_arr), parts
        _, future = self._robot_policy_batch(next_obs_list, prev_actions, power_v)
        targets = self.config["gamma"] * expectation(u_r + (1 - done_arr) * future)
        if self.power_q_n_step > 1:
            # Q_r(s, a) = gamma E[U_r(s_1)] + E[gamma^2 U_r(s_2) + ... + gamma^n
            # U_r(s_n) + gamma^n E_pi_r Q_r(s_n, .)]: the first step stays an exact
            # expectation over the prior, the rest is one sampled continuation from
            # an s_1 drawn from the prior.
            num_steps = (
                len(pair_steps) if self.power_q_n_step_extras else len(sample_batch)
            )
            branches = []
            for pair in range(num_steps):
                indices = np.flatnonzero(pair_arr == pair)
                probs = weight_arr[indices] / weight_arr[indices].sum()
                branches.append(np.random.choice(indices, p=probs))
            branch_arr = np.array(branches)
            continuation = self._prior_n_step_continuation(
                [next_obs_list[branch] for branch in branch_arr],
                prev_actions[branch_arr],
                done_arr[branch_arr] > 0,
                None if power_v is None else power_v[branch_arr],
            )
            targets[:num_steps] = (
                self.config["gamma"] * expected_u_r[:num_steps] + continuation
            )
        return targets, expected_u_r, expectation(done_arr), None

    def _recomputable_target_parts(
        self,
        sample_batch: SampleBatch,
        next_obs_list: List[Any],
        pair_arr: np.ndarray,
        weight_arr: np.ndarray,
        prev_actions: np.ndarray,
        done_arr: np.ndarray,
        power_v: Optional[torch.Tensor],
        expected_u_r: np.ndarray,
    ) -> tuple:
        """
        For power_q_recompute_targets, each pair's target split into the part that
        is fixed once simulated and the part that depends on the current Q_r:
        target = reward + discount * E_pi_r Q_r(boot state, .). The first step stays
        an exact expectation over the prior in the reward; the bootstrap comes from
        one s_1 drawn from the prior (then n - 1 more simulated steps for the pairs
        that get n-step targets), so it is a single state that can be stored.
        Returns (reward, boot states, robot actions into them, discounts, path).

        With power_q_recompute_rewards the reward's first step also comes from that
        one s_1, and path = (path states, robot actions into them, discounts), each
        indexed [pair][k - 1], so the whole reward, sum_k discount_k U_r(s_k), can
        be recomputed later; path is None otherwise.
        """
        gamma = self.config["gamma"]
        num_pairs = int(pair_arr.max()) + 1 if len(pair_arr) else 0
        branches = []
        for pair in range(num_pairs):
            indices = np.flatnonzero(pair_arr == pair)
            probs = weight_arr[indices] / weight_arr[indices].sum()
            branches.append(np.random.choice(indices, p=probs))
        branch_arr = np.array(branches, dtype=int)
        rewards = gamma * expected_u_r[:num_pairs]
        n = self.power_q_n_step
        path_obs: List[List[Any]] = [[None] * n for _ in range(num_pairs)]
        path_prev = np.zeros((num_pairs, n), dtype=np.float32)
        path_discounts = np.zeros((num_pairs, n), dtype=np.float32)
        if self.power_q_recompute_rewards:
            # One sampled s_1 instead of the exact expectation over the prior.
            u_r_branch = self._u_r_batch(
                [next_obs_list[branch] for branch in branch_arr],
                prev_actions[branch_arr],
                None if power_v is None else power_v[branch_arr],
            )
            rewards = (gamma * u_r_branch).astype(np.float32)
            for pair, branch in enumerate(branch_arr):
                path_obs[pair][0] = next_obs_list[branch]
            path_prev[:, 0] = prev_actions[branch_arr]
            path_discounts[:, 0] = gamma
        boot_obs = [next_obs_list[branch] for branch in branch_arr]
        boot_prev = prev_actions[branch_arr].copy()
        boot_discounts = (gamma * (1 - done_arr[branch_arr])).astype(np.float32)
        num_n_step = 0
        if self.power_q_n_step > 1:
            num_n_step = num_pairs if self.power_q_n_step_extras else len(sample_batch)
        if num_n_step > 0:
            n_step = branch_arr[:num_n_step]
            record: list = []
            more_rewards, final_obs, final_prev, active, _ = self._prior_n_step_rollout(
                boot_obs[:num_n_step],
                boot_prev[:num_n_step],
                done_arr[n_step] > 0,
                None if power_v is None else power_v[n_step],
                record if self.power_q_recompute_rewards else None,
            )
            for k, indices, states, actions in record:
                for row, (pair, state) in enumerate(zip(indices, states)):
                    path_obs[pair][k - 1] = state
                    path_prev[pair, k - 1] = actions[row]
                    path_discounts[pair, k - 1] = gamma**k
            rewards[:num_n_step] += more_rewards
            boot_obs[:num_n_step] = final_obs
            boot_prev[:num_n_step] = final_prev
            boot_discounts[:num_n_step] = gamma**self.power_q_n_step * active
        path = (
            (path_obs, path_prev, path_discounts)
            if self.power_q_recompute_rewards
            else None
        )
        return rewards.astype(np.float32), boot_obs, boot_prev, boot_discounts, path

    def _bootstrap_values(
        self,
        boot_obs: List[Any],
        boot_prev: np.ndarray,
        boot_discounts: np.ndarray,
    ) -> np.ndarray:
        """E_pi_r Q_r(s, .) for each boot state with a nonzero discount (0 for the
        rest), from the current live and frozen networks, in eval mode."""
        values = np.zeros(len(boot_obs), dtype=np.float32)
        rows = np.flatnonzero(boot_discounts > 0)
        if len(rows) == 0:
            return values
        with self._eval_mode():
            _, future = self._robot_policy_batch(
                [boot_obs[row] for row in rows], np.asarray(boot_prev)[rows]
            )
        values[rows] = future
        return values

    def _prior_n_step_continuation(
        self,
        obs_list: List[Any],
        prev_actions: np.ndarray,
        dones: np.ndarray,
        power_v: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """
        From each s_1 in obs_list, gamma^2 U_r(s_2) + ... + gamma^n U_r(s_n) +
        gamma^n E_pi_r Q_r(s_n, .) along one rollout in the env model, with human
        moves sampled from the prior (as in _human_prior_moves) and robot actions
        from pi_r. Stops without bootstrapping where an episode ends; 0 if s_1 ends it.
        power_v: the power network's V_h^e for obs_list, if already computed (see
        _power_abilities_batch); each later state's is computed once and reused.
        """
        values, current, prev_actions, active, power_v = self._prior_n_step_rollout(
            obs_list, prev_actions, dones, power_v
        )
        indices = np.flatnonzero(active)
        if len(indices) > 0:
            _, future = self._robot_policy_batch(
                [current[i] for i in indices],
                prev_actions[indices],
                None if power_v is None else power_v[indices],
            )
            values[indices] += self.config["gamma"] ** self.power_q_n_step * future
        return values

    def _prior_n_step_rollout(
        self,
        obs_list: List[Any],
        prev_actions: np.ndarray,
        dones: np.ndarray,
        power_v: Optional[torch.Tensor] = None,
        record: Optional[list] = None,
    ) -> Tuple[np.ndarray, List[Any], np.ndarray, np.ndarray, Optional[torch.Tensor]]:
        """
        The rewards part of _prior_n_step_continuation, gamma^2 U_r(s_2) + ... +
        gamma^n U_r(s_n), plus where each rollout stopped: s_n, the robot action
        that led to it, whether it is still going (so bootstraps), and its V_h^e.
        record: if given, gets (k, rollout indices, s_k, robot actions into s_k) for
        each step k >= 2, i.e. every state whose U_r went into the rewards.
        """
        env = self.envs[0]
        gamma = self.config["gamma"]
        values = np.zeros(len(obs_list), dtype=np.float32)
        current = list(obs_list)
        prev_actions = np.array(prev_actions)
        active = ~np.asarray(dones, dtype=bool)
        for k in range(2, self.power_q_n_step + 1):
            indices = np.flatnonzero(active)
            if len(indices) == 0:
                break
            pi_r, _ = self._robot_policy_batch(
                [current[i] for i in indices],
                prev_actions[indices],
                None if power_v is None else power_v[indices],
            )
            for row, i in enumerate(indices):
                robot_action = np.random.choice(len(pi_r[row]), p=pi_r[row])
                moves, probs = self._human_prior_moves(current[i])
                env.set_state_from_obs(current[i])
                current[i], _, terminated, truncated, _ = env.step(
                    int(robot_action),
                    other_player_actions=[int(np.random.choice(moves, p=probs))],
                )
                prev_actions[i] = robot_action
                if terminated or truncated:
                    active[i] = False
            stepped = [current[i] for i in indices]
            if record is not None:
                record.append((k, indices, stepped, prev_actions[indices].copy()))
            stepped_v = (
                self._power_abilities_batch(stepped, prev_actions[indices])
                if power_v is not None
                else None
            )
            values[indices] += gamma**k * self._u_r_batch(
                stepped, prev_actions[indices], stepped_v
            )
            if stepped_v is not None:
                assert power_v is not None
                power_v[indices] = stepped_v
        return values, current, prev_actions, active, power_v

    def _power_abilities_batch(
        self, obs_list: List[Any], prev_actions: np.ndarray
    ) -> Optional[torch.Tensor]:
        """
        With power_q_power_features, the power network's V_h^e for every pool goal
        at each observation, computed once (in eval mode, exactly as the Q_r
        networks compute it themselves) so U_r and all the Q_r networks can share
        it. None otherwise.
        """
        if not getattr(self, "power_q_power_features", False) or not obs_list:
            return None
        power_net = self._q_power_net()
        was_training = power_net.training
        power_net.eval()
        parts = []
        try:
            for start in range(0, len(obs_list), 512):
                power_net.compute_priors_and_value(
                    obs_list[start : start + 512],
                    prev_actions=prev_actions[start : start + 512],
                )
                with torch.no_grad():
                    parts.append(power_net.goal_set_abilities())
        finally:
            power_net.train(was_training)
        return torch.cat(parts)

    def _u_r_batch(
        self,
        obs_list: List[Any],
        prev_actions: np.ndarray,
        power_v: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """U_r(s) from the power network for a list of observations. power_v (see
        _power_abilities_batch) is reused when the power network is in eval mode,
        the mode it was computed in."""
        power_net = self._q_power_net()
        parts = []
        for start in range(0, len(obs_list), 512):
            if power_v is not None and not power_net.training:
                # Same as aggregate_goal_ability() with a goal set (paper eq. 7).
                abilities = power_v[start : start + 512]
                x_h = convert_to_numpy(
                    (abilities**power_net.goal_set_zeta).sum(dim=1).float()
                )
            else:
                power_net.compute_priors_and_value(
                    obs_list[start : start + 512],
                    prev_actions=prev_actions[start : start + 512],
                )
                x_h = convert_to_numpy(power_net.aggregate_goal_ability())
            parts.append(self._power_rewards(x_h))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def _robot_policy_batch(
        self,
        obs_list: List[Any],
        prev_actions: np.ndarray,
        power_v: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        pi_r(.|s) and E_pi_r Q_r(s, .) from this worker's (or the frozen) network. With
        power_q_double, pi_r comes from the live network and Q_r from the frozen one.
        With power_q_power_features, the power network's V_h^e is computed once per
        chunk (or taken from power_v) and shared by all the Q_r networks.
        """
        target = self._prior_target_model()
        model = cast(MbagTorchModel, self.model) if self.power_q_double else target
        beta_r, _ = self._q_learning_schedule()
        pi_parts, future_parts = [], []
        for start in range(0, len(obs_list), 512):
            chunk = obs_list[start : start + 512]
            chunk_prev_actions = prev_actions[start : start + 512]
            chunk_v = (
                power_v[start : start + 512]
                if power_v is not None
                else (
                    self._power_abilities_batch(chunk, chunk_prev_actions)
                    if getattr(self, "power_q_power_features", False)
                    else None
                )
            )
            model.compute_priors_and_value(
                chunk, prev_actions=chunk_prev_actions, q_power_features=chunk_v
            )
            with torch.no_grad():
                q_values = model.q_values()
                mask = torch.as_tensor(
                    self.envs[0].get_valid_actions(
                        tuple(np.stack(piece) for piece in zip(*chunk)), is_batch=True
                    ),
                    device=q_values.device,
                ).bool()
                q_for_pi = q_values
                if getattr(self, "power_q_clipped_policy", False):
                    # pi_r from the smaller of the two networks' Q_r, as the robot
                    # acts (see _compute_actions_with_q_r).
                    model_q2 = cast(MbagTorchModel, model.q2_model)
                    model_q2.compute_priors_and_value(
                        chunk,
                        prev_actions=chunk_prev_actions,
                        q_power_features=chunk_v,
                    )
                    q_for_pi = torch.minimum(q_values, model_q2.q_values())
                pi_r = soft_power_policy_torch(q_for_pi, mask, beta_r)
                if model is not target:
                    target.compute_priors_and_value(
                        chunk,
                        prev_actions=chunk_prev_actions,
                        q_power_features=chunk_v,
                    )
                    q_values = target.q_values()
                if getattr(self, "power_q_clipped", False):
                    # Clipped double Q: bootstrap from the smaller of the two
                    # networks' estimates (pi_r comes from the first network, or
                    # from the smaller of the two with power_q_clipped_policy).
                    target_q2 = cast(MbagTorchModel, target.q2_model)
                    target_q2.compute_priors_and_value(
                        chunk,
                        prev_actions=chunk_prev_actions,
                        q_power_features=chunk_v,
                    )
                    q_values = torch.minimum(q_values, target_q2.q_values())
                future = (pi_r * q_values.masked_fill(~mask, 0)).sum(dim=1)
            pi = convert_to_numpy(pi_r).astype(np.float64)
            pi_parts.append(pi / pi.sum(axis=1, keepdims=True))
            future_parts.append(convert_to_numpy(future))
        if not pi_parts:
            return np.zeros((0, self.action_space.n)), np.zeros(0, dtype=np.float32)
        return np.concatenate(pi_parts), np.concatenate(future_parts)

    def _prior_target_model(self) -> MbagTorchModel:
        """The network for simulated-prior targets: the latest weights, or a frozen
        copy refreshed every power_q_prior_target_sync_steps timesteps."""
        assert isinstance(self.model, MbagTorchModel)
        if getattr(self, "power_q_soft_target_active", False):
            return cast(MbagTorchModel, self.q_target_model)
        if self.power_q_prior_target_sync_steps <= 0:
            return self.model
        version = self.global_timestep // self.power_q_prior_target_sync_steps
        if version != self.power_q_prior_target_version:
            if self.power_q_double:
                # Stay one period behind, so the frozen copy differs from the live
                # network even though workers only get new weights once per round.
                if self.power_q_prior_target_snapshot is not None:
                    self.q_target_model.load_state_dict(
                        self.power_q_prior_target_snapshot
                    )
                self.power_q_prior_target_snapshot = {
                    key: value.detach().clone()
                    for key, value in self._q_state_dict().items()
                }
            else:
                self._sync_q_target_model()
            self.power_q_prior_target_version = version
        return cast(MbagTorchModel, self.q_target_model)

    def _add_q_learning_columns(self, sample_batch: SampleBatch) -> None:
        """U_r(s') from the power network, and whether s' ends the episode."""
        assert self.model is not None
        if self.power_q_human_model == "prior":
            self._add_prior_q_r_targets(sample_batch)
            return
        power_net = self._q_power_net()
        input_dict = self._lazy_tensor_dict(
            SampleBatch(
                {
                    SampleBatch.OBS: convert_to_numpy(
                        sample_batch[SampleBatch.NEXT_OBS]
                    ),
                    SampleBatch.PREV_ACTIONS: convert_to_numpy(
                        sample_batch[SampleBatch.ACTIONS]
                    ),
                }
            )
        )
        power_net(input_dict)
        sample_batch[POWER_NEXT_REWARDS] = self._power_rewards(
            convert_to_numpy(power_net.aggregate_goal_ability())
        )
        dones = np.asarray(sample_batch[SampleBatch.TERMINATEDS], dtype=bool)
        if SampleBatch.TRUNCATEDS in sample_batch:
            dones = dones | np.asarray(sample_batch[SampleBatch.TRUNCATEDS], dtype=bool)
        sample_batch[POWER_NEXT_DONES] = dones.astype(np.float32)

    def _q_r_targets(self, train_batch: SampleBatch) -> torch.Tensor:
        """gamma_r * (U_r(s') + [not done] * sum_a' pi_r(a'|s') Q_target(s', a'))."""
        next_input = SampleBatch(
            {
                SampleBatch.OBS: train_batch[SampleBatch.NEXT_OBS],
                SampleBatch.PREV_ACTIONS: train_batch[SampleBatch.ACTIONS],
            }
        )
        self.q_target_model(next_input)
        next_q = self.q_target_model.q_values()
        next_mask = self.q_target_model.action_mask().bool()
        beta_r, _ = self._q_learning_schedule()
        next_pi = soft_power_policy_torch(next_q, next_mask, beta_r)
        next_future = (next_pi * next_q.masked_fill(~next_mask, 0)).sum(dim=1)
        next_v_r = (
            train_batch[POWER_NEXT_REWARDS]
            + (1 - train_batch[POWER_NEXT_DONES]) * next_future
        )
        return self.config["gamma"] * next_v_r

    def _robot_value_loss(
        self,
        model: MbagTorchModel,
        train_batch: SampleBatch,
        value_loss: torch.Tensor,
        reduce_mean,
    ) -> Tuple[torch.Tensor, float]:
        """
        The robot's value loss and entropy coefficient. With
        power_robot_policy="q_learning", a TD loss for Q_r replaces the V_r loss,
        and the search-policy losses are skipped in loss().
        """
        if self.power_q_learning:
            q_r_loss = self._q_r_loss(model, train_batch, reduce_mean)
            if getattr(self, "power_q_clipped", False):
                q2_model = cast(MbagTorchModel, model.q2_model)
                q2_model(train_batch)
                q2_r_loss = self._q_r_loss(
                    q2_model, train_batch, reduce_mean, log_stats=False
                )
                model.tower_stats["q2_r_loss"] = q2_r_loss.detach()
                model.tower_stats["q2_r_mean"] = reduce_mean(
                    q2_model.q_values()
                    .gather(
                        1,
                        cast(torch.Tensor, train_batch[SampleBatch.ACTIONS]).long()[
                            :, None
                        ],
                    )
                    .squeeze(1)
                ).detach()
                q_r_loss = q_r_loss + q2_r_loss
            if self.global_timestep < self.power_q_start_steps or (
                getattr(self, "power_q_target_tau", 0.0) > 0
            ):
                # empo's staged warm-up: the power network trains alone first. With
                # power_q_target_tau, Q_r trains only from the buffer, whose targets
                # are recomputed on the learner (the fresh batch's targets came from
                # the workers' copies); the fresh batch is replayed from there.
                q_r_loss = q_r_loss * 0.0
            return q_r_loss, 0.0
        return self.config["vf_loss_coeff"] * value_loss, self.entropy_coeff

    def _q_r_errors(
        self, model: MbagTorchModel, actions: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Squared Q_r errors at (batch, k) actions, in z-space with power_q_z_loss."""
        if self.power_q_z_loss:
            # empo's use_z_based_loss: the squared error in z-space.
            z = model.q_values_z().gather(1, actions)
            return (z - MbagTorchModel.value_to_z(targets, model.q_z_exponent)) ** 2
        return (model.q_values().gather(1, actions) - targets) ** 2

    def _q_r_loss(
        self,
        model: MbagTorchModel,
        train_batch: SampleBatch,
        reduce_mean,
        log_stats: bool = True,
    ):
        """
        TD loss for Q_r at the action taken, and at any power_q_extra_actions, each
        (state, action) pair weighted equally (call after model's forward pass).
        With log_stats=False (the second network under power_q_clipped), nothing is
        written to model.tower_stats.
        """
        q_values = model.q_values()
        actions = cast(torch.Tensor, train_batch[SampleBatch.ACTIONS]).long()
        q_taken = q_values.gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            if POWER_Q_TARGETS in train_batch:
                q_r_targets = cast(torch.Tensor, train_batch[POWER_Q_TARGETS])
            else:
                q_r_targets = self._q_r_targets(train_batch)
        errors = self._q_r_errors(model, actions[:, None], q_r_targets[:, None])[:, 0]
        if POWER_Q_EXTRA_ACTIONS in train_batch:
            extra_mask = cast(torch.Tensor, train_batch[POWER_Q_EXTRA_MASK])
            extra_errors = self._q_r_errors(
                model,
                cast(torch.Tensor, train_batch[POWER_Q_EXTRA_ACTIONS]).long(),
                cast(torch.Tensor, train_batch[POWER_Q_EXTRA_TARGETS]),
            )
            q_r_loss = reduce_mean(errors + (extra_errors * extra_mask).sum(1)) / (
                1 + reduce_mean(extra_mask.sum(1))
            )
            if not log_stats:
                return q_r_loss
            model.tower_stats["q_r_extra_target_mean"] = (
                cast(torch.Tensor, train_batch[POWER_Q_EXTRA_TARGETS]) * extra_mask
            ).sum() / extra_mask.sum().clamp(min=1)
        else:
            q_r_loss = reduce_mean(errors)
        if not log_stats:
            return q_r_loss
        model.tower_stats["q_r_loss"] = q_r_loss.detach()
        model.tower_stats["q_r_mean"] = reduce_mean(q_taken).detach()
        model.tower_stats["q_r_target_mean"] = reduce_mean(q_r_targets)
        model.tower_stats["u_r_next_mean"] = reduce_mean(
            cast(torch.Tensor, train_batch[POWER_NEXT_REWARDS])
        )
        return q_r_loss

    def _check_expected_rewards_and_store_in_episodes(
        self,
        episodes: List[Episode],
        compute_actions_extra_out: Dict[str, np.ndarray],
        prev_rewards: np.ndarray,
    ):
        expected_rewards = compute_actions_extra_out[EXPECTED_REWARDS]
        expected_own_rewards = compute_actions_extra_out[EXPECTED_OWN_REWARDS]

        for env_index, episode in enumerate(episodes):
            player_index = self.envs[env_index].player_index

            if (
                self.config.get("_strict_mode", False)
                and self._training
                and not (
                    self.config["use_goal_predictor"]
                    or self.envs[env_index].config["num_players"] > 1
                )
            ):
                # If there was an expected reward, make sure it matches the actual
                # reward given by the environment so we're not out of sync.
                episode_expected_rewards: Dict[int, float] = episode.user_data.get(
                    EXPECTED_REWARDS, {}
                )
                prev_expected_reward = episode_expected_rewards.get(player_index)
                if prev_expected_reward is not None:
                    assert np.isclose(
                        prev_rewards[env_index],
                        prev_expected_reward,
                    )

            episode_expected_rewards = episode.user_data.setdefault(
                EXPECTED_REWARDS, {}
            )
            episode_expected_rewards[player_index] = expected_rewards[env_index]
            episode_expected_own_rewards = episode.user_data.setdefault(
                EXPECTED_OWN_REWARDS, {}
            )
            episode_expected_own_rewards[player_index] = expected_own_rewards[env_index]

    def compute_actions_from_input_dict(
        self,
        input_dict,
        explore=None,
        timestep=None,
        episodes=None,
        force_noop=False,
        **kwargs,
    ):
        if logger.isEnabledFor(logging.DEBUG):
            if episodes is not None:
                info: MbagInfoDict = episodes[0].last_info_for("player_1")
                if info is not None:
                    reward = input_dict[SampleBatch.REWARDS][0]
                    own_reward = info["own_reward"]
                    goal_similarity = info["goal_similarity"]
                    logger.debug(f"{reward=} {own_reward=} {goal_similarity=}")

        assert self.mcts.model == self.model
        cast(nn.Module, self.model).eval()

        obs = input_dict[SampleBatch.OBS]
        obs = restore_original_dimensions(obs, self.obs_space, "numpy")

        num_envs = obs[0].shape[0]
        self._ensure_enough_envs(num_envs)

        with torch.no_grad():
            if self.config["pretrain"] or force_noop:
                actions, state_out, compute_actions_extra_out = (
                    self._compute_actions_noop(input_dict, obs)
                )
            elif self.power_q_learning:
                actions, state_out, compute_actions_extra_out = (
                    self._compute_actions_with_q_r(input_dict, obs)
                )
            else:
                actions, state_out, compute_actions_extra_out = (
                    self._compute_actions_with_mcts(
                        input_dict,
                        obs,
                    )
                )

        if episodes is not None:
            self._check_expected_rewards_and_store_in_episodes(
                episodes, compute_actions_extra_out, input_dict[SampleBatch.REWARDS]
            )

        action_mask = compute_actions_extra_out[ACTION_MASK]
        mcts_policies = compute_actions_extra_out[MCTS_POLICIES]
        prior_policies = compute_actions_extra_out[PRIOR_POLICIES]
        action_dist_inputs = np.log(mcts_policies)
        action_dist_inputs[mcts_policies == 0] = MbagTorchModel.MASK_LOGIT
        extra_out = {
            **self.extra_action_out(
                input_dict,
                kwargs.get("state_batches", []),
                cast(TorchModelV2, self.model),
                cast(Any, None),
            ),
            ACTION_MASK: action_mask,
            MCTS_POLICIES: mcts_policies,
            PRIOR_POLICIES: prior_policies,
            SampleBatch.ACTION_DIST_INPUTS: action_dist_inputs,
            EXPECTED_REWARDS: compute_actions_extra_out[EXPECTED_REWARDS],
            EXPECTED_OWN_REWARDS: compute_actions_extra_out[EXPECTED_OWN_REWARDS],
            VALUE_ESTIMATES: compute_actions_extra_out[VALUE_ESTIMATES],
            C_PUCT: compute_actions_extra_out[C_PUCT],
        }
        if GOAL_LOGITS in compute_actions_extra_out:
            extra_out[GOAL_LOGITS] = compute_actions_extra_out[GOAL_LOGITS]

        return np.array(actions), state_out, extra_out

    @staticmethod
    def _pool_goals(goal_generator, world_size, env_config) -> List[MinecraftBlocks]:
        """
        The fixed goal pool, each goal embedded in the world exactly as MbagEnv
        places it. Needs pool goals that fill the build area, so each has exactly
        one placement.
        """
        if not isinstance(goal_generator, FixedPoolGoalGenerator):
            raise ValueError("this power setting requires goal_pool_size > 0")
        inf_blocks = MbagEnv.get_config(env_config)["abilities"]["inf_blocks"]
        goal_size = get_goal_size(world_size, inf_blocks)
        usable_x = world_size[0] if inf_blocks else world_size[0] - 1
        goals = []
        for small_goal in goal_generator.get_pool(goal_size):
            if usable_x - small_goal.size[0] - 1 > 1:
                raise ValueError(
                    "pool goals must fill the build area (their placement must not "
                    "be random)"
                )
            goals.append(embed_goal(small_goal, world_size, inf_blocks))
        return goals

    def _set_up_power_progress_baseline(
        self, goal_generator, world_size, env_config, config
    ) -> None:
        """
        Predict X_h on top of the mean progress toward the pool of possible goals
        (see mbag.rllib.alpha_zero.power.progress). Needs a fixed goal pool whose
        structures fill the buildable area, so each pool goal has exactly one
        placement in the world.
        """
        goals = [
            goal.blocks
            for goal in self._pool_goals(goal_generator, world_size, env_config)
        ]
        goals_tensor = torch.from_numpy(np.stack(goals).astype(np.int64))
        reference: Union[ProgressReference, StepsToGoalReference]
        if config.get("power_progress_kind", "progress") == "steps":
            reference = StepsToGoalReference(
                goals_tensor, config.get("power_gamma_h", config["gamma"])
            )
        else:
            initial_world = np.zeros(world_size, dtype=np.int64)
            initial_world[:, 0, :] = MinecraftBlocks.BEDROCK
            initial_world[:, 1, :] = MinecraftBlocks.NAME2ID["dirt"]
            reference = ProgressReference(goals_tensor, torch.from_numpy(initial_world))
        models = getattr(self, "model_gpu_towers", None) or [self.model]
        for model in models:
            model.set_progress_reference(
                reference,
                config.get("power_zeta", 2.0),
                scale=float(config.get("power_num_goals", 1)),
            )

    def _add_power_training_columns(
        self,
        sample_batch: SampleBatch,
        last_input_dict: Optional[SampleBatch],
        terminated: bool,
    ) -> None:
        """
        Sample one possible goal g_h for this trajectory fragment (see
        mbag.rllib.alpha_zero.power) and compute Monte Carlo regression
        targets for V_h^e(s_t, g_h) and X_h(s_t) at each timestep, mirroring
        how VALUE_TARGETS above bootstraps V_r with the model's own value
        prediction at the truncation boundary.

        If the fragment ends in true termination (not just truncation), the
        last transition's achievement is read from the final observation
        (NEXT_OBS), and -- exactly like VALUE_TARGETS' last_r=0 convention -- the
        bootstrap value past it is 0.
        """
        assert self.model is not None

        # sample_batch[SampleBatch.OBS] may already be a torch tensor by this
        # point depending on the connector pipeline in use, even though
        # tensorlib="numpy" is requested below -- restore_original_dimensions
        # reshapes but doesn't necessarily cast, so force numpy explicitly.
        world_obs, inventory_obs, timestep_obs = restore_original_dimensions(
            convert_to_numpy(sample_batch[SampleBatch.OBS]), self.obs_space, "numpy"
        )

        if self.power_rollout_goal:
            # As in the paper's Phase 2, the goal g_h is the one the human is pursuing
            # in this rollout (the episode's goal, which the observation carries even
            # though the model masks it), so V_h^e(s, g_h) is estimated for a goal the
            # human is actually working toward. The robot's networks never see it.
            goal_blocks = world_obs[0, GOAL_BLOCKS]
            if not np.any(goal_blocks):
                raise ValueError(
                    "power_rollout_goal needs the goal in the observation "
                    "(goal_visibility must be True)"
                )
            true_goal = MinecraftBlocks(goal_blocks.shape)
            true_goal.blocks[:] = goal_blocks
            true_goal.block_states[:] = world_obs[0, GOAL_BLOCK_STATES]
            possible_goal = MinecraftStructureGoal(
                true_goal, lenient=self.power_goal_lenient
            )
        else:
            possible_goal, _ = self.power_possible_goal_sampler.sample(None, 0)
        assert isinstance(possible_goal, MinecraftStructureGoal)
        target_blocks = possible_goal.target.blocks
        # achieved[t] for t = 0..T-2 is whether g_h is achieved in the state
        # reached after timestep t's action, i.e. OBS[t + 1].
        achieved = possible_goal.matches_blocks(
            world_obs[1:, CURRENT_BLOCKS], world_obs[1:, CURRENT_BLOCK_STATES]
        ).astype(np.float32)

        last_achieved: float
        last_human_goal_ability: float
        if terminated:
            # The last transition's successor state is the observation RLlib stores
            # as NEXT_OBS (the final observation returned with done=True), so we can
            # check whether g_h was achieved by the final action, e.g. the human
            # completing its house. Past that state there is nothing to bootstrap.
            last_achieved = 0.0
            if SampleBatch.NEXT_OBS in sample_batch:
                final_world_obs, _, _ = restore_original_dimensions(
                    convert_to_numpy(sample_batch[SampleBatch.NEXT_OBS][-1:]),
                    self.obs_space,
                    "numpy",
                )
                last_achieved = float(
                    possible_goal.matches_blocks(
                        final_world_obs[0, CURRENT_BLOCKS],
                        final_world_obs[0, CURRENT_BLOCK_STATES],
                    )
                )
            last_human_goal_ability = 0.0
        else:
            assert last_input_dict is not None
            last_world_obs, _, _ = restore_original_dimensions(
                convert_to_numpy(last_input_dict[SampleBatch.OBS]),
                self.obs_space,
                "numpy",
            )
            last_achieved = float(
                possible_goal.matches_blocks(
                    last_world_obs[0, CURRENT_BLOCKS],
                    last_world_obs[0, CURRENT_BLOCK_STATES],
                )
            )
            target_blocks_tensor = torch.from_numpy(target_blocks[None]).to(
                self.model.device
            )
            power_net = getattr(self.model, "power_model", None)
            if power_net is not None:
                power_net(self._lazy_tensor_dict(last_input_dict), [], None)
            else:
                power_net = self.model
            last_human_goal_ability = float(
                power_net.human_goal_ability(target_blocks_tensor)[0].item()
            )

        achieved = np.concatenate([achieved, [last_achieved]])
        v_h_e_targets = human_goal_ability_monte_carlo_targets(
            achieved,
            gamma_h=self.power_gamma_h,
            bootstrap_v_h_e=last_human_goal_ability,
        ).astype(np.float32)
        # Paper eq. (14): x_h(s) = |G_h| * V_h^e(s, g_h) ** zeta.
        x_h_targets = (self.power_num_goals * v_h_e_targets**self.power_zeta).astype(
            np.float32
        )

        x_h_mask = np.ones(len(x_h_targets), dtype=np.float32)
        if getattr(self, "power_goal_simulator", None) is not None:
            # Model-based X_h targets (paper Section 3.1): simulate the human prior
            # pursuing each possible goal from a few states of this fragment, and
            # train X_h only on those states.
            x_h_mask[:] = 0
            simulated_abilities: Optional[np.ndarray] = None
            if self.power_x_from_v:
                simulated_abilities = np.zeros(
                    (len(x_h_targets), len(self.power_goal_simulator.goals)),
                    dtype=np.float32,
                )
            rollout_states = self.power_x_from_v and self.power_rollout_state_targets
            if rollout_states:
                flat_obs = convert_to_numpy(sample_batch[SampleBatch.OBS])
                rollout_obs = np.zeros_like(flat_obs)
                rollout_abilities = np.zeros(
                    (len(x_h_targets), len(self.power_goal_simulator.goals)),
                    dtype=np.float32,
                )
                rollout_mask = np.zeros(len(x_h_targets), dtype=np.float32)
            num_states = min(self.power_simulated_x_targets, len(x_h_targets))
            offset = np.random.randint(max(1, len(x_h_targets) // max(1, num_states)))
            indices = np.unique(
                (np.linspace(0, len(x_h_targets) - 1, num_states) + offset)
                .astype(int)
                .clip(0, len(x_h_targets) - 1)
            )
            with_robot = getattr(self, "power_simulation_with_robot", False)
            robot_labels: Dict[int, np.ndarray] = {}
            pending_rollout_states: List[Tuple[int, Any, Optional[int]]] = []
            if with_robot:
                # Paper eq. 6: V_h^e is the human prior's chance of reaching each
                # goal with the robot acting under its own pi_r. Simulated for all
                # chosen states at once so the robot's network runs in batches.
                robot_labels = dict(
                    zip(
                        indices,
                        self._simulated_goal_abilities_with_robot(
                            [
                                (world_obs[t], inventory_obs[t], timestep_obs[t])
                                for t in indices
                            ],
                            self._fragment_prev_actions(sample_batch)[indices],
                            [self._steps_left(timestep_obs[t]) for t in indices],
                        ),
                    )
                )
            for t in indices:
                current = MinecraftBlocks(world_obs[t, CURRENT_BLOCKS].shape)
                current.blocks[:] = world_obs[t, CURRENT_BLOCKS]
                current.block_states[:] = world_obs[t, CURRENT_BLOCK_STATES]
                steps_left: Optional[int] = None
                if self.power_simulation_time_aware:
                    # Only count goals the human could still finish before the
                    # episode ends.
                    steps_left = max(
                        0, self.power_episode_horizon - int(np.asarray(timestep_obs[t]))
                    )
                abilities = (
                    robot_labels[t]
                    if with_robot
                    else self._simulated_goal_abilities(current, steps_left)
                )
                x_h_targets[t] = float(
                    (abilities**self.power_goal_simulator.zeta).sum()
                )
                if simulated_abilities is not None:
                    simulated_abilities[t] = abilities
                x_h_mask[t] = 1
                if rollout_states:
                    # Paper Sec. 3.1 learns from states visited by rollouts of the
                    # human prior. The real episodes rarely contain open, nearly
                    # finished houses, so also train on one state from inside a
                    # simulated rollout toward a reachable goal.
                    reachable = np.nonzero(abilities > 0)[0]
                    if len(reachable) == 0:
                        continue
                    goal = self.power_goal_simulator.goals[np.random.choice(reachable)]
                    visited = self.power_goal_simulator.rollout_state(
                        current, goal, steps_left
                    )
                    if visited is None:
                        continue
                    visited_blocks, steps_taken = visited
                    visited_steps_left = (
                        None if steps_left is None else steps_left - steps_taken
                    )
                    visited_world_obs = world_obs[t].copy()
                    visited_world_obs[CURRENT_BLOCKS] = visited_blocks.blocks
                    visited_world_obs[CURRENT_BLOCK_STATES] = (
                        visited_blocks.block_states
                    )
                    visited_timestep = np.asarray(timestep_obs[t]) + steps_taken
                    if with_robot:
                        pending_rollout_states.append(
                            (
                                t,
                                (visited_world_obs, inventory_obs[t], visited_timestep),
                                visited_steps_left,
                            )
                        )
                    else:
                        rollout_abilities[t] = self._simulated_goal_abilities(
                            visited_blocks, visited_steps_left
                        )
                    rollout_obs[t] = np.concatenate(
                        [
                            visited_world_obs.reshape(-1),
                            np.asarray(inventory_obs[t]).reshape(-1),
                            visited_timestep.reshape(-1),
                        ]
                    )
                    rollout_mask[t] = 1
            if pending_rollout_states:
                prev_actions = self._fragment_prev_actions(sample_batch)
                labels = self._simulated_goal_abilities_with_robot(
                    [obs for _, obs, _ in pending_rollout_states],
                    np.array([prev_actions[t] for t, _, _ in pending_rollout_states]),
                    [left for _, _, left in pending_rollout_states],
                )
                for (t, _, _), label in zip(pending_rollout_states, labels):
                    rollout_abilities[t] = label
            if simulated_abilities is not None:
                sample_batch[SIMULATED_GOAL_ABILITIES] = simulated_abilities
            if rollout_states:
                sample_batch[ROLLOUT_STATE_OBS] = rollout_obs
                sample_batch[ROLLOUT_STATE_ABILITIES] = rollout_abilities
                sample_batch[ROLLOUT_STATE_MASK] = rollout_mask

        sample_batch[AGGREGATE_GOAL_ABILITY_MASK] = x_h_mask
        sample_batch[POSSIBLE_GOAL_BLOCKS] = np.repeat(
            target_blocks[None], len(sample_batch), axis=0
        )
        sample_batch[HUMAN_GOAL_ABILITY_TARGETS] = v_h_e_targets
        sample_batch[AGGREGATE_GOAL_ABILITY_TARGETS] = x_h_targets

    def _simulated_goal_abilities(
        self, current: MinecraftBlocks, steps_left: Optional[int]
    ) -> np.ndarray:
        """
        V_h^e(s, g) labels for every pool goal, averaged over
        power_simulated_label_samples simulated human rollouts (each a 0-or-gamma^k
        sample), so the power network trains on less noisy targets.
        """
        assert self.power_goal_simulator is not None
        samples = getattr(self, "power_simulated_label_samples", 1)
        return np.mean(
            [
                self.power_goal_simulator.goal_abilities(current, steps_left)
                for _ in range(samples)
            ],
            axis=0,
        ).astype(np.float32)

    def _steps_left(self, timestep: Any) -> Optional[int]:
        """Steps until the episode ends, with power_simulation_time_aware."""
        if not self.power_simulation_time_aware:
            return None
        return max(0, self.power_episode_horizon - int(np.asarray(timestep)))

    @staticmethod
    def _fragment_prev_actions(sample_batch: SampleBatch) -> np.ndarray:
        """The robot's previous action at each step of a fragment (NOOP at its start)."""
        actions = np.asarray(convert_to_numpy(sample_batch[SampleBatch.ACTIONS]))
        return np.concatenate([[0], actions[:-1]]).astype(actions.dtype)

    def _simulated_goal_abilities_with_robot(
        self,
        obs_list: List[Any],
        prev_actions: np.ndarray,
        steps_left: List[Optional[int]],
    ) -> np.ndarray:
        """
        V_h^e(s, g) labels for every pool goal at each observation, as in paper eq. 6:
        the human prior pursues g while the robot acts under its own pi_r (the
        policy the Q_r targets use, without epsilon exploration), both in this
        worker's env model. Each label averages power_simulated_label_samples
        rollouts, each worth gamma_h^(k-1) if g is first achieved after k steps and
        0 if it isn't achieved within the horizon (or before the episode ends).
        Unlike the human-alone simulation, a goal blocked by bedrock is simulated
        too, since the robot may clear it. All rollouts advance together so the
        robot's network runs in batches. Returns shape (len(obs_list), num_goals).
        """
        sim = self.power_goal_simulator
        assert sim is not None
        self._ensure_enough_envs(1)
        env = self.envs[0]
        env_config = cast(MbagTorchModel, self.model).env_config
        goals = sim.goals
        num_samples = getattr(self, "power_simulated_label_samples", 1)
        values = np.zeros((len(obs_list), len(goals), num_samples), dtype=np.float32)

        keys: List[Tuple[int, int, int]] = []
        current: List[Any] = []
        prev: List[int] = []
        horizons: List[int] = []
        for n, obs in enumerate(obs_list):
            world, inventory, timestep = obs
            left = steps_left[n]
            horizon = sim.horizon if left is None else min(sim.horizon, left)
            for g, goal in enumerate(goals):
                if goal.matches_blocks(
                    world[CURRENT_BLOCKS], world[CURRENT_BLOCK_STATES]
                ):
                    values[n, g] = 1.0
                    continue
                if horizon <= 0:
                    continue
                # The env model reads the goal from the observation (it decides
                # when the episode ends); the robot's network never sees it.
                goal_world = np.array(world, copy=True)
                goal_world[GOAL_BLOCKS] = goal.target.blocks
                goal_world[GOAL_BLOCK_STATES] = goal.target.block_states
                for s in range(num_samples):
                    keys.append((n, g, s))
                    current.append((goal_world, inventory, timestep))
                    prev.append(int(prev_actions[n]))
                    horizons.append(horizon)

        prev_arr = np.array(prev, dtype=np.int64)
        active = np.ones(len(keys), dtype=bool)
        for k in range(1, max(horizons, default=0) + 1):
            indices = np.flatnonzero(active)
            if len(indices) == 0:
                break
            pi_r, _ = self._robot_policy_batch(
                [current[i] for i in indices], prev_arr[indices]
            )
            for row, i in enumerate(indices):
                n, g, s = keys[i]
                goal = goals[g]
                robot_action = int(np.random.choice(len(pi_r[row]), p=pi_r[row]))
                human_probs = MbagActionDistribution.to_flat(
                    env_config,
                    sim.prior.action_distribution(current[i], goal)[None],
                )[0]
                human_probs = human_probs / human_probs.sum()
                human_action = int(np.random.choice(len(human_probs), p=human_probs))
                env.set_state_from_obs(current[i])
                current[i], _, terminated, truncated, _ = env.step(
                    robot_action, other_player_actions=[human_action]
                )
                prev_arr[i] = robot_action
                world = current[i][0]
                if goal.matches_blocks(
                    world[CURRENT_BLOCKS], world[CURRENT_BLOCK_STATES]
                ):
                    values[n, g, s] = self.power_gamma_h ** (k - 1)
                    active[i] = False
                elif terminated or truncated or k >= horizons[i]:
                    active[i] = False
        return values.mean(axis=2)

    def postprocess_trajectory(
        self,
        sample_batch: SampleBatch,
        other_agent_batches: Optional[
            Dict[AgentID, Tuple[PolicyID, Type[TorchPolicy], SampleBatch]]
        ] = None,
        episode: Optional[Episode] = None,
    ):
        with torch.no_grad():
            last_r: float
            terminated = sample_batch[SampleBatch.TERMINATEDS][-1]
            input_dict: Optional[SampleBatch] = None
            if terminated:
                last_r = 0
            else:
                input_dict = sample_batch.get_single_step_input_dict(
                    self.view_requirements, index="last"
                )
                input_dict = SampleBatch(input_dict)
                assert self.model is not None
                self._run_model_on_input_dict(input_dict)
                last_r = self.model.value_function()[0].item()
            rewards = sample_batch[SampleBatch.REWARDS]
            if self.use_power_reward and self.power_value_from_ur:
                # The robot has no extrinsic reward: V_r is the discounted sum of the
                # intrinsic reward U_r the search used, not the environment reward.
                rewards = np.asarray(sample_batch[EXPECTED_REWARDS], dtype=np.float32)
            rewards_plus_v = np.concatenate([rewards, np.array([last_r])])
            discounted_returns = discount_cumsum(rewards_plus_v, self.config["gamma"])[
                :-1
            ].astype(np.float32)
            sample_batch[Postprocessing.VALUE_TARGETS] = discounted_returns

            if self.use_power_reward:
                self._add_power_training_columns(sample_batch, input_dict, terminated)
            if self.power_q_learning:
                self._add_q_learning_columns(sample_batch)

        if other_agent_batches is not None:
            if len(other_agent_batches) > 1:
                raise RuntimeError(
                    "Training with multiple other agents is not supported."
                )
            elif len(other_agent_batches) == 1:
                other_agent_id, (_, _, other_agent_batch) = next(
                    iter(other_agent_batches.items())
                )
                if SampleBatch.ACTION_DIST_INPUTS in other_agent_batch:
                    sample_batch[OTHER_AGENT_ACTION_DIST_INPUTS] = other_agent_batch[
                        SampleBatch.ACTION_DIST_INPUTS
                    ]

                    assert len(sample_batch) == len(other_agent_batch)
                else:
                    logger.warn(
                        f"no action_dist_inputs in sample batch for {other_agent_id}"
                    )
            else:
                pass  # No need to include other agent batch for single player case.

        assert episode is not None
        infos: List[MbagInfoDict] = list(sample_batch[SampleBatch.INFOS][1:])
        agent_index = sample_batch[SampleBatch.AGENT_INDEX][0]
        agent_id = episode.get_agents()[agent_index]
        last_info = cast(MbagInfoDict, episode.last_info_for(agent_id))
        infos.append(last_info)
        sample_batch[OWN_REWARDS] = np.array([info["own_reward"] for info in infos])

        sample_batch[PREV_GOAL_KL_COEFF] = np.full(
            len(sample_batch), self.prev_goal_kl_coeff
        )

        # Remove state_out_* entries from the sample batch since they aren't needed
        # for training and they take up a lot of space.
        for key in list(sample_batch.keys()):
            if key.startswith("state_out_"):
                del sample_batch[key]

        return sample_batch

    def learn_on_batch(self, postprocessed_batch):
        fetches = TorchPolicy.learn_on_batch(self, postprocessed_batch)
        if self.power_q_learning:
            self.power_q_learner_steps += 1
            if (
                self.power_q_target_tau <= 0
                and self.power_q_learner_steps % self.power_q_target_update_interval
                == 0
            ):
                self._sync_q_target_model()
            if self.power_q_buffer_size > 0 and POWER_Q_TARGETS in postprocessed_batch:
                self._add_to_q_buffer(postprocessed_batch)
                if self.global_timestep >= self.power_q_start_steps:
                    fetches.setdefault(LEARNER_STATS_KEY, {}).update(
                        self._train_q_from_buffer()
                    )
        if (
            getattr(self, "power_buffer_size", 0) > 0
            and SIMULATED_GOAL_ABILITIES in postprocessed_batch
        ):
            self._add_to_power_buffer(postprocessed_batch)
            power_stats = self._train_power_network()
            fetches.setdefault(LEARNER_STATS_KEY, {}).update(power_stats)
        if getattr(self, "power_slow_power_tau", 0.0) > 0:
            self._soft_update(
                getattr(self.model, "power_model_slow"),
                getattr(self.model, "power_model").state_dict(),
                self.power_slow_power_tau,
            )
        return fetches

    def _add_to_q_buffer(self, batch: SampleBatch) -> None:
        """Store each (state, action, Q_r target) pair, extra actions included."""
        obs = convert_to_numpy(batch[SampleBatch.OBS])
        actions = convert_to_numpy(batch[SampleBatch.ACTIONS]).astype(int)
        targets = convert_to_numpy(batch[POWER_Q_TARGETS])
        steps = np.arange(len(actions))
        slots = np.zeros(len(actions), dtype=int)
        if POWER_Q_EXTRA_ACTIONS in batch:
            extra_mask = convert_to_numpy(batch[POWER_Q_EXTRA_MASK]) > 0
            extra_steps, extra_slots = np.nonzero(extra_mask)
            steps = np.concatenate([steps, extra_steps])
            slots = np.concatenate([slots, 1 + extra_slots])
            actions = np.concatenate(
                [
                    actions,
                    convert_to_numpy(batch[POWER_Q_EXTRA_ACTIONS])[extra_mask].astype(
                        int
                    ),
                ]
            )
            targets = np.concatenate(
                [targets, convert_to_numpy(batch[POWER_Q_EXTRA_TARGETS])[extra_mask]]
            )
        if self.power_q_buffer is None:
            self.power_q_buffer = {
                # float16 holds the integer-valued observations exactly.
                "obs": np.zeros(
                    (self.power_q_buffer_size,) + obs.shape[1:], np.float16
                ),
                "actions": np.zeros(self.power_q_buffer_size, np.int64),
                "targets": np.zeros(self.power_q_buffer_size, np.float32),
            }
        parts: Dict[str, np.ndarray] = {}
        if POWER_Q_REWARDS in batch:
            # Columns indexed [step, slot]; see POWER_Q_REWARDS.
            columns = {
                "rewards": POWER_Q_REWARDS,
                "boot_obs": POWER_Q_BOOT_OBS,
                "boot_prev": POWER_Q_BOOT_PREV_ACTIONS,
                "boot_discounts": POWER_Q_BOOT_DISCOUNTS,
            }
            if POWER_Q_PATH_OBS in batch:
                columns.update(
                    path_obs=POWER_Q_PATH_OBS,
                    path_prev=POWER_Q_PATH_PREV_ACTIONS,
                    path_discounts=POWER_Q_PATH_DISCOUNTS,
                )
            parts = {
                key: convert_to_numpy(batch[column])[steps, slots]
                for key, column in columns.items()
            }
            for key, values in parts.items():
                if key not in self.power_q_buffer:
                    dtype = np.float16 if key.endswith("_obs") else np.float32
                    self.power_q_buffer[key] = np.zeros(
                        (self.power_q_buffer_size,) + values.shape[1:], dtype
                    )
        for start in range(0, len(steps), self.power_q_buffer_size):
            chunk = slice(start, start + self.power_q_buffer_size)
            indices = (
                self.power_q_buffer_next + np.arange(len(steps[chunk]))
            ) % self.power_q_buffer_size
            self.power_q_buffer["obs"][indices] = obs[steps[chunk]]
            self.power_q_buffer["actions"][indices] = actions[chunk]
            self.power_q_buffer["targets"][indices] = targets[chunk]
            for key, values in parts.items():
                self.power_q_buffer[key][indices] = values[chunk]
            self.power_q_buffer_next = int(indices[-1] + 1) % self.power_q_buffer_size
            self.power_q_buffer_count = min(
                self.power_q_buffer_size, self.power_q_buffer_count + len(indices)
            )

    def _train_q_from_buffer(self) -> Dict[str, float]:
        """A few Q_r steps on random minibatches of replayed (state, action) pairs."""
        assert self.power_q_buffer is not None and self.model is not None
        model = cast(MbagTorchModel, self.model)
        optimizer = self._optimizers[0]
        power_model = getattr(model, "power_model", None)
        power_ids = (
            {id(param) for param in power_model.parameters()} if power_model else set()
        )
        params = [param for param in model.parameters() if id(param) not in power_ids]
        clip = self.config.get("grad_clip")
        batch_size = min(self.power_q_buffer_batch_size, self.power_q_buffer_count)
        losses = []
        if self.power_q_target_tau > 0:
            self.power_q_soft_target_active = True
        model.train()
        for _ in range(self.power_q_buffer_updates):
            indices = np.random.randint(0, self.power_q_buffer_count, batch_size)
            obs = torch.as_tensor(
                self.power_q_buffer["obs"][indices].astype(np.float32),
                device=model.device,
            )
            actions = torch.as_tensor(
                self.power_q_buffer["actions"][indices], device=model.device
            )
            targets = torch.as_tensor(
                self._replayed_q_targets(indices), device=model.device
            )
            model.train()
            model(SampleBatch({SampleBatch.OBS: obs}))
            loss = self._q_r_errors(model, actions[:, None], targets[:, None]).mean()
            if getattr(self, "power_q_clipped", False):
                q2_model = cast(MbagTorchModel, model.q2_model)
                q2_model.train()
                q2_model(SampleBatch({SampleBatch.OBS: obs}))
                loss = (
                    loss
                    + self._q_r_errors(
                        q2_model, actions[:, None], targets[:, None]
                    ).mean()
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(params, clip)
            optimizer.step()
            if self.power_q_target_tau > 0:
                self._soft_update(
                    cast(nn.Module, self.q_target_model),
                    self._q_state_dict(),
                    self.power_q_target_tau,
                )
            losses.append(loss.item())
        return {"q_r_buffer_loss": float(np.mean(losses))}

    def _replayed_q_targets(self, indices: np.ndarray) -> np.ndarray:
        """Q_r targets for buffer entries: as stored, or with
        power_q_recompute_targets, the stored rewards plus a bootstrap from the
        current networks."""
        assert self.power_q_buffer is not None
        if not self.power_q_recompute_targets:
            return self.power_q_buffer["targets"][indices]
        buffer = self.power_q_buffer
        self._ensure_enough_envs(1)
        discounts = buffer["boot_discounts"][indices]
        rewards = buffer["rewards"][indices]
        if "path_obs" in buffer:
            rewards = self._path_rewards(
                buffer["path_obs"][indices],
                buffer["path_prev"][indices],
                buffer["path_discounts"][indices],
            )
        return rewards + discounts * self._bootstrap_values(
            self._unflatten_obs(buffer["boot_obs"][indices]),
            buffer["boot_prev"][indices].astype(int),
            discounts,
        )

    def _unflatten_obs(self, flat_obs: np.ndarray) -> List[Any]:
        """Flattened observations back to the env's (world, inventory, timestep)
        tuples and dtypes."""
        flat_obs = flat_obs.astype(np.float32)
        original_space = getattr(self.obs_space, "original_space", None)
        if original_space is None:
            return list(flat_obs)
        pieces = [
            piece.astype(space.dtype)
            for piece, space in zip(
                restore_original_dimensions(flat_obs, self.obs_space, "numpy"),
                original_space.spaces,
            )
        ]
        return [tuple(piece[i] for piece in pieces) for i in range(len(flat_obs))]

    def _path_rewards(
        self, path_obs: np.ndarray, path_prev: np.ndarray, path_discounts: np.ndarray
    ) -> np.ndarray:
        """sum_k discount_k U_r(s_k) along each stored path, with U_r from the
        current power network (in eval mode)."""
        rows, steps = np.nonzero(path_discounts > 0)
        rewards = np.zeros(len(path_obs), dtype=np.float32)
        if len(rows) == 0:
            return rewards
        with self._eval_mode():
            u_r = self._u_r_batch(
                self._unflatten_obs(path_obs[rows, steps]),
                path_prev[rows, steps].astype(int),
            )
        return np.bincount(
            rows, weights=path_discounts[rows, steps] * u_r, minlength=len(path_obs)
        ).astype(np.float32)

    @contextlib.contextmanager
    def _eval_mode(self):
        """Every module of the live and frozen networks in eval mode, then back."""
        models: List[Optional[nn.Module]] = [
            cast(nn.Module, self.model),
            getattr(self, "q_target_model", None),
        ]
        modes = {
            module: module.training
            for model in models
            if model is not None
            for module in model.modules()
        }
        for module in modes:
            module.eval()
        try:
            yield
        finally:
            for module, mode in modes.items():
                module.training = mode

    def _add_to_power_buffer(self, batch: SampleBatch) -> None:
        mask = convert_to_numpy(batch[AGGREGATE_GOAL_ABILITY_MASK]) > 0
        obs = convert_to_numpy(batch[SampleBatch.OBS])[mask]
        targets = convert_to_numpy(batch[SIMULATED_GOAL_ABILITIES])[mask]
        if ROLLOUT_STATE_MASK in batch:
            rollout_mask = convert_to_numpy(batch[ROLLOUT_STATE_MASK]) > 0
            obs = np.concatenate(
                [obs, convert_to_numpy(batch[ROLLOUT_STATE_OBS])[rollout_mask]]
            )
            targets = np.concatenate(
                [
                    targets,
                    convert_to_numpy(batch[ROLLOUT_STATE_ABILITIES])[rollout_mask],
                ]
            )
        if len(obs) == 0:
            return
        if self.power_buffer_obs is None:
            self.power_buffer_obs = np.zeros(
                (self.power_buffer_size,) + obs.shape[1:], dtype=obs.dtype
            )
            self.power_buffer_targets = np.zeros(
                (self.power_buffer_size,) + targets.shape[1:], dtype=np.float32
            )
        assert self.power_buffer_targets is not None
        for row_obs, row_targets in zip(obs, targets):
            self.power_buffer_obs[self.power_buffer_next] = row_obs
            self.power_buffer_targets[self.power_buffer_next] = row_targets
            self.power_buffer_next = (
                self.power_buffer_next + 1
            ) % self.power_buffer_size
            self.power_buffer_count = min(
                self.power_buffer_count + 1, self.power_buffer_size
            )

    def _train_power_network(self) -> Dict[str, float]:
        """
        A few supervised steps for the separate power network on random
        minibatches of simulated (observation, V_h^e per pool goal) examples.
        """
        assert self.power_buffer_obs is not None
        assert self.power_buffer_targets is not None
        power_model = self.model.power_model
        use_bce = self.config.get("power_v_loss", "mse") == "bce"
        clip = self.config.get("grad_clip")
        losses = []
        batch_size = min(self.power_buffer_batch_size, self.power_buffer_count)
        reachable = np.nonzero(
            self.power_buffer_targets[: self.power_buffer_count].max(axis=1) > 0.01
        )[0]
        unreachable = np.nonzero(
            self.power_buffer_targets[: self.power_buffer_count].max(axis=1) <= 0.01
        )[0]
        balance = (
            self.power_buffer_balance and len(reachable) > 0 and len(unreachable) > 0
        )
        power_model.train()
        for _ in range(self.power_buffer_updates):
            if balance:
                # Most late-build states are dead ends, so without balancing the
                # network learns to rate all late-build states as hopeless.
                indices = np.concatenate(
                    [
                        np.random.choice(reachable, batch_size // 2),
                        np.random.choice(unreachable, batch_size - batch_size // 2),
                    ]
                )
            else:
                indices = np.random.randint(self.power_buffer_count, size=batch_size)
            obs = torch.from_numpy(self.power_buffer_obs[indices]).to(
                power_model.device
            )
            targets = torch.from_numpy(self.power_buffer_targets[indices]).to(
                power_model.device
            )
            power_model({SampleBatch.OBS: obs}, [], None)
            if use_bce:
                loss = F.binary_cross_entropy_with_logits(
                    power_model.goal_set_abilities(logits=True), targets
                )
            else:
                loss = ((power_model.goal_set_abilities() - targets) ** 2).mean()
            self.power_optimizer.zero_grad()
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(power_model.parameters(), clip)
            self.power_optimizer.step()
            losses.append(loss.item())
        return {
            "power_buffer_loss": float(np.mean(losses)),
            "power_buffer_count": float(self.power_buffer_count),
            "power_buffer_reachable_fraction": len(reachable)
            / max(1, self.power_buffer_count),
        }

    def loss(
        self,
        model: ModelV2,
        dist_class: Type[ActionDistribution],
        train_batch: SampleBatch,
    ) -> Union[TensorType, List[TensorType]]:
        assert isinstance(model, MbagTorchModel)

        # Forward pass in model.
        logits, state = model(train_batch)
        values = model.value_function()
        logits, values = torch.squeeze(logits), torch.squeeze(values)
        dist = dist_class(cast(Any, logits), model=model)
        assert isinstance(dist, TorchCategorical)

        # RNN case: Mask away 0-padded chunks at end of time axis.
        if state:
            B = len(train_batch[SampleBatch.SEQ_LENS])  # noqa: N806
            max_seq_len = logits.shape[0] // B
            mask = sequence_mask(
                train_batch[SampleBatch.SEQ_LENS],
                max_seq_len,
                time_major=model.is_time_major(),
            )
            assert isinstance(mask, torch.Tensor)
            mask = torch.reshape(mask, [-1])

        # non-RNN case: No masking.
        else:
            mask = None

        policy_mask: torch.Tensor
        model_mask: torch.Tensor
        if FOR_TRAINING_MODEL in train_batch:
            policy_mask = cast(torch.Tensor, ~train_batch[FOR_TRAINING_MODEL])
            model_mask = cast(torch.Tensor, train_batch[FOR_TRAINING_MODEL])
        else:
            policy_mask = torch.ones_like(values, dtype=torch.bool)
            model_mask = torch.ones_like(values, dtype=torch.bool)
        if mask is not None:
            policy_mask = policy_mask & mask
            model_mask = model_mask & mask
        num_policy = torch.sum(policy_mask)
        num_model = torch.sum(model_mask)

        def reduce_mean_policy(t):
            return torch.sum(t[policy_mask]) / num_policy

        def reduce_mean_model(t):
            return torch.sum(t[model_mask]) / num_model

        # Compute actor and critic losses.
        policy_loss = reduce_mean_policy(
            -torch.sum(train_batch[MCTS_POLICIES] * dist.dist.logits, dim=-1)
        )
        prev_policy_kl = reduce_mean_policy(
            F.kl_div(
                F.log_softmax(dist.dist.logits, dim=1),
                cast(torch.Tensor, train_batch[PRIOR_POLICIES]),
                log_target=False,
                reduction="none",
            ).sum(dim=1)
        )
        if model.value_z_exponent is not None:
            # Value transform: fit the bounded output z to the transformed target.
            value_loss = reduce_mean_policy(
                (
                    torch.squeeze(model.value_function_z())
                    - model.value_to_z(
                        cast(torch.Tensor, train_batch[Postprocessing.VALUE_TARGETS]),
                        model.value_z_exponent,
                    )
                )
                ** 2
            )
        else:
            value_loss = reduce_mean_policy(
                (values - train_batch[Postprocessing.VALUE_TARGETS]) ** 2
            )

        entropy = reduce_mean_policy(dist.entropy())

        # Compute goal prediction loss.
        goal_logits: torch.Tensor = model.goal_predictor()
        world_obs, _, _ = restore_original_dimensions(
            train_batch[SampleBatch.OBS],
            obs_space=self.observation_space,
            tensorlib=torch,
        )
        goal = world_obs[:, GOAL_BLOCKS].long()
        ce = nn.CrossEntropyLoss(reduction="none")
        goal_ce: torch.Tensor = ce(goal_logits, goal)
        goal_loss = reduce_mean_model(goal_ce.flatten(start_dim=1).mean(dim=1))

        unplaced_blocks = (goal != MinecraftBlocks.AIR) & (
            world_obs[:, CURRENT_BLOCKS] == MinecraftBlocks.AIR
        )
        unplaced_blocks_goal_loss = goal_ce[unplaced_blocks].mean()

        prev_goal_kl: torch.Tensor = torch.tensor(0.0, device=policy_loss.device)
        weighted_prev_goal_kl: torch.Tensor = torch.tensor(
            0.0, device=policy_loss.device
        )
        if GOAL_LOGITS in train_batch:
            prev_goal_logits = cast(torch.Tensor, train_batch[GOAL_LOGITS])
            prev_goal_logits = prev_goal_logits.permute(0, 2, 3, 4, 1).flatten(
                end_dim=3
            )
            flat_goal_logits = goal_logits.permute(0, 2, 3, 4, 1).flatten(end_dim=3)
            prev_goal_kl = (
                F.kl_div(
                    F.log_softmax(flat_goal_logits, dim=1),
                    F.log_softmax(prev_goal_logits, dim=1),
                    reduction="none",
                    log_target=True,
                )
                .sum(dim=1)
                .reshape_as(goal_ce)
                .flatten(start_dim=1)
                .mean(dim=1)
            )
            weighted_prev_goal_kl = prev_goal_kl * cast(
                torch.Tensor, train_batch[PREV_GOAL_KL_COEFF]
            )
            prev_goal_kl = reduce_mean_model(prev_goal_kl)
            weighted_prev_goal_kl = reduce_mean_model(weighted_prev_goal_kl)

        # Compute human-power (empowerment) objective losses: TD regressions
        # for V_h^e and X_h against the Monte Carlo targets computed in
        # postprocess_trajectory (see mbag.rllib.alpha_zero.power). Absent
        # (POSSIBLE_GOAL_BLOCKS not in train_batch) whenever use_power_reward
        # is False, so this is a no-op for the CIRL/assistance-games objective.
        human_goal_ability_loss: torch.Tensor = torch.tensor(
            0.0, device=policy_loss.device
        )
        aggregate_goal_ability_loss: torch.Tensor = torch.tensor(
            0.0, device=policy_loss.device
        )
        x_h_stats = {
            name: torch.tensor(0.0, device=policy_loss.device)
            for name in [
                "x_h_pred_min",
                "x_h_pred_mean",
                "x_h_target_mean",
                "x_h_target_max",
                "u_r_min",
            ]
        }
        if POSSIBLE_GOAL_BLOCKS in train_batch:
            power_net = getattr(model, "power_model", None)
            if power_net is not None:
                power_net(train_batch)  # Its own forward pass, with gradients.
            else:
                power_net = model
            predicted_v_h_e = power_net.human_goal_ability(
                cast(torch.Tensor, train_batch[POSSIBLE_GOAL_BLOCKS])
            )
            human_goal_ability_loss = reduce_mean_model(
                (predicted_v_h_e - train_batch[HUMAN_GOAL_ABILITY_TARGETS]) ** 2
            )

            if SIMULATED_GOAL_ABILITIES in train_batch:
                # power_x_from_v: train V_h^e on the simulated values for every pool
                # goal at the simulated states; X_h is then computed from V_h^e
                # (paper eq. 7), so there is no separate aggregate head to train.
                sim_mask = cast(torch.Tensor, train_batch[AGGREGATE_GOAL_ABILITY_MASK])
                sim_targets = cast(torch.Tensor, train_batch[SIMULATED_GOAL_ABILITIES])
                if self.config.get("power_v_loss", "mse") == "bce":
                    # V_h^e is a probability: cross-entropy on the logits keeps a
                    # useful gradient even when predictions are near 0 or 1, unlike
                    # squared error through a sigmoid.
                    sim_error = F.binary_cross_entropy_with_logits(
                        power_net.goal_set_abilities(logits=True),
                        sim_targets,
                        reduction="none",
                    ).mean(dim=1)
                else:
                    sim_error = (
                        (power_net.goal_set_abilities() - sim_targets) ** 2
                    ).mean(dim=1)
                human_goal_ability_loss = reduce_mean_model(
                    sim_mask * sim_error
                ) / reduce_mean_model(sim_mask).clamp(min=1e-8)

            predicted_x_h = power_net.aggregate_goal_ability()
            x_h_squared_error = (
                predicted_x_h - train_batch[AGGREGATE_GOAL_ABILITY_TARGETS]
            ) ** 2
            if SIMULATED_GOAL_ABILITIES in train_batch:
                # X_h is derived from V_h^e, which is trained above; keep the X_h
                # error for logging only.
                x_h_mask = cast(torch.Tensor, train_batch[AGGREGATE_GOAL_ABILITY_MASK])
                aggregate_goal_ability_loss = (
                    reduce_mean_model(x_h_mask * x_h_squared_error)
                    / reduce_mean_model(x_h_mask).clamp(min=1e-8)
                ).detach()
            elif AGGREGATE_GOAL_ABILITY_MASK in train_batch:
                # Only states with an X_h target count (see power_simulated_x_targets).
                x_h_mask = cast(torch.Tensor, train_batch[AGGREGATE_GOAL_ABILITY_MASK])
                aggregate_goal_ability_loss = reduce_mean_model(
                    x_h_mask * x_h_squared_error
                ) / reduce_mean_model(x_h_mask).clamp(min=1e-8)
            else:
                aggregate_goal_ability_loss = reduce_mean_model(x_h_squared_error)

            # Diagnostics only: how small X_h gets, since U_r = -(X_h^-xi)^eta
            # blows up as X_h -> 0.
            x_h_targets = cast(
                torch.Tensor, train_batch[AGGREGATE_GOAL_ABILITY_TARGETS]
            )
            x_h_stats = {
                "x_h_pred_min": predicted_x_h.min().detach(),
                "x_h_pred_mean": predicted_x_h.mean().detach(),
                "x_h_target_mean": x_h_targets.mean().detach(),
                "x_h_target_max": x_h_targets.max().detach(),
                "u_r_min": (
                    -(
                        (
                            (predicted_x_h.min().detach() + self.mcts.power_x_epsilon)
                            ** (-self.mcts.power_xi)
                        )
                        ** self.mcts.power_eta
                    )
                ),
            }

        robot_value_loss, entropy_coeff = self._robot_value_loss(
            model, train_batch, value_loss, reduce_mean_policy
        )

        # With a power buffer, the power network is trained only from the buffer
        # (in learn_on_batch); its losses here are for logging.
        power_loss_weight = 0.0 if getattr(self, "power_buffer_size", 0) > 0 else 1.0

        # Compute total loss.
        total_loss: torch.Tensor = (
            robot_value_loss
            + self.config["goal_loss_coeff"] * goal_loss
            + weighted_prev_goal_kl
            + power_loss_weight
            * (
                self.human_goal_ability_loss_coeff * human_goal_ability_loss
                + self.aggregate_goal_ability_loss_coeff * aggregate_goal_ability_loss
            )
            - entropy_coeff * entropy
        )
        if not self.config["pretrain"] and not self.power_q_learning:
            total_loss = (
                total_loss
                + self.config["policy_loss_coeff"] * policy_loss
                + self.config["prev_policy_kl_coeff"] * prev_policy_kl
            )

        if isinstance(model, OtherAgentActionPredictorMixin):
            # Compute other agent action prediction loss.
            predicted_other_agent_action_dist = dist_class(
                cast(Any, model.predict_other_agent_action()),
                model=model,
            )
            other_agent_action_dist_inputs = train_batch[OTHER_AGENT_ACTION_DIST_INPUTS]
            # Get rid of -inf action dist inputs to avoid numeric issues with
            # KL divergence.
            other_agent_action_dist_inputs[
                other_agent_action_dist_inputs == -np.inf
            ] = -1e4
            actual_other_agent_action_dist = dist_class(
                other_agent_action_dist_inputs,  # type: ignore
                model=model,
            )
            other_agent_action_predictor_loss = reduce_mean_model(
                actual_other_agent_action_dist.kl(predicted_other_agent_action_dist)
            )

            model.tower_stats["other_agent_action_predictor_loss"] = (
                other_agent_action_predictor_loss.detach()
            )
            total_loss = (
                total_loss
                + self.config["other_agent_action_predictor_loss_coeff"]
                * other_agent_action_predictor_loss
            )

        # KL regularization.
        if ANCHOR_POLICY_ACTION_DIST_INPUTS in train_batch:
            action_dist = dist_class(cast(Any, logits), model)
            anchor_policy_action_dist_inputs = train_batch[
                ANCHOR_POLICY_ACTION_DIST_INPUTS
            ]
            anchor_policy_action_dist = dist_class(
                cast(Any, anchor_policy_action_dist_inputs), model
            )

            anchor_policy_kl = reduce_mean_policy(
                action_dist.kl(anchor_policy_action_dist)
            )
            model.tower_stats["anchor_policy_kl"] = anchor_policy_kl.detach()
            total_loss = (
                total_loss + self.config["anchor_policy_kl_coeff"] * anchor_policy_kl
            )

        model.tower_stats["total_loss"] = total_loss.detach()
        model.tower_stats["policy_loss"] = policy_loss.detach()
        model.tower_stats["prev_policy_kl"] = prev_policy_kl.detach()
        model.tower_stats["vf_loss"] = value_loss.detach()
        model.tower_stats["vf_explained_var"] = cast(
            torch.Tensor,
            explained_variance(train_batch[Postprocessing.VALUE_TARGETS], values),
        ).detach()
        model.tower_stats["goal_loss"] = goal_loss.detach()
        model.tower_stats["prev_goal_kl"] = prev_goal_kl.detach()
        model.tower_stats["weighted_prev_goal_kl"] = weighted_prev_goal_kl.detach()
        model.tower_stats["unplaced_blocks_goal_loss"] = (
            unplaced_blocks_goal_loss.detach()
        )
        model.tower_stats["entropy"] = entropy.detach()
        model.tower_stats["human_goal_ability_loss"] = human_goal_ability_loss.detach()
        model.tower_stats["aggregate_goal_ability_loss"] = (
            aggregate_goal_ability_loss.detach()
        )
        for name, value in x_h_stats.items():
            model.tower_stats[name] = value

        return total_loss

    def optimizer(self):
        optimizers = super().optimizer()
        power_model = getattr(getattr(self, "model", None), "power_model", None)
        if power_model is None:
            return optimizers
        optimizers = force_list(optimizers)
        main_optimizer = optimizers[0]
        power_ids = {id(param) for param in power_model.parameters()}
        main_params = [
            param for param in self.model.parameters() if id(param) not in power_ids
        ]
        # Separate parameter groups are clipped separately (apply_grad_clipping), so
        # large value-loss gradients can't shrink the power network's updates.
        power_lr = main_optimizer.defaults["lr"] * self._power_lr_scale()
        split_optimizer = type(main_optimizer)(
            [
                {"params": main_params},
                {"params": list(power_model.parameters()), "lr": power_lr},
            ],
            **main_optimizer.defaults,
        )
        logger.info(f"separate power network: learning rate {power_lr}")
        return [split_optimizer] + optimizers[1:]

    def _power_lr_scale(self) -> float:
        config = getattr(self, "config", None) or {}
        return float(config.get("power_lr_scale", 1.0))

    def extra_grad_process(self, optimizer, loss):
        return apply_grad_clipping(self, optimizer, loss)

    def extra_grad_info(self, train_batch: SampleBatch):
        grad_info: Dict[str, TensorType] = {
            "entropy_coeff": self.entropy_coeff,
            "cur_lr": self.cur_lr,
            "mcts/temperature": self.mcts.temperature,
        }
        for metric in [
            "total_loss",
            "policy_loss",
            "prev_policy_kl",
            "vf_loss",
            "vf_explained_var",
            "goal_loss",
            "prev_goal_kl",
            "weighted_prev_goal_kl",
            "unplaced_blocks_goal_loss",
            "entropy",
            "human_goal_ability_loss",
            "aggregate_goal_ability_loss",
            "x_h_pred_min",
            "x_h_pred_mean",
            "x_h_target_mean",
            "x_h_target_max",
            "u_r_min",
            "other_agent_action_predictor_loss",
            "anchor_policy_kl",
            "q_r_loss",
            "q_r_mean",
            "q_r_target_mean",
            "u_r_next_mean",
            "q_r_extra_target_mean",
            "q2_r_loss",
            "q2_r_mean",
        ]:
            try:
                grad_info[metric] = torch.mean(
                    torch.stack(cast(List[torch.Tensor], self.get_tower_stats(metric)))
                )
            except AssertionError:
                pass
        if self.power_q_learning:
            grad_info["beta_r"], grad_info["epsilon_r"] = self._q_learning_schedule()
        return convert_to_numpy(grad_info)

    def on_global_var_update(self, global_vars):
        super().on_global_var_update(global_vars)

        if getattr(self.model, "power_model", None) is not None:
            # A learning rate schedule resets every parameter group to cur_lr;
            # keep the power network's group at its scaled rate.
            for optimizer in self._optimizers:
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = (
                        self.cur_lr * self._power_lr_scale()
                    )

        if self._training:
            self.global_timestep_for_envs = global_vars["timestep"]
        for env in self.envs:
            unwrap_mbag_env(env).update_global_timestep(self.global_timestep_for_envs)

        self.prev_goal_kl_coeff = self._prev_goal_kl_coeff_schedule.value(
            global_vars["timestep"]
        )
