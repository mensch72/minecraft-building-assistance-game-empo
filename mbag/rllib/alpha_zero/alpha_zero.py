import logging
from typing import Dict, List, Mapping, Optional, Tuple, cast

import numpy as np
from ray.rllib.algorithms.algorithm_config import NotProvided
from ray.rllib.algorithms.alpha_zero.alpha_zero import AlphaZero, AlphaZeroConfig
from ray.rllib.evaluation import SampleBatch
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.execution.rollout_ops import synchronous_parallel_sample
from ray.rllib.execution.train_ops import multi_gpu_train_one_step, train_one_step
from ray.rllib.models.modelv2 import restore_original_dimensions
from ray.rllib.policy.policy import Policy
from ray.rllib.policy.sample_batch import MultiAgentBatch, concat_samples
from ray.rllib.utils.from_config import from_config
from ray.rllib.utils.metrics import (
    NUM_AGENT_STEPS_SAMPLED,
    NUM_ENV_STEPS_SAMPLED,
    SAMPLE_TIMER,
    SYNCH_WORKER_WEIGHTS_TIMER,
)
from ray.rllib.utils.replay_buffers import ReplayBuffer, StorageUnit
from ray.rllib.utils.sgd import minibatches
from ray.rllib.utils.typing import PolicyID, ResultDict, SampleBatchType
from ray.tune.registry import register_trainable

from mbag.environment.blocks import MinecraftBlocks
from mbag.environment.types import CURRENT_BLOCKS, GOAL_BLOCKS

from ..kl_regularization import KLRegularizationMixin
from .alpha_zero_policy import (
    EXPECTED_OWN_REWARDS,
    EXPECTED_REWARDS,
    FOR_TRAINING_MODEL,
    GOAL_LOGITS,
    OWN_REWARDS,
    VALUE_ESTIMATES,
    MbagAlphaZeroPolicy,
)
from .replay_buffer import PartialReplayBuffer

logger = logging.getLogger(__name__)


def _mean_or_zero(total: float, count: int) -> float:
    if count <= 0:
        return 0.0
    return total / count


class MbagAlphaZeroConfig(AlphaZeroConfig):
    def __init__(self, algo_class=None):
        super().__init__(algo_class)

        self.use_model_replay_buffer = False
        self.model_replay_buffer_config: dict = {
            "type": "MultiAgentReplayBuffer",
            "capacity": 1_000,
            "storage_unit": StorageUnit.SEQUENCES,
            "underlying_buffer_config": {
                "type": PartialReplayBuffer,
                "storage_probability": 0.1,
            },
        }
        self.model_train_batch_size: int = self.train_batch_size
        self.mcts_batch_size: Optional[int] = None
        self.sample_batch_size = 1000
        self.sample_freq = 1
        self.policy_loss_coeff = 1.0
        self.prev_policy_kl_coeff = 0.0
        self.vf_loss_coeff = 1.0
        self.other_agent_action_predictor_loss_coeff = 1.0
        self.goal_loss_coeff = 1.0
        self.prev_goal_kl_coeff = 0.0
        self.entropy_coeff = 0
        self.entropy_coeff_schedule = 0
        self.use_critic = True
        self.use_goal_predictor = True
        self.use_other_agent_action_predictor = True
        self.expected_own_reward_scale = 1.0
        self.expected_reward_shift = 0.0
        # Human-power (empowerment) objective (see mbag.rllib.alpha_zero.power),
        # an alternative to the assistance-games/CIRL objective above -- set
        # use_power_reward=True (and use_goal_predictor=False, and
        # use_power_heads=True in the model config) to switch to it. Both
        # objectives remain independently runnable; see the
        # empowerment_assistant named config alongside assistancezero_assistant
        # in mbag/scripts/train_configs.py.
        self.use_power_reward = False
        self.power_xi = 1.0
        """Inter-human inequality aversion exponent (xi) in U_r's Pigou-Dalton
        aggregation; irrelevant with a single human (MBAG's standard setup)."""
        self.power_eta = 1.0
        """Intertemporal inequality aversion exponent (eta) in U_r = -y^eta."""
        self.power_gamma_h = 0.99
        """Human's discount factor, used in V_h^e's TD targets."""
        self.power_zeta = 2.0
        """Risk/reliability aversion exponent (zeta) in X_h = E_g[V_h^e^zeta]."""
        self.power_beta_h = 10.0
        self.power_value_from_ur = False
        """If True, V_r is trained on the discounted sum of the intrinsic reward
        U_r (the model-based EXPECTED_REWARDS) instead of the environment reward. The
        paper's robot has no extrinsic reward."""
        self.power_rollout_goal = False
        """If True, V_h^e/X_h targets use the goal the human is pursuing in the
        rollout (the episode's goal), as in the paper's Phase 2, instead of an
        independently sampled possible goal."""
        self.power_num_goals = 1
        """|G_h|: X_h targets are |G_h| * V_h^e ** zeta (paper eq. 14)."""
        self.power_x_epsilon = 0.0
        """Paper's epsilon_X (Appendix H.1): added to X_h before taking the -xi
        power in U_r, which keeps U_r bounded when X_h is near 0."""
        self.power_goal_predicate = "exact"
        """When a possible goal counts as achieved: "exact" (the whole world matches
        the goal structure) or "lenient" (every cell the structure needs holds the
        right block; the rest of the world is ignored)."""
        self.power_simulated_x_targets = 0
        """If > 0, train X_h on model-based targets: simulate the human prior
        pursuing each pool goal from this many states per trajectory fragment
        (paper Section 3.1). Requires a goal pool."""
        self.power_simulation_horizon = 80
        """Steps per simulated human rollout for power_simulated_x_targets."""
        self.power_prior_respects_abilities = False
        self.power_x_from_v = False
        self.power_separate_network = False
        self.power_lr_scale = 1.0
        self.power_v_loss = "mse"
        self.power_simulation_time_aware = False
        self.power_simulation_with_robot = False
        """Simulate V_h^e labels with the robot acting under its own pi_r next to the
        human prior (paper eq. 6), instead of the human alone."""
        self.power_value_transform = False
        """Predict V_r through a bounded output z in (0, 1) with
        V_r = -(z^-(eta*xi) - 1), and train the value head on z (adapted from
        empo's z-space value transform)."""
        self.power_buffer_size = 0
        """If > 0, keep this many simulated (observation, V_h^e per pool goal)
        examples and train the separate power network on them with its own
        optimizer (requires power_separate_network and power_x_from_v)."""
        self.power_buffer_updates = 5
        """Power-network update steps per learner minibatch."""
        self.power_buffer_batch_size = 64
        self.power_buffer_balance = False
        self.power_rollout_state_targets = False
        self.power_simulated_label_samples = 1
        """Simulated human rollouts averaged per V_h^e(s, g) training label (1 = a
        single 0-or-gamma^k sample). More samples give less noisy labels."""
        self.power_robot_policy = "mcts"
        """How the robot picks actions: "mcts" (tree search) or "q_learning" (the
        paper's learned Q_r with the soft power-law policy
        pi_r(a) propto (-Q_r(s, a))^-beta_r, no search)."""
        self.power_beta_r = 10.0
        """Exponent of the soft power-law policy (power_robot_policy="q_learning")."""
        self.power_beta_r_warmup_steps = 0
        """Timesteps with beta_r = 0 (a uniformly random robot) before the ramp-up, as
        in empo's warm-up."""
        self.power_beta_r_rampup_steps = 0
        """If > 0, ramp beta_r from 0 up with empo's sigmoid over this many timesteps
        after power_beta_r_warmup_steps."""
        self.power_q_n_step = 1
        """With power_q_human_model="prior", the Q_r target for the action taken
        sums simulated power rewards over this many steps before bootstrapping
        (empo's q_r_target_mode="n_step"), sampling the human from the prior and the
        robot from pi_r after the first step."""
        self.power_q_n_step_extras = False
        """Also use the power_q_n_step targets for the power_q_extra_actions, rather
        than one-step targets."""
        self.power_q_init = None
        """Initial Q_r for every action (e.g. -300; needs power_q_z_space off). A
        pessimistic start keeps actions the robot has never tried from looking
        accidentally good. None leaves the network's own initial values."""
        self.power_q_relative_margin = None
        """If set, Q_r of every move is written as Q_r of NOOP in the same state plus
        a learned difference that starts at this margin (in head-output units; about
        margin * |Q_r| while |Q_r| < power_q_scale, e.g. 0.1 starts moves about 10%
        below NOOP), instead of
        every move starting at the same fixed value. Untried moves then start a
        little worse than doing nothing at whatever scale the values have."""
        self.power_q_scale = 1.0
        """Q_r = -power_q_scale * softplus(head + offset), so a head output change of
        about 1 moves Q_r by about this much (used with power_q_init)."""
        self.power_q_extra_actions = 0
        """With power_q_human_model="prior", also train Q_r on this many other robot
        actions per state (NOOP, the actions pi_r rates highest, and random valid
        ones), not only the action taken, each with the same prior-averaged target."""
        self.power_q_extra_fraction = 1.0
        """Fraction of states that get the power_q_extra_actions."""
        self.power_q_extra_by_type = False
        """Spread the extra actions evenly over action types (NOOP, place, break,
        ...): each type's pi_r favourite first, then random ones of that type."""
        self.power_q_buffer_size = 0
        """If > 0, keep this many recent (state, action, Q_r target) examples and
        take power_q_buffer_updates extra Q_r steps on them per learner minibatch.
        Targets are stored as computed, not recomputed with the newest network."""
        self.power_q_buffer_updates = 0
        self.power_q_buffer_batch_size = 256
        self.power_q_recompute_targets = False
        """With power_q_buffer_size > 0, store each example's simulated rewards and
        the state it bootstraps from, and recompute the bootstrap E_pi_r Q_r(s_n, .)
        with the current networks every time the example is replayed (standard
        n-step Q-learning), instead of keeping the target computed at collection."""
        self.power_q_recompute_rewards = False
        """With power_q_recompute_targets, also store every state along each
        example's simulated path and recompute its U_r with the current power
        network on replay, so no part of a replayed target is out of date."""
        self.power_q_target_tau = 0.0
        """If > 0, the frozen Q_r copy used for bootstrapping trails the live network
        smoothly instead of being replaced in jumps: after every Q_r update it moves
        this fraction of the way toward the live weights (Polyak averaging). Needs
        power_q_recompute_targets, so that all targets come from the learner's copy."""
        self.power_slow_power_tau = 0.0
        """If > 0, Q_r reads U_r and its V_h^e input features from a slowly trailing
        copy of the power network, which moves this fraction of the way toward the
        live power network once per training iteration. The live power network
        keeps learning at its usual rate; Q_r just sees a smoothed version of it."""
        self.power_q_prior_target_sync_steps = 0
        """If > 0, simulated-prior Q_r targets use a frozen copy of the network that is
        refreshed every this many timesteps, instead of the latest weights."""
        self.power_q_double = False
        """Double Q-learning for the simulated-prior targets: pi_r(s') comes from the
        latest network and Q_r(s', .) from a frozen copy one refresh period behind
        (needs power_q_prior_target_sync_steps > 0), reducing overestimation."""
        self.power_q_clipped = False
        """Clipped double Q-learning: a second, independently initialized Q_r network
        is trained on the same targets, and targets bootstrap from the smaller of
        the two (frozen) networks' Q_r(s', a'). The robot still acts with the first."""
        self.power_q_clipped_policy = False
        """With power_q_clipped: the robot acts (and pi_r in the targets is computed)
        with the smaller of the two networks' Q_r, rather than the first network's."""
        self.power_q_power_features = False
        """Feed the separate power network's V_h^e for every pool goal into the Q_r
        action head (needs power_separate_network and power_x_from_v), so Q_r can
        see when a goal has become impossible."""
        self.power_q_z_space = False
        """Predict Q_r in empo's z-space: z = sigmoid(head) in (0, 1) and
        Q_r = -(z^-(eta * xi) - 1), as power_value_transform does for V_r."""
        self.power_q_z_loss = False
        """With power_q_z_space, compute the Q_r loss on z rather than on Q_r (empo's
        use_z_based_loss; empo's default is the loss on Q_r)."""
        self.power_q_start_steps = 0
        """Timesteps before Q_r starts training, so the power network (and so U_r)
        trains alone first, as in empo's staged warm-up."""
        self.power_q_target_update_interval = 100
        """Learner steps between Q_r target network syncs (power_q_human_model="real")."""
        self.power_q_human_model = "prior"
        """Where the human's next move in the Q_r target comes from: "prior" (the
        paper: the human prior averaged over the goal pool, replayed in the env model)
        or "real" (the move the real human made in the episode)."""
        self.power_q_prior_mass = 0.99
        """With power_q_human_model="prior", keep the most likely human moves that
        cover this much of the prior's probability."""
        self.power_epsilon_r_start = 1.0
        self.power_epsilon_r_end = 0.01
        self.power_epsilon_r_decay_steps = 10000
        """Robot exploration rate for q_learning: a random valid action with
        probability epsilon, decayed linearly from start to end over this many
        timesteps."""
        """Also train the power network on one state from inside the simulated human
        rollouts per simulated state (paper Sec. 3.1), so it sees nearly finished
        houses that real episodes rarely contain."""
        """Draw half of each power-network minibatch from buffer examples where
        some goal is still reachable (simulated V_h^e > 0.01 for some goal)."""
        """Stop simulated human rollouts at the episode's end (horizon minus the
        current timestep), so goals that can't be finished in time count as
        unreachable."""
        """Loss for the simulated V_h^e targets (power_x_from_v): "mse" or "bce"
        (cross-entropy on the logits)."""
        """Learning rate of the separate power network, as a multiple of lr
        (only with power_separate_network)."""
        """Use a separate copy of the model (own embedding, backbone, heads and
        gradient clipping) for V_h^e and X_h, as the paper uses separate networks."""
        """Compute X_h from the V_h^e head over the goal pool (paper eq. 7), with
        V_h^e trained on simulated values for every pool goal. Requires
        power_simulated_x_targets > 0."""
        """Make the human prior skip actions the human can't take (breaking
        bedrock) and, with the lenient goal rule, cells the goal doesn't need."""
        self.power_progress_baseline = False
        self.power_progress_kind = "progress"
        """Which baseline power_progress_baseline uses: "progress" (correct minus
        wrong blocks) or "steps" (gamma_h ** steps still needed, 0 if bedrock blocks
        a needed cell; meant for the lenient goal rule). See power.progress."""
        """If True, X_h is predicted on top of a progress-toward-the-goal-pool
        baseline (requires a fixed goal pool; see
        mbag.rllib.alpha_zero.power.progress)."""
        """Inverse temperature of the heuristic human policy prior used to
        simulate the human during MCTS tree search (see
        HeuristicMbagHumanPolicyPrior)."""
        self.human_goal_ability_loss_coeff = 1.0
        self.aggregate_goal_ability_loss_coeff = 1.0
        self.use_replay_buffer = True
        self.num_steps_sampled_before_learning_starts: int = 0
        self.anchor_policy_mapping: Mapping[PolicyID, PolicyID] = {}
        self.anchor_policy_kl_coeff = 0.0
        self.pretrain = False
        self.player_index: Optional[int] = None
        self.strict_mode = False

        del self.vf_share_layers

    def training(  # noqa: C901
        self,
        *args,
        use_model_replay_buffer=NotProvided,
        model_replay_buffer_config=NotProvided,
        model_train_batch_size=NotProvided,
        mcts_batch_size=NotProvided,
        sample_freq=NotProvided,
        sample_batch_size=NotProvided,
        policy_loss_coeff=NotProvided,
        prev_policy_kl_coeff=NotProvided,
        vf_loss_coeff=NotProvided,
        other_agent_action_predictor_loss_coeff=NotProvided,
        goal_loss_coeff=NotProvided,
        prev_goal_kl_coeff=NotProvided,
        prev_goal_kl_coeff_schedule=NotProvided,
        entropy_coeff=NotProvided,
        entropy_coeff_schedule=NotProvided,
        use_critic=NotProvided,
        use_goal_predictor=NotProvided,
        use_other_agent_action_predictor=NotProvided,
        expected_own_reward_scale=NotProvided,
        expected_reward_shift=NotProvided,
        use_power_reward=NotProvided,
        power_xi=NotProvided,
        power_eta=NotProvided,
        power_gamma_h=NotProvided,
        power_zeta=NotProvided,
        power_beta_h=NotProvided,
        power_value_from_ur=NotProvided,
        power_rollout_goal=NotProvided,
        power_num_goals=NotProvided,
        power_x_epsilon=NotProvided,
        power_goal_predicate=NotProvided,
        power_simulated_x_targets=NotProvided,
        power_simulation_horizon=NotProvided,
        power_prior_respects_abilities=NotProvided,
        power_x_from_v=NotProvided,
        power_separate_network=NotProvided,
        power_lr_scale=NotProvided,
        power_v_loss=NotProvided,
        power_simulation_time_aware=NotProvided,
        power_simulation_with_robot=NotProvided,
        power_value_transform=NotProvided,
        power_buffer_size=NotProvided,
        power_buffer_updates=NotProvided,
        power_buffer_batch_size=NotProvided,
        power_buffer_balance=NotProvided,
        power_rollout_state_targets=NotProvided,
        power_simulated_label_samples=NotProvided,
        power_robot_policy=NotProvided,
        power_beta_r=NotProvided,
        power_beta_r_warmup_steps=NotProvided,
        power_beta_r_rampup_steps=NotProvided,
        power_q_start_steps=NotProvided,
        power_q_n_step=NotProvided,
        power_q_n_step_extras=NotProvided,
        power_q_init=NotProvided,
        power_q_relative_margin=NotProvided,
        power_q_scale=NotProvided,
        power_q_extra_actions=NotProvided,
        power_q_extra_fraction=NotProvided,
        power_q_extra_by_type=NotProvided,
        power_q_buffer_size=NotProvided,
        power_q_buffer_updates=NotProvided,
        power_q_buffer_batch_size=NotProvided,
        power_q_recompute_targets=NotProvided,
        power_q_recompute_rewards=NotProvided,
        power_q_target_tau=NotProvided,
        power_slow_power_tau=NotProvided,
        power_q_prior_target_sync_steps=NotProvided,
        power_q_double=NotProvided,
        power_q_clipped=NotProvided,
        power_q_clipped_policy=NotProvided,
        power_q_power_features=NotProvided,
        power_q_z_space=NotProvided,
        power_q_z_loss=NotProvided,
        power_q_target_update_interval=NotProvided,
        power_q_human_model=NotProvided,
        power_q_prior_mass=NotProvided,
        power_epsilon_r_start=NotProvided,
        power_epsilon_r_end=NotProvided,
        power_epsilon_r_decay_steps=NotProvided,
        power_progress_baseline=NotProvided,
        power_progress_kind=NotProvided,
        human_goal_ability_loss_coeff=NotProvided,
        aggregate_goal_ability_loss_coeff=NotProvided,
        use_replay_buffer=NotProvided,
        num_steps_sampled_before_learning_starts=NotProvided,
        anchor_policy_mapping=NotProvided,
        anchor_policy_kl_coeff=NotProvided,
        pretrain=NotProvided,
        player_index=NotProvided,
        _strict_mode=NotProvided,
        **kwargs,
    ):
        """
        Set training parameters.
        Args:
            use_model_replay_buffer (bool): Whether to use a separate training buffer
                to train the model parts of the network (i.e., goal and other agent
                action prediction).
            model_replay_buffer_config (dict): Config for the model replay buffer.
            model_train_batch_size (int): Number of samples to include in each
                training batch from the model replay buffer.
            mcts_batch_size (int): Number of environments to run MCTS over in parallel.
                If there are more environments than this, then they will be split into
                batches of this size. If None, then this will be set to the number of
                environments.
            sample_freq (int): If > 1, then only sample new data every `sample_freq`
                iterations.
            sample_batch_size (int): Number of samples to include in each
                training batch.
            policy_loss_coeff (float): Coefficient of the policy loss.
            prev_policy_kl_coeff (float): Coefficient between the KL of the previous
                and current policy network output during training.
            vf_loss_coeff (float): Coefficient of the value function loss.
            other_agent_action_predictor_loss_coeff (float): Coefficient of the
                other agent action predictor loss.
            goal_loss_coeff (float): Coefficient of the goal predictor loss.
            prev_goal_kl_coeff (float): Coefficient between the KL of the previous
                goal predictions and the current goal predictions during training
                (encourages stability of goal predictions).
            prev_goal_kl_coeff_schedule (float): Schedule for the previous goal KL
                coefficient.
            entropy_coeff (float): Coefficient of the entropy loss.
            entropy_coeff_schedule (float): Schedule for the entropy
                coefficient.
            use_critic (bool): Whether to use a critic.
            use_goal_predictor (bool): Whether to use a goal predictor.
            use_other_agent_action_predictor (bool): Whether to use an other agent
                action predictor. If False and there are two agents, then always
                predicts NOOPs for the other player.
            expected_own_reward_scale (float): The expected own reward is scaled by
                this value before being used for planning.
            expected_reward_shift (float): The expected reward is shifted by this
                value before being used for planning.
            use_power_reward (bool): Whether to use the human-power (empowerment)
                objective's U_r-based MCTS reward instead of the CIRL
                belief-weighted reward (see mbag.rllib.alpha_zero.power).
            power_xi (float): Inter-human inequality aversion exponent.
            power_eta (float): Intertemporal inequality aversion exponent.
            power_gamma_h (float): Human's discount factor for V_h^e.
            power_zeta (float): Risk/reliability aversion exponent for X_h.
            power_beta_h (float): Inverse temperature of the heuristic human
                policy prior used to simulate the human during tree search.
            human_goal_ability_loss_coeff (float): Coefficient of the V_h^e
                regression loss.
            aggregate_goal_ability_loss_coeff (float): Coefficient of the X_h
                regression loss.
            use_replay_buffer (bool): Whether to use a replay buffer.
            num_steps_sampled_before_learning_starts (int): Number of steps
                collected before learning starts.
            anchor_policy_mapping (dict): Mapping from policy IDs to anchor
                policies for KL regularization.
            anchor_policy_kl_coeff (float): Coefficient of the KL regularization
                loss to the anchor policy.
            pretrain (bool): If True, then this will just pretrain the AlphaZero
                predictors for goal, other agent action, etc. and take only NOOP
                actions.
            player_index (int): Override the AGENT_INDEX field in the sample
                batch with this value.
            _strict_mode (bool): Enables various assertions that may slow down or
                mess up training in practice but are useful for testing.
        """

        super().training(*args, **kwargs)

        if use_model_replay_buffer is not NotProvided:
            self.use_model_replay_buffer = use_model_replay_buffer
        if model_replay_buffer_config is not NotProvided:
            self.model_replay_buffer_config.update(model_replay_buffer_config)
        if model_train_batch_size is not NotProvided:
            self.model_train_batch_size = model_train_batch_size
        if mcts_batch_size is not NotProvided:
            self.mcts_batch_size = mcts_batch_size
        if sample_freq is not NotProvided:
            self.sample_freq = sample_freq
        if sample_batch_size is not NotProvided:
            self.sample_batch_size = sample_batch_size
        if policy_loss_coeff is not NotProvided:
            self.policy_loss_coeff = policy_loss_coeff
        if prev_policy_kl_coeff is not NotProvided:
            self.prev_policy_kl_coeff = prev_policy_kl_coeff
        if vf_loss_coeff is not NotProvided:
            self.vf_loss_coeff = vf_loss_coeff
        if other_agent_action_predictor_loss_coeff is not NotProvided:
            self.other_agent_action_predictor_loss_coeff = (
                other_agent_action_predictor_loss_coeff
            )
        if goal_loss_coeff is not NotProvided:
            self.goal_loss_coeff = goal_loss_coeff
        if prev_goal_kl_coeff is not NotProvided:
            self.prev_goal_kl_coeff = prev_goal_kl_coeff
        if prev_goal_kl_coeff_schedule is not NotProvided:
            self.prev_goal_kl_coeff_schedule = prev_goal_kl_coeff_schedule
        if entropy_coeff is not NotProvided:
            self.entropy_coeff = entropy_coeff
        if entropy_coeff_schedule is not NotProvided:
            self.entropy_coeff_schedule = entropy_coeff_schedule
        if use_critic is not NotProvided:
            self.use_critic = use_critic
        if use_goal_predictor is not NotProvided:
            self.use_goal_predictor = use_goal_predictor
        if use_other_agent_action_predictor is not NotProvided:
            self.use_other_agent_action_predictor = use_other_agent_action_predictor
        if expected_own_reward_scale is not NotProvided:
            self.expected_own_reward_scale = expected_own_reward_scale
        if expected_reward_shift is not NotProvided:
            self.expected_reward_shift = expected_reward_shift
        if use_power_reward is not NotProvided:
            self.use_power_reward = use_power_reward
        if power_xi is not NotProvided:
            self.power_xi = power_xi
        if power_eta is not NotProvided:
            self.power_eta = power_eta
        if power_gamma_h is not NotProvided:
            self.power_gamma_h = power_gamma_h
        if power_zeta is not NotProvided:
            self.power_zeta = power_zeta
        if power_beta_h is not NotProvided:
            self.power_beta_h = power_beta_h
        if power_value_from_ur is not NotProvided:
            self.power_value_from_ur = power_value_from_ur
        if power_rollout_goal is not NotProvided:
            self.power_rollout_goal = power_rollout_goal
        if power_num_goals is not NotProvided:
            self.power_num_goals = power_num_goals
        if power_x_epsilon is not NotProvided:
            self.power_x_epsilon = power_x_epsilon
        if power_goal_predicate is not NotProvided:
            if power_goal_predicate not in ("exact", "lenient"):
                raise ValueError("power_goal_predicate must be 'exact' or 'lenient'")
            self.power_goal_predicate = power_goal_predicate
        if power_simulated_x_targets is not NotProvided:
            self.power_simulated_x_targets = power_simulated_x_targets
        if power_simulation_horizon is not NotProvided:
            self.power_simulation_horizon = power_simulation_horizon
        if power_prior_respects_abilities is not NotProvided:
            self.power_prior_respects_abilities = power_prior_respects_abilities
        if power_x_from_v is not NotProvided:
            self.power_x_from_v = power_x_from_v
        if power_separate_network is not NotProvided:
            self.power_separate_network = power_separate_network
        if power_lr_scale is not NotProvided:
            self.power_lr_scale = power_lr_scale
        if power_v_loss is not NotProvided:
            if power_v_loss not in ("mse", "bce"):
                raise ValueError("power_v_loss must be 'mse' or 'bce'")
            self.power_v_loss = power_v_loss
        if power_simulation_time_aware is not NotProvided:
            self.power_simulation_time_aware = power_simulation_time_aware
        if power_simulation_with_robot is not NotProvided:
            self.power_simulation_with_robot = power_simulation_with_robot
        if power_value_transform is not NotProvided:
            self.power_value_transform = power_value_transform
        if power_buffer_size is not NotProvided:
            self.power_buffer_size = power_buffer_size
        if power_buffer_updates is not NotProvided:
            self.power_buffer_updates = power_buffer_updates
        if power_buffer_batch_size is not NotProvided:
            self.power_buffer_batch_size = power_buffer_batch_size
        if power_buffer_balance is not NotProvided:
            self.power_buffer_balance = power_buffer_balance
        if power_rollout_state_targets is not NotProvided:
            self.power_rollout_state_targets = power_rollout_state_targets
        if power_simulated_label_samples is not NotProvided:
            self.power_simulated_label_samples = power_simulated_label_samples
        if power_robot_policy is not NotProvided:
            self.power_robot_policy = power_robot_policy
        if power_beta_r is not NotProvided:
            self.power_beta_r = power_beta_r
        if power_beta_r_warmup_steps is not NotProvided:
            self.power_beta_r_warmup_steps = power_beta_r_warmup_steps
        if power_beta_r_rampup_steps is not NotProvided:
            self.power_beta_r_rampup_steps = power_beta_r_rampup_steps
        if power_q_start_steps is not NotProvided:
            self.power_q_start_steps = power_q_start_steps
        if power_q_n_step is not NotProvided:
            self.power_q_n_step = power_q_n_step
        if power_q_n_step_extras is not NotProvided:
            self.power_q_n_step_extras = power_q_n_step_extras
        if power_q_init is not NotProvided:
            self.power_q_init = power_q_init
        if power_q_relative_margin is not NotProvided:
            self.power_q_relative_margin = power_q_relative_margin
        if power_q_scale is not NotProvided:
            self.power_q_scale = power_q_scale
        if power_q_extra_actions is not NotProvided:
            self.power_q_extra_actions = power_q_extra_actions
        if power_q_extra_fraction is not NotProvided:
            self.power_q_extra_fraction = power_q_extra_fraction
        if power_q_extra_by_type is not NotProvided:
            self.power_q_extra_by_type = power_q_extra_by_type
        if power_q_buffer_size is not NotProvided:
            self.power_q_buffer_size = power_q_buffer_size
        if power_q_buffer_updates is not NotProvided:
            self.power_q_buffer_updates = power_q_buffer_updates
        if power_q_buffer_batch_size is not NotProvided:
            self.power_q_buffer_batch_size = power_q_buffer_batch_size
        if power_q_recompute_targets is not NotProvided:
            self.power_q_recompute_targets = power_q_recompute_targets
        if power_q_recompute_rewards is not NotProvided:
            self.power_q_recompute_rewards = power_q_recompute_rewards
        if power_q_target_tau is not NotProvided:
            self.power_q_target_tau = power_q_target_tau
        if power_slow_power_tau is not NotProvided:
            self.power_slow_power_tau = power_slow_power_tau
        if power_q_prior_target_sync_steps is not NotProvided:
            self.power_q_prior_target_sync_steps = power_q_prior_target_sync_steps
        if power_q_double is not NotProvided:
            self.power_q_double = power_q_double
        if power_q_clipped is not NotProvided:
            self.power_q_clipped = power_q_clipped
        if power_q_clipped_policy is not NotProvided:
            self.power_q_clipped_policy = power_q_clipped_policy
        if power_q_power_features is not NotProvided:
            self.power_q_power_features = power_q_power_features
        if power_q_z_space is not NotProvided:
            self.power_q_z_space = power_q_z_space
        if power_q_z_loss is not NotProvided:
            self.power_q_z_loss = power_q_z_loss
        if power_q_target_update_interval is not NotProvided:
            self.power_q_target_update_interval = power_q_target_update_interval
        if power_q_human_model is not NotProvided:
            self.power_q_human_model = power_q_human_model
        if power_q_prior_mass is not NotProvided:
            self.power_q_prior_mass = power_q_prior_mass
        if power_epsilon_r_start is not NotProvided:
            self.power_epsilon_r_start = power_epsilon_r_start
        if power_epsilon_r_end is not NotProvided:
            self.power_epsilon_r_end = power_epsilon_r_end
        if power_epsilon_r_decay_steps is not NotProvided:
            self.power_epsilon_r_decay_steps = power_epsilon_r_decay_steps
        if power_progress_baseline is not NotProvided:
            self.power_progress_baseline = power_progress_baseline
        if power_progress_kind is not NotProvided:
            if power_progress_kind not in ("progress", "steps"):
                raise ValueError("power_progress_kind must be 'progress' or 'steps'")
            self.power_progress_kind = power_progress_kind
        if human_goal_ability_loss_coeff is not NotProvided:
            self.human_goal_ability_loss_coeff = human_goal_ability_loss_coeff
        if aggregate_goal_ability_loss_coeff is not NotProvided:
            self.aggregate_goal_ability_loss_coeff = aggregate_goal_ability_loss_coeff
        if use_replay_buffer is not NotProvided:
            self.use_replay_buffer = use_replay_buffer
        if num_steps_sampled_before_learning_starts is not NotProvided:
            self.num_steps_sampled_before_learning_starts = (
                num_steps_sampled_before_learning_starts
            )
        if anchor_policy_mapping is not NotProvided:
            self.anchor_policy_mapping = anchor_policy_mapping
        if anchor_policy_kl_coeff is not NotProvided:
            self.anchor_policy_kl_coeff = anchor_policy_kl_coeff
        if pretrain is not NotProvided:
            self.pretrain = pretrain
        if player_index is not NotProvided:
            self.player_index = player_index
        if _strict_mode is not NotProvided:
            self._strict_mode = _strict_mode

        return self

    def update_from_dict(self, config_dict):
        if "mcts_config" in config_dict and isinstance(config_dict, dict):
            self.mcts_config.update(config_dict["mcts_config"])
            del config_dict["mcts_config"]

        return super().update_from_dict(config_dict)


class MbagAlphaZero(AlphaZero, KLRegularizationMixin):
    local_replay_buffer: Optional[ReplayBuffer]  # type: ignore[assignment]
    model_replay_buffer: Optional[ReplayBuffer]

    def __init__(self, config: MbagAlphaZeroConfig, *args, **kwargs):
        del config.ranked_rewards

        super().__init__(config, *args, **kwargs)

        if not config.use_replay_buffer:
            self.local_replay_buffer = None
        else:
            assert self.local_replay_buffer is not None

        if config.use_model_replay_buffer:
            self.model_replay_buffer = from_config(
                ReplayBuffer, config["model_replay_buffer_config"]
            )
        else:
            self.model_replay_buffer = None

        self._have_set_policies_training = False

    @classmethod
    def get_default_config(cls):
        return MbagAlphaZeroConfig()

    @classmethod
    def get_default_policy_class(cls, config):
        return MbagAlphaZeroPolicy

    def _set_policies_training(self):
        is_policy_to_train_dict = {}
        assert self.workers is not None
        policy_ids = self.workers.local_worker().foreach_policy(
            lambda policy, policy_id, *args, **kwargs: policy_id
        )
        for policy_id in policy_ids:
            is_policy_to_train_dict[
                policy_id
            ] = self.workers.local_worker().is_policy_to_train(
                policy_id, None  # type: ignore
            )

        def set_policy_training(
            policy: Policy,
            policy_id: PolicyID,
            is_policy_to_train_dict=is_policy_to_train_dict,
        ):
            if isinstance(policy, MbagAlphaZeroPolicy):
                policy.set_training(is_policy_to_train_dict[policy_id])

        self.workers.foreach_policy_to_train(set_policy_training)

    def get_reward_and_value_prediction_metrics(
        self, sample_batch: MultiAgentBatch
    ) -> Dict[PolicyID, dict]:
        metrics_by_policy = {}

        for policy_id, policy_batch in sample_batch.policy_batches.items():
            policy = self.get_policy(policy_id)
            if not isinstance(policy, MbagAlphaZeroPolicy):
                continue

            prediction_stats = {}
            for stat_key, estimates, targets in [
                (
                    "vf",
                    policy_batch[VALUE_ESTIMATES],
                    policy_batch[Postprocessing.VALUE_TARGETS],
                ),
                (
                    "reward",
                    policy_batch[EXPECTED_REWARDS],
                    policy_batch[SampleBatch.REWARDS],
                ),
                (
                    "own_reward",
                    policy_batch[EXPECTED_OWN_REWARDS],
                    policy_batch[OWN_REWARDS],
                ),
            ]:
                bias = np.mean(estimates - targets)
                mse = np.mean((estimates - targets) ** 2)
                var = mse - bias**2
                prediction_stats[f"{stat_key}_bias"] = bias
                prediction_stats[f"{stat_key}_var"] = var
                prediction_stats[f"{stat_key}_mse"] = mse

            metrics_by_policy[policy_id] = {"prediction_stats": prediction_stats}

        return metrics_by_policy

    def get_goal_prediction_metrics(
        self, sample_batch: MultiAgentBatch
    ) -> Dict[PolicyID, dict]:
        metrics_by_policy: Dict[PolicyID, dict] = {}

        for policy_id, policy_batch in sample_batch.policy_batches.items():
            policy = self.get_policy(policy_id)
            if not isinstance(policy, MbagAlphaZeroPolicy):
                continue
            if GOAL_LOGITS not in policy_batch:
                continue

            total_blocks = 0
            total_cross_entropy = 0.0
            total_unplaced_blocks = 0
            total_unplaced_blocks_cross_entropy = 0.0

            for minibatch in minibatches(
                policy_batch, self.config["sgd_minibatch_size"]
            ):
                minibatch.decompress_if_needed()
                world_obs, _, _ = restore_original_dimensions(
                    minibatch[SampleBatch.OBS],
                    obs_space=policy.observation_space,
                    tensorlib=np,
                )
                goal_blocks: np.ndarray = world_obs[:, GOAL_BLOCKS].astype(np.uint8)

                goal_blocks_flat: np.ndarray = goal_blocks.reshape(-1)
                goal_logits_flat: np.ndarray = (
                    minibatch[GOAL_LOGITS]
                    .transpose(0, 2, 3, 4, 1)
                    .reshape(
                        -1,
                        MinecraftBlocks.NUM_BLOCKS,
                    )
                )
                goal_logprobs_flat = goal_logits_flat - np.log(
                    np.sum(np.exp(goal_logits_flat), axis=1, keepdims=True)
                )
                if self.config["_strict_mode"]:
                    assert np.allclose(
                        np.sum(np.exp(goal_logprobs_flat), axis=1),
                        np.ones(len(goal_blocks_flat)),
                    )

                goal_ce = -goal_logprobs_flat[
                    np.arange(len(goal_blocks_flat)), goal_blocks_flat
                ]
                unplaced_blocks = (goal_blocks != MinecraftBlocks.AIR) & (
                    world_obs[:, CURRENT_BLOCKS] == MinecraftBlocks.AIR
                )
                unplaced_blocks_flat = unplaced_blocks.reshape(-1)

                total_blocks += len(goal_ce)
                total_cross_entropy += np.sum(goal_ce)
                total_unplaced_blocks += np.sum(unplaced_blocks)
                total_unplaced_blocks_cross_entropy += np.sum(
                    goal_ce[unplaced_blocks_flat]
                )

            metrics_by_policy[policy_id] = {
                "goal_cross_entropy": _mean_or_zero(
                    total_cross_entropy, total_blocks
                ),
                "unplaced_blocks_goal_cross_entropy": _mean_or_zero(
                    total_unplaced_blocks_cross_entropy, total_unplaced_blocks
                ),
            }

        return metrics_by_policy

    def _combine_train_batches(
        self,
        policy_train_batch: MultiAgentBatch,
        model_train_batch: MultiAgentBatch,
    ) -> MultiAgentBatch:
        combined_policy_batches: Dict[PolicyID, SampleBatch] = {}

        for policy_id in (
            policy_train_batch.policy_batches.keys()
            | model_train_batch.policy_batches.keys()
        ):
            policy_batch = policy_train_batch.policy_batches[policy_id]
            model_batch = model_train_batch.policy_batches[policy_id]
            policy_batch[FOR_TRAINING_MODEL] = np.zeros(
                len(policy_batch[SampleBatch.REWARDS]), dtype=bool
            )
            model_batch[FOR_TRAINING_MODEL] = np.ones(
                len(model_batch[SampleBatch.REWARDS]), dtype=bool
            )

            if "seq_lens" in policy_batch and "seq_lens" in model_batch:
                policy_batch_sequences: List[SampleBatch] = []
                seq_start = 0
                assert not policy_batch.zero_padded
                for seq_len in policy_batch["seq_lens"]:
                    seq_end = seq_start + seq_len
                    policy_batch_sequences.append(
                        policy_batch.slice(seq_start, seq_end)
                    )
                    seq_start = seq_end
                assert seq_start == policy_batch.count

                model_batch_sequences: List[SampleBatch] = []
                seq_start = 0
                assert not model_batch.zero_padded
                for seq_len in model_batch["seq_lens"]:
                    seq_end = seq_start + seq_len
                    model_batch_sequences.append(model_batch.slice(seq_start, seq_end))
                    seq_start = seq_end
                assert seq_start == model_batch.count

                combined_sequences = policy_batch_sequences + model_batch_sequences
                np.random.shuffle(combined_sequences)  # type: ignore
                combined_batch = concat_samples(
                    cast(List[SampleBatchType], combined_sequences)
                )
                assert isinstance(combined_batch, SampleBatch)
            else:
                combined_batch = concat_samples([policy_batch, model_batch])
                assert isinstance(combined_batch, SampleBatch)
                combined_batch.shuffle()
            combined_policy_batches[policy_id] = combined_batch

        return MultiAgentBatch(
            combined_policy_batches,
            policy_train_batch.env_steps() + model_train_batch.env_steps(),
        )

    def _sample_and_add_to_replay_buffer(
        self,
    ) -> Tuple[MultiAgentBatch, Dict[PolicyID, dict]]:
        assert self.workers is not None

        # Sample n MultiAgentBatches from n workers.
        with self._timers[SAMPLE_TIMER]:
            new_sample_batches = synchronous_parallel_sample(
                worker_set=self.workers,
                concat=False,
                max_env_steps=self.config["sample_batch_size"],
            )

        if isinstance(new_sample_batches, list):
            new_sample_batch = concat_samples(new_sample_batches)
        else:
            new_sample_batch = new_sample_batches

        new_sample_batch = self._add_anchor_policy_action_dist_inputs_to_sample_batch(
            new_sample_batch
        )

        assert isinstance(new_sample_batch, MultiAgentBatch)
        prediction_metrics_by_policy: Dict[PolicyID, dict] = {}
        for (
            policy_id,
            prediction_metrics,
        ) in self.get_reward_and_value_prediction_metrics(new_sample_batch).items():
            prediction_metrics_by_policy.setdefault(policy_id, {}).update(
                prediction_metrics
            )
        for policy_id, prediction_metrics in self.get_goal_prediction_metrics(
            new_sample_batch
        ).items():
            prediction_metrics_by_policy.setdefault(policy_id, {}).update(
                prediction_metrics
            )

        # Update sampling step counters.
        self._counters[NUM_ENV_STEPS_SAMPLED] += new_sample_batch.env_steps()
        self._counters[NUM_AGENT_STEPS_SAMPLED] += new_sample_batch.agent_steps()
        # Store new samples in the replay buffer.
        if self.local_replay_buffer is not None:
            with self._timers["replay_buffer"]:
                # First, remove non-trainable policies and get rid of info dicts.
                for policy_id in list(new_sample_batch.policy_batches.keys()):
                    del new_sample_batch.policy_batches[policy_id][SampleBatch.INFOS]
                    if not self.workers.local_worker().is_policy_to_train(policy_id):  # type: ignore
                        del new_sample_batch.policy_batches[policy_id]
                self.local_replay_buffer.add(new_sample_batch)

                if self.model_replay_buffer is not None:
                    self.model_replay_buffer.add(new_sample_batch)

        return new_sample_batch, prediction_metrics_by_policy

    def training_step(self) -> ResultDict:
        assert self.workers is not None
        assert isinstance(self.config, MbagAlphaZeroConfig)

        if not self._have_set_policies_training:
            # Only policies that are set as training will use reward shaping schedules;
            # others will just use the final point in the schedule.
            # We only set the policies as training once train() is actually called so
            # that if policies are loaded for evaluation then the shaped reward
            # annealing is not used.
            self._set_policies_training()
            self._have_set_policies_training = True

        new_sample_batch: Optional[MultiAgentBatch]
        prediction_metrics_by_policy: Dict[PolicyID, dict] = {}
        if self.iteration % self.config["sample_freq"] == 0:
            new_sample_batch, prediction_metrics_by_policy = (
                self._sample_and_add_to_replay_buffer()
            )
        else:
            new_sample_batch = None

        if self.local_replay_buffer is not None:
            del new_sample_batch
            with self._timers["replay_buffer"]:
                cur_ts = self._counters[
                    (
                        NUM_AGENT_STEPS_SAMPLED
                        if self.config.count_steps_by == "agent_steps"
                        else NUM_ENV_STEPS_SAMPLED
                    )
                ]

                if cur_ts > self.config.num_steps_sampled_before_learning_starts:
                    policy_train_batch = self.local_replay_buffer.sample(
                        self.config.train_batch_size
                    )
                    if self.model_replay_buffer is not None:
                        model_train_batch = self.model_replay_buffer.sample(
                            self.config.model_train_batch_size
                        )

                        assert (
                            policy_train_batch is not None
                            and model_train_batch is not None
                        )
                        train_batch = self._combine_train_batches(
                            policy_train_batch.as_multi_agent(),
                            model_train_batch.as_multi_agent(),
                        )
                        del policy_train_batch, model_train_batch
                    else:
                        train_batch = policy_train_batch
                else:
                    train_batch = None
        else:
            train_batch = new_sample_batch

        # Learn on the training batch.
        # Use simple optimizer (only for multi-agent or tf-eager; all other
        # cases should use the multi-GPU optimizer, even if only using 1 GPU)
        train_results = {}
        if train_batch is not None:
            if self.config.get("simple_optimizer") is True:
                train_results = train_one_step(self, train_batch)
            else:
                train_results = multi_gpu_train_one_step(self, train_batch)

        # Update weights and global_vars - after learning on the local worker - on all
        # remote workers.
        global_vars = {
            "timestep": self._counters[NUM_ENV_STEPS_SAMPLED],
        }
        with self._timers[SYNCH_WORKER_WEIGHTS_TIMER]:
            self.workers.sync_weights(global_vars=global_vars)

        for policy_id, prediction_metrics in prediction_metrics_by_policy.items():
            train_results.setdefault(policy_id, {}).setdefault(
                "custom_metrics", {}
            ).update(prediction_metrics)

        # Return all collected metrics for the iteration.
        return train_results


register_trainable("MbagAlphaZero", MbagAlphaZero)
