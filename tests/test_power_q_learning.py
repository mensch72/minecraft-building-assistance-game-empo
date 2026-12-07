import contextlib
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from mbag.environment.mbag_env import DEFAULT_CONFIG
from mbag.rllib.alpha_zero.power.formulas import robot_value, soft_power_policy

try:
    import torch
    from ray.rllib.models.catalog import ModelCatalog
    from ray.rllib.policy.sample_batch import SampleBatch

    from mbag.rllib.alpha_zero.alpha_zero_policy import (
        POWER_NEXT_DONES,
        POWER_NEXT_REWARDS,
        MbagAlphaZeroPolicy,
        soft_power_policy_torch,
    )
    from mbag.rllib.alpha_zero.planning import create_mbag_env_model
except ImportError:
    pass


WORLD_SIZE = (5, 5, 5)


def _make_config():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["world_size"] = WORLD_SIZE
    config["goal_generator"] = "basic"
    config["num_players"] = 1
    return config


@pytest.mark.uses_rllib
def test_soft_power_policy_torch_matches_formula_on_valid_actions():
    q_values = torch.tensor([[-0.5, -2.0, -1.0, -3.0]])
    mask = torch.tensor([[True, True, False, True]])
    pi_r = soft_power_policy_torch(q_values, mask, beta_r=2.0)[0].numpy()

    assert pi_r[2] == 0
    expected = soft_power_policy(np.array([-0.5, -2.0, -3.0]), beta_r=2.0)
    assert np.allclose(pi_r[[0, 1, 3]], expected)


def _make_model():
    env_model = create_mbag_env_model(_make_config())
    model = ModelCatalog.get_model_v2(
        env_model.observation_space.spaces[env_model.agent_id],
        env_model.action_space,
        num_outputs=1,
        model_config={
            "custom_model": "mbag_convolutional_model",
            "custom_action_dist": "mbag_bilevel_categorical",
            "custom_model_config": {
                "env_config": _make_config(),
                "embedding_size": 4,
                "hidden_size": 8,
                "hidden_channels": 8,
                "num_layers": 1,
                "mask_goal": True,
            },
            "vf_share_layers": True,
        },
        framework="torch",
    )
    obs, _ = env_model.reset()
    return model, obs, env_model.action_space.n


@pytest.mark.uses_rllib
def test_q_values_are_negative():
    model, obs, num_actions = _make_model()
    with torch.no_grad():
        model.compute_priors_and_value([obs])
        q_values = model.q_values()
    assert q_values.shape == (1, num_actions)
    assert torch.all(q_values < 0)


@pytest.mark.uses_rllib
def test_q_values_z_space():
    from mbag.rllib.torch_models import MbagTorchModel

    model, obs, _ = _make_model()
    model.set_q_transform(1.1)
    with torch.no_grad():
        model.compute_priors_and_value([obs])
        q_values = model.q_values()
        z = model.q_values_z()
    assert torch.all(q_values < 0)
    assert torch.allclose(q_values, -(z**-1.1 - 1), atol=1e-5)
    assert torch.allclose(MbagTorchModel.value_to_z(q_values, 1.1), z, atol=1e-5)


class _FakeTargetModel:
    """Returns fixed Q_r values and action masks for the next states."""

    def __init__(self, q_values, mask):
        self._q_values = q_values
        self._mask = mask

    def __call__(self, input_dict):
        pass

    def q_values(self):
        return self._q_values

    def action_mask(self):
        return self._mask


class _FakeQPolicy:
    """The attributes MbagAlphaZeroPolicy's Q_r helpers read."""

    def __init__(self, q_values, mask, gamma, beta_r, timestep=0):
        self.q_target_model = _FakeTargetModel(q_values, mask)
        self.config = {"gamma": gamma}
        self.power_beta_r = beta_r
        self.power_beta_r_warmup_steps = 0
        self.power_beta_r_rampup_steps = 0
        self.power_epsilon_r_start = 1.0
        self.power_epsilon_r_end = 0.01
        self.power_epsilon_r_decay_steps = 100
        self.global_timestep_for_envs = timestep

    def _q_learning_schedule(self):
        return MbagAlphaZeroPolicy._q_learning_schedule(self)


@pytest.mark.uses_rllib
def test_q_r_targets_match_paper_formula():
    next_q = torch.tensor([[-0.5, -2.0, -1.0], [-1.0, -1.5, -4.0]])
    next_mask = torch.tensor([[True, True, False], [True, True, True]])
    u_r_next = np.array([-0.3, -0.7], dtype=np.float32)
    dones = np.array([0.0, 1.0], dtype=np.float32)
    gamma, beta_r = 0.95, 3.0
    policy = _FakeQPolicy(next_q, next_mask, gamma, beta_r)
    train_batch = SampleBatch(
        {
            SampleBatch.NEXT_OBS: torch.zeros(2, 1),
            SampleBatch.ACTIONS: torch.zeros(2, dtype=torch.long),
            POWER_NEXT_REWARDS: torch.from_numpy(u_r_next),
            POWER_NEXT_DONES: torch.from_numpy(dones),
        }
    )

    targets = MbagAlphaZeroPolicy._q_r_targets(policy, train_batch).numpy()

    # Not done: Q_r(s, a) = gamma_r * V_r(s'), V_r(s') = U_r(s') + E_pi_r[Q_r(s', .)].
    valid_q = next_q[0, :2].numpy()
    pi_r = soft_power_policy(valid_q, beta_r)
    assert np.isclose(targets[0], gamma * robot_value(u_r_next[0], valid_q, pi_r))
    # Done: nothing after s', so the target is gamma_r * U_r(s').
    assert np.isclose(targets[1], gamma * u_r_next[1])


@pytest.mark.uses_rllib
def test_q_learning_schedule():
    policy = _FakeQPolicy(None, None, gamma=0.95, beta_r=10.0)
    assert MbagAlphaZeroPolicy._q_learning_schedule(policy) == (10.0, 1.0)
    policy.global_timestep_for_envs = 50
    assert np.isclose(MbagAlphaZeroPolicy._q_learning_schedule(policy)[1], 0.505)
    policy.global_timestep_for_envs = 2**63 - 1  # Not training.
    assert np.isclose(MbagAlphaZeroPolicy._q_learning_schedule(policy)[1], 0.01)

    # empo's warm-up and sigmoid ramp: beta_r = 0 until step 40, then 0 -> 10 over
    # 100 steps, halfway at the middle of the ramp.
    policy.power_beta_r_warmup_steps = 40
    policy.power_beta_r_rampup_steps = 100
    for timestep, beta_r in [(30, 0.0), (40, 0.0), (90, 5.0), (140, 10.0), (500, 10.0)]:
        policy.global_timestep_for_envs = timestep
        assert np.isclose(MbagAlphaZeroPolicy._q_learning_schedule(policy)[0], beta_r)


@pytest.mark.uses_rllib
def test_q_r_loss_off_before_q_start_steps():
    class _Policy:
        power_q_learning = True
        power_q_start_steps = 100

        def _q_r_loss(self, model, train_batch, reduce_mean):
            return torch.tensor(3.0)

    policy = _Policy()
    policy.global_timestep = 50
    loss, _ = MbagAlphaZeroPolicy._robot_value_loss(policy, None, None, None, None)
    assert loss.item() == 0
    policy.global_timestep = 100
    loss, _ = MbagAlphaZeroPolicy._robot_value_loss(policy, None, None, None, None)
    assert loss.item() == 3.0


class _FakePrior:
    def __init__(self, dists):
        self.dists = dists

    def action_distribution(self, obs, goal):
        return self.dists[goal]


class _FakePriorPolicy:
    """The attributes MbagAlphaZeroPolicy._human_prior_moves reads."""

    def __init__(self, env_config, num_actions, dists, mass):
        self.model = type("Model", (), {"env_config": env_config})()
        self.power_goal_simulator = type("Sim", (), {"goals": list(dists)})()
        self.power_human_policy_prior = _FakePrior(dists)
        self.action_space = type("Space", (), {"n": num_actions})()
        self.power_q_prior_mass = mass


@pytest.mark.uses_rllib
def test_human_prior_moves_average_over_goals():
    from mbag.agents.action_distributions import MbagActionDistribution
    from mbag.environment.mbag_env import MbagEnv

    env_config = MbagEnv.get_config(_make_config())
    env_model = create_mbag_env_model(_make_config())
    shape = (MbagActionDistribution.NUM_CHANNELS,) + WORLD_SIZE
    place = MbagActionDistribution.PLACE_BLOCK.start + 1
    goal_a = np.zeros(shape)
    goal_a[0, 0, 0, 0] = 1.0  # NOOP.
    goal_b = np.zeros(shape)
    goal_b[0, 0, 0, 0] = 0.199
    goal_b[place, 1, 0, 0] = 0.8
    goal_b[place, 2, 0, 0] = 0.001
    policy = _FakePriorPolicy(
        env_config, env_model.action_space.n, {0: goal_a, 1: goal_b}, mass=0.99
    )

    moves, probs = MbagAlphaZeroPolicy._human_prior_moves(policy, None)

    flat_b = MbagActionDistribution.to_flat(env_config, goal_b[None])[0]
    # Equal goal weights: NOOP 0.5995, the likely placement 0.4; the 0.0005 move is
    # past 99% of the probability and is dropped.
    assert moves[0] == 0
    assert moves[1] == np.argmax(flat_b)
    assert len(moves) == 2
    assert np.allclose(probs, np.array([0.5995, 0.4]) / 0.9995)


@pytest.mark.uses_rllib
def test_q_init_sets_initial_q_values():
    model, obs, _ = _make_model()
    model.set_q_init(100.0, -300.0)
    with torch.no_grad():
        model.compute_priors_and_value([obs])
        model._flat_logits = torch.zeros_like(model._flat_logits)
        q_values = model.q_values()
    assert torch.allclose(q_values, torch.full_like(q_values, -300.0), atol=1e-3)


@pytest.mark.uses_rllib
def test_relative_q_starts_moves_a_little_below_noop_at_any_scale():
    model, obs, _ = _make_model()
    model.set_q_init(100.0, -250.0)
    model.set_q_relative(0.1)
    with torch.no_grad():
        model.compute_priors_and_value([obs])
        for noop_head in [-6.0, -3.0, 0.0]:  # NOOP worth about -3, -45 and -250.
            # The NOOP output sets every move's start; the moves' own outputs are 0.
            model._flat_logits = torch.zeros_like(model._flat_logits)
            model._flat_logits[:, 0] = noop_head
            q_values = model.q_values()[0]
            q_noop = q_values[0]
            assert torch.allclose(q_values[1:], q_values[1:2].expand_as(q_values[1:]))
            gap = (q_noop - q_values[1]) / -q_noop
            # Below NOOP by a small fraction of its value, whatever that value is.
            assert 0.02 < gap < 0.11

        # A move's own output still moves it freely, above or below NOOP.
        model._flat_logits = torch.zeros_like(model._flat_logits)
        model._flat_logits[:, 1] = -5.0
        model._flat_logits[:, 2] = 5.0
        q_values = model.q_values()[0]
        assert q_values[1] > q_values[0] > q_values[2]


@pytest.mark.uses_rllib
def test_relative_q_in_z_space_also_starts_moves_below_noop():
    model, obs, _ = _make_model()
    model.set_q_transform(1.1)
    model.set_q_relative(0.1)
    with torch.no_grad():
        model.compute_priors_and_value([obs])
        model._flat_logits = torch.zeros_like(model._flat_logits)
        q_values = model.q_values()[0]
    assert torch.all(q_values[1:] < q_values[0])


class _ExtraActionsPolicy:
    power_q_extra_actions = 4
    power_q_extra_by_type = False
    power_q_extra_fraction = 1.0
    power_q_z_loss = False
    power_q_buffer_size = 5


@pytest.mark.uses_rllib
def test_extra_q_actions_noop_top_and_random():
    num_actions = 10
    action_mask = np.zeros((1, num_actions), dtype=bool)
    action_mask[0, [0, 2, 3, 5, 7, 9]] = True
    pi_r = np.zeros((1, num_actions))
    pi_r[0, [3, 9, 5, 2]] = [0.5, 0.3, 0.15, 0.05]
    actions = np.array([3])

    extra_actions, extra_mask = MbagAlphaZeroPolicy._extra_q_actions(
        _ExtraActionsPolicy(), action_mask, pi_r, actions
    )

    chosen = list(extra_actions[0][extra_mask[0]])
    # NOOP, then the two pi_r favourites other than the taken action 3, then one
    # random valid action.
    assert chosen[:3] == [0, 9, 5]
    assert chosen[3] in [2, 7]
    assert extra_mask.all()


class _ByTypePolicy(_ExtraActionsPolicy):
    power_q_extra_actions = 5
    power_q_extra_by_type = True
    # Flat actions 0..9: NOOP, then places 1-5, then breaks 6-9.
    power_q_action_types = np.array([0, 1, 1, 1, 1, 1, 2, 2, 2, 2])

    def _extra_q_actions_by_type(self, valid, pi_r):
        return MbagAlphaZeroPolicy._extra_q_actions_by_type(self, valid, pi_r)


@pytest.mark.uses_rllib
def test_extra_q_actions_by_type_cycles_through_types():
    action_mask = np.ones((1, 10), dtype=bool)
    action_mask[0, 8] = False
    pi_r = np.zeros((1, 10))
    pi_r[0, [4, 7, 2]] = [0.6, 0.3, 0.1]
    actions = np.array([2])

    extra_actions, extra_mask = MbagAlphaZeroPolicy._extra_q_actions(
        _ByTypePolicy(), action_mask, pi_r, actions
    )

    chosen = list(extra_actions[0][extra_mask[0]])
    # One per type in turn (NOOP, place, break), each type's favourite first, then
    # random ones of the remaining types; never the taken or an invalid action.
    assert chosen[:3] == [0, 4, 7]
    assert chosen[3] in [1, 3, 5] and chosen[4] in [6, 9]
    assert extra_mask.all()


class _FakeQModel:
    def __init__(self, q_values):
        self._q_values = q_values
        self.tower_stats = {}

    def q_values(self):
        return self._q_values


@pytest.mark.uses_rllib
def test_q_r_loss_weights_extra_actions_like_the_taken_one():
    from mbag.rllib.alpha_zero.alpha_zero_policy import (
        POWER_Q_EXTRA_ACTIONS,
        POWER_Q_EXTRA_MASK,
        POWER_Q_EXTRA_TARGETS,
        POWER_Q_TARGETS,
    )

    class _Policy(_ExtraActionsPolicy):
        def _q_r_errors(self, model, actions, targets):
            return MbagAlphaZeroPolicy._q_r_errors(self, model, actions, targets)

    model = _FakeQModel(torch.tensor([[-1.0, -2.0, -3.0], [-4.0, -5.0, -6.0]]))
    train_batch = SampleBatch(
        {
            SampleBatch.ACTIONS: torch.tensor([0, 1]),
            POWER_Q_TARGETS: torch.tensor([-2.0, -5.0]),
            POWER_NEXT_REWARDS: torch.zeros(2),
            POWER_Q_EXTRA_ACTIONS: torch.tensor([[1.0, 2.0], [0.0, 0.0]]),
            POWER_Q_EXTRA_TARGETS: torch.tensor([[-4.0, -3.0], [-1.0, 0.0]]),
            POWER_Q_EXTRA_MASK: torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        }
    )

    loss = MbagAlphaZeroPolicy._q_r_loss(_Policy(), model, train_batch, torch.mean)

    # Pairs: (0,0) err 1, (0,1) err 4, (0,2) err 0, (1,1) err 0, (1,0) err 9.
    assert np.isclose(loss.item(), (1 + 4 + 0 + 0 + 9) / 5)


@pytest.mark.uses_rllib
def test_q_buffer_stores_pairs_and_wraps_around():
    from mbag.rllib.alpha_zero.alpha_zero_policy import (
        POWER_Q_EXTRA_ACTIONS,
        POWER_Q_EXTRA_MASK,
        POWER_Q_EXTRA_TARGETS,
        POWER_Q_TARGETS,
    )

    policy = _ExtraActionsPolicy()
    policy.power_q_buffer = None
    policy.power_q_buffer_count = 0
    policy.power_q_buffer_next = 0
    batch = SampleBatch(
        {
            SampleBatch.OBS: np.array([[1.0, 1.0], [2.0, 2.0]]),
            SampleBatch.ACTIONS: np.array([4, 5]),
            POWER_Q_TARGETS: np.array([-1.0, -2.0]),
            POWER_Q_EXTRA_ACTIONS: np.array([[6.0, 7.0], [8.0, 0.0]]),
            POWER_Q_EXTRA_TARGETS: np.array([[-3.0, -4.0], [-5.0, 0.0]]),
            POWER_Q_EXTRA_MASK: np.array([[1.0, 1.0], [1.0, 0.0]]),
        }
    )

    MbagAlphaZeroPolicy._add_to_q_buffer(policy, batch)
    assert policy.power_q_buffer_count == 5
    assert list(policy.power_q_buffer["actions"]) == [4, 5, 6, 7, 8]
    assert list(policy.power_q_buffer["targets"]) == [-1, -2, -3, -4, -5]
    assert list(policy.power_q_buffer["obs"][:, 0]) == [1, 2, 1, 1, 2]

    MbagAlphaZeroPolicy._add_to_q_buffer(policy, batch)
    assert policy.power_q_buffer_count == 5
    # The second batch's 5 pairs overwrite the buffer in order.
    assert list(policy.power_q_buffer["actions"]) == [4, 5, 6, 7, 8]
    assert policy.power_q_buffer_next == 0


class _CountingEnv:
    """The observation is the step count; the episode ends at step end_at."""

    def __init__(self, end_at):
        self.end_at = end_at

    def set_state_from_obs(self, obs):
        self.count = obs

    def step(self, action, other_player_actions):
        self.count += 1
        return self.count, 0, self.count >= self.end_at, False, {}


class _ContinuationPolicy:
    """U_r(s) = -s, E_pi_r Q_r(s, .) = -10 * s, a single sure human move."""

    def __init__(self, n_step, end_at):
        self.envs = [_CountingEnv(end_at)]
        self.config = {"gamma": 0.9}
        self.power_q_n_step = n_step
        self.power_q_recompute_rewards = False

    def _human_prior_moves(self, obs):
        return np.array([0]), np.array([1.0])

    def _u_r_batch(self, obs_list, prev_actions, power_v=None):
        return -np.array(obs_list, dtype=np.float32)

    def _robot_policy_batch(self, obs_list, prev_actions, power_v=None):
        pi_r = np.full((len(obs_list), 2), 0.5)
        return pi_r, -10 * np.array(obs_list, dtype=np.float32)

    def _prior_n_step_rollout(self, *args):
        return MbagAlphaZeroPolicy._prior_n_step_rollout(self, *args)


@pytest.mark.uses_rllib
def test_prior_n_step_continuation_matches_formula():
    gamma = 0.9
    # From s_1 = 1 with n = 3: gamma^2 U(s_2) + gamma^3 U(s_3) + gamma^3 * future(s_3).
    policy = _ContinuationPolicy(n_step=3, end_at=100)
    values = MbagAlphaZeroPolicy._prior_n_step_continuation(
        policy, [1, 5], np.zeros(2, dtype=int), np.array([False, True])
    )
    assert np.isclose(values[0], gamma**2 * -2 + gamma**3 * -3 + gamma**3 * -30)
    assert values[1] == 0  # s_1 ended the episode.

    # The episode ends at s_2: its reward counts, nothing after it.
    policy = _ContinuationPolicy(n_step=3, end_at=2)
    values = MbagAlphaZeroPolicy._prior_n_step_continuation(
        policy, [1], np.zeros(1, dtype=int), np.array([False])
    )
    assert np.isclose(values[0], gamma**2 * -2)


@pytest.mark.uses_rllib
def test_recomputable_target_parts_add_up_to_the_target():
    gamma = 0.9
    policy = _ContinuationPolicy(n_step=3, end_at=100)
    policy.power_q_n_step_extras = False
    # Pair 0 is the step's own action (n-step target), pair 1 an extra action
    # (one-step target); each has one sure s_1, 1 and 4.
    rewards, boot_obs, boot_prev, discounts, path = (
        MbagAlphaZeroPolicy._recomputable_target_parts(
            policy,
            [None],  # A sample batch of one step.
            [1, 4],
            np.array([0, 1]),
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([7, 8]),
            np.zeros(2, dtype=np.float32),
            None,
            np.array([-1.0, -4.0], dtype=np.float32),
        )
    )
    assert boot_obs == [3, 4]  # Pair 0 bootstraps from s_3.
    assert np.allclose(discounts, [gamma**3, gamma])
    targets = rewards + discounts * -10 * np.array(boot_obs, dtype=np.float32)
    expected_n_step = gamma * -1 + gamma**2 * -2 + gamma**3 * -3 + gamma**3 * -30
    assert np.allclose(targets, [expected_n_step, gamma * (-4 + -40)])
    assert boot_prev[1] == 8
    assert path is None

    # A pair whose s_1 ends the episode doesn't bootstrap.
    policy = _ContinuationPolicy(n_step=3, end_at=100)
    policy.power_q_n_step_extras = False
    *_, discounts, _ = MbagAlphaZeroPolicy._recomputable_target_parts(
        policy,
        [None],
        [1, 4],
        np.array([0, 1]),
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([7, 8]),
        np.array([0.0, 1.0], dtype=np.float32),
        None,
        np.array([-1.0, -4.0], dtype=np.float32),
    )
    assert discounts[1] == 0


@pytest.mark.uses_rllib
def test_recomputable_target_parts_record_the_reward_path():
    gamma = 0.9
    policy = _ContinuationPolicy(n_step=3, end_at=100)
    policy.power_q_n_step_extras = False
    policy.power_q_recompute_rewards = True
    rewards, boot_obs, _, discounts, path = (
        MbagAlphaZeroPolicy._recomputable_target_parts(
            policy,
            [None],
            [1, 4],
            np.array([0, 1]),
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([7, 8]),
            np.zeros(2, dtype=np.float32),
            None,
            np.array([-1.0, -4.0], dtype=np.float32),
        )
    )
    path_obs, path_prev, path_discounts = path
    assert path_obs == [[1, 2, 3], [4, None, None]]
    assert np.allclose(path_discounts, [[gamma, gamma**2, gamma**3], [gamma, 0, 0]])
    assert list(path_prev[1]) == [8, 0, 0]
    # The rewards are exactly sum_k discount_k U_r(s_k) along the path (U_r = -s).
    for pair in range(2):
        states = [s for s in path_obs[pair] if s is not None]
        expected = sum(d * -state for d, state in zip(path_discounts[pair], states))
        assert np.isclose(rewards[pair], expected)


class _RecomputePolicy(_ExtraActionsPolicy):
    """A Q_r buffer whose bootstrap E_pi_r Q_r(s, .) is boot_value * (obs[0] + 1)."""

    def __init__(self):
        super().__init__()
        from gymnasium import spaces

        self.power_q_extra_actions = 2
        self.power_q_recompute_targets = True
        self.power_q_buffer = None
        self.power_q_buffer_count = 0
        self.power_q_buffer_next = 0
        self.observation_space = self.obs_space = spaces.Box(-1, 100, shape=(2,))
        self.model = SimpleNamespace(preprocessor=SimpleNamespace(transform=np.asarray))
        self.boot_value = -10.0

    def _flat_obs_shape(self):
        return (2,)

    def _ensure_enough_envs(self, num_envs):
        pass

    def _bootstrap_values(self, boot_obs, boot_prev, discounts):
        values = np.array([self.boot_value * (obs[0] + 1) for obs in boot_obs])
        return np.where(discounts > 0, values, 0).astype(np.float32)

    def _unflatten_obs(self, flat_obs):
        return MbagAlphaZeroPolicy._unflatten_obs(self, flat_obs)

    def _path_rewards(self, *args):
        return MbagAlphaZeroPolicy._path_rewards(self, *args)

    def _eval_mode(self):
        return contextlib.nullcontext()

    def _u_r_batch(self, obs_list, prev_actions, power_v=None):
        # U_r(s) = u_scale * obs[0], from "the current power network".
        return np.array([self.u_scale * obs[0] for obs in obs_list], np.float32)


@pytest.mark.uses_rllib
def test_replayed_rewards_come_from_the_current_power_network():
    from mbag.rllib.alpha_zero.alpha_zero_policy import (
        POWER_Q_EXTRA_ACTIONS,
        POWER_Q_EXTRA_MASK,
        POWER_Q_EXTRA_TARGETS,
        POWER_Q_TARGETS,
    )

    policy = _RecomputePolicy()
    policy.power_q_n_step = 2
    policy.u_scale = -1.0
    batch = SampleBatch(
        {
            SampleBatch.OBS: np.array([[1.0, 1.0]]),
            SampleBatch.ACTIONS: np.array([4]),
            POWER_Q_TARGETS: np.zeros(1),
            POWER_Q_EXTRA_ACTIONS: np.array([[6.0, 0.0]]),
            POWER_Q_EXTRA_TARGETS: np.zeros((1, 2)),
            POWER_Q_EXTRA_MASK: np.array([[1.0, 0.0]]),
        }
    )
    # Action 4: path s_1 = 2, s_2 = 3, bootstraps from 3. Action 6: path s_1 = 5 only,
    # and it ended the episode (no bootstrap).
    path = (
        [[np.array([2.0, 0.0]), np.array([3.0, 0.0])], [np.array([5.0, 0.0]), None]],
        np.array([[1, 2], [3, 0]], dtype=np.float32),
        np.array([[0.5, 0.25], [0.5, 0.0]], dtype=np.float32),
    )
    parts = (
        np.array([-99.0, -99.0], dtype=np.float32),  # Ignored once paths are stored.
        [np.array([3.0, 0.0]), np.array([5.0, 0.0])],
        np.array([2, 3]),
        np.array([0.25, 0.0], dtype=np.float32),
        path,
    )
    MbagAlphaZeroPolicy._add_target_part_columns(policy, batch, np.array([0, 0]), parts)
    MbagAlphaZeroPolicy._add_to_q_buffer(policy, batch)
    indices = np.arange(2)

    def expected(u_scale, boot_value):
        return np.array(
            [
                0.5 * 2 * u_scale + 0.25 * 3 * u_scale + 0.25 * boot_value * 4,
                0.5 * 5 * u_scale,
            ]
        )

    targets = MbagAlphaZeroPolicy._replayed_q_targets(policy, indices)
    assert np.allclose(targets, expected(-1.0, -10.0))
    policy.u_scale = -3.0  # The power network has changed.
    targets = MbagAlphaZeroPolicy._replayed_q_targets(policy, indices)
    assert np.allclose(targets, expected(-3.0, -10.0))


@pytest.mark.uses_rllib
def test_replayed_targets_bootstrap_from_the_current_network():
    from mbag.rllib.alpha_zero.alpha_zero_policy import (
        POWER_Q_EXTRA_ACTIONS,
        POWER_Q_EXTRA_MASK,
        POWER_Q_EXTRA_TARGETS,
        POWER_Q_TARGETS,
    )

    policy = _RecomputePolicy()
    batch = SampleBatch(
        {
            SampleBatch.OBS: np.array([[1.0, 1.0], [2.0, 2.0]]),
            SampleBatch.ACTIONS: np.array([4, 5]),
            POWER_Q_TARGETS: np.zeros(2),
            POWER_Q_EXTRA_ACTIONS: np.array([[6.0, 7.0], [8.0, 0.0]]),
            POWER_Q_EXTRA_TARGETS: np.zeros((2, 2)),
            POWER_Q_EXTRA_MASK: np.array([[1.0, 1.0], [1.0, 0.0]]),
        }
    )
    # Pairs in _prior_q_r_targets order: actions taken 4, 5, then extras 6, 7, 8.
    pair_steps = np.array([0, 1, 0, 0, 1])
    rewards = np.array([-1.0, -2.0, -3.0, -4.0, -5.0], dtype=np.float32)
    boot_obs = [np.array([float(i), 0.0]) for i in range(5)]
    boot_prev = np.array([40, 50, 60, 70, 80])
    discounts = np.array([0.5, 0.5, 0.5, 0.0, 0.5], dtype=np.float32)
    MbagAlphaZeroPolicy._add_target_part_columns(
        policy, batch, pair_steps, (rewards, boot_obs, boot_prev, discounts, None)
    )
    MbagAlphaZeroPolicy._add_to_q_buffer(policy, batch)

    buffer = policy.power_q_buffer
    assert list(buffer["actions"]) == [4, 5, 6, 7, 8]
    # Each action's parts stay with it.
    assert list(buffer["rewards"]) == list(rewards)
    assert list(buffer["boot_prev"]) == list(boot_prev)
    assert list(buffer["boot_obs"][:, 0]) == [0, 1, 2, 3, 4]

    indices = np.arange(5)
    expected = rewards + discounts * -10.0 * (np.arange(5) + 1)
    targets = MbagAlphaZeroPolicy._replayed_q_targets(policy, indices)
    assert np.allclose(targets, expected)
    # A changed network changes the replayed targets; the no-bootstrap one stays.
    policy.boot_value = -20.0
    new_targets = MbagAlphaZeroPolicy._replayed_q_targets(policy, indices)
    assert np.allclose(new_targets, rewards + discounts * -20.0 * (np.arange(5) + 1))
    assert new_targets[3] == targets[3] == -4.0


class _PriorTargetPolicy:
    def __init__(self, model, sync_steps):
        self.model = model
        self.q_target_model = copy.deepcopy(model)
        self.power_q_prior_target_sync_steps = sync_steps
        self.power_q_prior_target_version = None
        self.power_q_double = False
        self.global_timestep = 0

    def _q_state_dict(self):
        return MbagAlphaZeroPolicy._q_state_dict(self)

    def _sync_q_target_model(self):
        MbagAlphaZeroPolicy._sync_q_target_model(self)


@pytest.mark.uses_rllib
def test_prior_target_model_is_frozen_between_syncs():
    model, _, _ = _make_model()
    assert MbagAlphaZeroPolicy._prior_target_model(_PriorTargetPolicy(model, 0)) is (
        model
    )

    policy = _PriorTargetPolicy(model, 100)
    target = MbagAlphaZeroPolicy._prior_target_model(policy)
    assert target is policy.q_target_model
    first_param = next(model.parameters())
    with torch.no_grad():
        first_param.add_(1.0)
    policy.global_timestep = 99
    MbagAlphaZeroPolicy._prior_target_model(policy)
    assert not torch.equal(next(target.parameters()), first_param)
    policy.global_timestep = 100
    MbagAlphaZeroPolicy._prior_target_model(policy)
    assert torch.equal(next(target.parameters()), first_param)


class _DoublePolicy(_PriorTargetPolicy):
    def __init__(self, model, sync_steps, valid):
        super().__init__(model, sync_steps)
        self.power_q_double = True
        self.power_q_prior_target_snapshot = None
        self.envs = [SimpleNamespace(get_valid_actions=lambda obs, is_batch: valid)]

    def _prior_target_model(self):
        return MbagAlphaZeroPolicy._prior_target_model(self)

    def _q_learning_schedule(self):
        return 10.0, 0.0


@pytest.mark.uses_rllib
def test_double_q_lags_one_period_and_mixes_networks():
    model, obs, num_actions = _make_model()
    valid = np.ones((1, num_actions), dtype=bool)
    policy = _DoublePolicy(model, 100, valid)
    first_param = next(model.parameters())
    initial = first_param.detach().clone()

    MbagAlphaZeroPolicy._prior_target_model(policy)
    with torch.no_grad():
        first_param.add_(1.0)
    after_first_update = first_param.detach().clone()
    policy.global_timestep = 100
    target = MbagAlphaZeroPolicy._prior_target_model(policy)
    # The frozen copy now holds the weights from the previous period.
    assert torch.equal(next(target.parameters()), initial)

    with torch.no_grad():
        first_param.add_(1.0)
    policy.global_timestep = 200
    MbagAlphaZeroPolicy._prior_target_model(policy)
    assert torch.equal(next(target.parameters()), after_first_update)

    pi_r, future = MbagAlphaZeroPolicy._robot_policy_batch(
        policy, [obs], np.zeros(1, dtype=int)
    )
    with torch.no_grad():
        model.compute_priors_and_value([obs], prev_actions=np.zeros(1, dtype=int))
        live_q = model.q_values()
        target.compute_priors_and_value([obs], prev_actions=np.zeros(1, dtype=int))
        target_q = target.q_values()
        mask = torch.ones_like(live_q, dtype=torch.bool)
        expected_pi = soft_power_policy_torch(live_q, mask, 10.0)
    assert np.allclose(pi_r, expected_pi.numpy(), atol=1e-6)
    assert np.isclose(future[0], (expected_pi * target_q).sum().item(), rtol=1e-4)


@pytest.mark.uses_rllib
def test_second_q_network_is_independent_submodule():
    model, _, _ = _make_model()
    policy = SimpleNamespace(model=model, optimizer=lambda: [])
    MbagAlphaZeroPolicy._set_up_second_q_network(policy)
    q2_model = model.q2_model
    assert any(
        key.startswith("q2_model.") for key in model.state_dict()
    ), "workers need the second network's weights"
    assert not torch.equal(next(q2_model.parameters()), next(model.parameters()))


class _ClippedPolicy(_DoublePolicy):
    def __init__(self, model, sync_steps, valid):
        super().__init__(model, sync_steps, valid)
        self.power_q_clipped = True


@pytest.mark.uses_rllib
def test_clipped_double_q_bootstraps_from_the_smaller_q():
    model, obs, num_actions = _make_model()
    MbagAlphaZeroPolicy._set_up_second_q_network(
        SimpleNamespace(model=model, optimizer=lambda: [])
    )
    valid = np.ones((1, num_actions), dtype=bool)
    policy = _ClippedPolicy(model, 100, valid)
    MbagAlphaZeroPolicy._prior_target_model(policy)
    policy.global_timestep = 100
    target = MbagAlphaZeroPolicy._prior_target_model(policy)

    prev = np.zeros(1, dtype=int)
    pi_r, future = MbagAlphaZeroPolicy._robot_policy_batch(policy, [obs], prev)
    with torch.no_grad():
        model.compute_priors_and_value([obs], prev_actions=prev)
        live_q = model.q_values()
        target.compute_priors_and_value([obs], prev_actions=prev)
        target_q1 = target.q_values()
        target.q2_model.compute_priors_and_value([obs], prev_actions=prev)
        target_q2 = target.q2_model.q_values()
        mask = torch.ones_like(live_q, dtype=torch.bool)
        expected_pi = soft_power_policy_torch(live_q, mask, 10.0)
    assert not torch.allclose(target_q1, target_q2)
    expected = (expected_pi * torch.minimum(target_q1, target_q2)).sum().item()
    assert np.allclose(pi_r, expected_pi.numpy(), atol=1e-6)
    assert np.isclose(future[0], expected, rtol=1e-4)
    assert future[0] <= (expected_pi * target_q1).sum().item() + 1e-4


@pytest.mark.uses_rllib
def test_clipped_policy_uses_the_smaller_q_for_pi_r():
    model, obs, num_actions = _make_model()
    MbagAlphaZeroPolicy._set_up_second_q_network(
        SimpleNamespace(model=model, optimizer=lambda: [])
    )
    valid = np.ones((1, num_actions), dtype=bool)
    policy = _ClippedPolicy(model, 100, valid)
    policy.power_q_clipped_policy = True
    MbagAlphaZeroPolicy._prior_target_model(policy)
    policy.global_timestep = 100
    target = MbagAlphaZeroPolicy._prior_target_model(policy)

    prev = np.zeros(1, dtype=int)
    pi_r, future = MbagAlphaZeroPolicy._robot_policy_batch(policy, [obs], prev)
    with torch.no_grad():
        model.compute_priors_and_value([obs], prev_actions=prev)
        live_q1 = model.q_values()
        model.q2_model.compute_priors_and_value([obs], prev_actions=prev)
        live_q2 = model.q2_model.q_values()
        target.compute_priors_and_value([obs], prev_actions=prev)
        target_q1 = target.q_values()
        target.q2_model.compute_priors_and_value([obs], prev_actions=prev)
        target_q2 = target.q2_model.q_values()
        mask = torch.ones_like(live_q1, dtype=torch.bool)
        expected_pi = soft_power_policy_torch(
            torch.minimum(live_q1, live_q2), mask, 10.0
        )
    expected = (expected_pi * torch.minimum(target_q1, target_q2)).sum().item()
    assert np.allclose(pi_r, expected_pi.numpy(), atol=1e-6)
    assert np.isclose(future[0], expected, rtol=1e-4)


def test_simulated_goal_abilities_average_several_rollouts():
    draws = iter([np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([1.0, 1.0])])
    policy = SimpleNamespace(
        power_goal_simulator=SimpleNamespace(
            goal_abilities=lambda current, steps_left: next(draws)
        ),
        power_simulated_label_samples=3,
    )
    labels = MbagAlphaZeroPolicy._simulated_goal_abilities(policy, None, None)
    assert np.allclose(labels, [2 / 3, 2 / 3])
    assert labels.dtype == np.float32


def _make_power_model(model):
    """A stand-in separate power network: a copy of the model with V_h^e heads."""
    power_model = copy.deepcopy(model)
    power_model.use_power_heads = True
    power_model.human_goal_ability_head = (
        power_model._construct_human_goal_ability_head()
    )
    goals = torch.randint(0, 3, (2, *WORLD_SIZE))
    power_model.set_goal_set(goals, 2.0)
    return power_model


@pytest.mark.uses_rllib
def test_q_power_features_start_neutral_and_then_feed_q():
    model, obs, _ = _make_model()
    power_model = _make_power_model(model)
    prev = np.zeros(1, dtype=int)
    with torch.no_grad():
        model.compute_priors_and_value([obs], prev_actions=prev)
        q_before = model.q_values().clone()

    model.add_q_power_feature_layer(2)
    model.set_q_power_features(power_model)
    with torch.no_grad():
        model.compute_priors_and_value([obs], prev_actions=prev)
        q_neutral = model.q_values().clone()
    assert torch.allclose(q_before, q_neutral), "the zero last layer leaves Q_r as is"

    with torch.no_grad():
        for param in model.q_power_feature_layer.parameters():
            param.normal_()
        model.compute_priors_and_value([obs], prev_actions=prev)
        q_with = model.q_values().clone()
        # Changing what the power network says changes Q_r.
        for param in power_model.human_goal_ability_head.parameters():
            param.add_(1.0)
        model.compute_priors_and_value([obs], prev_actions=prev)
        q_changed = model.q_values().clone()
    assert not torch.allclose(q_neutral, q_with)
    assert not torch.allclose(q_with, q_changed)


@pytest.mark.uses_rllib
def test_q_power_features_dont_train_or_own_the_power_network():
    model, obs, _ = _make_model()
    power_model = _make_power_model(model)
    power_model.train()
    model.add_q_power_feature_layer(2)
    model.set_q_power_features(power_model)
    with torch.no_grad():
        for param in model.q_power_feature_layer.parameters():
            param.normal_()

    obs_tensor = convert_obs_for_forward(model, obs)
    logits, _ = model(obs_tensor, [], None)
    logits.sum().backward()
    assert all(param.grad is None for param in power_model.parameters())
    assert any(p.grad is not None for p in model.q_power_feature_layer.parameters())
    assert power_model.training, "the power network's mode is restored"
    assert not any(key.startswith("_q_power_source") for key in model.state_dict())
    assert any(key.startswith("q_power_feature_layer.") for key in model.state_dict())


def convert_obs_for_forward(model, obs):
    from ray.rllib.models.modelv2 import restore_original_dimensions
    from ray.rllib.utils.torch_utils import convert_to_torch_tensor

    flat = convert_to_torch_tensor(np.stack([model.preprocessor.transform(obs)]))
    return {
        SampleBatch.OBS: restore_original_dimensions(flat, model.obs_space, "torch")
    }


class _SharedFeaturesPolicy(_DoublePolicy):
    def __init__(self, model, sync_steps, valid):
        super().__init__(model, sync_steps, valid)
        self.power_q_power_features = True
        self.mcts = SimpleNamespace(power_xi=1.0, power_eta=1.1, power_x_epsilon=0.1)

    def _power_abilities_batch(self, obs_list, prev_actions):
        return MbagAlphaZeroPolicy._power_abilities_batch(self, obs_list, prev_actions)

    def _power_rewards(self, x_h):
        return MbagAlphaZeroPolicy._power_rewards(self, x_h)

    def _q_power_net(self):
        return MbagAlphaZeroPolicy._q_power_net(self)


@pytest.mark.uses_rllib
def test_shared_power_features_give_the_same_targets():
    model, obs, num_actions = _make_model()
    power_model = _make_power_model(model)
    model.add_q_power_feature_layer(2)
    with torch.no_grad():
        for param in model.q_power_feature_layer.parameters():
            param.normal_()
    model.power_model = power_model
    valid = np.ones((1, num_actions), dtype=bool)
    policy = _SharedFeaturesPolicy(model, 100, valid)
    policy.q_target_model.power_model = None  # As in _set_up_q_learning.
    for q_model in [model, policy.q_target_model]:
        q_model.set_q_power_features(power_model)
    with torch.no_grad():  # Make the frozen copy differ from the live network.
        next(model.parameters()).add_(0.5)
    MbagAlphaZeroPolicy._prior_target_model(policy)
    policy.global_timestep = 200
    MbagAlphaZeroPolicy._prior_target_model(policy)
    model.eval()

    obs_list, prev = [obs, obs], np.zeros(2, dtype=int)
    power_v = MbagAlphaZeroPolicy._power_abilities_batch(policy, obs_list, prev)
    assert power_v.shape == (2, 2)

    # Each network computing V_h^e itself (the old path) vs. one shared pass.
    policy.power_q_power_features = False
    pi_own, future_own = MbagAlphaZeroPolicy._robot_policy_batch(policy, obs_list, prev)
    u_r_own = MbagAlphaZeroPolicy._u_r_batch(policy, obs_list, prev)
    policy.power_q_power_features = True
    pi_shared, future_shared = MbagAlphaZeroPolicy._robot_policy_batch(
        policy, obs_list, prev, power_v
    )
    pi_chunked, future_chunked = MbagAlphaZeroPolicy._robot_policy_batch(
        policy, obs_list, prev
    )
    u_r_shared = MbagAlphaZeroPolicy._u_r_batch(policy, obs_list, prev, power_v)

    assert np.allclose(pi_own, pi_shared) and np.allclose(future_own, future_shared)
    assert np.allclose(pi_own, pi_chunked) and np.allclose(future_own, future_chunked)
    assert np.allclose(u_r_own, u_r_shared)
    # The shared values are really used: different ones give different results.
    _, future_wrong = MbagAlphaZeroPolicy._robot_policy_batch(
        policy, obs_list, prev, 1 - power_v
    )
    assert not np.allclose(future_own, future_wrong)
    u_r_wrong = MbagAlphaZeroPolicy._u_r_batch(policy, obs_list, prev, 1 - power_v)
    assert not np.allclose(u_r_own, u_r_wrong)


@pytest.mark.uses_rllib
def test_soft_update_moves_weights_part_way_and_copies_counters():
    target = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    source = copy.deepcopy(target)
    with torch.no_grad():
        for param in source.parameters():
            param.add_(1.0)
    source[1].num_batches_tracked.fill_(7)
    before = {key: value.clone() for key, value in target.state_dict().items()}

    MbagAlphaZeroPolicy._soft_update(target, source.state_dict(), 0.25)

    for key, value in target.state_dict().items():
        if value.dtype.is_floating_point:
            expected = 0.75 * before[key] + 0.25 * source.state_dict()[key]
            assert torch.allclose(value, expected)
    assert int(target[1].num_batches_tracked) == 7


@pytest.mark.uses_rllib
def test_q_reads_the_slow_power_network_when_there_is_one():
    model = torch.nn.Module()
    model.power_model = torch.nn.Linear(2, 2)
    fake = SimpleNamespace(model=model)
    assert MbagAlphaZeroPolicy._q_power_net(fake) is model.power_model
    model.power_model_slow = torch.nn.Linear(2, 2)
    assert MbagAlphaZeroPolicy._q_power_net(fake) is model.power_model_slow


@pytest.mark.uses_rllib
def test_q_copies_leave_out_both_power_networks():
    model = torch.nn.Module()
    model.head = torch.nn.Linear(2, 2)
    model.power_model = torch.nn.Linear(2, 2)
    model.power_model_slow = torch.nn.Linear(2, 2)
    keys = MbagAlphaZeroPolicy._q_state_dict(SimpleNamespace(model=model)).keys()
    assert set(keys) == {"head.weight", "head.bias"}


class _BuildEnv:
    """Each step the human adds 1 to the single cell, and the robot adds 1 more if
    its action is 1. The episode never ends on its own."""

    def set_state_from_obs(self, obs):
        self.obs = obs

    def step(self, action, other_player_actions):
        from mbag.environment.types import CURRENT_BLOCKS

        world, inventory, timestep = self.obs
        world = world.copy()
        world[CURRENT_BLOCKS] += 1 + (action == 1)
        return (world, inventory, timestep + 1), 0, False, False, {}


class _CountGoal:
    """Achieved once the cell's count reaches `need`."""

    def __init__(self, need):
        self.need = need
        self.target = SimpleNamespace(
            blocks=np.zeros((1, 1, 1)), block_states=np.zeros((1, 1, 1))
        )

    def matches_blocks(self, blocks, block_states):
        return bool(np.all(blocks >= self.need))


def _robot_sim_policy(robot_action, num_samples=2, horizon=10):
    pi = np.zeros(2)
    pi[robot_action] = 1.0
    return SimpleNamespace(
        power_goal_simulator=SimpleNamespace(
            goals=[_CountGoal(3), _CountGoal(100)],
            horizon=horizon,
            prior=SimpleNamespace(
                action_distribution=lambda obs, goal: np.array([1.0, 0.0])
            ),
        ),
        power_simulated_label_samples=num_samples,
        power_gamma_h=0.9,
        envs=[_BuildEnv()],
        _ensure_enough_envs=lambda n: None,
        model=SimpleNamespace(env_config={}),
        _robot_policy_batch=lambda obs_list, prev, power_v=None: (
            np.repeat(pi[None], len(obs_list), axis=0),
            None,
        ),
    )


@pytest.mark.uses_rllib
def test_simulated_goal_abilities_with_robot_depend_on_the_robot(monkeypatch):
    from mbag.agents.action_distributions import MbagActionDistribution
    from mbag.environment.types import CURRENT_BLOCKS, GOAL_BLOCKS

    monkeypatch.setattr(
        MbagActionDistribution, "to_flat", staticmethod(lambda config, probs: probs)
    )
    world = np.zeros((max(CURRENT_BLOCKS, GOAL_BLOCKS) + 3, 1, 1, 1))
    obs = (world, np.zeros(1), 0)

    def labels(robot_action, horizon=10, obs_list=(obs,)):
        policy = _robot_sim_policy(robot_action, horizon=horizon)
        return MbagAlphaZeroPolicy._simulated_goal_abilities_with_robot(
            policy, list(obs_list), np.zeros(len(obs_list), dtype=int),
            [None] * len(obs_list)
        )

    # Passive robot: the human alone needs 3 steps, worth gamma^2.
    assert np.allclose(labels(0), [[0.9**2, 0.0]])
    # Helpful robot: 2 steps, worth gamma^1, so the robot's policy raises V_h^e.
    assert np.allclose(labels(1), [[0.9, 0.0]])
    # Too little time for the passive robot.
    assert np.allclose(labels(0, horizon=2), [[0.0, 0.0]])
    # Already achieved: 1, without simulating.
    done_world = world.copy()
    done_world[CURRENT_BLOCKS] = 5
    assert np.allclose(labels(0, obs_list=((done_world, np.zeros(1), 0),)), [[1.0, 0.0]])


@pytest.mark.uses_rllib
def test_fragment_prev_actions_shift_by_one():
    batch = {SampleBatch.ACTIONS: np.array([4, 5, 6])}
    assert list(MbagAlphaZeroPolicy._fragment_prev_actions(batch)) == [0, 4, 5]
