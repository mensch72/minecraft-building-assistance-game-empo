import random
from typing import Dict, List, Optional, Tuple, Type, TypedDict, Union

from typing_extensions import NotRequired

import numpy as np

from ..blocks import MinecraftBlocks
from ..types import WorldSize
from .goal_generator import GoalGenerator, GoalGeneratorConfig


class FixedPoolGoalGeneratorConfig(TypedDict):
    goal_generator: Union[str, Type[GoalGenerator]]
    """The inner generator used to build the pool (a name or a class)."""

    goal_generator_config: GoalGeneratorConfig
    num_goals: int
    """Number of distinct goals in the pool."""

    pool_seed: int
    """Seed for building the pool, so every instance builds the same pool."""

    regions: NotRequired[Optional[Tuple[int, int]]]
    """If set to (nx, nz), split the goal area's footprint into an nx by nz grid
    of regions and build goal k inside region k only (full height), so no two
    goals need the same cell. Requires num_goals <= nx * nz."""


class FixedPoolGoalGenerator(GoalGenerator):
    """
    Draws goals from a small fixed pool of structures made by an inner generator.

    The pool is built once per world size from ``pool_seed``, without touching the
    global random state, so any two instances with the same config hold the same
    pool. Used as the environment's goal generator, the true goal of each episode is
    one of the pool's ``num_goals`` structures. The human-power possible-goal sampler
    builds its own instance from the same config, so it samples from the same pool,
    which always contains the human's true goal.
    """

    config: FixedPoolGoalGeneratorConfig

    def __init__(self, config: GoalGeneratorConfig):
        super().__init__(config)
        if self.config["num_goals"] < 1:
            raise ValueError("num_goals must be at least 1")
        regions = self.config.get("regions")
        if regions is not None and self.config["num_goals"] > regions[0] * regions[1]:
            raise ValueError("num_goals must be at most the number of regions")

        inner = self.config["goal_generator"]
        if isinstance(inner, str):
            from . import ALL_GOAL_GENERATORS

            inner = ALL_GOAL_GENERATORS[inner]
        self.inner_goal_generator = inner(self.config["goal_generator_config"])
        self._pools: Dict[Tuple[int, int, int], List[MinecraftBlocks]] = {}

    def get_pool(self, size: WorldSize) -> List[MinecraftBlocks]:
        key = (size[0], size[1], size[2])
        if key not in self._pools:
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            try:
                random.seed(self.config["pool_seed"])
                np.random.seed(self.config["pool_seed"])
                regions = self.config.get("regions")
                if regions is not None:
                    self._pools[key] = [
                        self._goal_in_region(size, (regions[0], regions[1]), index)
                        for index in range(self.config["num_goals"])
                    ]
                else:
                    self._pools[key] = [
                        self._pad_to_width(
                            self.inner_goal_generator.generate_goal(size), size[0]
                        )
                        for _ in range(self.config["num_goals"])
                    ]
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        return self._pools[key]

    @staticmethod
    def _pad_to_width(goal: MinecraftBlocks, width: int) -> MinecraftBlocks:
        """
        Pad a structure to the full goal width at a fixed (seeded) x offset. MbagEnv
        places narrower structures at a random x offset, which would make the same
        pool goal appear in different places; at full width the placement is
        deterministic. The padding keeps the ground (dirt) that the environment would
        leave untouched next to the structure.
        """
        if goal.size[0] >= width:
            return goal
        padded = MinecraftBlocks((width, goal.size[1], goal.size[2]))
        padded.blocks[:, 0, :] = MinecraftBlocks.NAME2ID["dirt"]
        offset = random.randint(0, width - goal.size[0])
        padded.blocks[offset : offset + goal.size[0]] = goal.blocks
        padded.block_states[offset : offset + goal.size[0]] = goal.block_states
        return padded

    def _goal_in_region(
        self, size: WorldSize, regions: Tuple[int, int], index: int
    ) -> MinecraftBlocks:
        """
        A goal built by the inner generator inside region ``index`` of an
        ``regions[0]`` by ``regions[1]`` grid over the footprint, padded to the full
        size. Outside the region the goal is air above the ground layer and dirt on
        it (what the environment starts with), so it needs nothing built there.
        """
        nx, nz = regions
        width, depth = size[0] // nx, size[2] // nz
        if width < 1 or depth < 1:
            raise ValueError(f"goal area {size} is too small for {regions} regions")
        region_x, region_z = (index % nx) * width, (index // nx) * depth
        goal = self.inner_goal_generator.generate_goal((width, size[1], depth))
        padded = MinecraftBlocks(size)
        padded.blocks[:, 0, :] = MinecraftBlocks.NAME2ID["dirt"]
        x = region_x + random.randint(0, width - goal.size[0])
        z = region_z + random.randint(0, depth - goal.size[2])
        cells = (
            slice(x, x + goal.size[0]),
            slice(0, goal.size[1]),
            slice(z, z + goal.size[2]),
        )
        padded.blocks[cells] = goal.blocks
        padded.block_states[cells] = goal.block_states
        return padded

    def generate_goal(self, size: WorldSize) -> MinecraftBlocks:
        return random.choice(self.get_pool(size)).copy()
