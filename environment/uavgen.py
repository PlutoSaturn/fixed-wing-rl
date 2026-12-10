#!/usr/bin/env python3
"""
uavgen.py - obstacle environments at the scale of the small fixed-wing (HEEWING T2 Cruza class).

Each environment has:
  * trees and buildings, by COUNT: N_TREES and N_BUILDINGS are drawn per environment and placed
    at random along the corridor (start and goal kept clear);
  * generic obstacles (spheroids, oriented cylinders, boxes) by FILL, as in envgen.py: a fill
    target is drawn from OCCUPANCY_RANGE and random generic obstacles are kept until they fill
    that fraction of the box (counted on the generic obstacles only).
Environments whose straight start-goal line is free are rejected. It reuses envgen's obstacle
shapes and file format (envgen.py itself is not changed). The two new types:

    tree       a trunk (upright cylinder from the ground) and a porous canopy (spheroid). The canopy
               is solid for collisions, but carries a leaf density, extinction_per_m: a sensor ray
               that crosses c metres of canopy passes through with probability exp(-extinction * c)
               and otherwise returns from a random depth inside it. (Sensor simulation reads it.)
    building   an upright box standing on the ground, at any heading

There are no walls. All sizes are in metres (envgen gives its generic sizes as fractions of the
smallest box dimension; here they are set directly, at tree to building scale).

The box is sized for about 4 minutes of flight (4,100 m at a stand-in cruise of 17 m/s), with the
ceiling at tree height so most trees cannot be flown over: passing over one needs the vehicle
radius + margin (4.2 m) between its top and the ceiling, so only trees under ~26 m can be hopped.
Start and goal are at tree height (ENDPOINT_HEIGHT).

Files with trees need the "tree" type registered, which importing this module does:
    import environment.uavgen          # then envgen.Environment.from_dict / load_environments work

Usage (normally through supervised-learning-main/generate_envs.py --generator uav):
    python environment/uavgen.py --n 3 --seed 0 --out uav_envs.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from environment import envgen                                                    # noqa: E402
from environment.envgen import (Box, Cylinder, EnvConfig, Environment, EnvironmentGenerator,  # noqa: E402
                                Obstacle, Spheroid, _r_eq)


# ==========================================================================
# USER SETTINGS (stand-in values; metres unless noted)
# ==========================================================================
WORKSPACE_SIZE     = (4100.0, 400.0, 30.0)    # about 4 min at 17 m/s; ceiling at tree height
VEHICLE_RADIUS     = 0.6                      # half the 1.2 m wingspan
SAFETY_MARGIN      = 3.0                      # extra clearance (GPS / estimator error)

OCCUPANCY_RANGE    = (0.005, 0.01)            # fill target for the GENERIC obstacles only

TYPE_WEIGHTS = {                              # the generic obstacles' mix (trees and buildings
    "spheroid": 1.0,                          #   are placed by count, below)
    "oriented_cylinder": 1.0,
    "box": 1.0,
}
N_TREES            = (60, 200)                # per environment, drawn uniformly
N_BUILDINGS        = (10, 40)
ENDPOINT_HEIGHT    = (8.0, 22.0)              # start / goal height above the ground

# generic obstacle sizes, metres (log-uniform, as in envgen); orientations are envgen's defaults
SPHEROID_RADIUS    = (3.0, 15.0)      # equatorial semi-axis (polar = this x envgen's aspect 0.5-2)
BOX_HALF_EXTENT    = (3.0, 15.0)      # each side
CYLINDER_RADIUS    = (0.5, 4.0)
CYLINDER_LENGTH    = (10.0, 60.0)     # end cap to end cap

# trees
TREE_HEIGHT        = (15.0, 30.0)     # ground to canopy top
TREE_CANOPY_RADIUS = (2.5, 7.0)       # horizontal canopy semi-axis
TREE_CANOPY_ASPECT = (0.8, 1.6)       # vertical / horizontal canopy semi-axis
TREE_CANOPY_BASE   = (2.0, 8.0)       # ground to canopy bottom (the bare trunk below it)
TREE_TRUNK_RADIUS  = (0.15, 0.4)
TREE_LEAF_MFP      = (1.5, 6.0)       # mean free path of a ray inside the canopy (m):
                                      #   extinction_per_m = 1 / this (dense ... sparse)

# buildings
BUILDING_HALF_FOOTPRINT = (4.0, 20.0) # half-extent of each side of the footprint
BUILDING_HEIGHT    = (4.0, 30.0)     # up to the ceiling

# everything else (generic sizes, rotations, endpoints, retries) comes from envgen's defaults,
# except these, which match the C172 datasets
ENDPOINT_MODE      = "ends"           # start near one end of the corridor, goal near the other


# --------------------------------------------------------------------------
# obstacle types
# --------------------------------------------------------------------------
@dataclass
class Canopy(Spheroid):
    """A tree's canopy: an envgen Spheroid (same collision constraint, kind 'spheroid', so solvers
    and caches treat it as one) plus its leaf density for sensor rays."""
    extinction_per_m: float = 0.3

    def to_dict(self):
        d = super().to_dict()
        d["extinction_per_m"] = float(self.extinction_per_m)
        return d


@dataclass
class Tree(Obstacle):
    """Trunk + canopy. Two convex pieces (like envgen's walls, which are several boxes):
        h = min(h_trunk, h_canopy)    (outside both)
    The trunk is an upright pillar from the ground to the canopy centre."""
    trunk: Cylinder
    canopy: Canopy
    kind = "tree"
    n_features = 12

    def __post_init__(self):
        if isinstance(self.trunk, dict):
            t = dict(self.trunk)
            t.pop("type", None)
            self.trunk = Cylinder(**t)
        if isinstance(self.canopy, dict):
            c = dict(self.canopy)
            c.pop("type", None)
            self.canopy = Canopy(**c)

    def pieces(self):
        return [self.trunk, self.canopy]

    def constraint(self, p, d=0.0):
        return np.minimum(self.trunk.constraint(p, d), self.canopy.constraint(p, d))

    def gradient(self, p, d=0.0):
        use_trunk = self.trunk.constraint(p, d) < self.canopy.constraint(p, d)
        return np.where(np.asarray(use_trunk)[..., None], self.trunk.gradient(p, d), self.canopy.gradient(p, d))

    def formula(self, d):
        return f"tree: trunk [{self.trunk.formula(d)}] OR canopy [{self.canopy.formula(d)}]"

    def features(self):
        c = self.canopy
        return np.r_[self.trunk.center_xy, self.trunk.radius, self.trunk.z_top,
                     c.center, c.radii, c.extinction_per_m, 0.0]

    def equivalent_radius(self):
        return _r_eq(4.0 / 3.0 * np.pi * float(np.prod(self.canopy.radii)))

    def to_dict(self):
        return {"type": self.kind, "trunk": self.trunk.to_dict(), "canopy": self.canopy.to_dict()}


envgen.OBSTACLE_TYPES.setdefault("tree", Tree)        # so Environment.from_dict can read trees


# --------------------------------------------------------------------------
# generator
# --------------------------------------------------------------------------
@dataclass
class UavConfig(EnvConfig):
    """envgen's settings with this scale's defaults, plus tree and building sizes."""
    size: tuple = WORKSPACE_SIZE
    vehicle_radius: float = VEHICLE_RADIUS
    margin: float = SAFETY_MARGIN
    occupancy_range: tuple = OCCUPANCY_RANGE
    type_weights: dict = field(default_factory=lambda: dict(TYPE_WEIGHTS))
    max_walls: int = 0
    endpoint_mode: str = ENDPOINT_MODE
    spheroid_radius: tuple = SPHEROID_RADIUS        # metres here (envgen: fractions of the box)
    box_half_extent: tuple = BOX_HALF_EXTENT
    cylinder_radius: tuple = CYLINDER_RADIUS
    cylinder_length: tuple = CYLINDER_LENGTH
    min_obstacle_radius: float = 0.0                # sizes are set directly; nothing dropped
    n_trees: tuple = N_TREES
    n_buildings: tuple = N_BUILDINGS
    endpoint_height: tuple = ENDPOINT_HEIGHT
    tree_height: tuple = TREE_HEIGHT
    tree_canopy_radius: tuple = TREE_CANOPY_RADIUS
    tree_canopy_aspect: tuple = TREE_CANOPY_ASPECT
    tree_canopy_base: tuple = TREE_CANOPY_BASE
    tree_trunk_radius: tuple = TREE_TRUNK_RADIUS
    tree_leaf_mfp: tuple = TREE_LEAF_MFP
    building_half_footprint: tuple = BUILDING_HALF_FOOTPRINT
    building_height: tuple = BUILDING_HEIGHT


class UavEnvironmentGenerator(EnvironmentGenerator):
    """envgen's generator with trees and buildings (by count) added and walls removed. Same
    interface: UavEnvironmentGenerator(cfg, seed).generate() -> envgen.Environment."""

    GENERIC = ("spheroid", "oriented_cylinder", "box", "cylinder")

    def __init__(self, cfg: UavConfig = None, seed=None):
        cfg = cfg or UavConfig()
        bad = set(cfg.type_weights) - set(self.GENERIC)
        if bad:
            raise ValueError(f"type_weights is for the generic obstacles only ({', '.join(self.GENERIC)}); "
                             f"got {sorted(bad)} (no walls; trees / buildings are set by N_TREES / N_BUILDINGS)")
        base = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(EnvConfig)}
        super().__init__(EnvConfig(**base), seed)       # envgen's checks and proposers
        self.cfg = cfg
        self.scale = 1.0                                 # envgen multiplies sizes by this: metres
    def _sample_endpoints(self):
        """envgen's start / goal (one near each end), with their heights at tree level."""
        start, goal = super()._sample_endpoints()
        for p in (start, goal):
            p[2] = self.lo[2] + self.rng.uniform(*self.cfg.endpoint_height)
        return start, goal

    # ---- new types ---------------------------------------------------------
    def _propose_tree(self, start, goal, s=1.0):
        c, rng = self.cfg, self.rng
        H = rng.uniform(*c.tree_height)
        base = rng.uniform(*c.tree_canopy_base)
        rh = rng.uniform(*c.tree_canopy_radius)
        rv = min(rh * rng.uniform(*c.tree_canopy_aspect), 0.5 * (H - base))
        if rv < 1.0:
            return None                                # too short for its canopy: redraw
        xy = rng.uniform(self.lo[:2], self.hi[:2])
        z_ground = self.lo[2]
        canopy = Canopy(center=np.array([xy[0], xy[1], z_ground + H - rv]), radii=np.array([rh, rh, rv]),
                        angles_deg=np.zeros(3), extinction_per_m=1.0 / rng.uniform(*c.tree_leaf_mfp))
        trunk = Cylinder(center_xy=xy, radius=rng.uniform(*c.tree_trunk_radius), z_top=z_ground + H - rv)
        return Tree(trunk, canopy)

    def _propose_building(self, start, goal, s=1.0):
        c, rng = self.cfg, self.rng
        ex, ey = rng.uniform(*c.building_half_footprint, size=2)
        h = min(rng.uniform(*c.building_height), self.hi[2] - self.lo[2])
        xy = rng.uniform(self.lo[:2], self.hi[:2])
        return Box(center=np.array([xy[0], xy[1], self.lo[2] + 0.5 * h]),
                   half_extents=np.array([ex, ey, 0.5 * h]),
                   angles_deg=np.array([0.0, 0.0, rng.uniform(-180.0, 180.0)]))

    def _place_by_count(self, propose, n, keep_clear, tries_per=20):
        """n obstacles from `propose`, each redrawn (up to tries_per times) until clear of start / goal."""
        out = []
        for _ in range(n):
            for _ in range(tries_per):
                obs = propose(None, None)
                if obs is not None and self._clear_of(obs, keep_clear):
                    out.append(obs)
                    break
        return out

    # ---- trees and buildings by count, then envgen's fill loop for the generic obstacles ----
    def _try_generate(self):
        c, rng = self.cfg, self.rng
        target = rng.uniform(*c.occupancy_range)
        start, goal = self._sample_endpoints()
        keep_clear = [(np.stack([start, goal]), c.endpoint_clearance * self.d)]
        obstacles = (self._place_by_count(self._propose_tree, int(rng.integers(*c.n_trees, endpoint=True)), keep_clear)
                     + self._place_by_count(self._propose_building, int(rng.integers(*c.n_buildings, endpoint=True)),
                                            keep_clear))
        samples = rng.uniform(self.lo, self.hi, size=(c.occupancy_samples, 3))
        occupied = np.zeros(len(samples), dtype=bool)     # filled by the GENERIC obstacles only
        kinds = [k for k, w in c.type_weights.items() if w > 0]
        probs = np.array([c.type_weights[k] for k in kinds], float)
        probs /= probs.sum()
        min_r = c.min_obstacle_radius * self.scale

        size_scale, fails = 1.0, 0
        for _ in range(c.max_proposals):
            if occupied.mean() >= target:
                break
            kind = kinds[rng.choice(len(kinds), p=probs)]
            obs = self.proposers[kind](start, goal, size_scale)
            if obs is not None and obs.equivalent_radius() < min_r:
                continue                                 # too small to keep; not a placement failure
            if obs is not None and self._clear_of(obs, keep_clear):
                new_occ = occupied | (obs.constraint(samples, 0.0) < 0)
                if new_occ.mean() <= target + c.occupancy_tolerance:
                    obstacles.append(obs)
                    occupied, fails = new_occ, 0
                    continue
            fails += 1
            if fails >= c.shrink_after:                  # stuck: try smaller generic obstacles
                size_scale = max(size_scale * c.shrink_factor, c.min_size_scale)
                fails = 0
        else:
            return None                                  # ran out of proposals

        if occupied.mean() < target:
            return None
        line_blocked = self._line_blocked(start, goal, obstacles)
        if c.require_blocked_line and not line_blocked:
            return None

        u = rng.normal(size=3)
        start_vel = rng.uniform(0.0, c.start_speed_max) * u / np.linalg.norm(u)
        env = Environment(self.lo.copy(), self.hi.copy(), obstacles, start, start_vel,
                          goal, np.zeros(3), c.vehicle_radius, c.margin)
        total = float((env.constraint_values(samples, d=0.0) < 0).any(axis=0).mean())
        env.metrics = self._metrics(env, samples, line_blocked, target, total)
        env.metrics["generator"] = "uavgen"
        env.metrics["generic_fill"] = float(occupied.mean())     # what the target applies to
        env.metrics["n_trees"] = sum(o.kind == "tree" for o in obstacles)
        return env


def main():
    ap = argparse.ArgumentParser(description="UAV-scale obstacle environments (envgen format).")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save the environments to this JSON file")
    a = ap.parse_args()
    envs = []
    for i in range(a.n):
        seed = int(np.random.SeedSequence([a.seed, i]).generate_state(1)[0])
        env = UavEnvironmentGenerator(UavConfig(), seed=seed).generate()
        m = env.metrics
        print(f"env {i}: generic fill {m['generic_fill']:.3f} (target {m['occupancy_target']:.3f}), "
              f"total fill {m['occupancy_fraction']:.3f}, "
              f"{len(env.obstacles)} obstacles, {m['n_constraint_pieces']} pieces, {m['obstacle_counts']}")
        envs.append(env)
    if a.out:
        Path(a.out).write_text(json.dumps([e.to_dict() for e in envs]))


if __name__ == "__main__":
    main()