"""Unified unit tests for Environment, BA*, BCD-BFS, C*, simplified epsilon*, and rl_ccpp."""

from pathlib import Path
import importlib.util
import math
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = CODE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ccpp import (
    ALL_DIRS,
    BCDRobot,
    BaStarRobot,
    COVERED,
    CStarRobot,
    Environment,
    EpsilonStarRobot,
    FREE,
    OBSTACLE,
    build_indoor_maps,
    compute_metrics,
    ensure_connected,
    find_free_start,
    minimum_spanning_tree_lower_bound,
)
from ccpp.analysis import exact_held_karp_open_path, holm_bonferroni, loglog_ols, wilcoxon_signed_rank
def _load_env_wrapper_module():
    spec = importlib.util.spec_from_file_location(
        "rl_env_wrapper_standalone",
        SRC_DIR / "ccpp" / "rl_ccpp" / "env_wrapper.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_rl_ew = _load_env_wrapper_module()
ActionMask = _rl_ew.ActionMask
GridEnvironment = _rl_ew.GridEnvironment
ObsBuilder = _rl_ew.ObsBuilder
tv_delta_on_cover = _rl_ew.tv_delta_on_cover

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_known_cstar(grid, start=(0, 0), diagonal=True, radius=2):
    env = Environment(grid, start=start)
    robot = CStarRobot(env, sense_radius=radius, diagonal=diagonal)
    h, w = len(grid), len(grid[0])
    for r in range(-1, h + 1):
        for c in range(-1, w + 1):
            rel = (c - start[1], r - start[0])
            if 0 <= r < h and 0 <= c < w:
                robot.belief[rel] = OBSTACLE if grid[r][c] == 1 else FREE
            else:
                robot.belief[rel] = OBSTACLE
    robot.belief[(0, 0)] = COVERED
    return robot


def _total_tv(covered_set):
    if not covered_set:
        return 0.0
    xs = [p[0] for p in covered_set]
    ys = [p[1] for p in covered_set]
    total = 0.0
    for x in range(min(xs) - 1, max(xs) + 2):
        for y in range(min(ys) - 1, max(ys) + 2):
            c = 1.0 if (x, y) in covered_set else 0.0
            cx = 1.0 if (x + 1, y) in covered_set else 0.0
            cy = 1.0 if (x, y + 1) in covered_set else 0.0
            total += math.sqrt((cx - c) ** 2 + (cy - c) ** 2)
    return total


class TestSharedEnvironment(unittest.TestCase):
    def test_bounds_and_obstacle_blocking(self):
        grid = [[0, 1], [0, 0]]
        env = Environment(grid, start=(0, 0))
        self.assertFalse(env.move("E"))
        self.assertFalse(env.move("N"))
        self.assertFalse(env.move("W"))
        self.assertTrue(env.move("S"))
        self.assertEqual(env._pos, (0, 1))

    def test_diagonal_prevents_corner_cutting(self):
        grid = [[0, 1], [1, 0]]
        env = Environment(grid, start=(0, 0))
        self.assertFalse(env.move("SE"))

        grid_one = [[0, 1], [0, 0]]
        env2 = Environment(grid_one, start=(0, 0))
        self.assertFalse(env2.move("SE"))

    def test_bresenham_occlusion(self):
        grid = [[0, 0, 1, 0, 0]]
        env = Environment(grid, start=(0, 0))
        sensed = env.sense(radius=4, line_of_sight=True)
        self.assertIn((1, 0), sensed)
        self.assertEqual(sensed[(2, 0)], OBSTACLE)
        self.assertNotIn((3, 0), sensed)
        self.assertNotIn((4, 0), sensed)

    def test_ensure_connected_removes_isolated_pocket(self):
        grid = [
            [0, 0, 1, 0],
            [0, 0, 1, 0],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
        ]
        cleaned = ensure_connected(grid)
        self.assertEqual(sum(1 for row in cleaned for v in row if v == 0), 4)
        self.assertEqual(cleaned[0][3], 1)

    def test_mst_lower_bound_connected_grid(self):
        grid = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        self.assertAlmostEqual(minimum_spanning_tree_lower_bound(grid, diagonal=True), 7.0, places=6)


class TestBaStarAndBCD(unittest.TestCase):
    def test_bastar_complete_coverage_with_backtracking(self):
        grid = [
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ]
        start = find_free_start(grid)
        env = Environment(grid, start=start)
        robot = BaStarRobot(env, sense_radius=2, diagonal=True)
        ok = robot.run(max_steps=5000)
        self.assertTrue(ok)
        m = compute_metrics(grid, start, robot.trail, 0.01)
        self.assertAlmostEqual(m["coverage_pct"], 100.0)

    def test_bcd_complete_coverage_small_grid(self):
        grid = [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ]
        start = find_free_start(grid)
        env = Environment(grid, start=start)
        robot = BCDRobot(env, sense_radius=2, diagonal=True)
        ok = robot.run(max_steps=5000)
        self.assertTrue(ok)
        m = compute_metrics(grid, start, robot.trail, 0.01)
        self.assertAlmostEqual(m["coverage_pct"], 100.0)


class TestCStarCore(unittest.TestCase):
    def test_rcg_split_and_merge_vertical_edge(self):
        grid = [[0] * 3 for _ in range(5)]
        robot = _make_known_cstar(grid, start=(0, 0))
        robot._add_node((0, 0), "Op")
        robot._add_node((0, 4), "Op")
        self.assertIn((0, 4), robot.adj[(0, 0)])
        robot._add_node((0, 2), "Op")
        self.assertNotIn((0, 4), robot.adj[(0, 0)])
        self.assertIn((0, 2), robot.adj[(0, 0)])
        robot._remove_node((0, 2))
        self.assertIn((0, 4), robot.adj[(0, 0)])

    def test_link_node_created_on_left_jump(self):
        grid = [[0] * 3 for _ in range(5)]
        robot = _make_known_cstar(grid, start=(2, 1))
        robot._add_node((-1, 0), "Op")
        robot._add_node((0, 0), "Op")
        robot._add_node((0, 2), "Op")
        robot.cur_node = (0, 0)
        robot._update_state((0, 0), (-1, 0), "L")
        self.assertEqual(robot.nodes[(0, 0)], "Cl")
        self.assertIn((0, 1), robot.link_nodes)

    def test_cstar_complete_on_indoor_lab(self):
        indoor = dict(build_indoor_maps())
        grid = indoor["indoor_lab"]
        start = find_free_start(grid)
        env = Environment(grid, start=start)
        robot = CStarRobot(env, sense_radius=2, diagonal=True)
        self.assertTrue(robot.run(max_steps=10000))
        m = compute_metrics(grid, start, robot.trail, 0.01)
        self.assertAlmostEqual(m["coverage_pct"], 100.0)


class TestEpsilonStarCore(unittest.TestCase):
    def test_epsilon_star_complete_and_no_corner_cut(self):
        grid = [
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ]
        start = find_free_start(grid)
        env = Environment(grid, start=start)
        robot = EpsilonStarRobot(env, sense_radius=2, diagonal=True, serpentine_priority=True)
        self.assertTrue(robot.run(max_steps=5000))
        m = compute_metrics(grid, start, robot.trail, 0.01)
        self.assertAlmostEqual(m["coverage_pct"], 100.0)
        # Verify no corner cutting anywhere in trail
        for (x0, y0), (x1, y1) in zip(robot.trail, robot.trail[1:]):
            dx, dy = x1 - x0, y1 - y0
            self.assertIn((dx, dy), ALL_DIRS.values())
            if dx and dy:
                r0, c0 = start[0] + y0, start[1] + x0
                self.assertEqual(grid[r0][c0 + dx], 0)
                self.assertEqual(grid[r0 + dy][c0], 0)

    def test_serpentine_toggle_changes_behavior(self):
        indoor = dict(build_indoor_maps())
        grid = indoor["indoor_lab"]
        start = find_free_start(grid)
        e1 = Environment(grid, start=start)
        r1 = EpsilonStarRobot(e1, sense_radius=2, diagonal=True, serpentine_priority=True)
        self.assertTrue(r1.run())
        e2 = Environment(grid, start=start)
        r2 = EpsilonStarRobot(e2, sense_radius=2, diagonal=True, serpentine_priority=False)
        self.assertTrue(r2.run())
        m1 = compute_metrics(grid, start, r1.trail, 0.01)
        m2 = compute_metrics(grid, start, r2.trail, 0.01)
        self.assertEqual(m1["coverage_pct"], 100.0)
        self.assertEqual(m2["coverage_pct"], 100.0)
        self.assertLess(m1["num_turns"], m2["num_turns"])


class TestRLCoreNonTorch(unittest.TestCase):
    def test_tv_delta_matches_brute_force(self):
        covered = {(0, 0), (1, 0), (0, 1), (2, 1)}
        candidates = [(1, 1), (2, 0), (0, 2), (3, 1), (1, 2)]
        for pt in candidates:
            before = _total_tv(covered)
            after = _total_tv(covered | {pt})
            expected_delta = after - before
            got_delta = tv_delta_on_cover(covered, pt[0], pt[1])
            self.assertAlmostEqual(got_delta, expected_delta, places=9)
            covered.add(pt)

    def test_action_mask_and_obs_builder_zero_leakage(self):
        grid = [
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]
        env = GridEnvironment(grid, start=(0, 0))
        belief = {(0, 0): COVERED}
        belief.update(env.sense(radius=2, line_of_sight=True))
        covered = {(0, 0)}
        frontier = {p for p, s in belief.items() if s == FREE and any(
            (p[0] + dx, p[1] + dy) in covered for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )}
        action_names = _rl_ew.PRIORITY8
        mask = ActionMask.action_mask(belief, covered, (0, 0), action_names)
        # PRIORITY8 = [N, S, E, W, NE, NW, SE, SW]
        # E is (1,0) obstacle; SE is (1,1) blocked by flanking obstacle at (1,0)
        self.assertFalse(bool(mask[2]))  # E
        self.assertFalse(bool(mask[6]))  # SE
        self.assertTrue(bool(mask[1]))   # S

        ob = ObsBuilder({"m": 4, "scale_factor": 2, "patch_size": 15, "channels_per_scale": 4})
        maps, local = ob.build(belief, covered, (0, 0), frontier, None, action_names, mask)
        self.assertEqual(maps.shape, (4, 4, 15, 15))
        self.assertEqual(local.shape, (48,))
        # Every scale must flag frontier presence channel (index 3) at center pixel (7, 7) or adjacent
        for s in range(4):
            self.assertGreaterEqual(float(maps[s, 3].max()), 1.0)


class TestAnalysisUtilities(unittest.TestCase):
    def test_held_karp_open_path_exact(self):
        open_3x3 = [[0] * 3 for _ in range(3)]
        opt = exact_held_karp_open_path(open_3x3, start=(0, 0), diagonal=True)
        self.assertAlmostEqual(opt, 8.0, places=6)

        utrap = [
            [0, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
        ]
        self.assertAlmostEqual(exact_held_karp_open_path(utrap, start=(0, 0), diagonal=True), 8.0, places=6)

    def test_wilcoxon_holm_loglog(self):
        x = [10, 12, 15, 18, 20, 22, 25, 30]
        y = [5, 7, 9, 10, 11, 13, 14, 18]
        res = wilcoxon_signed_rank(x, y)
        self.assertLess(res["p_value"], 0.02)
        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertAlmostEqual(adj[2], 0.06)
        self.assertAlmostEqual(adj[1], 0.06)
        fit = loglog_ols([10, 100, 1000], [100, 10000, 1000000])
        self.assertAlmostEqual(fit["slope"], 2.0, places=6)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=6)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_rl_sgcnn_parameter_count(self):
        from ccpp.rl_ccpp.models import SGCNN, SGCNNConfig, count_parameters
        model = SGCNN(SGCNNConfig())
        self.assertEqual(count_parameters(model), 263753)


if __name__ == "__main__":
    unittest.main()
