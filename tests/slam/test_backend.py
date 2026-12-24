"""Gaussian store, memory policies, mapping, and navigation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from amari.backend.navigation import Navigator, OccupancyMap
from amari.backend.store import PARAMETERS, GaussianStore, pack_regions, region_centers
from amari.config import MappingConfig, NavigationConfig

from .conftest import INTRINSICS, make_pose


def parameters(means) -> dict[str, torch.Tensor]:
    means = torch.as_tensor(np.asarray(means), dtype=torch.float32)
    count = len(means)
    return {
        "means": means,
        "log_scales": torch.full((count, 3), -3.0),
        "quats": torch.tensor([1.0, 0, 0, 0]).repeat(count, 1),
        "logit_opacity": torch.linspace(-1, 1, count),
        "color_logit": torch.zeros(count, 3),
    }


def filled_store(rng, hierarchical=True) -> GaussianStore:
    """Three batches of 100 Gaussians, created by keyframes 0, 10 and 20."""
    store = GaussianStore(0.5, hierarchical, device="cpu")

    for anchor in (0, 10, 20):
        store.add(parameters(rng.uniform(-3, 3, (100, 3))), anchor)

    store.active["contribution"] = torch.as_tensor(rng.permutation(300), dtype=torch.float32)
    return store


VIEW = torch.eye(4)
K = torch.tensor([160.0, 160, 160, 120])


# -- Storage ------------------------------------------------------------------


def test_regions_contain_their_points(rng):
    points = torch.as_tensor(rng.uniform(-20, 20, (500, 3)), dtype=torch.float32)
    centers = region_centers(pack_regions(points, 0.5), 0.5)
    assert ((points - centers).abs() <= 0.25 + 1e-5).all()


def test_archiving_moves_data_without_losing_any(rng):
    store = filled_store(rng)
    before = store.snapshot()
    store.set_working_set([VIEW], K, (320, 240))

    assert store.num_active > 0 and store.num_archived > 0 and len(store) == 300
    assert all(block["means"].device.type == "cpu" for block in store.archive.values())

    # Every archived block holds exactly the Gaussians of its region.
    for key, block in store.archive.items():
        assert (pack_regions(block["means"], 0.5) == key).all()

    store.activate_all()
    after = store.snapshot()
    order = [np.lexsort(data["means"].T) for data in (before, after)]

    for key in before:
        np.testing.assert_array_equal(before[key][order[0]], after[key][order[1]])


def test_everything_in_view_is_active(rng):
    store = filled_store(rng)
    store.set_working_set([VIEW], K, (320, 240))
    archived = torch.cat([block["means"] for block in store.archive.values()])
    pixels = archived[:, :2] / archived[:, 2:] * 160 + torch.tensor([160.0, 120.0])
    visible = (archived[:, 2] > 0) & (pixels >= 0).all(1) & (pixels < torch.tensor([320.0, 240.0])).all(1)
    assert not visible.any()


def test_flat_storage_never_archives(rng):
    store = filled_store(rng, hierarchical=False)
    store.set_working_set([VIEW], K, (320, 240))
    assert store.num_archived == 0


@pytest.mark.parametrize(
    ("policy", "column"), [("fifo", "anchor"), ("opacity", "logit_opacity"), ("information_aware", "contribution")]
)
def test_policies_delete_the_lowest_scores_everywhere(rng, policy, column):
    store = filled_store(rng)
    values = np.sort(store.snapshot()[column])
    store.set_working_set([VIEW], K, (320, 240))
    removed = store.make_room(50, 200, policy)

    assert removed == 150 and len(store) == 150
    np.testing.assert_array_equal(np.sort(store.snapshot()[column]), values[150:])


def test_no_pruning_deletes_nothing(rng):
    store = filled_store(rng)
    assert store.make_room(1000, None, "no_pruning") == 0 and len(store) == 300


def test_anchor_motion_moves_only_attached_gaussians(rng):
    store = filled_store(rng)
    before = store.snapshot()
    store.set_working_set([VIEW], K, (320, 240))
    motion = make_pose([0, 0, np.pi / 2], [1, 0, 0])
    store.move_anchors({10: motion})
    after = store.snapshot()
    key = lambda data: np.lexsort((data["contribution"],))  # noqa: E731  Unique per Gaussian here.
    old, new = before["means"][key(before)], after["means"][key(after)]
    moved = before["anchor"][key(before)] == 10

    np.testing.assert_array_equal(old[~moved], new[~moved])
    np.testing.assert_allclose(new[moved], old[moved] @ motion[:3, :3].T + motion[:3, 3], atol=1e-5)
    np.testing.assert_allclose(np.abs(after["quats"][key(after)][moved]), [[2**-0.5, 0, 0, 2**-0.5]] * 100, atol=1e-6)


def test_neighbourhood_finds_all_regions_with_close_points(rng):
    store = filled_store(rng)
    means = store.active["means"]
    close = means.norm(dim=1) < 1.0
    expected = set(pack_regions(means[close], 0.5).tolist())
    assert expected <= set(store.neighbourhood(np.zeros(3), 1.0).tolist())


# -- Mapping (GPU) ------------------------------------------------------------


def checker_view(size=(640, 480)):
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    image = np.stack([(x // 40 % 2) * 200, (y // 40 % 2) * 200, np.full_like(x, 90)], -1).astype(np.uint8)
    return image, np.full((size[1], size[0]), 2.0, np.float32)


def make_mapper(**settings):
    from amari.backend.mapper import Mapper

    defaults = {"iterations": 60, "new_gaussians": 8000, "max_gaussians": 10000, "policy": "information_aware"}
    return Mapper(MappingConfig(**{**defaults, **settings}), INTRINSICS, (640, 480), 0)


def test_mapper_reproduces_the_image_and_keeps_its_budget(needs_gpu):
    mapper = make_mapper(iterations=150)
    image, depth = checker_view()

    for index in range(3):
        mapper.add_keyframe(index, make_pose([0, 0, 0], [0.1 * index, 0, 0]), np.roll(image, -25 * index, 1), depth,
                            None, densify=True)  # fmt: skip
        assert len(mapper.store) <= 10000

    rendered, rendered_depth, _ = mapper.render_from(np.eye(4))
    target = mapper.shrink(image)
    psnr = 10 * np.log10(255**2 / np.mean((rendered.astype(float) - target) ** 2))
    assert psnr > 20
    assert np.median(rendered_depth) == pytest.approx(2.0, rel=0.05)


def test_mapper_projects_gaussians_to_their_pixels(needs_gpu):
    """Guards the pixel-centre convention between tracker, mapper and gsplat."""
    mapper = make_mapper()
    # Full-resolution pixels 200 and 201 become pixel 100, centred at 200.5.
    point = [[(200.5 - 320) / 500 * 2, (100.5 - 240) / 500 * 2, 2.0]]
    values = parameters(point)
    values["logit_opacity"][:] = 5.0
    values["log_scales"][:] = -5.5
    mapper.store.add(values, 0)
    alpha = mapper.render_from(np.eye(4))[2]
    y, x = np.mgrid[0:240, 0:320]
    assert (alpha * x).sum() / alpha.sum() == pytest.approx(100, abs=0.02)
    assert (alpha * y).sum() / alpha.sum() == pytest.approx(50, abs=0.02)


def test_unreliable_keyframes_create_no_gaussians(needs_gpu):
    mapper = make_mapper()
    image, depth = checker_view()
    assert mapper.add_keyframe(0, np.eye(4), image, depth, None, densify=False)["added"] == 0
    assert len(mapper.store) == 0


def test_contribution_matches_the_exact_jacobian(needs_gpu, monkeypatch):
    """The random probes must estimate the trace of J^T J of each Gaussian centre."""
    from amari.backend import mapper as module

    monkeypatch.setattr(module, "PROBES", 400)
    mapper = make_mapper(downscale=16)
    values = parameters([[0, 0, 2.0], [0.4, 0.2, 3.0], [-0.3, 0.1, 1.5]])
    values["log_scales"][:] = -2.0
    values["color_logit"] = torch.tensor([[2.0, 0, 0], [0, 1, 0], [-1, 0, 2]])
    mapper.store.add(values, 0)
    image, depth = checker_view()
    view = module.View(0, np.eye(4), torch.from_numpy(mapper.shrink(image)), None, None)
    mapper._measure_contribution([view])

    active = mapper.store.active
    frozen = {key: active[key] for key in PARAMETERS}
    render = lambda means: mapper._render({**frozen, "means": means}, torch.eye(4, device="cuda"))[0]  # noqa: E731
    step, exact = 1e-3, torch.zeros(3, device="cuda")

    for axis in range(3):
        for row in range(3):
            shift = torch.zeros(3, 3, device="cuda")
            shift[row, axis] = step
            derivative = (render(active["means"] + shift) - render(active["means"] - shift)) / (2 * step)
            exact[row] += derivative.square().sum()

    np.testing.assert_allclose(active["contribution"].cpu(), exact.cpu(), rtol=0.25)


# -- Navigation ---------------------------------------------------------------


def wall_scene(grid: OccupancyMap, repeats: int = 4) -> None:
    """Look along +z at a wall 2 m away."""
    for _ in range(repeats):
        grid.integrate(np.eye(4), np.full((480, 640), 2.0, np.float32), INTRINSICS, 6, 3.5)


def test_depth_becomes_free_space_and_a_wall():
    grid = OccupancyMap(0.1)
    wall_scene(grid)
    at = lambda *point: tuple(grid.cell(np.array(point)))  # noqa: E731
    assert grid.free[at(0, 0, 1.0)] and not grid.occupied[at(0, 0, 1.0)]
    assert grid.occupied[at(0, 0, 2.01)]
    assert not grid.observed[at(0, 0, 2.35)]  # Behind the wall: unknown.


def test_distant_surfaces_only_carve_free_space():
    grid = OccupancyMap(0.1)
    grid.integrate(np.eye(4), np.full((480, 640), 5.0, np.float32), INTRINSICS, 6, 3.5)
    assert not grid.occupied.any() and grid.free.any()


def test_growing_the_grid_keeps_world_positions():
    grid = OccupancyMap(0.1)
    wall_scene(grid, 1)
    before = {tuple(np.round(p, 6)) for p in grid.center(np.argwhere(grid.log_odds > 0))}
    grid.ensure(np.array([[-5.0, -5, -5], [5, 5, 5]]))
    assert {tuple(np.round(p, 6)) for p in grid.center(np.argwhere(grid.log_odds > 0))} == before


def navigator(goal, **settings) -> Navigator:
    return Navigator(NavigationConfig(voxel_size_m=0.1, robot_radius_m=0.15, **settings), np.array(goal, float))


def test_plan_avoids_the_wall_and_reports_its_clearance():
    planner = navigator([0, 0, 2.8])
    wall_scene(planner.map)
    plan = planner.step(0, np.zeros(3), True)
    obstacles = planner.map.center(np.argwhere(planner.map.occupied))
    distances = np.linalg.norm(plan.path[:, None] - obstacles[None], axis=2)

    assert plan.status == "ok" and plan.reason == "initial"
    assert distances.min() >= 0.15 and distances.min() == pytest.approx(plan.clearance_m, abs=1e-6)
    assert plan.length_m > 2.8 and plan.unknown_fraction > 0


def test_replans_only_when_needed():
    planner = navigator([0, 0, 2.8])
    planner.map.ensure(np.array([[-2.0, -2, -1], [2, 2, 4]]))
    assert planner.step(0, np.zeros(3), True).reason == "initial"
    assert planner.step(1, np.array([0, 0, 0.1]), True) is None  # Still on a valid path.
    wall_scene(planner.map)
    assert planner.step(2, np.array([0, 0, 0.1]), True).reason == "blocked"
    assert planner.step(3, np.array([0, -1.5, -0.8]), False).reason == "off_path"


def test_enclosed_goal_gives_no_path():
    planner = navigator([0, 0, 0])
    planner.map.ensure(np.array([[-2.0, -2, -2], [2, 2, 2]]))
    centers = planner.map.center(np.indices(planner.map.log_odds.shape).reshape(3, -1).T)
    shell = np.abs(np.abs(centers).max(axis=1) - 0.75) < 0.06
    planner.map.log_odds.reshape(-1)[shell] = 3.0
    plan = planner.step(0, np.array([1.6, 1.6, 1.6]), True)
    assert plan.status == "no_path" and len(plan.path) == 0


def test_frozen_map_ignores_new_depth():
    planner = navigator([0, 0, 1])
    planner.frozen = True
    planner.update_map(np.eye(4), np.full((480, 640), 2.0, np.float32), INTRINSICS)
    assert not planner.map.observed.any()
