"""Orientations and centres from pairwise measurements."""

from __future__ import annotations

import numpy as np
import pytest

from frmony.geometry import exponential_map, random_rotations, relative_angle
from frmony.graph import build_pairs
from frmony.symmetry import fixed_directions, point_group
from frmony.synchronization.power_method import (
    collapse,
    polar_rows,
    synchronize,
)
from frmony.synchronization.rotations import (
    propagate_along_tree,
    synchronize_rotations,
)
from frmony.synchronization.translations import synchronize_shifts


def _symmetric_agreement(
    found: np.ndarray, truth: np.ndarray, group: np.ndarray, step: int = 1
) -> float:
    """How far the pairs agree [deg], allowing symmetry.

    With a point group the orientation of each particle is recovered only
    up to a member of it, independently of every other particle, so what
    has to be a group element is ``truth_i.T @ found_i @ found_j.T @
    truth_j``. Comparing the relative orientations directly, which is right
    without symmetry, is not right with it.
    """
    count = len(found)
    worst = 0.0
    for first in range(0, count, step):
        for second in range(first + 1, count, step):
            residual = (
                truth[first].T @ found[first] @ found[second].T @ truth[second]
            )
            closest = max(
                float(np.trace(residual @ element.T)) for element in group
            )
            worst = max(
                worst,
                float(
                    np.degrees(
                        np.arccos(np.clip(0.5 * (closest - 1.0), -1.0, 1.0))
                    )
                ),
            )
    return worst


def _centres_agree(
    found: np.ndarray, truth: np.ndarray, orientations: np.ndarray
) -> float:
    """How far the centres are from the truth, up to moving the structure.

    The freedom is ``t_i -> t_i - Q_i @ d``, so the best ``d`` is fitted
    out before comparing.
    """
    offset = np.linalg.lstsq(
        np.concatenate(orientations, axis=0),
        np.concatenate(truth - found, axis=0),
        rcond=None,
    )[0]
    return float(
        np.abs(
            (truth - found) - np.einsum('nij,j->ni', orientations, offset)
        ).max()
    )


def _agreement(found: np.ndarray, truth: np.ndarray) -> float:
    """How far the relative orientations are from the true ones [deg].

    Orientations are only ever known up to one global rotation, so what is
    compared is what each pair says, not the orientations themselves.
    """
    count = len(found)
    pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
    return float(
        np.max(
            [
                np.degrees(
                    relative_angle(found[i] @ found[j].T, truth[i] @ truth[j].T)
                )
                for i, j in pairs
            ]
        )
    )


def _measurements(
    rng: np.random.Generator,
    count: int,
    partners: int,
    noise: float = 0.0,
    symmetry: str = 'C1',
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    truth = random_rotations(rng, count)
    # The partners asked for throughout this file are two and a half
    # times what they once were. `build_pairs` used to hand out that
    # many more than it was asked for, and the tolerances below were
    # measured on those graphs, so asking for what they really had keeps
    # each test measuring what it measured.
    left, right = build_pairs(count, partners, rng)
    group = point_group(symmetry)
    chosen = group[rng.integers(0, len(group), len(left))]
    measured = truth[left] @ chosen @ np.swapaxes(truth[right], -2, -1)

    if noise > 0.0:
        angles = rng.normal(0.0, noise, size=(len(left), 3))
        from frmony.geometry import exponential_map

        measured = measured @ exponential_map(np.radians(angles))
    return truth, left, right, measured


# ------------------------------------------------------------ power method


def test_polar_rows_orthonormalizes(rng: np.random.Generator) -> None:
    blocks = rng.normal(size=(16, 3, 7))
    projected = polar_rows(blocks)
    gram = np.einsum('nir,njr->nij', projected, projected)
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(3), gram.shape), atol=1e-12
    )


def test_synchronize_recovers_the_orientations(
    rng: np.random.Generator,
) -> None:
    truth, left, right, measured = _measurements(rng, 60, 20)
    weights = rng.uniform(0.5, 2.0, len(left))

    found, iterations = synchronize(60, left, right, measured, weights)
    assert 1 < iterations < 512
    assert _agreement(found, truth) < 0.01


def test_synchronize_survives_noise(rng: np.random.Generator) -> None:
    truth, left, right, measured = _measurements(rng, 80, 24, noise=5.0)
    weights = np.ones(len(left))

    found, _ = synchronize(80, left, right, measured, weights)
    assert _agreement(found, truth) < 8.0


def test_the_result_is_a_rotation_not_a_reflection(
    rng: np.random.Generator,
) -> None:
    """The closest orthogonal matrix is not the closest rotation.

    Letting a reflection through would mirror the structure, and nothing
    downstream would notice.
    """
    _, left, right, measured = _measurements(rng, 40, 15, noise=3.0)
    found, _ = synchronize(40, left, right, measured, np.ones(len(left)))
    np.testing.assert_allclose(np.linalg.det(found), 1.0, atol=1e-9)


def test_collapse_is_not_fooled_by_degenerate_singular_values(
    rng: np.random.Generator,
) -> None:
    """The trap that cost an afternoon.

    At the solution every lifted block is the same rotation times one
    common matrix, and all three singular values of the stack are equal.
    Taking an arbitrary basis of that degenerate subspace leaves a nearly
    singular matrix in the way, and the orientations come out scrambled
    while the objective sits at its maximum.
    """
    count = 50
    truth = random_rotations(rng, count)
    for rank in (3, 5, 7):
        lifted = np.zeros((count, 3, rank))
        # Any common matrix with orthonormal rows is a valid solution.
        common = polar_rows(rng.normal(size=(1, 3, rank)))[0]
        lifted[:] = truth @ common
        assert _agreement(collapse(lifted), truth) < 1e-4


def test_a_weight_of_zero_ignores_a_pair(rng: np.random.Generator) -> None:
    truth, left, right, measured = _measurements(rng, 40, 15)
    weights = np.ones(len(left))

    spoiled = measured.copy()
    spoiled[0] = random_rotations(rng, 1)[0]
    weights[0] = 0.0

    found, _ = synchronize(40, left, right, spoiled, weights)
    assert _agreement(found, truth) < 0.01


def test_synchronize_refuses_nonsense(rng: np.random.Generator) -> None:
    _, left, right, measured = _measurements(rng, 10, 8)
    weights = np.ones(len(left))
    with pytest.raises(ValueError, match='each pair'):
        synchronize(10, left, right, measured, weights[:-1])
    with pytest.raises(ValueError, match='not negative'):
        synchronize(10, left, right, measured, -weights)
    with pytest.raises(ValueError, match='3x3'):
        synchronize(10, left, right, measured[:, :2], weights)
    with pytest.raises(ValueError, match='rank'):
        synchronize(10, left, right, measured, weights, rank=2)


def test_no_pairs_keeps_the_start(rng: np.random.Generator) -> None:
    start = random_rotations(rng, 5)
    found, iterations = synchronize(
        5,
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        np.zeros((0, 3, 3)),
        np.zeros(0),
        start=start,
    )
    assert iterations == 0
    assert _agreement(found, start) < 1e-4


# ------------------------------------------------------------------- tree


def test_the_tree_satisfies_its_own_edges(rng: np.random.Generator) -> None:
    """A tree has no cycles, so nothing can disagree along it."""
    truth, left, right, measured = _measurements(rng, 50, 12)
    weights = rng.uniform(0.1, 1.0, len(left))

    found = propagate_along_tree(50, left, right, measured, weights)
    assert _agreement(found, truth) < 0.01


def test_the_tree_is_a_good_start(rng: np.random.Generator) -> None:
    truth, left, right, measured = _measurements(rng, 60, 15, noise=6.0)
    weights = np.ones(len(left))

    start = propagate_along_tree(60, left, right, measured, weights)
    found, iterations = synchronize(
        60, left, right, measured, weights, start=start
    )
    assert _agreement(found, truth) < 15.0
    assert iterations < 512


# -------------------------------------------------------------- the driver


def test_the_driver_recovers_the_orientations(
    rng: np.random.Generator,
) -> None:
    truth, left, right, measured = _measurements(rng, 60, 20, noise=4.0)
    result = synchronize_rotations(
        60, left, right, measured, np.ones(len(left))
    )
    assert _agreement(result.orientations, truth) < 10.0
    assert result.kept.all()
    assert np.degrees(np.median(result.residuals)) < 8.0


@pytest.mark.parametrize('symmetry', ['C2', 'C4', 'D2'])
def test_a_symmetric_particle_still_synchronizes(
    rng: np.random.Generator, symmetry: str
) -> None:
    """Each measurement is on an arbitrary member of its coset.

    Handed to the synchronization unchanged, these average over the orbit
    instead of settling on it. Snapping them back first is what makes the
    problem solvable at all.
    """
    count = 60
    truth, left, right, measured = _measurements(
        rng, count, 24, noise=2.0, symmetry=symmetry
    )
    result = synchronize_rotations(
        count,
        left,
        right,
        measured,
        np.ones(len(left)),
        symmetry=symmetry,
        rounds=6,
    )
    worst = _symmetric_agreement(
        result.orientations, truth, point_group(symmetry)
    )
    assert worst < 15.0


def test_ignoring_symmetry_fails(rng: np.random.Generator) -> None:
    """The case that makes the symmetry handling worth having."""
    count = 60
    truth, left, right, measured = _measurements(rng, count, 24, symmetry='C4')
    group = point_group('C4')

    naive = synchronize_rotations(
        count,
        left,
        right,
        measured,
        np.ones(len(left)),
        symmetry='C1',
        reject_above=None,
    )
    aware = synchronize_rotations(
        count, left, right, measured, np.ones(len(left)), symmetry='C4'
    )

    assert _symmetric_agreement(aware.orientations, truth, group, 7) < 5.0
    assert _symmetric_agreement(naive.orientations, truth, group, 7) > 20.0


def test_outliers_are_dropped(rng: np.random.Generator) -> None:
    count = 60
    truth, left, right, measured = _measurements(rng, count, 24, noise=2.0)
    spoiled = measured.copy()
    broken = rng.permutation(len(left))[: len(left) // 8]
    spoiled[broken] = random_rotations(rng, len(broken))

    result = synchronize_rotations(
        count, left, right, spoiled, np.ones(len(left)), rounds=4
    )
    assert not result.kept[broken].all(), 'the bad pairs should be noticed'
    assert _agreement(result.orientations, truth) < 15.0


def test_the_driver_refuses_nonsense(rng: np.random.Generator) -> None:
    _, left, right, measured = _measurements(rng, 10, 8)
    with pytest.raises(ValueError, match='two particles'):
        synchronize_rotations(1, left, right, measured, np.ones(len(left)))
    with pytest.raises(ValueError, match='one pair'):
        synchronize_rotations(
            10,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 3, 3)),
            np.zeros(0),
        )


# ------------------------------------------------------------------ shifts


def test_shifts_are_recovered(rng: np.random.Generator) -> None:
    count = 50
    truth = random_rotations(rng, count)
    centres = rng.normal(0.0, 3.0, size=(count, 3))
    centres -= centres.mean(axis=0)
    left, right = build_pairs(count, 15, rng)

    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    measured = centres[left] - np.einsum('pij,pj->pi', relative, centres[right])

    found, residuals = synchronize_shifts(count, left, right, measured, truth)
    assert residuals.max() < 1e-7
    # Up to a move of the structure, which no measurement can see.
    assert _centres_agree(found, centres, truth) < 1e-6


def test_shifts_fix_the_gauge(rng: np.random.Generator) -> None:
    """Moving the structure leaves every measurement alone, so the answer
    needs a convention to be unique.

    The freedom is not a constant shift of the centres. Taking the
    structure to ``S(y - d)`` sends ``t_i`` to ``t_i - Q_i @ d``, which is
    different for every particle, and that is what the gauge removes.
    """
    count = 30
    truth = random_rotations(rng, count)
    centres = rng.normal(0.0, 2.0, size=(count, 3))
    left, right = build_pairs(count, 12, rng)
    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    measured = centres[left] - np.einsum('pij,pj->pi', relative, centres[right])

    found, residuals = synchronize_shifts(count, left, right, measured, truth)
    assert residuals.max() < 1e-6

    # The convention: the structure sits at the middle of its own box.
    np.testing.assert_allclose(
        np.einsum('nji,nj->i', truth, found), 0.0, atol=1e-6
    )

    # And what is left over is exactly a move of the structure.
    offset = np.linalg.lstsq(
        np.concatenate(truth, axis=0),
        np.concatenate(centres - found, axis=0),
        rcond=None,
    )[0]
    np.testing.assert_allclose(
        centres - found, np.einsum('nij,j->ni', truth, offset), atol=1e-6
    )


def test_shifts_survive_noise(rng: np.random.Generator) -> None:
    count = 60
    truth = random_rotations(rng, count)
    centres = rng.normal(0.0, 3.0, size=(count, 3))
    centres -= centres.mean(axis=0)
    left, right = build_pairs(count, 20, rng)
    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    measured = centres[left] - np.einsum('pij,pj->pi', relative, centres[right])
    measured = measured + rng.normal(0.0, 0.3, size=measured.shape)

    found, residuals = synchronize_shifts(count, left, right, measured, truth)
    assert np.abs(found - centres).max() < 1.0
    assert np.median(residuals) < 1.0


def test_weights_tilt_the_fit(rng: np.random.Generator) -> None:
    count = 40
    truth = random_rotations(rng, count)
    centres = rng.normal(0.0, 2.0, size=(count, 3))
    centres -= centres.mean(axis=0)
    left, right = build_pairs(count, 15, rng)
    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    measured = centres[left] - np.einsum('pij,pj->pi', relative, centres[right])

    spoiled = measured.copy()
    spoiled[::7] += 20.0
    weights = np.ones(len(left))
    weights[::7] = 0.0

    found, _ = synchronize_shifts(count, left, right, spoiled, truth, weights)
    assert _centres_agree(found, centres, truth) < 1e-6


def _symmetric_pairs(
    rng: np.random.Generator, name: str, count: int
) -> tuple[np.ndarray, ...]:
    """Pairs of particles with a point group, off their axes.

    Each pair is measured under a copy of its own, as a search would, and
    its shift is the one that goes with that copy. The last thing returned
    is the group in the frame of the orientations, which is the named one
    turned by whatever the synchronization settled on.
    """
    named = point_group(name)
    frame = random_rotations(rng, 1)[0]
    orientations = random_rotations(rng, count) @ frame
    group = frame.T @ named @ frame
    centres = rng.normal(0.0, 3.0, size=(count, 3))
    left, right = build_pairs(count, 14, rng)
    copies = group[rng.integers(0, len(group), len(left))]
    measured = (
        orientations[left] @ copies @ np.swapaxes(orientations[right], -2, -1)
    )
    shifts = centres[left] - np.einsum('pij,pj->pi', measured, centres[right])
    return orientations, centres, left, right, measured, shifts, group


def _off_the_axis(
    found: np.ndarray,
    truth: np.ndarray,
    orientations: np.ndarray,
    group: np.ndarray,
) -> float:
    """How far the centres are from the truth, up to moving the structure
    the only way its symmetry allows: along the axis, if it has one."""
    moved = np.einsum('nji,nj->ni', orientations, found - truth)
    free = fixed_directions(group)
    return float(np.abs(moved - moved.mean(axis=0) @ free).max())


@pytest.mark.parametrize('name', ['C1', 'C2', 'C4', 'C7', 'D2', 'D7', 'T', 'O'])
def test_the_shifts_of_symmetric_particles_are_recovered(
    rng: np.random.Generator, name: str
) -> None:
    """A shift belongs to the copy it was measured under.

    Off the axis the copies have different shifts, and a centre can only be
    right if each is read against its own. Without the copies, which is
    what this did, every one of these but C1 is out by the size of the
    displacements themselves; the last assertion holds that in place, so
    that this test is known to be able to fail.
    """
    q, centres, left, right, measured, shifts, group = _symmetric_pairs(
        rng, name, 40
    )
    found, residuals = synchronize_shifts(
        40, left, right, shifts, q, measurements=measured, group=group
    )
    # Without symmetry the solver is exact to 1e-6. With one the centres are
    # damped, by 0.1 against a pair's one: measured, 0.009 at worst here
    # for a centre and 0.015 for a pair.
    tolerance = 1e-6 if name == 'C1' else 0.02
    assert residuals.max() < tolerance
    assert _off_the_axis(found, centres, q, group) < tolerance

    ignored, _ = synchronize_shifts(40, left, right, shifts, q)
    wrong = _off_the_axis(ignored, centres, q, group)
    assert wrong < 1e-6 if name == 'C1' else wrong > 1.0


@pytest.mark.parametrize('name', ['C1', 'C4', 'D2'])
def test_the_gauge_is_what_the_symmetry_leaves_free(
    rng: np.random.Generator, name: str
) -> None:
    """Along the axis nothing says where the structure is, and the centres
    are gauged there. Across it the copies do, and asking for a gauge there
    as well would push the centres off."""
    q, _, left, right, measured, shifts, group = _symmetric_pairs(rng, name, 30)
    found, _ = synchronize_shifts(
        30, left, right, shifts, q, measurements=measured, group=group
    )
    free = fixed_directions(group)
    assert np.linalg.matrix_rank(free) == {'C1': 3, 'C4': 1, 'D2': 0}[name]
    total = np.einsum('nji,nj->i', q, found)
    np.testing.assert_allclose(free @ total, 0.0, atol=1e-6)


def test_no_symmetry_is_the_group_of_one(rng: np.random.Generator) -> None:
    """There is one code path: a group of the identity alone gives what
    giving none does, to rounding."""
    q, _, left, right, measured, shifts, _ = _symmetric_pairs(rng, 'C1', 30)
    shifts = shifts + rng.normal(0.0, 0.3, size=shifts.shape)
    plain, _ = synchronize_shifts(30, left, right, shifts, q)
    grouped, _ = synchronize_shifts(
        30,
        left,
        right,
        shifts,
        q,
        measurements=measured,
        group=np.eye(3)[None],
    )
    np.testing.assert_allclose(grouped, plain, atol=1e-9)


@pytest.mark.parametrize('name', ['C4', 'D2', 'T'])
def test_the_shifts_survive_what_a_run_does_to_them(
    rng: np.random.Generator, name: str
) -> None:
    """Rotations found first, as the pipeline finds them: the group read
    off noisy measurements, a mirror image among the particles, and the
    shifts off by a tenth of a voxel.

    Measured over six seeds, centres displaced by three voxels: 0.08 to
    0.68 at the root mean square. Ignoring the copies, 2.0 to 3.5.
    """
    count = 40
    q, centres, left, right, measured, _, group = _symmetric_pairs(
        rng, name, count
    )
    # The orientation of particle 3 is inverted, so the rotations of its
    # pairs are, and their shifts with them.
    q[3] = -q[3]
    sign = np.where((left == 3) != (right == 3), -1.0, 1.0)
    measured = measured * sign[:, None, None]
    shifts = centres[left] - np.einsum('pij,pj->pi', measured, centres[right])
    measured = measured @ exponential_map(
        np.radians(rng.normal(0.0, 1.5, size=(len(left), 3)))
    )
    shifts = shifts + rng.normal(0.0, 0.1, size=shifts.shape)

    result = synchronize_rotations(
        count,
        left,
        right,
        measured,
        np.ones(len(left)),
        symmetry=name,
        rounds=8,
        improper=True,
    )
    assert result.group is not None
    assert len(result.group) == len(group)
    keep = result.kept
    assert result.inliers is not None

    def error(**copies: np.ndarray) -> float:
        found, _ = synchronize_shifts(
            count,
            left[keep],
            right[keep],
            shifts[keep],
            result.orientations,
            result.inliers[keep],
            **copies,
        )
        moved = np.einsum('nji,nj->ni', result.orientations, found - centres)
        moved = moved - moved.mean(axis=0) @ fixed_directions(result.group)
        return float(np.sqrt((moved**2).sum(axis=1).mean()))

    assert error(measurements=measured[keep], group=result.group) < 1.0
    assert error() > 1.5


def test_a_centre_nothing_holds_does_not_run_away() -> None:
    """Where the rotations leave particles in the wrong place, the copies
    of their pairs disagree and almost nothing says where their centres
    are. They have to stay within reach of the box all the same, or the
    next pass brings a particle back from outside it.

    A tenth of the pairs of C4 particles are wrong here, and the rotations
    leave six of forty misplaced. The largest true centre is 11.7.
    Measured, the largest found is 11.5, and 34.9 without the damping.
    """
    rng = np.random.default_rng(0)
    count = 40
    _, centres, left, right, measured, _, _ = _symmetric_pairs(rng, 'C4', count)
    shifts = centres[left] - np.einsum('pij,pj->pi', measured, centres[right])
    measured = measured @ exponential_map(
        np.radians(rng.normal(0.0, 1.5, size=(len(left), 3)))
    )
    shifts = shifts + rng.normal(0.0, 0.1, size=shifts.shape)
    junk = rng.random(len(left)) < 0.1
    measured[junk] = random_rotations(rng, int(junk.sum()))
    shifts[junk] += rng.normal(0.0, 5.0, size=(int(junk.sum()), 3))

    result = synchronize_rotations(
        count,
        left,
        right,
        measured,
        np.ones(len(left)),
        symmetry='C4',
        rounds=8,
    )
    keep = result.kept
    assert result.inliers is not None
    found, _ = synchronize_shifts(
        count,
        left[keep],
        right[keep],
        shifts[keep],
        result.orientations,
        result.inliers[keep],
        measurements=measured[keep],
        group=result.group,
    )
    assert np.abs(found).max() < 1.5 * np.abs(centres).max()


def test_a_group_with_elements_missing_still_fixes_its_axis(
    rng: np.random.Generator,
) -> None:
    """The group is read off the residuals, so it can come back short and a
    little out. Two of the four elements of C4 leave the axis alone, and
    nothing else, as all four do."""
    group = point_group('C4')[:2] @ exponential_map(
        np.radians(rng.normal(0.0, 2.0, size=(2, 3)))
    )
    free = fixed_directions(group)
    assert np.linalg.matrix_rank(free) == 1
    assert free[2, 2] > 0.99


def test_shift_synchronization_refuses_nonsense(
    rng: np.random.Generator,
) -> None:
    count = 10
    truth = random_rotations(rng, count)
    left, right = build_pairs(count, 8, rng)
    shifts = np.zeros((len(left), 3))

    with pytest.raises(ValueError, match='each pair'):
        synchronize_shifts(count, left, right, shifts[:-1], truth)
    with pytest.raises(ValueError, match='three components'):
        synchronize_shifts(count, left, right, shifts[:, :2], truth)
    with pytest.raises(ValueError, match='one for each particle'):
        synchronize_shifts(count, left, right, shifts, truth[:-1])
    with pytest.raises(ValueError, match='not negative'):
        synchronize_shifts(
            count, left, right, shifts, truth, -np.ones(len(left))
        )
    group = point_group('C4')
    with pytest.raises(ValueError, match='measured under'):
        synchronize_shifts(count, left, right, shifts, truth, group=group)
    with pytest.raises(ValueError, match='one rotation for each pair'):
        synchronize_shifts(
            count,
            left,
            right,
            shifts,
            truth,
            measurements=np.zeros((1, 3, 3)),
            group=group,
        )


def test_everything_together(rng: np.random.Generator) -> None:
    """Rotations then shifts, as the pipeline runs them."""
    count = 50
    truth = random_rotations(rng, count)
    centres = rng.normal(0.0, 2.0, size=(count, 3))
    centres -= centres.mean(axis=0)
    left, right = build_pairs(count, 20, rng)

    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    from frmony.geometry import exponential_map

    wobble = exponential_map(
        np.radians(rng.normal(0.0, 3.0, size=(len(left), 3)))
    )
    measured_rotation = relative @ wobble
    measured_shift = centres[left] - np.einsum(
        'pij,pj->pi', relative, centres[right]
    )

    result = synchronize_rotations(
        count, left, right, measured_rotation, np.ones(len(left))
    )
    found, residuals = synchronize_shifts(
        count,
        left[result.kept],
        right[result.kept],
        measured_shift[result.kept],
        result.orientations,
    )
    assert _agreement(result.orientations, truth) < 10.0
    assert np.median(residuals) < 1.0
    np.testing.assert_allclose(
        np.einsum('nji,nj->i', result.orientations, found), 0.0, atol=1e-6
    )


# ------------------------------------------------- weighing pairs by residual


def _particle_errors(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Each orientation's error [deg], once the one global rotation that
    orientations are known up to is taken out."""
    gram = np.einsum('nji,njk->ik', truth, found)
    u, _, vt = np.linalg.svd(gram)
    turn = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    return np.degrees(relative_angle(found, truth @ turn))


def test_a_mixture_of_residuals_is_taken_apart(
    rng: np.random.Generator,
) -> None:
    """Right pairs off by a few degrees, wrong ones off at random: the fit
    finds how many of each and how far the right ones are off. Measured:
    a share of 0.31 for 0.30, and a width of 3.01 degrees for 3."""
    from frmony.synchronization.rotations import inlier_probabilities

    count = 4000
    right = rng.random(count) < 0.3
    width = np.radians(3.0)
    small = np.linalg.norm(rng.normal(size=(count, 3)) * width, axis=1)
    noise = random_rotations(rng, count)
    large = np.arccos(
        np.clip((np.trace(noise, axis1=1, axis2=2) - 1) / 2, -1, 1)
    )
    residuals = np.where(right, small, large)

    posterior, fitted, share = inlier_probabilities(residuals)
    assert share == pytest.approx(0.3, abs=0.03)
    assert np.degrees(fitted) == pytest.approx(3.0, abs=0.3)
    assert posterior[right].mean() > 0.95
    assert posterior[~right].mean() < 0.05


def test_a_perfect_measurement_is_right() -> None:
    # Both densities vanish as r**2 at nought. Compared as they are, a
    # residual of exactly nought is nought over nought.
    from frmony.synchronization.rotations import inlier_probabilities

    residuals = np.concatenate((np.zeros(50), np.linspace(1.0, 3.0, 50)))
    posterior, _, _ = inlier_probabilities(residuals)
    assert np.all(posterior[:50] > 0.99)
    assert np.all(np.isfinite(posterior))


def test_a_group_brings_wrong_pairs_closer() -> None:
    # Modulo C4 a random rotation is never more than its nearest element
    # away, so a wrong pair looks less wrong, and the density says so.
    # Measured: a mean of 2.21 radians with no group and 1.64 with C4.
    from frmony.synchronization.rotations import outlier_density

    angles = np.linspace(0.0, np.pi, 2001)
    plain = outlier_density(angles)
    four = outlier_density(angles, point_group('C4'))
    for density in (plain, four):
        assert np.trapezoid(density, angles) == pytest.approx(1.0, abs=0.01)
    mean = lambda d: np.trapezoid(angles * d, angles)  # noqa: E731
    assert mean(four) < mean(plain) - 0.3


def test_weighing_beats_a_threshold_when_most_pairs_are_wrong(
    rng: np.random.Generator,
) -> None:
    """Seven pairs in ten wrong, the rest off by five degrees.

    Measured: a median error of 6.1 degrees, and 11.3 at the ninetieth
    percentile, dropping what is off by more than ninety degrees; 0.85
    and 1.4 weighing every pair by its residual, which put the right
    pairs at 0.999 and the wrong ones at 0.001.
    """
    count = 300
    truth = random_rotations(rng, count)
    left, right = build_pairs(count, 120, rng)
    relative = truth[left] @ np.swapaxes(truth[right], -2, -1)
    good = rng.random(len(left)) < 0.3
    noise = exponential_map(
        rng.normal(size=(len(left), 3)) * np.radians(5.0) / np.sqrt(3.0)
    )
    measured = np.where(
        good[:, None, None], relative @ noise, random_rotations(rng, len(left))
    )

    threshold = synchronize_rotations(
        count,
        left,
        right,
        measured,
        np.ones(len(left)),
        robust=False,
        reject_above=np.radians(90.0),
        rounds=6,
    )
    weighed = synchronize_rotations(
        count, left, right, measured, np.ones(len(left))
    )
    errors = {
        name: _particle_errors(result.orientations, truth)
        for name, result in (('threshold', threshold), ('weighed', weighed))
    }
    assert np.median(errors['weighed']) < 2.0
    assert np.percentile(errors['weighed'], 90) < 3.0
    assert np.median(errors['threshold']) > 3.0 * np.median(errors['weighed'])
    assert weighed.inliers is not None
    assert weighed.inliers[good].mean() > 0.9
    assert weighed.inliers[~good].mean() < 0.1


def test_mirrors_are_synchronized_over_the_orthogonal_group(
    rng: np.random.Generator,
) -> None:
    """A third of the particles mirror images. Over the orthogonal group
    their hands and orientations come back, up to one element of it, and
    the hand most of them have is called proper."""
    count = 60
    truth = random_rotations(rng, count)
    flip = rng.random(count) < 0.3
    truth = np.where(flip[:, None, None], -truth, truth)
    left, right = build_pairs(count, 24, rng)
    measured = truth[left] @ np.swapaxes(truth[right], -2, -1)
    found = synchronize_rotations(
        count, left, right, measured, np.ones(len(left)), improper=True
    )
    np.testing.assert_array_equal(np.linalg.det(found.orientations) < 0, flip)
    # Up to one element of the group, which pairs never see.
    pair = found.orientations[left] @ np.swapaxes(
        found.orientations[right], -2, -1
    )
    np.testing.assert_allclose(pair, measured, atol=1e-6)


def test_a_mirror_where_none_was_measured_is_as_wrong_as_can_be() -> None:
    from frmony.symmetry import residual_angles

    orientations = np.stack((np.eye(3), -np.eye(3)))
    measured = np.eye(3)[None]
    angles = residual_angles(
        measured, np.array([0]), np.array([1]), orientations, np.eye(3)[None]
    )
    assert angles[0] == pytest.approx(np.pi)
