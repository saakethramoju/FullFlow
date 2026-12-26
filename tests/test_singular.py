"""A matrix that cannot be solved fails its step, and never ends the process.

A model of more than 200 unknowns keeps the matrix of a step by its entries
that are not zero, and a sparse solver factors it. An equation that answers
to no unknown at the point the matrix is made at, as one whose stored total
jumps up from zero, is a row of zeros, which is then a row that holds
nothing. The sparse solver reads past what it was handed when it is given
such a matrix, so it is never given one.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg, sparse
from scipy.sparse.csgraph import structural_rank
from scipy.sparse.linalg import splu

import singular_check
from fullflow import Transient
from fullflow.Engine import newton, runtime
from fullflow.Engine.newton import JacobianModel, NewtonFailure, sparse_lu
from fullflow.Solvers.transient import newton as general

SIZE = 215


def filled(seed=0):
    return np.random.default_rng(seed).normal(size=(SIZE, SIZE)) + 5.0 * np.eye(SIZE)


def without(kind):
    """A matrix whose stored entries cannot be paired off, one to a row and a column."""
    matrix = filled()
    if kind == "a row":
        matrix[7] = 0.0
    elif kind == "all but eleven rows":
        matrix[11:] = 0.0
    elif kind == "a column":
        matrix[:, 7] = 0.0
    elif kind == "three columns in two rows":
        matrix[2:, :3] = 0.0
    elif kind == "anything":
        matrix[:] = 0.0
    return sparse.csc_matrix(matrix)


@pytest.fixture
def unused(monkeypatch):
    """The sparse solver itself must not be reached."""
    def reached(*arguments, **named):
        raise AssertionError("the sparse solver was given the matrix")

    monkeypatch.setattr(newton, "splu", reached)


@pytest.fixture
def watched(monkeypatch):
    """What the sparse solver is given; a matrix it cannot take is listed and kept from it."""
    given = {"taken": 0, "refused": []}

    def watch(matrix, *arguments, **named):
        if structural_rank(matrix) < matrix.shape[0]:
            given["refused"].append(matrix.shape)
            raise RuntimeError("Factor is exactly singular")
        given["taken"] += 1
        return splu(matrix, *arguments, **named)

    monkeypatch.setattr(newton, "splu", watch)
    return given


@pytest.mark.parametrize("kind", ["a row", "all but eleven rows", "a column", "three columns in two rows", "anything"])
def test_a_matrix_without_an_entry_for_each_row_and_column_is_not_given_to_the_sparse_solver(kind, unused):
    with pytest.raises(NewtonFailure, match="singular"):
        sparse_lu(without(kind))


def test_a_matrix_that_is_singular_in_its_numbers_fails_the_same_way():
    matrix = filled()
    matrix[7] = matrix[3]
    stored = sparse.csc_matrix(matrix)
    stored.data[stored.indices == 7] = 0.0            # zeros that are stored: every row holds entries
    assert structural_rank(stored) == SIZE
    with pytest.raises(NewtonFailure, match="singular"):
        sparse_lu(stored)


def test_a_matrix_that_is_not_finite_fails_the_same_way(unused):
    matrix = filled()
    matrix[3, 4] = np.inf
    with pytest.raises(NewtonFailure, match="non-finite"):
        sparse_lu(sparse.csc_matrix(matrix))


def test_a_matrix_that_can_be_solved_is_solved_as_it_was():
    matrix = sparse.csc_matrix(filled(3))
    rhs = np.linspace(-1.0, 1.0, SIZE)
    assert np.array_equal(sparse_lu(matrix).solve(rhs), splu(matrix).solve(rhs))
    assert np.allclose(sparse_lu(matrix).solve(rhs), np.linalg.solve(matrix.toarray(), rhs), rtol=1e-10, atol=1e-12)


def test_a_row_of_zeros_in_a_large_matrix_fails_the_step_matrix(unused):
    jacobian = filled(5)
    jacobian[40] = 0.0
    stored = sparse.csc_matrix(np.ones((SIZE, SIZE)))
    stored.data[:] = jacobian.ravel(order="F")        # the row is kept, as zeros
    assert stored.nnz == SIZE * SIZE
    with pytest.raises(NewtonFailure, match="singular"):
        JacobianModel.from_jacobian(stored, np.ones(SIZE), np.ones(SIZE, dtype=bool), 0.01, None)


def test_the_general_newton_iteration_does_not_give_the_sparse_solver_such_a_matrix(unused):
    matrix = np.diag(np.linspace(1.0, 2.0, 60)) + np.diag(np.full(59, 0.3), 1)
    matrix[20] = 0.0
    with pytest.raises(linalg.LinAlgError, match="singular"):
        general._FactoredNewtonMatrix(matrix)


def test_the_general_newton_iteration_still_solves_with_a_sparse_matrix():
    matrix = np.diag(np.linspace(1.0, 2.0, 60)) + np.diag(np.full(59, 0.3), 1)
    rhs = np.linspace(-1.0, 1.0, 60)
    factored = general._FactoredNewtonMatrix(matrix)
    assert factored.sparse
    assert np.allclose(factored.solve(rhs), np.linalg.solve(matrix, rhs), rtol=1e-12)


@pytest.mark.parametrize("compiled", [True, False])
def test_totals_that_jump_from_zero_in_a_large_model_are_solved(compiled, watched, monkeypatch):
    """Twenty of 215 equations answer to no unknown at the first guess after the jump."""
    if compiled:
        pytest.importorskip("llvmlite")
    monkeypatch.setattr(runtime, "COMPILED", compiled)
    network, x, exact = singular_check.jumping(20)
    Transient(network).solve(dt=0.05, t_final=0.6, verbose=False)
    assert singular_check.off(x, exact) < 1e-9
    assert watched["taken"] > 0
    assert watched["refused"] == []


@pytest.mark.slow
@pytest.mark.parametrize("jumping", [204, 20])
def test_a_model_of_215_unknowns_never_ends_the_process(jumping):
    """With all but eleven totals jumping, two of three such runs ended the process."""
    script = Path(singular_check.__file__)
    for run in range(3):
        done = subprocess.run([sys.executable, str(script), str(jumping), "2"], capture_output=True, text=True,
                              cwd=str(script.parent), timeout=600)
        assert done.returncode == 0, (run, done.returncode, done.stderr[-2000:])
        assert "illegal value" not in done.stderr, done.stderr[-2000:]
        lines = done.stdout.strip().splitlines()
        assert len(lines) == 2 and all(float(line.split()[-1]) < 1e-9 for line in lines), done.stdout
