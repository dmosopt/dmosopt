"""
Tests that dmosopt optimizes correctly when each objective evaluation
is shared by a group of MPI processes.

Each process of a group sums its share of the parameters, and an
allreduce over the group communicator (worker.merged_comm) combines the
shares.  The reduce function checks that it receives one result from
each process of the group and that the results agree.  The controller
checks each best solution against objective values computed in a single
process.

Run it under MPI with 1 + k * N ranks, for k groups of N processes:

    mpirun -n 5 python tests/mpi/test_mpi_worker_groups.py --nprocs-per-worker 2
    mpirun -n 9 python tests/mpi/test_mpi_worker_groups.py \\
        --nprocs-per-worker 4 --collective-mode sendrecv
"""

import argparse
import logging

import numpy as np
from mpi4py import MPI

from dmosopt import dmosopt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

N_PARAMS = 6


def sphere_2obj(x):
    return np.array([np.sum(x**2), np.sum((x - 1.0) ** 2)])


def obj_fun_init(worker=None):
    """Returns the objective function evaluated by one group process."""
    comm = worker.merged_comm

    def obj_fun(pp):
        x = np.asarray([pp[k] for k in sorted(pp)])
        mine = np.arange(len(x)) % comm.size == comm.rank
        partial = sphere_2obj(x[mine]) if np.any(mine) else np.zeros(2)
        return comm.allreduce(partial, op=MPI.SUM)

    return obj_fun


def reduce_fun(results, nprocs_per_worker):
    """Combines the results of one task from the processes of a group."""
    assert len(results) == nprocs_per_worker, (
        f"expected {nprocs_per_worker} results, one per group process, "
        f"got {len(results)}"
    )
    first = results[0]
    for other in results[1:]:
        for problem_id, value in first.items():
            if problem_id == "time":
                continue
            assert np.allclose(other[problem_id], value), (
                f"group processes disagree: {other[problem_id]} != {value}"
            )
    return dict(first, time=max(r["time"] for r in results))


if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argparser.add_argument("--nprocs-per-worker", type=int, default=2)
    argparser.add_argument(
        "--collective-mode", choices=["gather", "sendrecv"], default="gather"
    )
    argparser.add_argument("--n-epochs", type=int, default=2)
    args = argparser.parse_args()

    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    nprocs = args.nprocs_per_worker
    assert size >= 1 + nprocs and (size - 1) % nprocs == 0, (
        f"need 1 + k * {nprocs} ranks for groups of {nprocs}, got size={size}"
    )

    dmosopt_params = {
        "opt_id": "mpi_worker_groups",
        "obj_fun_init_name": "test_mpi_worker_groups.obj_fun_init",
        "obj_fun_init_args": {},
        "reduce_fun_name": "test_mpi_worker_groups.reduce_fun",
        "reduce_fun_args": (nprocs,),
        "problem_parameters": {},
        "space": {f"x{i}": [0.0, 1.0] for i in range(N_PARAMS)},
        "objective_names": ["f1", "f2"],
        "population_size": 8,
        "num_generations": 2,
        "initial_maxiter": 2,
        "optimizer_name": "nsga2",
        "surrogate_method_name": "gpr",
        "termination_conditions": False,
        "n_initial": 4,
        "n_epochs": args.n_epochs,
        "save": False,
    }

    best = dmosopt.run(
        dmosopt_params,
        nprocs_per_worker=nprocs,
        collective_mode=args.collective_mode,
        verbose=True,
    )

    # Only the controller rank (rank 0) gets a non-None result back.
    if best is not None:
        # The best solutions come as lists of (name, values) pairs.
        bestx, besty = dict(best[0]), dict(best[1])
        x = np.column_stack([bestx[f"x{i}"] for i in range(N_PARAMS)])
        y = np.column_stack([besty["f1"], besty["f2"]])
        assert len(x) > 0, "no evaluations recorded"
        expected = np.vstack([sphere_2obj(row) for row in x])
        assert np.allclose(y, expected, rtol=1e-5), (
            "objective values from the worker groups do not match "
            "the values computed in one process"
        )
        logger.info(
            f"MPI world size: {size}; {(size - 1) // nprocs} worker groups of "
            f"{nprocs} ({args.collective_mode}); {len(x)} best solutions checked"
        )
