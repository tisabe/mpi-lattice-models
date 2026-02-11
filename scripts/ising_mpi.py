# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///


import argparse
import time

import numpy as np
from mpi4py import MPI


COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


def print0(*args, **kwargs):
    """Print only from the root process."""
    if RANK == 0:
        print(*args, **kwargs)


def get_translations(model):
    """Return index translation values for interaction energy."""
    match model:
        case "square":
            return [(1, 0), (0, 1)]
        case "triangular":
            return [(1, 0), (0, 1), (1, 1)]
        case _:
            raise ValueError(f"Unknown lattice model '{model}'")


def get_translations_diff(model):
    """Return index translation values for difference in interaction energies."""
    match model:
        case "square":
            return [(1, 0), (-1, 0), (1, 1), (-1, 1)]
        case "triangular":
            return [
                (1, 0),
                (-1, 0),
                (1, 1),
                (-1, 1),
                ((1, 1), (0, 1)),
                ((-1, -1), (0, 1)),
            ]
        case _:
            raise ValueError(f"Unknown lattice model '{model}'")


def initialize_lattice(n, rng, random=True):
    """Initialize N x N lattice with random or aligned spins."""
    if random:
        out = 2 * rng.integers(2, size=(n, n), dtype=np.int8) - 1
    else:
        out = np.ones((n, n), dtype=np.int8)
    return out


def energy(lattice, J, B, translations):
    """Calculate total energy of the lattice."""
    N = len(lattice)
    e = 0
    for i in range(N):
        for j in range(N):
            neighbors_sum = 0
            for shift in translations:
                neighbors_sum += lattice[(i + shift[0]) % N, (j + shift[1]) % N]
            e += J * lattice[i, j] * neighbors_sum
            e -= B * lattice[i, j]
    return e


def energy_difference(lattice, J, B, i, j):
    """Calculate energy difference if spin at (i, j) is flipped."""
    N = len(lattice)
    de = (
        -2
        * J
        * lattice[i, j]
        * (
            lattice[(i + 1) % N, j]
            + lattice[(i - 1) % N, j]
            + lattice[i, (j + 1) % N]
            + lattice[i, (j - 1) % N]
        )
    )
    de += 2 * B * lattice[i, j]
    return de


def metropolis_step(lattice, beta, J, B, i, j, rng):
    """Perform one Metropolis update step."""
    de = energy_difference(lattice, J, B, i, j)
    s_ij = lattice[i, j]
    if de <= 0:
        return -1 * s_ij, de
    elif rng.random() < np.exp(-beta * de):
        return -1 * s_ij, de
    return s_ij, 0


def run(lattice, steps, t_arr, J, B, translations_diff, rng):
    """Run Ising model simulation and return final lattice and energy."""
    betas = 1.0 / t_arr
    e_hist = np.empty((steps,), dtype="f")
    e = 0.0
    magnetization = np.sum(lattice)
    n = len(lattice)
    flips_recv = np.zeros((3,), dtype="i")
    flips_send = np.zeros((3,), dtype="i")

    rng_rank = np.random.default_rng(seed=RANK + rng.integers(1000))
    n_rank = n // SIZE

    progress = range(steps)
    t_start = time.time()
    for step, beta in zip(progress, betas):
        i0 = rng.integers(n_rank)  # index without rank offset
        i = i0 + RANK * n_rank
        j = rng_rank.integers(len(lattice))
        s_new, de = metropolis_step(lattice, beta, J, B, i, j, rng_rank)
        e += de
        e_hist[step] = e

        magnetization += s_new - lattice[i, j]
        lattice[i, j] = s_new
        # Communicate flips at the boundaries between processes
        if i0 == 0:
            flips_send[0] = i
            flips_send[1] = j
            flips_send[2] = s_new
            COMM.Sendrecv(
                flips_send,
                dest=(RANK - 1) % SIZE,
                recvbuf=flips_recv,
                source=(RANK + 1) % SIZE,
            )
            i, j, s_new = flips_recv
            lattice[i, j] = s_new
        elif i0 == n_rank - 1:
            flips_send[0] = i
            flips_send[1] = j
            flips_send[2] = s_new
            COMM.Sendrecv(
                flips_send,
                dest=(RANK + 1) % SIZE,
                recvbuf=flips_recv,
                source=(RANK - 1) % SIZE,
            )
            i, j, s_new = flips_recv
            lattice[i, j] = s_new

    t_end = time.time()
    COMM.Barrier()

    print0(
        f"Process {RANK} flips per second: {SIZE * steps / (t_end - t_start) / 1000:.2f}k."
    )
    lattice_gather = np.empty_like(lattice)
    COMM.Allgather(lattice[RANK * n_rank : (RANK + 1) * n_rank], lattice_gather)
    return lattice_gather, e_hist


def plot_run(args):
    N = args.N
    steps = args.steps
    J = args.J
    B = args.B
    translations_diff = get_translations_diff(args.model)

    rng = np.random.default_rng(seed=42)

    lattice = initialize_lattice(N, rng, args.random)
    if args.equilibrate:
        equilibration_steps = steps // 10
        print0(f"Running {equilibration_steps} equilibration steps at T={args.t0}...")
        t_arr = np.linspace(args.t0, args.t0, equilibration_steps)
        lattice, e_hist = run(
            lattice, equilibration_steps, t_arr, J, B, translations_diff, rng
        )

    print0(f"Running {steps} monte-carlo steps...")
    t_arr = np.linspace(args.t0, args.t1, steps)
    lattice, e_hist = run(lattice, steps, t_arr, J, B, translations_diff, rng)

    energies = np.empty((SIZE, len(e_hist)), dtype="f")
    COMM.Gather(e_hist, energies, root=0)
    if RANK == 0:
        energies = np.sum(energies, axis=0)
        energies /= N * N

    all_sums = np.empty((SIZE,), dtype="i")
    COMM.Gather(np.sum(lattice, dtype="i"), all_sums, root=0)
    if RANK == 0:
        for i, sum_other in enumerate(all_sums[1:], start=1):
            assert all_sums[0] == sum_other, (
                f"Sum mismatch: {all_sums[0]} != {sum_other} (process {i})!"
            )
        print("Final magnetization: ", all_sums[0])

    if args.show_plot and RANK == 0:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].plot(energies)
        ax[0].set_xlabel("Step")
        ax[0].set_ylabel("Energy per site")
        ax[0].set_title("Energy vs Step")

        ax[1].set_title("Final Lattice Configuration")
        ax[1].imshow(lattice, cmap="binary", vmin=-1, vmax=1)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # Run a small simulation
    parser = argparse.ArgumentParser(description="Run 2D Ising model simulation")
    parser.add_argument("--N", type=int, default=128, help="Lattice size")
    parser.add_argument("--steps", type=int, default=10000, help="Number of steps")
    parser.add_argument("--t0", type=float, default=2.0, help="minimum temperature")
    parser.add_argument("--t1", type=float, default=3.0, help="maximum temperature")
    parser.add_argument("--J", type=float, default=-1.0, help="Coupling constant")
    parser.add_argument("--B", type=float, default=0.0, help="Magnetic field")
    parser.add_argument("--model", type=str, default="square", help="Lattice model")
    parser.add_argument(
        "--random", action="store_true", help="Start from random lattice"
    )
    parser.add_argument(
        "--equilibrate",
        action="store_true",
        help="Run `steps//10` equilibration steps before main simulation",
    )
    parser.add_argument("--show_plot", action="store_true", help="Show plot of results")
    _args = parser.parse_args()
    plot_run(_args)
