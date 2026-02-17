import time

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def print0(*args, **kwargs):
    if rank == 0:
        print(*args, **kwargs)


def print_all(*args, **kwargs):
    for r in range(size):
        if r == rank:
            print(*args, **kwargs)
        comm.Barrier()


dims = MPI.Compute_dims(size, 2)
periods = [True, False]

cart_comm = comm.Create_cart(dims, periods=periods, reorder=True)
nx_local = 4
ny_local = 5
k = 1
# Full array includes ghost cells
u = np.full((nx_local + 2 * k, ny_local + 2 * k), np.nan, dtype=np.double)

# Fill interior with np arange + rank number for visualization
u[k:-k, k:-k] = (
    np.arange(0, (nx_local * ny_local)).reshape((nx_local, ny_local)) + rank * 10
)
print_all(f"\nRank {rank}, coords={cart_comm.Get_coords(rank)}\n{u}")

full_nx, full_ny = u.shape  # includes ghosts

neighbor_dict = {}  # maps offsets to ranks
for dx in [-1, 0, 1]:
    for dy in [-1, 0, 1]:
        if dx == 0 and dy == 0:
            continue
        offset = (dx, dy)
        neighbor_coords = cart_comm.Get_coords(rank) + np.array(offset)
        # wrap around if periodic, otherwise mark as MPI.PROC_NULL
        neighbor_coords = np.where(periods, neighbor_coords % dims, neighbor_coords)
        if np.any(neighbor_coords < 0) or np.any(neighbor_coords >= dims):
            neighbor_dict[offset] = MPI.PROC_NULL
        else:
            neighbor_dict[offset] = cart_comm.Get_cart_rank(neighbor_coords)

print_all(f"Rank {rank} neighbors: {neighbor_dict}")
exit()

start_time = time.time()
for _ in range(1_000_000):
    continue

end_time = time.time()
print(f"Time for 1,000,000 halo exchanges: {end_time - start_time:.2f} seconds")

comm.Barrier()
for r in range(size):
    if r == rank:
        print(f"\nRank {rank}, coords={cart_comm.Get_coords(rank)}")
        print(u)
    comm.Barrier()

cart_comm.Free()
