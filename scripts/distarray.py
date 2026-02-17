from mpi4py import MPI
import numpy as np


def print0(*args, **kwargs):
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(*args, **kwargs)


def offset_slice_or_int(slice_obj, offset):
    """Shift a slice or int by a given offset."""
    if isinstance(slice_obj, int):
        return slice_obj + offset
    start = slice_obj.start + offset if slice_obj.start is not None else None
    stop = slice_obj.stop + offset if slice_obj.stop is not None else None
    return slice(start, stop, slice_obj.step)


class DistributedArray2D:
    def __init__(self, global_shape, periods=[True, True], halo=1, comm=MPI.COMM_WORLD):
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()

        self.global_shape = global_shape
        self.halo = halo
        self.periods = periods

        # 2D Cartesian layout
        self.dims = MPI.Compute_dims(self.size, len(global_shape))
        self.px, self.py = self.dims
        self.coords = np.unravel_index(self.rank, self.dims)

        self.local_shape = np.array(global_shape) // self.dims
        if np.any((np.array(global_shape) % self.dims) != 0):
            raise ValueError(
                "DistributedArray2D is not able to handle array shapes that "
                "are not evenly divisible by number of processors: "
                f"global_shape={global_shape}, n_procs={self.size}, dims={self.dims}"
            )

        # local array including halo
        k = halo
        self.u = np.zeros((self.local_shape + 2 * k), dtype=np.double)
        self.u.fill(np.nan)  # for visualization

        self.neighbors = []
        self.offsets = []
        self.neighbor_dict = {}  # maps offsets to ranks
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                offset = (dx, dy)
                neighbor_coords = self.coords + np.array(offset)
                # wrap around if periodic, otherwise mark as MPI.PROC_NULL
                neighbor_coords = np.where(
                    periods, neighbor_coords % self.dims, neighbor_coords
                )
                if np.any(neighbor_coords < 0) or np.any(neighbor_coords >= self.dims):
                    self.neighbor_dict[offset] = MPI.PROC_NULL
                else:
                    self.offsets.append(offset * self.local_shape + k)
                    neighbor_rank = np.ravel_multi_index(neighbor_coords, self.dims)
                    self.neighbors.append(neighbor_rank)
                    self.neighbor_dict[offset] = neighbor_rank

        self.neighbors = np.array(self.neighbors, dtype=int)
        self.graph_comm = self.comm.Create_dist_graph_adjacent(
            self.neighbors, self.neighbors
        )

        self.sendbuf = np.empty(len(self.neighbors), dtype=np.double)
        self.recvbuf = np.empty(len(self.neighbors), dtype=np.double)

    def __len__(self):
        """Number of interior cells on this rank."""
        return self.local_shape[0]

    def __getitem__(self, key):
        k = self.halo
        if isinstance(key, int):
            return self.u[key + k, k:-k]  # return row
        if isinstance(key, slice):
            start, stop, step = key.start, key.stop, key.step
            start = start if start is not None else 0
            stop = stop if stop is not None else self.local_shape[0]
            step = step if step is not None else 1
            return np.vstack([self[i] for i in range(start, stop, step)])
        if isinstance(key, tuple):
            index = tuple([offset_slice_or_int(i, k) for i in key])
            return self.u[index]
        raise IndexError(f"Invalid index type: {type(key)}")

    def update(self, i, j, value):
        """
        Update interior cell (local indices 0..nx-1, 0..ny-1).
        If on boundary, propagate to neighbors.
        """
        k = self.halo
        self.u[i + k, j + k] = value

        index = np.array([i, j])
        if np.any(index <= k) or np.any(index >= self.local_shape - k):
            self.sendbuf.fill(value)
            self.graph_comm.Neighbor_alltoall(self.sendbuf, self.recvbuf)
            for recv, offset in zip(self.recvbuf, self.offsets):
                halo_index = index + offset
                if np.any(halo_index < 0) or np.any(
                    halo_index >= self.local_shape + 2 * k
                ):
                    continue
                self.u[*halo_index] = recv
        self.graph_comm.Barrier()

    def sync_arrays(self):
        """Propagate halo values to neighbors. Should be called after directly modifying local array."""
        k = self.halo
        nx, ny = self.local_shape
        for i in range(0, nx):
            for j in range(0, ny):
                if i < k or i >= nx - k or j < k or j >= ny - k:
                    self.update(i, j, self.u[i + k, j + k])

    def initialize_local(self, array):
        k = self.halo
        self.u[k:-k, k:-k] = array
        self.sync_arrays()

    def __repr__(self):
        """
        Assemble global interior (excluding halos) on rank 0 and return string.
        """
        k = self.halo
        local_interior = self.u[k:-k, k:-k].copy()

        gathered = self.comm.gather(local_interior, root=0)
        nx, ny = self.local_shape

        if self.rank == 0:
            gx, gy = self.global_shape
            global_array = np.zeros((gx, gy), dtype=np.double)

            for r, block in enumerate(gathered):
                coords = np.unravel_index(r, self.dims)
                x0 = coords[0] * nx
                y0 = coords[1] * ny
                global_array[x0 : x0 + nx, y0 : y0 + ny] = block

            return np.array2string(global_array)
        else:
            return ""

    def finalize(self):
        self.graph_comm.Free()


# Example usage
if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    da = DistributedArray2D(global_shape=(8, 8), periods=[True, True], halo=2)

    # update a boundary cell on each rank
    da.update(0, 0, da.rank)
    da.update(1, 1, 10 * da.rank)
    da.update(2, 2, 100 * da.rank)
    da.update(3, 3, 101 * da.rank)

    comm.Barrier()
    for r in range(comm.Get_size()):
        if r == comm.Get_rank():
            print(f"\nRank {r}, coords={da.coords}")
            print(da.u)
        comm.Barrier()

    print(da)

    da = DistributedArray2D(global_shape=(8, 8), periods=[True, True], halo=2)
    da.initialize_local(np.full(da.local_shape, da.rank, dtype=np.double))
    comm.Barrier()
    for r in range(comm.Get_size()):
        if r == comm.Get_rank():
            print(f"\nRank {r}, coords={da.coords}")
            print(da.u)
        comm.Barrier()
    print(da)

    # standard indexing
    assert da[0, 0] == da.rank
    # assert (da[:, :] == da.rank).all()
    # slicing
    if da.rank == 0:
        print(da[:, :])
        print(f"rank {da.rank} slice 0", da[0:2])
        print(f"rank {da.rank} slice 1", da[0:2, 0:2])
        print(f"rank {da.rank} slice 2", da[-1:1])
        print(f"rank {da.rank} slice 3", da[-1:1, -1:1])
        print(f"rank {da.rank} slice 4", da[-1:1, 0])
        print(f"rank {da.rank} slice 5", da[0, -1:1])
    da.finalize()
