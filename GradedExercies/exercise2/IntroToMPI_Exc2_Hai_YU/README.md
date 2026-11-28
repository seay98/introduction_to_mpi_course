# 2D Heat Equation

- `serial_2d_heat.c`: serial implementation.
- `mpi_2d_heat.c`: parallel implementation using MPI.

## Compile

Requires GCC, Make, and an MPI implementation providing `mpicc` and `mpirun`.
From this directory, run:

```bash
make
```

This builds `serial_2d_heat.out` and `mpi_2d_heat.out`. Alternatively:

```bash
gcc -O3 serial_2d_heat.c -o serial_2d_heat.out -lm
mpicc -O3 mpi_2d_heat.c -o mpi_2d_heat.out -lm
```

Keep the bundled `Libraries/` directory alongside the MPI source.

## Run

```bash
./serial_2d_heat.out
mpirun -np 4 ./mpi_2d_heat.out
```

To remove the executables:

```bash
make clean
```

## Run on Aion

From this directory on Aion, compile and submit the Slurm batch script:

```bash
module load toolchain/foss
make clean
make
sbatch aion_heat2d.sh
```

`aion_heat2d.sh` runs the serial baseline and MPI runs with 1, 2, 4, 8, 16,
32, 64, and 128 processes. Results are saved in `results_<job_id>/` as
`out_serial.txt` and `out_<processes>.txt`; Slurm logs are saved as
`slurm-<job_id>.out` and `slurm-<job_id>.err`.
