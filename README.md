# EFI: tumor growth simulations

Finite element code (deal.II) for simulating tumor-induced brain deformation with a heterogeneous, hyperelastic brain model. Tumor growth is modeled by a multiplicative split of the deformation gradient, `F = Fe Fg` with `Fg = (1+g) I`. All materials use a modified one-term Ogden model. For growing materials, the strain energy is taken per unit reference volume, `Psi_0 = J_g Psi(Fe)` with `J_g = (1+g)^3`.

## Requirements

- deal.II 9.1.1 with Trilinos and MPI (recommended: install via spack)
- Boost (*filesystem*, *tti*, *any*)
- CMake and an MPI implementation (e.g. OpenMPI)

## Build

```bash
spack load dealii@... boost@... openmpi@...
mkdir myproject && cd myproject
cp -a /path/to/src .
mkdir build && cd build
cmake ../src
make release        # or: make debug
```

## Run

```bash
mpirun -np 1 --bind-to socket efi_vlab 3 tumor_growth_example.prm
```
## Inputs

All input files are read from the `input directory` set in the parameter file.

**Mesh** (`inpFile`): hexahedral mesh in UCD format (`.inp`), e.g. generated with [Brain-Creation-Code](https://github.com/BRAINIACS-Group/Brain-Creation-Code). Each cell carries a material id (brain region, tumor, CSF, dura).

**Growth file** (`input files`): CSV with the columns `time` and `displacement`, where `displacement` is the growth coefficient `g` at that time. Other columns are ignored.

## Parameter file

See `examples/tumor_growth_example.prm` for a complete example (synthetic lesion with falx and tentorium). Units: mm and MPa.

| Parameter | Meaning |
|---|---|
| `mu` | shear modulus (MPa) |
| `alpha` | Ogden nonlinearity parameter |
| `poisson ratio` | sets the bulk modulus, `kappa = 2 mu (1+nu) / (3 (1-2 nu))` |
| `empirical coefficient` | exponent of the volumetric energy; `-2` gives `Psi_vol = kappa/4 (J^2 - 1 - 2 ln J)` |
| `growth` | `true` for growing materials (tumor, edema), `false` otherwise |

To simulate the model without dura, assign the CSF parameters to the dura material ids (721, 821).
