
# GenUtils C++ Project

GenUtils is a consumer-independent C++20 scientific utility library. It provides
linear algebra, iterative solvers, random-number generation, statistics, lattice
and graph data structures, IO, and runtime helpers. Public APIs operate on
matrices, vectors, callables, indices, and generic containers; application models,
simulation state, and domain-specific control flow belong in consumer projects.

## Features
Features

- Linear Algebra Utilities: Includes solvers, preconditioners, and tools for handling generalized matrices.
- Random Number Generators: High-quality pseudo-random number generation, including implementations like xoshiro.
- Lattice Structures: Support for defining and working with square and hexagonal lattice configurations.
- Templated Design: Enables flexible integration and extensibility for a variety of use cases.
- Helper Functions: For operations such as string manipulation, directory handling, and mathematical utilities.
- Scalable and Efficient: Utilizes modern C++ techniques and libraries (e.g., Armadillo, Intel MKL) for high performance.

## TODO

- Add support to build and distribute as a shared library.
- Improve and extend the documentation.
- Implement automated tests.
- Move some of the files to .cpp sources
- Extend linear algebra utilities
- Extend lattice functionality
- Efficiency improvements
- Add suport to plain MKL and add more generalized templates

## Installation

To install the library, clone the repository and build it using CMake:

### Building standalone

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### From the QuantumEigenSolver

The repository is already integrated as a submodule in the [QuantumEigenSolver](https://github.com/makskliczkowski/QuantumEigenSolver) project. To use it within QuantumEigenSolver, simply clone the main repository with submodules enabled:
```sh
git clone --recurse-submodules https://github.com/makskliczkowski/QuantumEigenSolver.git
```
and 
```sh
cd QuantumEigenSolver
mkdir build
cd build
cmake ..
make
```

This produces a static `genutils` library (`genutils::genutils`). Consumers link
the target and inherit its include directories and backend definitions
automatically:

```cmake
add_subdirectory(general_cpp)
target_link_libraries(my_app PRIVATE genutils::genutils)
```

#### Command-line parsing

`genutils::cli::Arguments` is a backend-independent C++20 parser for command-line
tokens and configuration files. It supports `--key=value`, `--key value`, short
or long flags, repeated options, negative numeric values, positional arguments,
quoted file values, comments, and explicit typed conversion errors. It does not
create directories, generate random values, or substitute defaults after invalid
input.

```cpp
#include <user_interface/ui.h>

const auto arguments = genutils::cli::Arguments::from_argv(argc, argv);
const auto threads = arguments.get_or<std::size_t>("threads", 1);
const auto verbose = arguments.flag("verbose");
```

`runtime/slurm.h` provides scheduler-neutral stop notification through
`Slurm::install_checkpoint_signal_handlers()`. Applications poll
`Slurm::checkpoint_requested()` between durable work units. For Slurm,
`Slurm::checkpoint_signal_spec(180)` returns `B:USR1@180` for an early
pre-timeout checkpoint signal; no I/O is performed inside the signal handler.

#### Binning and jackknife errors

`maths/resampling.hpp` is an STL-only, model-independent statistics interface.
`BinnedAccumulator<T>` stores completed bin means rather than every sample, and
`RatioBinnedAccumulator<N, D>` performs correlated delete-one-bin jackknife
resampling for ratios such as reweighted measurements. Real and complex values
are supported; complex errors use the squared magnitude of replica deviations.

```cpp
#include <maths/resampling.hpp>

genutils::statistics::BinnedAccumulator<double> energy(32);
energy.reserve_bins(expected_measurements / 32);
energy.add(measurements);
const auto result = energy.estimate();
// Save result.value, result.standard_error, result.samples, and result.bins.

genutils::statistics::RatioBinnedAccumulator<
	std::complex<double>, std::complex<double>> reweighted(32);
reweighted.add(phase * observable, phase);
const auto ratio = reweighted.estimate();
// Check ratio.reliable before saving ratio.value and ratio.standard_error.
```

The central estimate retains a final partial bin. Error estimates use only
completed equal-sized bins, since mixing bin sizes invalidates the ordinary
delete-one-bin formula. `jackknife(samples, estimator)` is provided for simple
nonlinear estimators; it materializes replicas and is intended for modest data
sets rather than sweep hot paths.

#### Headers included on demand

These headers are not pulled in by `common.h`. Include them directly. Each one
compiles on its own.

| Header | Content | Needs |
| --- | --- | --- |
| `common/binary.h` | bit strings as integer words or site containers | STL |
| `common/containers.h` | aggregator of `common/containers/*.h` (zip, vector helpers, states, data container) | Armadillo |
| `maths/statistical.h` | histograms and sample measures on Armadillo columns | Armadillo |
| `maths/vector_statistics.h` | mean, variance, frequency map, combinations of `std::vector` | Armadillo |
| `algebra/diagonalizers.h` | dense diagonalization front end | Armadillo |
| `common/hdf5_manager.h` | named matrix collections in one HDF5 file | Armadillo and HDF5 (`GENUTILS_HAS_HDF5`); empty otherwise |

#### Backends are optional features

All third-party backends are optional and selected by CMake feature flags;
the core builds with none of them. On macOS the Accelerate framework supplies
BLAS/LAPACK and **MKL is never required**.

| Option | Default | Effect | Definition |
|---|---|---|---|
| `GENUTILS_USE_ARMADILLO` | ON | Armadillo linear-algebra backend | `GENUTILS_HAS_ARMADILLO` |
| `GENUTILS_USE_HDF5` | ON | HDF5 dataset IO | `GENUTILS_HAS_HDF5` |
| `GENUTILS_USE_MKL` | OFF | Intel MKL acceleration (non-Apple) | `GENUTILS_HAS_MKL` |
| `GENUTILS_BUILD_SHARED` | OFF | build a shared instead of static library | - |

When a requested backend is not found the build prints a status line and
continues with the feature disabled rather than failing.

- **Armadillo** (recommended): header-only linear algebra. Either point
  `ARMADILLO_INCL_DIR` at an unpacked source tree (no wrapper library needed)
  or install a system package found by `find_package(Armadillo)`.
- **HDF5** (optional): high-performance storage of large datasets.
- **Intel MKL** (optional, non-Apple): optimized BLAS/LAPACK and allocators.

#### Installing Libraries

If these libraries are not already installed, you can follow the instructions below to install them on Linux. You may need to adjust commands for other platforms.

#### Intel MKL
1. **Install Intel oneAPI Toolkit**: You can download the Intel oneAPI toolkit that includes MKL from the [Intel website](https://software.intel.com/content/www/us/en/develop/tools/oneapi.html).
2. **Installation for Linux**:
    ```bash
    sudo apt-get install intel-oneapi-mkl
    ```

#### HDF5
1. **Install HDF5** on Linux:
    ```bash
    sudo apt-get install libhdf5-dev
    ```

#### Armadillo
1. **Install Armadillo** on Linux:
    ```bash
    sudo apt-get install libarmadillo-dev
    ```

#### Environmental Variables

All of these are **optional** - the build finds system packages on its own and
disables any backend it cannot locate. Set them only to point at a non-standard
install (e.g. an unpacked Armadillo source tree). They can go in your shell
profile (`.bashrc` / `.zshrc`) or be exported before configuring.

| Variable | Backend | When needed |
|---|---|---|
| `ARMADILLO_INCL_DIR` | Armadillo | Path to an unpacked Armadillo source tree (root containing `include/armadillo`, or the dir containing `armadillo` itself). Skipped if a system Armadillo is found. |
| `HDF5_INCL_DIR` / `HDF5_LIB_DIR` | HDF5 | Fallback when `find_package(HDF5)` fails. |
| `MKL_INCL_DIR` / `MKL_LIB_DIR` | MKL | Only with `-DGENUTILS_USE_MKL=ON` on non-Apple platforms. |

```bash
# Armadillo source tree (header-only, no wrapper library required)
export ARMADILLO_INCL_DIR=/path/to/armadillo-15.2.7
# HDF5 fallback (Linux example)
export HDF5_INCL_DIR=/usr/include/hdf5/serial
export HDF5_LIB_DIR=/usr/lib/x86_64-linux-gnu/hdf5/serial
# MKL (non-Apple, only with GENUTILS_USE_MKL=ON)
export MKL_INCL_DIR=/opt/intel/oneapi/mkl/latest/include
export MKL_LIB_DIR=/opt/intel/oneapi/mkl/latest/lib/intel64
```

> macOS uses the Accelerate framework for BLAS/LAPACK; MKL is never required.

## Usage
Integrate the headers and source files into your project, link against the required libraries, and include the headers as needed. For example:
```cpp
#include "src/Include/linalg/generalized_matrix.h"
#include "src/Include/lin_alg.h"
#include "src/Lattices/square.h"
#include "src/Include/random.h"

int main() {
    // test the solvers
    auto _eps 				= 1e-13;
    auto _max_iter 			= 1000;
    auto _reg 				= 1e-15;

    auto _preconditionerType = -1;
    LOGINFO("Using real now...", LOG_TYPES::TRACE, 50, 'x', 0);
    // real 
    {
        algebra::Solvers::General::Tests::solve_test_multiple<double, true>(_eps, _max_iter, _reg, _preconditionerType, false);
        LOGINFO(5);
        // make random
        algebra::Solvers::General::Tests::solve_test_multiple<double, true>(_eps, _max_iter, _reg, _preconditionerType, true);
        LOGINFO(5);
    }
    // add preconditioner
    _preconditionerType = 1;
    // real with preconditioner
    {
        algebra::Solvers::General::Tests::solve_test_multiple<double, true>(_eps, _max_iter, _reg, _preconditionerType, false);
        LOGINFO(5);
        // make random with preconditioner
        algebra::Solvers::General::Tests::solve_test_multiple<double, true>(_eps, _max_iter, _reg, _preconditionerType, true);
        LOGINFO(5);
    }
    // Your simulation code here
}
```

## Documentation

Comprehensive documentation is in progress and will be added under the docs/ directory.

## Contributing

Contributions are welcome! Please submit issues or pull requests to improve the library. Guidelines will be outlined in a CONTRIBUTING.md file (coming soon).
## License

This project is licensed under the MIT License. See the `LICENSE` file for more details. !NOT YET IMPLEMENTED!

## Contact

For any questions or issues, please open an issue on GitHub or contact the maintainer at [maksymilian.kliczkowski@pwr.edu.pl] or [maxgrom97@gmail.com]. 
