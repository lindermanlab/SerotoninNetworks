# SerotoninNetworks





## Repository Organization

- `src/` contains source code shared across multiple files.
    - `atoms.jl` contains the different losses we use for the factorizations
    - `factorization.jl` contains the rest of the backbone code for the factorization (that is used in `experiments/factorize.jl`), including the PGD code enforcing constraints
    - `files.jl` has a command `load_cfos` which creates a dictionary `R` which contains the average fos activations by region
- `data/` contains raw data and results.
    - The data directory can either be a true directory inside `SerotoninNetworks/`, or a symbolic link to a directory elsewhere on your machine (this is useful, for example, when you want to exclude files from iCloud).
- `experiments/` is the main directory containing the code we are running to finish this project
    - `factorize` contains scripts related to the tensor factorization
        - `factorize.jl` is a script that does the matrix factorization: type `julia factorize.jl CONFIG_MY_CONFIG` to run
    - `preprocess` contains lots of data-processing scripts
        -`preprocess_fos.jl` is the final script that takes data and turns it into the form we are using (e.g. `cfos_data.bson`)
- `figures/` contains images from experiments.
- `dev/`
- `scripts/` contains preprocessing scripts that need to be run before running analyses.
- `notebooks/`


### Data Files

You'll need the following datafiles to load a mouse

- `data/translator.csv` - This has the mouse to drug mapping.
- `data/framestamps.csv` - This has data on when the light turns on/off in each experiment.
- `data/syllables.h5` - [Generated] This has data on the syllable at each time for each mouse.
- `data/mouse_scalars.h5` - [Generated] This has scalar data, e.g., velocity and position, over time for each mouse.
- `data/cfos/###_cfos.csv` - [Generated] Each file, e.g., `data/cfos/007_cfos.cvs`, contains information on the c-fos locations and intensities for a given mouse brain.




## Creating a script or notebook

To create a Julia script or Pluto notebook that uses `SerotoninNetworks`, initiate the script with the following line:

```
using Pkg
Pkg.activate(joinpath(@__DIR__, "path_to_serotonin_networks/dev"))
Pkg.instantiate()
```

Here, `path_to_serotonin_networks` is the relative path from the folder your script or notebook is in to the main `SerotoninNetworks/` folder.
For example, if you create a notebook in `notebooks/`, the you would use `..` in place of `path_to_serotonin_networks`.

Running this command will activate a local environment stored in `dev/Project.toml`, which installs `SerotoninNetworks` and other useful packages.

## Managing dependencies