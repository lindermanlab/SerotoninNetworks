# SerotoninNetworks


## Repository Organization

- `src/` contains source code shared across multiple files.
- `data/` contains raw data and results.
    - The data directory can either be a true directory inside `SerotoninNetworks/`, or a symbolic link to a directory elsewhere on your machine (this is useful, for example, when you want to exclude files from iCloud).
    - Raw data should be prefaced with `raw_`. This may include data that is *technically* not raw, e.g., c-fos data that has already been processed by Drew.
    - Data generated from experiments should be prefaced with `res_`
- `figures/` contains images from experiments.
- `dev/`
- `scripts/`
- `notebooks/`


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