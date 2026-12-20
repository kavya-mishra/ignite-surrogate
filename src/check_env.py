import cantera as ct

print("Cantera version:", ct.__version__)
gas = ct.Solution("h2o2.yaml")
print("Species:", gas.n_species)
print("Reactions:", gas.n_reactions)
print(gas.species_names)
