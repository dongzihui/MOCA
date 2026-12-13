# Average atomic weights in g/mol; list the possible elements
AW = {
    "C": 12.011, "H": 1.008, "N": 14.007, "S": 32.06,
    "P": 30.974, "F": 18.998, "Pd": 106.42,
}

# What is the metal? What is the counter-anion??? This must be changed to match
# the actual system — pay attention!!
m_Pd   = 2 * AW["Pd"]
m_PF6  = 4 * (AW["P"] + 6 * AW["F"])

# Ligands: compute M for one ligand first, then multiply by 4
# Fill in the molecular formula of a single ligand in the dict below
ligand_formula = {"C": 0, "H": 0, "N": 0, "S": 0}   # <- fill in the actual values
m_ligand = 4 * sum(AW[el] * n for el, n in ligand_formula.items())

# Solvent molecules; the count is adjustable
n_mecn = 2
m_mecn = n_mecn * (2*AW["C"] + 3*AW["H"] + AW["N"])

M = m_Pd + m_PF6 + m_ligand + m_mecn
# Ligand volume; this must be changed to match the actual system — pay attention!!
V = 2572.6
rho = 1.66042 * 2 * M / V
# print("Total molecular weight M =", round(M, 4), "g/mol")
print(f"Density = {rho:.4f} g/cm^3 = {rho:.4f} Mg/m^3")