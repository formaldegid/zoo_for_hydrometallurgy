from pathlib import Path
import pandas as pd


def test_demo_dataset_matches_2d_gas_adsorption_domain_and_is_explicitly_synthetic():
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "DEMO_SYNTHETIC_2D_GAS_ADSORPTION.csv"
    readme = root / "data" / "README_DEMO_DATA.md"

    assert path.is_file()
    assert readme.is_file()
    frame = pd.read_csv(path)

    required = {
        "substrate_formula", "material_family", "surface_modification",
        "dopant_element", "layer_count", "gas_molecule",
        "gas_molecular_mass_u", "gas_polarizability_A3", "gas_dipole_D",
        "strain_pct", "coverage_fraction", "adsorption_energy_eV",
    }
    assert required.issubset(frame.columns)
    assert len(frame) >= 100
    assert frame["adsorption_energy_eV"].notna().all()
    assert pd.api.types.is_numeric_dtype(frame["adsorption_energy_eV"])
    assert frame["substrate_formula"].nunique() >= 5
    assert frame["gas_molecule"].nunique() >= 5
    assert "NOT DFT" in readme.read_text(encoding="utf-8")
    assert not any("REE" == column for column in frame.columns)
