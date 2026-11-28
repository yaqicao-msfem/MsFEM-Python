# MsFEM-Python

Open-source code accompanying the manuscript:

**An open-source Python implementation of the multiscale finite element method for two- and three-dimensional linear elasticity**

**Authors:** Senlin Huo, Yaqi Cao, and Yong Zhao
Repository maintainer: Yaqi Cao (caoyaqi21@nudt.edu.cn)

## 1. Scope

The code implements the multiscale finite element method (MsFEM) for two- and three-dimensional linear elasticity, together with full-scale finite element analysis (FEA) for comparison. The implementation follows the conventional finite element solution procedure. Its functions perform local microscale calculations, construction of numerical basis functions and equivalent element stiffness matrices, macroscopic equilibrium solution, and downscaling.

The two-dimensional implementation includes linear microscale boundary conditions (LBC) and periodic microscale boundary conditions (PBC). Both the two- and three-dimensional implementations provide analytical and numerical construction functions for LBC. The supplied three-dimensional example uses a homogeneous solid model and LBC.

FEM and MsFEM computations are organized within the dimension-specific main solver files; different numerical tasks are implemented as separate functions rather than separate Python files.

## 2. Directory Structure

```text
MsFEM-Python/
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── Supplementary_Material_2D/
│   ├── Basic_Example_2D.py
│   ├── Main_2D.py
│   ├── generate_voxel_all.py
│   └── LevelSetFuns_ParentCells_2D_stiffness.py
└── Supplementary_Material_3D/
    ├── Basic_Example_3D.py
    └── Main_3D.py
```

The files have the following roles:

| File | Role |
| --- | --- |
| `Basic_Example_2D.py` | Defines the two-dimensional example parameters, prepares voxel fields, and calls `Main_2D`. |
| `Main_2D.py` | Contains the two-dimensional MsFEM and full-scale FEA functions, microscale boundary-condition functions, equivalent-stiffness calculations, macroscopic solution, downscaling, and associated post-processing. |
| `generate_voxel_all.py` | Generates two-dimensional voxel fields from the predefined level-set configurations and the cut-height control matrix `Input`. |
| `LevelSetFuns_ParentCells_2D_stiffness.py` | Provides the predefined two-dimensional parent-cell level-set functions selected by `microtype`. |
| `Basic_Example_3D.py` | Defines the three-dimensional example parameters and voxel fields, and calls `Main_3D`. |
| `Main_3D.py` | Contains the three-dimensional MsFEM and full-scale FEA functions, LBC construction functions, equivalent-stiffness calculations, macroscopic solution, downscaling, and associated post-processing. |

## 3. Software and Dependencies

The supplied Python files import these third-party packages:

- NumPy
- SciPy
- Matplotlib

Install them using the accompanying `requirements.txt` from the package root:

```bash
python -m pip install -r requirements.txt
```

**Software environment used to generate the numerical results reported in the manuscript (confirmed by the authors):**

| Software | Version | Provider / development project | Location |
| --- | --- | --- | --- |
| Python | 3.13.5 | Python Software Foundation | Delaware, USA |
| NumPy | 2.3.2 | NumPy Project (open-source contributors) | Distributed development team |
| SciPy | 1.16.1 | SciPy Project (open-source contributors) | Distributed development team |
| Matplotlib | 3.10.5 | Matplotlib Development Team | Distributed development team |

The locations indicate the organization or distributed development project associated with the software; they are not the location of the computer used for the numerical calculations. The authors confirmed that the versions shown above were used to generate the manuscript results.

To view installed versions:

```bash
python --version
python -m pip show numpy scipy matplotlib
```

## 4. Running the Examples

### 4.1 Two-dimensional example

From the package root:

```bash
cd Supplementary_Material_2D
python Basic_Example_2D.py
```

The example calls `Main_2D`, which performs both the MsFEM analysis and the full-scale FEA reference analysis for the same voxelized structure.

### 4.2 Three-dimensional example

From the package root:

```bash
cd Supplementary_Material_3D
python Basic_Example_3D.py
```

The example calls `Main_3D`, which performs both the MsFEM analysis and the full-scale FEA reference analysis for the same three-dimensional voxelized structure.

Both example scripts print the maximum displacement magnitudes and compliance values for MsFEM and full-scale FEA. The solver functions also display Matplotlib figures. The supplied example scripts do not automatically export numerical results to files.

## 5. Input Parameters and Mesh Convention

The names `nelX`, `nelY`, `nelZ`, `nelx`, `nely`, and `nelz` retain the array-order convention used in the supplied code:

| Variable | Meaning |
| --- | --- |
| `nelX` | Number of coarse elements in the y-direction |
| `nelY` | Number of coarse elements in the x-direction |
| `nelZ` | Number of coarse elements in the z-direction (3D) |
| `nelx` | Number of fine elements in the y-direction within a coarse element |
| `nely` | Number of fine elements in the x-direction within a coarse element |
| `nelz` | Number of fine elements in the z-direction within a coarse element (3D) |
| `DX`, `DY`, `DZ` | Physical dimensions of a coarse element along the x-, y-, and z-directions |
| `E0`, `emu0` | Young's modulus and Poisson's ratio of the base material |
| `delta` | Small material/stiffness lower bound applied in nearly void regions |

The required voxel array shapes are:

- 2D `Input_voxel`: `(nelx, nely, nelX * nelY)`
- 2D `All_voxel`: `(nelx * nelX, nely * nelY)`
- 3D `Input_voxel`: `(nelx, nely, nelz, nelX * nelY * nelZ)`
- 3D `All_voxel`: `(nelx * nelX, nely * nelY, nelz * nelZ)`

In the two-dimensional example, `microtype` selects a predefined parent-cell geometry using an integer from `0` to `8`. The array `Input` supplies four cut-height control parameters for each coarse element. The current example generates `Input_voxel` through `generate_voxel_all` and assembles `All_voxel` from the coarse-element voxel fields.

The three-dimensional default example defines both voxel arrays as homogeneous solid material.

## 6. Default Example Settings

### 6.1 Two-dimensional example (manuscript Table 2)

| Parameter | Default value |
| --- | --- |
| `E0` | `1.0` |
| `emu0` | `0.3` |
| `type` | `1` (plane stress) |
| `thick` | `0.1` |
| `delta` | `0.001` |
| `DX`, `DY` | `1.0`, `1.0` |
| `nelX`, `nelY` | `2`, `4` |
| `nelx`, `nely` | `40`, `40` |
| `microtype` | `0` (X-shaped configuration used by the benchmark) |
| Each row of `Input` | `[0.2, 0.2, 0.2, 0.2]` |
| `macro_BCtype` | `1` |
| `micro_BCtype` | `1` |

The default macroscopic condition fixes the left edge and applies a unit concentrated load at the lower-right corner node.

### 6.2 Three-dimensional example (manuscript Table 9)

| Parameter | Default value |
| --- | --- |
| `E0` | `1.0` |
| `emu0` | `0.3` |
| `type` | `3` (three-dimensional solid) |
| `delta` | `0.001` |
| `DX`, `DY`, `DZ` | `1.0`, `1.0`, `1.0` |
| `nelX`, `nelY`, `nelZ` | `2`, `3`, `2` |
| `nelx`, `nely`, `nelz` | `20`, `20`, `20` |
| `Input_voxel`, `All_voxel` | Homogeneous material multiplier equal to `1.0` |
| `macro_BCtype` | `1` |
| `micro_BCtype` | `1` |

The default macroscopic condition fixes the left face and applies a unit concentrated load in the negative z-direction at the lower-right corner of the opposite face.

## 7. Microscale Boundary-Condition Options

### 7.1 Two-dimensional boundary-condition types

Set `micro_BCtype` in `Basic_Example_2D.py`:

- `micro_BCtype = 1`: linear microscale boundary conditions (LBC).
- `micro_BCtype = 2`: periodic microscale boundary conditions (PBC).

The corresponding functions are defined in `Main_2D.py`.

### 7.2 Two-dimensional LBC construction

With `micro_BCtype = 1`, the two alternative construction functions are:

- `Generate_LBC_4nodes_stiffness_analytical`
- `Generate_LBC_4nodes_stiffness_numerical`

The analytical function is called by default in `EMsFEM_main_2D_stiffness`. To compare the two constructions, comment out the analytical call and activate the numerical call for a separate run; restore the analytical call for the analytical run. Only one construction is called in each run.

### 7.3 Three-dimensional LBC construction

The three-dimensional code currently implements `micro_BCtype = 1` (LBC). The two construction functions in `Main_3D.py` are:

- `Generate_LBC_8nodes_stiffness_analytical`
- `Generate_LBC_8nodes_stiffness_numerical`

The analytical call is active by default in `EMsFEM_main_3D_stiffness`. The numerical construction is selected by switching the active and commented calls and running the example separately. The supplied three-dimensional solver does not implement a PBC branch.

The supplied two- and three-dimensional examples also define only `macro_BCtype = 1`. Other macroscopic loading and support conditions are not predefined.

## 8. Relation to the Manuscript Numerical Examples

- **Table 3 and Fig. 10:** Use the default two-dimensional X-shaped benchmark with LBC and run the analytical and numerical LBC construction functions separately.
- **Tables 4–5:** Change the selected predefined two-dimensional microstructural configuration (`microtype`) while retaining the remaining common parameters stated in manuscript Table 2; run both LBC constructions for each configuration.
- **Tables 6–7:** Retain the two-dimensional X-shaped parent-cell configuration and generate four sets of cut-height control parameters in the `Input` matrix. `Input` has one row per coarse element and four columns per row. Readers can independently generate random `Input` matrices to examine variations in the microstructural distribution. 
- **Table 8:** Use the X-shaped two-dimensional model and compare micro_BCtype = 1 (LBC) with micro_BCtype = 2 (PBC) for the coarse meshes 2 x 4, 4 x 8, 8 x 16, 16 x 32, and 20 x 40 (nelX x nelY). The coarse-element dimensions DX and DY, the fine-mesh density within each coarse element, and the material and loading parameters are kept unchanged. Consequently, the overall structural dimensions increase with the number of coarse-grid elements. Each coarse element contains a 40 x 40 fine mesh.
- **Table 10 and Fig. 13:** Use the default homogeneous three-dimensional benchmark and compare analytical and numerical LBC construction in separate runs.

The default two-dimensional analytical LBC example was checked against the manuscript benchmark, with the following MsFEM outputs:

```text
Maximum displacement (MsFEM): 1387.38955295
Compliance (MsFEM):          1306.63228252
```

The default 3D example is provided with the parameters listed in Table 9. The quantitative comparison between the two 3D LBC construction methods is reported in Table 10.

## 9. Outputs

Both `Main_2D` and `Main_3D` return these quantities in the following order:

1. `Dis_res_EMs` — coarse-grid displacement-magnitude field from MsFEM;
2. `Dis_res_Downscale_EMs` — downscaled fine-grid displacement data;
3. `CEKs_EMs` — equivalent stiffness matrices for the coarse elements;
4. `Compliance_EMs` — compliance of the MsFEM coarse model;
5. `Strain_Downscale_EMs` — reconstructed fine-scale strain;
6. `Stress_Downscale_EMs` — reconstructed fine-scale stress;
7. `Dis_res_FEA` — displacement-magnitude field from full-scale FEA;
8. `Compliance_FEA` — compliance from full-scale FEA.

The example scripts assign these values to local variables and print selected numerical quantities. Additional descriptions of the function arguments and returned variables are provided in the Python docstrings.

## 10. License

This software is released under the MIT License. 

Copyright (c) 2026 Senlin Huo, Yaqi Cao, and Yong Zhao. 

See the accompanying `LICENSE` file for the complete license terms.

## 11. Code Availability and Citation

The source code is publicly available in the MsFEM-Python GitHub repository:

https://github.com/yaqicao-msfem/MsFEM-Python

The repository provides the Python source code, default input configurations, dependency information, and instructions for reproducing the two- and three-dimensional numerical examples described in the manuscript.

If you use this code in your research, please cite the following manuscript:

Huo S, Cao Y, Zhao Y. An open-source Python implementation of the multiscale finite element method for two- and three-dimensional linear elasticity.

The manuscript is currently being prepared for submission to the International Journal for Multiscale Computational Engineering. The citation information will be updated upon publication.
