# MATH 550: Numerical PDEs - Homework 5

## Project Structure

```
MATH550-HW0/
├── README.md
├── code/
│   ├── code.py
│   └── cat.py
└── writeup/
    ├── README.md
    ├── MATH550_HW5.pdf
    ├── README.md
    └── figures/
        ├── Allen.png
        ├── AllenMod.png
        ├── MassComparison.png
        ├── MultipleTimes.png
        └── cat.png
```

## Files

| Path | Description |
|------|-------------|
| `writeup/MATH550_HW5.pdf` | Homework submission |
| `writeup/figures/Allen.png` | $$\phi$$ at $$t = 50$$ and mass image for Allen-Cahn without mass conserving. |
| `writeup/figures/AllenMod.png` | $$\phi$$ at $$t = 50$$ and mass image for Allen-Cahn with mass conserving. |
| `writeup/figures/MassComparison.png` | Compares the total mass of Allen-Cahn with and without mass conserving. |
| `writeup/figures/MultipleTimes.png` | Allen-Cahn with random initial condition at multiple times |
| `writeup/figures/cat.png` | Allen-Cahn with cat equation at multiple times |
| `code/cat.py` | Code for Allen-Cahn with and without mass conserving. |
| `code/code.py` | Code for Allen-Cahn for cat pattern. |



## Running the Code

```bash 
pip install numpy scipy matplotlib
pip install cmocean
```