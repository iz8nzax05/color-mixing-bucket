# Color Mixing Bucket

A physics-based color mixing simulation. Drop colors into a cauldron and watch them swirl, blend, and mix like real paint — driven by a fluid dynamics engine.

---

## How it works

Colors are advected through a velocity field using two fluid simulation techniques layered together:

**BFECC (Back-and-Forth Error Compensation and Correction)**
Standard semi-Lagrangian advection runs forward then backward, uses the error to correct the forward pass. Significantly reduces numerical dissipation — color stays vivid instead of fading to grey.

**SLICE (Semi-Lagrangian Integrated Conservation Equation)**
An additional conservation correction pass on top of BFECC. Prevents the color mass loss that causes fading over time.

Together they keep colors sharp and accurate through thousands of simulation steps.

**Color mixing**
Uses [pymixbox](https://github.com/scrtwpns/mixbox) for physically accurate pigment mixing (cyan + yellow = green, not grey). Falls back to simple RGB blending if pymixbox isn't installed.

---

## Features

- Drop any color into the cauldron — colors swirl and mix with fluid dynamics
- Circular cauldron boundary mask — simulation stays inside the vessel
- Intensity restoration system — prevents colors from fading to black or washing out to white
- Real-time velocity field visualization toggle
- Pixelated / smooth rendering toggle
- Time control — speed up, slow down, reverse, or freeze the simulation
- History rewind system with branching timeline
- Procedural fallback textures when image assets aren't present
- Numba JIT-compiled simulation core for performance

---

## Controls

| Key / Input | Action |
|---|---|
| Mouse | Draw color into cauldron |
| Click color dots | Change paint color |
| `1` | Foundation mode |
| `2` | Smooth mode |
| `F` | Toggle flow field visualization |
| `P` | Toggle pixelated / smooth rendering |
| `R` | Toggle reverse / forward time |
| `Space` | Toggle flow on / off |
| `[` / `]` | Decrease / increase time speed |
| `0` | Stop time |
| `D` | Toggle drawing on / off |
| `E` | Toggle fluids / mixing on / off |
| `C` | Clear all colors |
| `ESC` | Quit |

---

## Running it

```bash
pip install pygame numpy numba
pip install pymixbox  # optional — for accurate pigment mixing
python main.py
```

---

**~2,778 lines.**
