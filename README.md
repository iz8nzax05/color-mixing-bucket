# Color Mixing Bucket

A physics-based color mixing simulation. Drop colors into a cauldron and watch them swirl, blend,
and mix like real paint, driven by an actual fluid dynamics engine instead of a simple blur.

Colors get carried through a velocity field using two fluid-sim techniques stacked together.
BFECC runs the standard semi-Lagrangian advection forward then backward and uses the difference
to correct the forward pass, which cuts down a lot on the numerical smearing that normally makes
simulated color fade to grey over time. On top of that, a SLICE conservation pass stops the
actual color mass from leaking out as it moves, so things stay vivid through thousands of
simulation steps instead of washing out. Mixing itself uses real pigment math through pymixbox
rather than naive RGB averaging, so cyan and yellow actually make green instead of a muddy brown.
It falls back to plain RGB blending if that library isn't installed.

Everything runs inside a circular cauldron boundary, with time control to speed up, slow down,
reverse, or freeze the simulation, and a rewind system that lets you scrub back through history
and branch off in a new direction from any point. The simulation core is Numba JIT-compiled so it
stays fast even with all that fluid math running every frame.

Controls: mouse draws color into the cauldron, click a color dot to change your current color,
`1`/`2` switch between foundation and smooth modes, `F` toggles the flow field visualization, `P`
toggles pixelated or smooth rendering, `R` reverses time, `Space` pauses the flow, `[`/`]` adjust
time speed, `D` toggles drawing, `E` toggles the fluid mixing itself, `C` clears all colors.

```bash
pip install pygame numpy numba
pip install pymixbox  # optional, for accurate pigment mixing
python main.py
```
