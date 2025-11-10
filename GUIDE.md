### AI Project Variant — Parametric Curve Fitting

This variant estimates parameters of a parametric curve from observed 2D points. The unknowns are the rotation angle (degrees), a small exponential coefficient, and a horizontal shift. The goal is to find parameters that minimize the L1 distance between observed and predicted points using global optimization followed by local refinement.

The model is:
\[ x(t) = t\cos(\theta) - e^{M|t|}\sin(0.3t)\sin(\theta) + X,\quad y(t) = 42 + t\sin(\theta) + e^{M|t|}\sin(0.3t)\cos(\theta) \]
We assume \(t\) is uniformly spaced on \([6, 60]\) with the same length as the data.

### Setup and Run
- Install dependencies: `pip install -r dependencies.txt`
- Run the fitter: `python main_fit.py` (or use `run_project.sh` / `run_project.bat`)
- Outputs:
  - `curve_graph.png` (fitted curve vs. data, equal aspect)
  - `output.txt` (LaTeX-ready equation, parameters, and L1 loss)

### Project Workflow
1. Load `data_points.csv` and build a uniform \(t\) grid on \([6,60]\).
2. Define the parametric model and L1 loss.
3. Run global search (differential evolution), then local refine (Nelder–Mead).
4. Save a plot and a text report; print a concise summary to the console.


