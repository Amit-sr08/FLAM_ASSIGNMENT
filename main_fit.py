import sys
import traceback
from dataclasses import dataclass
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
	# Optimization backends
	from scipy.optimize import differential_evolution, minimize
	_SCIPY = True
except Exception:
	differential_evolution = None  # type: ignore
	minimize = None  # type: ignore
	_SCIPY = False


class ParametricModel:
	"""Parametric curve model with methods to evaluate x(t), y(t).

	The mathematical form is equivalent to the reference implementation:
	  x = t*cos(theta) - exp(M*|t|)*sin(0.3*t)*sin(theta) + X
	  y = 42 + t*sin(theta) + exp(M*|t|)*sin(0.3*t)*cos(theta)
	Angle is provided in degrees at the API boundary.
	"""

	@staticmethod
	def predict(t_vals: np.ndarray, angle_deg: float, coeff: float, shift_val: float) -> Tuple[np.ndarray, np.ndarray]:
		"""Compute model predictions for arrays of t."""
		theta_rad = np.deg2rad(angle_deg)
		aux = np.exp(coeff * np.abs(t_vals)) * np.sin(0.3 * t_vals)
		x_pred = t_vals * np.cos(theta_rad) - aux * np.sin(theta_rad) + shift_val
		y_pred = 42.0 + t_vals * np.sin(theta_rad) + aux * np.cos(theta_rad)
		return x_pred, y_pred


def load_data(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Load observed x,y from CSV and construct a uniform t grid on [6, 60]."""
	df = pd.read_csv(file_path)
	if not {"x", "y"}.issubset(df.columns):
		raise ValueError("Input CSV must contain columns 'x' and 'y'.")
	n_points = len(df)
	if n_points < 3:
		raise ValueError("Insufficient observations; need at least three points.")
	t_vals = np.linspace(6.0, 60.0, n_points)
	return t_vals, df["x"].to_numpy(dtype=float), df["y"].to_numpy(dtype=float)


def l1_loss(t_vals: np.ndarray, x_obs: np.ndarray, y_obs: np.ndarray, params: np.ndarray) -> float:
	"""L1 distance between observed and predicted coordinates."""
	angle_deg, coeff, shift_val = float(params[0]), float(params[1]), float(params[2])
	x_hat, y_hat = ParametricModel.predict(t_vals, angle_deg, coeff, shift_val)
	return float(np.sum(np.abs(x_obs - x_hat) + np.abs(y_obs - y_hat)))


def fit_parameters(t_vals: np.ndarray, x_obs: np.ndarray, y_obs: np.ndarray) -> Tuple[np.ndarray, float]:
	"""Fit parameters using a global search followed by local refinement."""
	bounds = [(1e-6, 50.0 - 1e-6), (-0.05 + 1e-9, 0.05 - 1e-9), (0.0, 100.0)]

	def obj(p: np.ndarray) -> float:
		return l1_loss(t_vals, x_obs, y_obs, p)

	best_params = None
	best_loss = np.inf

	if _SCIPY:
		de = differential_evolution(
			obj,
			bounds=bounds,
			strategy="best1bin",
			maxiter=250,
			popsize=18,
			tol=1e-6,
			polish=False,
			seed=17,
		)
		best_params = de.x
		best_loss = float(de.fun)

		# Local refinement (Nelder-Mead)
		nm = minimize(
			obj,
			x0=np.array(best_params, dtype=float),
			method="Nelder-Mead",
			options={"maxiter": 3000, "xatol": 1e-10, "fatol": 1e-10},
		)
		if nm.success and float(nm.fun) < best_loss:
			best_params = nm.x
			best_loss = float(nm.fun)
	else:
		# Graceful fallback (coarse scan)
		theta_grid = np.linspace(1e-3, 49.999, 24)
		M_grid = np.linspace(-0.049, 0.049, 24)
		X_grid = np.linspace(0.0, 100.0, 24)
		for a in theta_grid:
			for c in M_grid:
				for s in X_grid:
					val = obj(np.array([a, c, s], dtype=float))
					if val < best_loss:
						best_loss = val
						best_params = np.array([a, c, s], dtype=float)

	if best_params is None:
		raise RuntimeError("No feasible parameters found during optimization.")
	return np.array(best_params, dtype=float), float(best_loss)


def generate_plot(t_dense: np.ndarray, x_fit: np.ndarray, y_fit: np.ndarray, x_obs: np.ndarray, y_obs: np.ndarray, path: str) -> None:
	"""Generate and save a PNG comparing observations to the fitted curve."""
	plt.figure(figsize=(8.5, 6.5))
	plt.scatter(x_obs, y_obs, c="#2ca02c", s=20, alpha=0.9, label="Measured points")
	plt.plot(x_fit, y_fit, color="#d62728", linewidth=2.2, label="Model prediction")
	plt.xlabel("X coordinate")
	plt.ylabel("Y coordinate")
	plt.title("Parametric Curve Fit — Variant Presentation")
	plt.grid(True, alpha=0.25, linestyle="--", linewidth=0.6)
	plt.legend(frameon=True, fancybox=True, framealpha=0.85)
	plt.axis("equal")
	plt.tight_layout()
	plt.savefig(path, dpi=200)
	plt.close()


@dataclass
class FitResult:
	"""Container for fitted parameters and summary metrics."""
	angle_deg: float
	coeff: float
	shift_val: float
	loss: float

	def as_dict(self) -> Dict[str, float]:
		return {"angle_deg": self.angle_deg, "coeff": self.coeff, "shift_val": self.shift_val, "loss": self.loss}


def write_text_report(result: FitResult, output_path: str) -> None:
	"""Write a LaTeX-ready equation and parameter summary to a text file."""
	latex_eq = (
		r"\[ x(t) = t\cos(\theta) - e^{M|t|}\sin(0.3t)\sin(\theta) + X,\ "
		r"y(t) = 42 + t\sin(\theta) + e^{M|t|}\sin(0.3t)\cos(\theta) \]"
	)
	with open(output_path, "w", encoding="utf-8") as f:
		f.write("Parametric model (LaTeX-ready):\n")
		f.write(latex_eq + "\n\n")
		f.write("Estimated parameters:\n")
		f.write(f"Angle (degrees): {result.angle_deg:.6f}\n")
		f.write(f"M coefficient:   {result.coeff:.8f}\n")
		f.write(f"Shift X:         {result.shift_val:.6f}\n")
		f.write(f"L1 loss:         {result.loss:.6f}\n")


def print_summary(result: FitResult, img_path: str) -> None:
	"""Print a concise, styled console summary."""
	print("====== FIT SUMMARY ======")
	print(f"Angle (°): {result.angle_deg:.4f}")
	print(f"M value  → {result.coeff:.6f}")
	print(f"Shift X  → {result.shift_val:.4f}")
	print(f"Loss (L1): {result.loss:.4f}")
	print(f"✓ Curve saved to {img_path}")
	print("=========================")


def main() -> None:
	try:
		# Load data
		t_vals, x_obs, y_obs = load_data("data_points.csv")

		# Optimize parameters
		params_opt, loss_val = fit_parameters(t_vals, x_obs, y_obs)
		angle_deg, coeff, shift_val = [float(v) for v in params_opt]

		# Dense curve for plotting
		t_dense = np.linspace(6.0, 60.0, 900)
		x_fit, y_fit = ParametricModel.predict(t_dense, angle_deg, coeff, shift_val)

		# Save figure and text report
		img_path = "curve_graph.png"
		generate_plot(t_dense, x_fit, y_fit, x_obs, y_obs, img_path)

		result = FitResult(angle_deg=angle_deg, coeff=coeff, shift_val=shift_val, loss=loss_val)
		write_text_report(result, "output.txt")
		print_summary(result, img_path)
	except Exception as exc:
		# Human-friendly phrasing with minimal jargon
		msg = f"Run did not complete: {exc}"
		print(msg, file=sys.stderr)
		try:
			with open("variant_error.log", "w", encoding="utf-8") as ef:
				ef.write(msg + "\n\n")
				ef.write("Traceback:\n")
				ef.write("".join(traceback.format_exc()))
		except Exception:
			pass
		sys.exit(1)


if __name__ == "__main__":
	main()


