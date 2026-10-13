"""Thinking Bayesian: a NumPyro lab of decision-focused case studies."""
import numpyro

# Must run before JAX initialises its CPU backend, so chains can run in parallel.
numpyro.set_host_device_count(4)
