"""Surrogate modelling and nature-inspired optimisation of FDM volume shrinkage."""
from .rsm import RSM, code, design_matrix, box_cox_profile
from .dnn import DNNEnsemble, nested_loocv, learning_curves
from .optimizers import ALGORITHMS, iterations_to_converge
from .sensitivity import sobol_indices

__version__ = "1.0.0"
