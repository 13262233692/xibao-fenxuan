from __future__ import annotations

import time
import numpy as np
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass
from scipy.optimize import minimize

from .gorkov_potential import GorkovPotential
from .transducer_array import TransducerArray
from ..models.schemas import (
    CellTarget,
    CalculationConfig,
    OptimizationConstraints,
    CalculationMetrics,
)


@dataclass
class OptimizationResult:
    phases: np.ndarray
    amplitudes: np.ndarray
    error: float
    iterations: int
    time: float
    history: List[float]


class PhaseOptimizer:
    """
    Phase optimization for acoustic tweezers using hybrid GA + gradient descent.

    The optimizer finds the optimal phase and amplitude configuration
    for a 256-element phased array to create stable trapping points
    at specified target positions.

    Optimization strategy:
    1. Initialize with geometric focusing for each target
    2. Use adaptive genetic algorithm for global search
    3. Refine with L-BFGS-B gradient descent for local optimization
    4. Apply constraints on phase gradients and power
    """

    def __init__(
        self,
        transducer_array: TransducerArray,
        config: CalculationConfig,
        constraints: Optional[OptimizationConstraints] = None,
    ):
        self.array = transducer_array
        self.config = config
        self.constraints = constraints
        self.gorkov = GorkovPotential(config)

    def _objective_function(
        self,
        phase_flat: np.ndarray,
        targets: List[CellTarget],
        amplitude_weight: float = 0.1,
    ) -> float:
        """
        Objective function to minimize.

        We want to create potential minima at each target position
        while maintaining reasonable power distribution.
        Uses vectorized batch computation to minimize Python overhead and GIL hold time.

        Args:
            phase_flat: Flattened phase array
            targets: List of cell targets
            amplitude_weight: Weight for amplitude regularization

        Returns:
            Objective value (lower is better)
        """
        phases = np.asarray(phase_flat, dtype=np.float64)
        amplitudes = self.array.amplitudes
        positions = self.array.positions
        active_mask = self.array.active_mask

        total_error = 0.0

        for target in targets:
            tx, ty, tz = target.position.x, target.position.y, target.position.z

            neighbor_offsets = np.array([
                [0.0, 0.0, 0.0],
                [1e-6, 0.0, 0.0],
                [-1e-6, 0.0, 0.0],
                [0.0, 1e-6, 0.0],
                [0.0, -1e-6, 0.0],
                [0.0, 0.0, 1e-6],
                [0.0, 0.0, -1e-6],
            ], dtype=np.float64)

            eval_points = np.array([tx, ty, tz], dtype=np.float64) + neighbor_offsets

            U_values = self.gorkov.calculate_potential_batch(
                eval_points, positions, phases, amplitudes, target, active_mask
            )

            U_target = U_values[0]
            U_neighbors = U_values[1:]

            for U_neighbor in U_neighbors:
                total_error += max(0.0, U_target - U_neighbor) ** 2

            Fx, Fy, Fz = self.gorkov.calculate_force_at_point(
                (tx, ty, tz), positions, phases, amplitudes, target, active_mask
            )
            total_error += 100.0 * (Fx ** 2 + Fy ** 2 + Fz ** 2)

        if self.constraints and self.constraints.max_phase_gradient:
            phase_matrix = phases.reshape(self.array.rows, self.array.cols)
            grad_x = np.abs(np.diff(phase_matrix, axis=1))
            grad_y = np.abs(np.diff(phase_matrix, axis=0))
            max_grad = self.constraints.max_phase_gradient
            total_error += 10.0 * np.sum(np.maximum(0.0, grad_x - max_grad) ** 2)
            total_error += 10.0 * np.sum(np.maximum(0.0, grad_y - max_grad) ** 2)

        if self.constraints and self.constraints.power_limit:
            total_power = np.sum(amplitudes ** 2)
            total_error += 1.0 * max(0.0, total_power - self.constraints.power_limit) ** 2

        total_error += amplitude_weight * np.sum(amplitudes ** 2)

        return float(total_error)

    def _initialize_phases(
        self,
        targets: List[CellTarget],
    ) -> np.ndarray:
        """
        Initialize phases using geometric focusing.

        For multiple targets, use weighted superposition of
        individual focus solutions.

        Args:
            targets: List of cell targets

        Returns:
            Initial phase array
        """
        if len(targets) == 0:
            return np.zeros(self.array.n_elements)

        complex_superposition = np.zeros(self.array.n_elements, dtype=np.complex128)

        for target in targets:
            target_pos = (target.position.x, target.position.y, target.position.z)
            self.array.apply_focus(target_pos, self.config.sound_speed)
            complex_superposition += np.exp(1j * self.array.phases)

        initial_phases = np.angle(complex_superposition)
        return np.mod(initial_phases, 2 * np.pi)

    def _genetic_algorithm(
        self,
        initial_phases: np.ndarray,
        targets: List[CellTarget],
        population_size: int = 50,
        generations: int = 30,
        mutation_rate: float = 0.1,
        elitism: int = 5,
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Adaptive genetic algorithm for global phase optimization.

        Args:
            initial_phases: Initial phase guess
            targets: List of cell targets
            population_size: Number of individuals in population
            generations: Maximum number of generations
            mutation_rate: Probability of mutation per gene
            elitism: Number of top individuals to keep each generation

        Returns:
            Tuple of (best phases, error history)
        """
        n_params = self.array.n_elements
        history: List[float] = []

        population = np.random.uniform(
            0, 2 * np.pi, (population_size, n_params)
        )
        population[0] = initial_phases

        fitness = np.array([
            self._objective_function(ind, targets)
            for ind in population
        ])

        for gen in range(generations):
            sorted_indices = np.argsort(fitness)
            best_idx = sorted_indices[0]
            history.append(float(fitness[best_idx]))

            if len(history) > 5 and max(history[-5:]) - min(history[-5:]) < self.config.convergence_threshold:
                break

            new_population = np.zeros_like(population)
            new_population[:elitism] = population[sorted_indices[:elitism]]

            for i in range(elitism, population_size):
                parent1 = self._tournament_selection(population, fitness)
                parent2 = self._tournament_selection(population, fitness)
                child = self._crossover(parent1, parent2)
                child = self._mutate(child, mutation_rate * (1 - gen / generations))
                new_population[i] = child

            population = new_population
            fitness = np.array([
                self._objective_function(ind, targets)
                for ind in population
            ])

        best_idx = np.argmin(fitness)
        return population[best_idx], history

    def _tournament_selection(
        self,
        population: np.ndarray,
        fitness: np.ndarray,
        tournament_size: int = 3,
    ) -> np.ndarray:
        """Tournament selection for GA."""
        candidates = np.random.choice(
            len(population), tournament_size, replace=False
        )
        winner_idx = candidates[np.argmin(fitness[candidates])]
        return population[winner_idx]

    def _crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
    ) -> np.ndarray:
        """Uniform crossover with phase continuity."""
        mask = np.random.random(len(parent1)) < 0.5
        child = np.where(mask, parent1, parent2)

        diff = np.abs(parent1 - parent2)
        blend_mask = diff > np.pi
        if np.any(blend_mask):
            child[blend_mask] = (parent1[blend_mask] + parent2[blend_mask]) / 2

        return np.mod(child, 2 * np.pi)

    def _mutate(
        self,
        individual: np.ndarray,
        mutation_rate: float,
    ) -> np.ndarray:
        """Gaussian mutation for continuous phase values."""
        mutated = individual.copy()
        mask = np.random.random(len(individual)) < mutation_rate
        n_mutations = np.sum(mask)
        if n_mutations > 0:
            mutated[mask] += np.random.normal(0, np.pi / 4, n_mutations)
        return np.mod(mutated, 2 * np.pi)

    def _gradient_descent(
        self,
        initial_phases: np.ndarray,
        targets: List[CellTarget],
        max_iterations: int = 50,
        learning_rate: float = 0.01,
    ) -> Tuple[np.ndarray, List[float]]:
        """
        L-BFGS-B style gradient descent using numerical gradients.

        Args:
            initial_phases: Initial phase array
            targets: List of cell targets
            max_iterations: Maximum iterations
            learning_rate: Initial learning rate

        Returns:
            Tuple of (optimized phases, error history)
        """
        phases = initial_phases.copy()
        history: List[float] = []

        current_error = self._objective_function(phases, targets)
        history.append(current_error)

        lr = learning_rate
        last_improvement = 0

        for iteration in range(max_iterations):
            gradient = self._numerical_gradient(phases, targets)

            candidate_phases = np.mod(phases - lr * gradient, 2 * np.pi)
            candidate_error = self._objective_function(candidate_phases, targets)

            if candidate_error < current_error:
                phases = candidate_phases
                current_error = candidate_error
                last_improvement = iteration
                lr *= 1.1
            else:
                lr *= 0.5

            history.append(current_error)

            if iteration - last_improvement > 10:
                break

            if (
                len(history) > 3
                and abs(history[-1] - history[-3]) < self.config.convergence_threshold
            ):
                break

        return phases, history

    def _numerical_gradient(
        self,
        phases: np.ndarray,
        targets: List[CellTarget],
        epsilon: float = 1e-4,
    ) -> np.ndarray:
        """Calculate numerical gradient using vectorized central differences."""
        n = len(phases)
        base_error = self._objective_function(phases, targets)

        phase_perturbations = np.tile(phases, (2 * n, 1))
        for i in range(n):
            phase_perturbations[2 * i, i] += epsilon
            phase_perturbations[2 * i + 1, i] -= epsilon

        gradient = np.zeros(n)
        for i in range(n):
            error_plus = self._objective_function(phase_perturbations[2 * i], targets)
            error_minus = self._objective_function(phase_perturbations[2 * i + 1], targets)
            gradient[i] = (error_plus - error_minus) / (2 * epsilon)

        return gradient

    def _objective_with_count(
        self,
        phase_flat: np.ndarray,
        targets: List[CellTarget],
    ) -> Tuple[float, np.ndarray]:
        """
        Wrapper for objective function that returns both value and gradient.
        Scipy's L-BFGS-B expects this format for gradient-based optimization.
        Also tracks function evaluation count.
        """
        self._eval_count += 1
        value = self._objective_function(phase_flat, targets)

        if self._eval_count % 5 == 0:
            gradient = self._numerical_gradient(phase_flat, targets)
        else:
            eps = 1e-5
            gradient = np.zeros_like(phase_flat)
            base_value = value

            for i in range(len(phase_flat)):
                phases_plus = phase_flat.copy()
                phases_plus[i] += eps
                val_plus = self._objective_function(phases_plus, targets)
                gradient[i] = (val_plus - base_value) / eps
                self._eval_count += 1

        return value, gradient

    def optimize(
        self,
        targets: List[CellTarget],
        include_force_field: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, CalculationMetrics, Optional[dict]]:
        """
        Full optimization pipeline.

        Uses a hybrid approach:
        1. Quick GA for global exploration (reduced iterations)
        2. Scipy L-BFGS-B for local refinement (releases GIL during computation)

        Args:
            targets: List of cell targets to trap
            include_force_field: Whether to compute full force field

        Returns:
            Tuple of (phase_matrix, amplitude_matrix, metrics, force_field_data)
        """
        start_time = time.time()
        self._eval_count = 0

        initial_phases = self._initialize_phases(targets)

        ga_iterations = min(20, self.config.optimization_iterations // 5)
        ga_phases, ga_history = self._genetic_algorithm(
            initial_phases,
            targets,
            population_size=min(30, self.config.optimization_iterations // 5),
            generations=ga_iterations,
        )

        bounds = [(0.0, 2 * np.pi)] * len(ga_phases)

        def objective_wrapper(phases):
            return self._objective_with_count(phases, targets)

        max_iter = min(100, self.config.optimization_iterations)

        result = minimize(
            objective_wrapper,
            ga_phases,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": max_iter,
                "ftol": self.config.convergence_threshold,
                "gtol": 1e-8,
                "disp": False,
            },
        )

        optimized_phases = np.mod(result.x, 2 * np.pi)
        self.array.phases = optimized_phases
        final_error = float(result.fun)

        force_field_data = None
        if include_force_field and targets:
            first_target = targets[0]
            center = (first_target.position.x, first_target.position.y, first_target.position.z)
            view_size = 50e-6

            grid_bounds = (
                center[0] - view_size, center[0] + view_size,
                center[1] - view_size, center[1] + view_size,
                center[2] - view_size, center[2] + view_size,
            )

            potential, fx, fy, fz, pressure = self.gorkov.calculate_force_field(
                grid_bounds,
                self.array.positions,
                self.array.phases,
                self.array.amplitudes,
                first_target,
                self.array.active_mask,
            )

            force_field_data = {
                "grid": {
                    "x_min": grid_bounds[0],
                    "x_max": grid_bounds[1],
                    "y_min": grid_bounds[2],
                    "y_max": grid_bounds[3],
                    "z_min": grid_bounds[4],
                    "z_max": grid_bounds[5],
                    "resolution": self.config.grid_resolution,
                },
                "potential": potential.tolist(),
                "force_x": fx.tolist(),
                "force_y": fy.tolist(),
                "force_z": fz.tolist(),
                "pressure": pressure.tolist(),
            }

        total_time = time.time() - start_time
        total_iterations = len(ga_history) + result.nit

        metrics = CalculationMetrics(
            convergence_error=float(final_error),
            calculation_time=float(total_time),
            iterations=total_iterations,
            function_evaluations=self._eval_count,
        )

        return (
            self.array.phase_matrix,
            self.array.amplitude_matrix,
            metrics,
            force_field_data,
        )
