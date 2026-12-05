"""Funções objetivo da Parte 1 (problemas contínuos 1 a 6)."""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Problema:
    id: int
    nome: str
    f: Callable[[np.ndarray], float]
    lower: np.ndarray
    upper: np.ndarray
    maximizar: bool
    otimo_x: tuple  # ótimo global conhecido/aproximado (para referência no relatório)


def f1(x):
    return x[0] ** 2 + x[1] ** 2


def f2(x):
    return np.exp(-(x[0] ** 2 + x[1] ** 2)) + 2 * np.exp(-((x[0] - 1.7) ** 2 + (x[1] - 1.7) ** 2))


def f3(x):  # Ackley
    return (-20 * np.exp(-0.2 * np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2)))
            - np.exp(0.5 * (np.cos(2 * np.pi * x[0]) + np.cos(2 * np.pi * x[1])))
            + 20 + np.e)


def f4(x):  # Rastrigin 2D
    return (x[0] ** 2 - 10 * np.cos(2 * np.pi * x[0]) + 10) + (x[1] ** 2 - 10 * np.cos(2 * np.pi * x[1]) + 10)


def f5(x):
    return x[0] * np.cos(x[0]) / 20 + 2 * np.exp(-x[0] ** 2 - (x[1] - 1) ** 2) + 0.01 * x[0] * x[1]


def f6(x):
    return x[0] * np.sin(4 * np.pi * x[0]) - x[1] * np.sin(4 * np.pi * x[1] + np.pi) + 1


def _b(*v):
    return np.array(v, dtype=float)


PROBLEMAS = {
    1: Problema(1, "Esfera", f1, _b(-100, -100), _b(100, 100), False, (0.0, 0.0)),
    2: Problema(2, "Duas gaussianas", f2, _b(-2, -2), _b(4, 5), True, (1.7, 1.7)),
    3: Problema(3, "Ackley", f3, _b(-8, -8), _b(8, 8), False, (0.0, 0.0)),
    4: Problema(4, "Rastrigin 2D", f4, _b(-5.12, -5.12), _b(5.12, 5.12), False, (0.0, 0.0)),
    5: Problema(5, "Cosseno + gaussiana", f5, _b(-10, -10), _b(10, 10), True, (None, None)),
    6: Problema(6, "Seno multimodal", f6, _b(-1, -1), _b(3, 3), True, (None, None)),
}
