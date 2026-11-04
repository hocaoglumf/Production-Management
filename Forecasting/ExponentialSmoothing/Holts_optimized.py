"""Holt linear exponential smoothing with optimized alpha and beta.

Requires Python 3.10+; no third-party packages.
Beta is the smoothing weight on changes in level (often written beta*).
Only alpha and beta are optimized; initial states are fixed.
Reference: https://otexts.com/fpp3/holt.html
"""

import math
import random
from dataclasses import dataclass

# Edit the observations and forecast horizon here.
DATA = [1325,1353,1305, 1275, 1210]
HORIZON = 3

# None uses the first observation and the difference of the first two values.
INITIAL_LEVEL = None
INITIAL_TREND = None


@dataclass
class HoltResult:
    alpha: float
    beta: float
    mse: float
    mae: float
    fitted: list[float | None]
    errors: list[float | None]
    levels: list[float]
    trends: list[float]
    forecasts: list[float]


def holt_states(data, alpha, beta, initial_level=None, initial_trend=None):
    """Predict BEFORE updating states: fitted[t] = level[t-1]+trend[t-1]."""
    values = [float(value) for value in data]
    if len(values) < 3 or not all(math.isfinite(v) for v in values):
        raise ValueError('Provide at least three finite observations.')
    if not (0 <= alpha <= 1 and 0 <= beta <= 1):
        raise ValueError('Alpha and beta must lie in [0, 1].')
    level = values[0] if initial_level is None else float(initial_level)
    trend = values[1] - values[0] if initial_trend is None else float(initial_trend)
    if not math.isfinite(level) or not math.isfinite(trend):
        raise ValueError('Initial level and trend must be finite.')
    fitted, errors = [None], [None]
    levels, trends = [level], [trend]
    for actual in values[1:]:
        prediction = level + trend
        fitted.append(prediction)
        errors.append(actual - prediction)
        new_level = alpha * actual + (1 - alpha) * prediction
        new_trend = beta * (new_level - level) + (1 - beta) * trend
        level, trend = new_level, new_trend
        levels.append(level)
        trends.append(trend)
    return fitted, errors, levels, trends


def optimize_parameters(objective, seed=42):
    """Bounded differential evolution, grid starts, and local refinement.

    Returns the best numerical solution found, not a proof of global optimality.
    The grid and refinement explicitly include parameter boundaries.
    """
    rng = random.Random(seed)
    population = [(rng.random(), rng.random()) for _ in range(40)]
    population[:4] = [(0., 0.), (0., 1.), (1., 0.), (1., 1.)]
    scores = [objective(point) for point in population]
    for _ in range(250):
        for i in range(len(population)):
            indices = rng.sample([j for j in range(len(population)) if j != i], 3)
            a, b, c = [population[j] for j in indices]
            mutant = [max(0., min(1., a[k] + .8 * (b[k] - c[k]))) for k in range(2)]
            forced = rng.randrange(2)
            trial = tuple(mutant[k] if k == forced or rng.random() < .9
                          else population[i][k] for k in range(2))
            score = objective(trial)
            if score < scores[i]:
                population[i], scores[i] = trial, score
    candidates = [(score, point) for score, point in zip(scores, population)]
    for i in range(41):
        for j in range(41):
            point = (i / 40, j / 40)
            candidates.append((objective(point), point))
    candidates.sort(key=lambda item: item[0])
    best = candidates[0]
    for score, point in candidates[:12]:
        step = .025
        while step > 1e-9:
            improved = False
            for da, db in [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                           (0, 1), (1, -1), (1, 0), (1, 1)]:
                trial = (max(0., min(1., point[0] + da * step)),
                         max(0., min(1., point[1] + db * step)))
                value = objective(trial)
                if value < score:
                    score, point, improved = value, trial, True
            if not improved:
                step /= 2
        if score < best[0]:
            best = score, point
    return best[1]


def fit_holt(data, horizon=3, initial_level=None, initial_trend=None, seed=42):
    """Minimize MSE of one-step forecasts over observations 2 through n.

    Observation 1 initializes the level and has no forecast/error.
    Default trend uses observations 1 and 2, so training MSE is not a
    held-out accuracy estimate. Pass initial states to change this choice.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError('Horizon must be a positive integer.')
    data = list(data)
    holt_states(data, .5, .5, initial_level, initial_trend)

    def objective(parameters):
        _, errors, _, _ = holt_states(data, *parameters, initial_level, initial_trend)
        return math.fsum(error * error for error in errors[1:]) / (len(data) - 1)

    alpha, beta = optimize_parameters(objective, seed)
    fitted, errors, levels, trends = holt_states(
        data, alpha, beta, initial_level, initial_trend
    )
    mse = objective((alpha, beta))
    mae = math.fsum(abs(error) for error in errors[1:]) / (len(data) - 1)
    forecasts = [levels[-1] + h * trends[-1] for h in range(1, horizon + 1)]
    return HoltResult(alpha, beta, mse, mae, fitted, errors, levels, trends, forecasts)


def main():
    result = fit_holt(DATA, HORIZON, INITIAL_LEVEL, INITIAL_TREND)
    print(f'Alpha = {result.alpha:.8f}\nBeta  = {result.beta:.8f}')
    print(f'MSE   = {result.mse:.6f}\nRMSE  = {math.sqrt(result.mse):.6f}')
    print(f'MAE   = {result.mae:.6f}')
    print('\nPeriod     Actual   Forecast      Error      Level      Trend')
    for i, actual in enumerate(DATA):
        fitted = '-' if result.fitted[i] is None else f'{result.fitted[i]:.4f}'
        error = '-' if result.errors[i] is None else f'{result.errors[i]:.4f}'
        print(f'{i+1:6d} {actual:10.4f} {fitted:>10} {error:>10} '
              f'{result.levels[i]:10.4f} {result.trends[i]:10.4f}')
    print('\nFuture forecasts:')
    for h, value in enumerate(result.forecasts, 1):
        print(f'Period {len(DATA)+h}: {value:.4f}')


if __name__ == '__main__':
    main()
