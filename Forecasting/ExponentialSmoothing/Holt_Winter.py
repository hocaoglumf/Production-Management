"""Additive Holt-Winters smoothing: level, trend, and seasonality.

Run: python holt_winters_additive.py
Requires Python 3.10+; no external packages.
Matches the illustrative Excel example, including initialization.
Reference: https://otexts.com/fpp3/exponential-smoothing.html
"""

import math
from dataclasses import dataclass


# Edit the observations and settings here.
DATA = [
    120, 130, 150, 160, 170, 180, 200, 190, 175, 165, 145, 135,
    125, 135, 155, 165, 175, 185, 205, 195, 180, 170, 150, 140,
]
SEASON_LENGTH = 12
ALPHA = 0.30       # Level smoothing weight.
BETA = 0.20        # Trend smoothing weight (often called beta*).
GAMMA = 0.20       # Seasonal weight using the UPDATED level (gamma*).
INITIAL_TREND = 0.0
HORIZON = 12

# Weights are illustrative, NOT optimized. The first cycle initializes
# the level and seasonal effects; errors are evaluated after that cycle.
# With only two cycles, GAMMA cannot be identified from these errors.


@dataclass
class PeriodResult:
    period: int
    actual: float
    forecast: float
    level: float
    trend: float
    seasonal: float
    error: float


@dataclass
class HoltWintersResult:
    initial_level: float
    initial_seasons: list[float]
    rows: list[PeriodResult]
    final_level: float
    final_trend: float
    final_seasons: list[float]
    forecasts: list[float]
    mse: float
    mae: float


def holt_winters_additive(
    data, season_length=12, alpha=0.30, beta=0.20, gamma=0.20,
    horizon=12, initial_trend=0.0,
):
    """Calculate one-step forecasts, state updates, and future forecasts.

    P_t = L_(t-1) + T_(t-1) + S_(t-m)
    L_t = alpha*(A_t-S_(t-m)) + (1-alpha)*(L_(t-1)+T_(t-1))
    T_t = beta*(L_t-L_(t-1)) + (1-beta)*T_(t-1)
    S_t = gamma*(A_t-L_t) + (1-gamma)*S_(t-m)

    Initializes L_m as the first-cycle mean and S_i = A_i - L_m.
    Default initial trend is zero; it is a fixed assumption.
    """
    if isinstance(season_length, bool) or not isinstance(season_length, int) or season_length < 2:
        raise ValueError('Season length must be an integer of at least 2.')
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError('Horizon must be a positive integer.')
    values = [float(value) for value in data]
    if len(values) < 2 * season_length:
        raise ValueError('Provide at least two complete seasonal cycles.')
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Observations must be finite numbers.')
    for name, weight in [('alpha', alpha), ('beta', beta), ('gamma', gamma)]:
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError(f'{name} must be a finite number in [0, 1].')
    if not math.isfinite(initial_trend):
        raise ValueError('Initial trend must be finite.')

    m = season_length
    initial_level = math.fsum(values[:m]) / m
    initial_seasons = [value - initial_level for value in values[:m]]
    seasons = initial_seasons.copy()
    level, trend = initial_level, float(initial_trend)
    rows = []

    for index in range(m, len(values)):
        actual = values[index]
        position = index % m
        previous_level, previous_trend = level, trend
        previous_season = seasons[position]

        # Forecast before using the current observation to update states.
        forecast = previous_level + previous_trend + previous_season
        error = actual - forecast
        level = (alpha * (actual - previous_season)
                 + (1 - alpha) * (previous_level + previous_trend))
        trend = (beta * (level - previous_level)
                 + (1 - beta) * previous_trend)
        seasons[position] = (gamma * (actual - level)
                             + (1 - gamma) * previous_season)
        rows.append(PeriodResult(
            index + 1, actual, forecast, level, trend,
            seasons[position], error,
        ))

    # Reuse the correct seasonal position, including horizons longer than m
    # and histories that end partway through a seasonal cycle.
    forecasts = [
        level + h * trend + seasons[(len(values) + h - 1) % m]
        for h in range(1, horizon + 1)
    ]
    mse = math.fsum(row.error ** 2 for row in rows) / len(rows)
    mae = math.fsum(abs(row.error) for row in rows) / len(rows)
    return HoltWintersResult(
        initial_level, initial_seasons, rows, level, trend,
        seasons.copy(), forecasts, mse, mae,
    )


def main():
    result = holt_winters_additive(
        DATA, SEASON_LENGTH, ALPHA, BETA, GAMMA, HORIZON, INITIAL_TREND,
    )
    print('Additive Holt-Winters seasonal smoothing')
    print(f'Alpha={ALPHA:.4f}, Beta={BETA:.4f}, Gamma={GAMMA:.4f}')
    print('Illustrative weights; not optimized.')
    print(f'Initial level: {result.initial_level:.4f}')
    print(f'Initial trend: {INITIAL_TREND:.4f}')
    print('\nInitial seasonal effects:')
    for position, value in enumerate(result.initial_seasons, 1):
        print(f'Position {position:2d}: {value:10.4f}')
    print('\nPeriod    Actual  Forecast     Level     Trend    Season     Error')
    for row in result.rows:
        print(f'{row.period:6d} {row.actual:9.4f} {row.forecast:9.4f} '
              f'{row.level:9.4f} {row.trend:9.4f} {row.seasonal:9.4f} '
              f'{row.error:9.4f}')
    print(f'\nTraining MSE: {result.mse:.6f}')
    print(f'Training RMSE: {math.sqrt(result.mse):.6f}')
    print(f'Training MAE: {result.mae:.6f}')
    print('\nFuture forecasts: final level + h*final trend + seasonal effect')
    print('Period   h     Level   h*Trend    Season  Forecast')
    for h, forecast in enumerate(result.forecasts, 1):
        seasonal = result.final_seasons[(len(DATA) + h - 1) % SEASON_LENGTH]
        print(f'{len(DATA)+h:6d} {h:3d} {result.final_level:9.4f} '
              f'{h*result.final_trend:9.4f} {seasonal:9.4f} {forecast:9.4f}')
    if len(DATA) <= 2 * SEASON_LENGTH:
        print('\nGamma is not identifiable from these training errors: '
              'updated seasonal effects need a third observed cycle.')


if __name__ == '__main__':
    main()
