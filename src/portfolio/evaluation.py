import numpy as np


def equal_weights(selection):
    x = np.asarray(selection, dtype=int)

    if not np.all(np.isin(x, [0, 1])):
        raise ValueError("Selection must contain only 0s and 1s")

    if x.sum() == 0:
        raise ValueError("At least one asset must be selected")

    return x / x.sum()


def portfolio_metrics(weights, expected_returns, covariance_matrix):

    w = np.asarray(weights, dtype=float)

    portfolio_return = float(expected_returns @ w)
    portfolio_variance = float(w @ covariance_matrix @ w)

    return {
        "expected_return": portfolio_return,
        "variance": portfolio_variance,
        "risk": float(np.sqrt(portfolio_variance)),
    }


def objective_value(weights, expected_returns, covariance_matrix,
                    risk_aversion):
    m = portfolio_metrics(weights, expected_returns, covariance_matrix)
    return risk_aversion * m["variance"] - m["expected_return"]


def evaluate_portfolio(selection, assets, expected_returns,
                       covariance_matrix, K, risk_aversion):

    x = np.asarray(selection, dtype=int)

    if len(x) != len(assets):
        raise ValueError("Selection must contain one value per asset")

    if np.sum(x) != K:
        raise ValueError(f"Exactly {K} assets must be selected")

    w = equal_weights(x)
    result = portfolio_metrics(w, expected_returns, covariance_matrix)

    result["selected_assets"] = [
        assets[i] for i in range(len(assets)) if x[i] == 1
    ]
    result["objective"] = (
        risk_aversion * result["variance"] - result["expected_return"]
    )

    return result