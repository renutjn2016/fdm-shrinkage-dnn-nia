"""Second-order response surface model (RSM) for the CCD data.

The model uses coded factors A (printing speed), B (immersion time) and
C (build platform temperature) with the terms A, B, C, AC, BC, A^2, B^2, C^2.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

CENTRE = np.array([65.0, 350.0, 95.0])     # PS (mm/s), IT (s), BPT (deg C)
HALF_RANGE = np.array([25.0, 150.0, 15.0])
TERMS = ["A", "B", "C", "AC", "BC", "A2", "B2", "C2"]


def code(X):
    """Convert actual factor values to coded units, Eq. (2) of the paper."""
    return (np.asarray(X, float) - CENTRE) / HALF_RANGE


def design_matrix(X_actual):
    A, B, C = code(X_actual).T
    return np.column_stack([np.ones(len(A)), A, B, C, A * C, B * C, A ** 2, B ** 2, C ** 2])


class RSM:
    def fit(self, X_actual, y):
        self.X = np.asarray(X_actual, float)
        self.y = np.asarray(y, float)
        self.res = sm.OLS(self.y, design_matrix(self.X)).fit()
        return self

    def predict(self, X_actual):
        return design_matrix(np.atleast_2d(X_actual)) @ self.res.params

    def coefficients(self):
        return pd.Series(self.res.params, index=["b0"] + TERMS)

    def anova(self, centre_mask):
        """Partial (type III) ANOVA in coded units with lack-of-fit test."""
        Xd = design_matrix(self.X)
        full = self.res
        rows = []
        for j, name in enumerate(TERMS, start=1):
            reduced = sm.OLS(self.y, np.delete(Xd, j, axis=1)).fit()
            ss = reduced.ssr - full.ssr
            f = ss / full.mse_resid
            rows.append([name, ss, 1, ss, f, stats.f.sf(f, 1, full.df_resid)])
        table = pd.DataFrame(rows, columns=["source", "SS", "df", "MS", "F", "p"])
        yc = self.y[centre_mask]
        ss_pe = ((yc - yc.mean()) ** 2).sum()
        df_pe = len(yc) - 1
        ss_lof = full.ssr - ss_pe
        df_lof = int(full.df_resid) - df_pe
        f_lof = (ss_lof / df_lof) / (ss_pe / df_pe)
        sst = ((self.y - self.y.mean()) ** 2).sum()
        hat = Xd @ np.linalg.pinv(Xd.T @ Xd) @ Xd.T
        press = ((full.resid / (1 - np.diag(hat))) ** 2).sum()
        n, p = Xd.shape
        summary = {
            "model_F": full.fvalue, "model_p": full.f_pvalue,
            "R2": full.rsquared, "R2_adj": full.rsquared_adj, "R2_pred": 1 - press / sst,
            "lack_of_fit_F": f_lof, "lack_of_fit_p": stats.f.sf(f_lof, df_lof, df_pe),
            "std_dev": np.sqrt(full.mse_resid), "mean": self.y.mean(),
            "adequate_precision": np.ptp(full.fittedvalues) / np.sqrt(p * full.mse_resid / n),
        }
        return table, summary

    def studentized_residuals(self):
        return self.res.get_influence().resid_studentized_internal


def box_cox_profile(X_actual, y, lambdas=np.linspace(-3, 3, 121)):
    """ln(residual SS) of the RSM refitted to the Box-Cox transformed response."""
    y = np.asarray(y, float)
    gm = np.exp(np.log(y).mean())
    Xd = design_matrix(X_actual)
    out = []
    for lam in lambdas:
        z = gm * np.log(y) if abs(lam) < 1e-9 else (y ** lam - 1) / (lam * gm ** (lam - 1))
        out.append(np.log(sm.OLS(z, Xd).fit().ssr))
    return lambdas, np.array(out)


def loocv(X_actual, y):
    X_actual, y = np.asarray(X_actual, float), np.asarray(y, float)
    pred = np.empty(len(y))
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        pred[i] = RSM().fit(X_actual[keep], y[keep]).predict(X_actual[i])[0]
    return pred
