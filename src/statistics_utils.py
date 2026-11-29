import numpy as np
from scipy import stats

def descriptive_stats(df,cols):
    """
    Beräknar medelvärde, median, minimum och maximum
    för valda variabler.
    """
    summary=df[cols].agg(
        ["mean", "median", "min", "max"]
    ).T

    return summary

def confidence_interval(df,confidence=0.95):
    """
    Beräknar konfidensintervall för medelvärdet
    med hjälp av normalapproximation.
    """
    mean=df.mean()
    std=df.std(ddof=1)
    n=len(df)
    se=std/np.sqrt(n)
    z=stats.norm.ppf((1+confidence)/2)

    ci_lower=mean-z*se
    ci_upper=mean+z*se

    return ci_lower, ci_upper

def bootstrap(df, n_bootstrap=10000,confidence=0.95, seed=42):
    """
    Skattar ett konfidensintervall för medelvärdet
    genom slumpmässiga återdragningar med återläggning.
    """
    rng=np.random.default_rng(seed)
    n=len(df)
    bootstrap_means=[]

    for i in range (n_bootstrap):
        sample=rng.choice(df,size=n,replace=True)
        bootstrap_means.append(sample.mean())
    
    alpha=(1-confidence) /2
    ci_boot = np.percentile(
        bootstrap_means,
        [alpha*100, (1-alpha) * 100]
    )

    return bootstrap_means, ci_boot

def welch_test(group1, group2, alternative="two-sided"):
    """
    Jämför två gruppers medelvärden utan antagande
    om lika varians.
    """
    t_stat, p_value = stats.ttest_ind(
        group1,
        group2,
        equal_var=False,
        alternative=alternative
    )

    return t_stat, p_value

def power_analysis(group1, group2, effects, baseline,
                   alpha=0.05, n_simulations=1000, seed=42):
    """
    Uppskattar statistisk styrka genom simulering
    av olika skillnader i medelvärde.
    """
    
    rng = np.random.default_rng(seed)

    n1 = len(group1)
    n2 = len(group2)

    std1 = group1.std()
    std2 = group2.std()

    power_results = []

    for effect in effects:
        significant = 0

        for _ in range(n_simulations):
            simulated_group2 = rng.normal(
                loc=baseline,
                scale=std2,
                size=n2
            )

            simulated_group1 = rng.normal(
                loc=baseline + effect,
                scale=std1,
                size=n1
            )

            t_stat, p_value = welch_test(
                simulated_group1,
                simulated_group2,
                alternative="greater"
            )

            if p_value < alpha:
                significant += 1

        power = significant / n_simulations
        power_results.append(power)

    return power_results


def regression_metrics(y, y_pred):
    """
    Beräknar R², MAE och RMSE för en regressionsmodell.
    """
    residuals = y - y_pred

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    r2 = 1 - ss_res / ss_tot
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals ** 2))

    return r2, mae, rmse