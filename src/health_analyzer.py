from .statistics_utils import (
    descriptive_stats,
    confidence_interval,
    bootstrap,
    welch_test,
    power_analysis,
    regression_metrics
)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd 


class HealthAnalyzer:
    """
    Klass för statistisk analys av hälsodata.
    """

    def __init__(self, df):
        self.df = df

    def descriptive_stats(self, cols):
        """
        Beräknar beskrivande statistik för valda variabler.
        """
        return descriptive_stats(self.df, cols)

    def confidence_interval(self, column, confidence=0.95):
        """
        Beräknar konfidensintervall för en vald variabel.
        """
        return confidence_interval(self.df[column], confidence)

    def bootstrap(self, column, n_bootstrap=10000,
                     confidence=0.95, seed=42):
        """
        Beräknar konfidensintervall med bootstrap.
        """
        return bootstrap(
            self.df[column],
            n_bootstrap,
            confidence,
            seed
        )

    def get_group(self, group_column, group_value, target_column):
        """
        Hämtar observationer för en specifik grupp och variabel.
        """
        return self.df.loc[
            self.df[group_column] == group_value,
            target_column
        ].dropna()

    def welch_test(self, group_column, value1, value2,
                   target_column, alternative="two-sided"):
        """
        Jämför medelvärdet mellan två grupper med Welchs t-test.
        """
        group1 = self.get_group(group_column, value1, target_column)
        group2 = self.get_group(group_column, value2, target_column)

        return welch_test(group1, group2, alternative)

    def power_analysis(self, group_column, value1, value2,
                       target_column, effects, baseline,
                       alpha=0.05, n_simulations=1000, seed=42):
        """
        Uppskattar statistisk styrka för olika skillnader
        i medelvärde mellan två grupper.
        """
        group1 = self.get_group(group_column, value1, target_column)
        group2 = self.get_group(group_column, value2, target_column)

        return power_analysis(
            group1,
            group2,
            effects,
            baseline,
            alpha,
            n_simulations,
            seed
        )
    def correlation_matrix(self, cols):
        """
        Beräknar Pearsons korrelationskoefficient
        mellan valda numeriska variabler.
        """
        return self.df[cols].corr(method="pearson")

    def plot_correlation(self, cols):
        """
        Visualiserar korrelationsmatrisen som en heatmap.
        """
        corr = self.correlation_matrix(cols)

        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))

        ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_yticklabels(cols)

        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                        ha="center", va="center")

        fig.colorbar(im, ax=ax)

        ax.set_title("Korrelationsmatris")
        plt.tight_layout()
        plt.show()

    def linear_regression(self, feature, target):
        """
        Utför enkel linjär regression med minsta
        kvadratmetoden med hjälp av NumPy.
        """
        data = self.df[[feature, target]].dropna()

        x = data[feature].to_numpy()
        y = data[target].to_numpy()

        X = np.column_stack((np.ones(len(x)), x))

        beta = np.linalg.lstsq(X, y, rcond=None)[0]

        y_pred = X @ beta

        return beta, y_pred

    def plot_linear_regression(self, feature, target):
        """
        Visualiserar observerade värden tillsammans
        med den skattade regressionslinjen.
        """
        data = self.df[[feature, target]].dropna()

        x = data[feature].to_numpy()
        y = data[target].to_numpy()

        beta, y_pred = self.linear_regression(feature, target)

        order = np.argsort(x)

        plt.figure(figsize=(10, 6))

        plt.scatter(x, y, alpha=0.4, label="Observationer")

        plt.plot(
            x[order],
            y_pred[order],
            color="red",
            linewidth=2,
            label="Regressionslinje"
        )

        plt.xlabel(feature)
        plt.ylabel(target)
        plt.title(f"Linjär regression: {feature} och {target}")
        plt.legend()
        plt.grid(alpha=0.2)
        plt.show()

    def evaluate_linear_regression(self, feature, target):
        """
        Utvärderar en enkel linjär regressionsmodell
        med R², MAE och RMSE.
        """
        data = self.df[[feature, target]].dropna()

        y = data[target].to_numpy()

        beta, y_pred = self.linear_regression(feature, target)

        return regression_metrics(y, y_pred)

    def evaluate_test_data(self, feature, target,
                           test_size=0.2, seed=42):
        """
        Anpassar en enkel linjär regressionsmodell på
        träningsdata och utvärderar den på testdata.
        """
        data = self.df[[feature, target]].dropna()

        x = data[feature].to_numpy()
        y = data[target].to_numpy()

        X = np.column_stack((np.ones(len(x)), x))

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=seed
        )

        beta = np.linalg.lstsq(
            X_train, y_train, rcond=None
        )[0]

        y_pred = X_test @ beta

        return regression_metrics(y_test, y_pred)

    def multiple_regression(self, features, target):
        """
        Utför multipel linjär regression med
        minsta kvadratmetoden.
        """
        data = self.df[features + [target]].dropna()

        x = data[features].to_numpy()
        y = data[target].to_numpy()

        X = np.column_stack((np.ones(len(x)), x))

        beta = np.linalg.lstsq(X, y, rcond=None)[0]

        y_pred = X @ beta

        return beta, y_pred

    def evaluate_multiple_regression(self, features, target):
        """
        Utvärderar en multipel linjär regressionsmodell
        med R², MAE och RMSE.
        """
        data = self.df[features + [target]].dropna()

        y = data[target].to_numpy()

        beta, y_pred = self.multiple_regression(features, target)

        return regression_metrics(y, y_pred)
    
    def compare_models(self, models, target,
                       test_size=0.2, seed=42):
        """
        Jämför regressionsmodeller med olika förklarande
        variabler på samma tränings- och testdata.
        """
        all_features = list(dict.fromkeys(
            feature
            for features in models.values()
            for feature in features
        ))

        data = self.df[all_features + [target]].dropna()

        train, test = train_test_split(
            data,
            test_size=test_size,
            random_state=seed
        )

        y_train = train[target].to_numpy()
        y_test = test[target].to_numpy()

        results = []

        for name, features in models.items():

            X_train = np.column_stack((
                np.ones(len(train)),
                train[features].to_numpy()
            ))

            X_test = np.column_stack((
                np.ones(len(test)),
                test[features].to_numpy()
            ))

            beta = np.linalg.lstsq(
                X_train, y_train, rcond=None
            )[0]

            y_pred = X_test @ beta

            r2, mae, rmse = regression_metrics(
                y_test, y_pred
            )

            results.append({
                "Modell": name,
                "Antal variabler": len(features),
                "R²": r2,
                "MAE": mae,
                "RMSE": rmse
            })

        return pd.DataFrame(results)