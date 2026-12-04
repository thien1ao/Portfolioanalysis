from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PLOTS_DIR = ROOT / "plots"
TABLES_DIR = ROOT / "tables"

for dir in [DATA_DIR, PLOTS_DIR, TABLES_DIR]:
    dir.mkdir(exist_ok=True)

START_DATE = "2021-01-01"
END_DATE = "2026-01-01" 
TRADING_DAYS = 252 
REBALANCING = "M"
ROLLING_WINDOW = 126

TICKERS = {
    "SIE.DE":  ("Siemens",        "Aktien"),
    "CON.DE":  ("Continental",    "Aktien"),
    "SAP.DE":  ("SAP",            "Aktien"),
    "EXHA.DE": ("Bundesanleihen", "Anleihen"),
    "4GLD.DE": ("Gold",           "Rohstoffe"),
    "EXXY.DE": ("Rohstoff-Index", "Rohstoffe"),
}

NAME_TO_TICKER = {info[0]: ticker for ticker, info in TICKERS.items()}

PORTFOLIOS = {
    "A": {"name": "Aktienportfolio",
          "weights": {"SIE.DE": 1/3, "CON.DE": 1/3, "SAP.DE": 1/3}},
    "B": {"name": "Aktien-Anleihen-Portfolio",
          "weights": {"SIE.DE": 0.20, "CON.DE": 0.20, "SAP.DE": 0.20, "EXHA.DE": 0.40}},
    "C": {"name": "Diversifiziertes Portfolio",
          "weights": {"SIE.DE": 0.20, "CON.DE": 0.20, "SAP.DE": 0.20,
                      "EXHA.DE": 0.20, "4GLD.DE": 0.10, "EXXY.DE": 0.10}},
}

PERIODS = {
    "2021":      ("2021-01-01", "2021-12-31"),
    "2022":      ("2022-01-01", "2022-12-31"),
    "2023–2025": ("2023-01-01", "2025-12-31"),
}

TRAIN_PERIOD = ("2021-01-01", "2022-12-31")
TEST_PERIOD  = ("2023-01-01", "2025-12-31")

BENCHMARK = "^GDAXI"
BENCHMARK_NAME = "DAX"

ESTR = pd.read_csv(DATA_DIR / "estr.csv", usecols=["TIME_PERIOD", "OBS_VALUE"], index_col="TIME_PERIOD", parse_dates=True)["OBS_VALUE"] / 100

def get_risk_free_rate(index):
    return ESTR.reindex(ESTR.index.union(index)).ffill().bfill().reindex(index)


class DataLoader:
    def __init__(self, tickers=TICKERS, start=START_DATE, end=END_DATE, cache_name="prices.csv"):
        self.tickers = list(tickers)
        self.names = {ticker: info[0] for ticker, info in tickers.items()}
        self.start = start
        self.end = end
        self.cache = DATA_DIR / cache_name

    def load_prices(self):
        if self.cache.exists():
            return pd.read_csv(self.cache, index_col=0, parse_dates=True)

        data = yf.download(self.tickers, start=self.start, end=self.end, auto_adjust=True, progress=False)
        prices = data["Close"][self.tickers]
        prices = prices.rename(columns=self.names)
        prices.columns.name = None
        prices = prices.ffill().dropna()

        prices.to_csv(self.cache)
        return prices

    @staticmethod
    def calculate_returns(prices):
        return prices.pct_change().dropna()


class Metrics:
    def __init__(self, returns):
        self.returns = returns.dropna()
        self.rf_daily = get_risk_free_rate(self.returns.index) / TRADING_DAYS

    def calculate_number_of_years(self):
        return len(self.returns) / TRADING_DAYS

    def calculate_wealth_index(self):
        return (1 + self.returns).cumprod()

    def calculate_total_return(self):
        return self.calculate_wealth_index().iloc[-1] - 1

    def calculate_annual_return(self):
        end_value = self.calculate_wealth_index().iloc[-1]
        return end_value ** (1 / self.calculate_number_of_years()) - 1

    def calculate_annual_volatility(self):
        return self.returns.std() * np.sqrt(TRADING_DAYS)

    def calculate_drawdown(self):
        wealth = self.calculate_wealth_index()
        return wealth / wealth.cummax() - 1

    def calculate_max_drawdown(self):
        return self.calculate_drawdown().min()

    def calculate_value_at_risk(self, level=0.95):
        return -np.percentile(self.returns, (1 - level) * 100)

    def calculate_cvar(self, level=0.95):
        threshold = np.percentile(self.returns, (1 - level) * 100)
        return -self.returns[self.returns <= threshold].mean()

    def calculate_sharpe(self):
        diff = self.returns -self.rf_daily
        return diff.mean() / self.returns.std() * np.sqrt(TRADING_DAYS)

    def get_summary(self):
        return pd.Series({
            "Gesamtrendite":            self.calculate_total_return(),
            "Rendite p.a.":             self.calculate_annual_return(),
            "Volatilität p.a.":         self.calculate_annual_volatility(),
            "Max. Drawdown":            self.calculate_max_drawdown(),
            "Sharpe":                   self.calculate_sharpe(),
            "VaR 95%":                  self.calculate_value_at_risk(),
            "CVaR 95%":                 self.calculate_cvar(),
        })


class PortfolioBuilder:
    def __init__(self, portfolio_id, name, weights, returns, rebalancing=REBALANCING):
        self.portfolio_id= portfolio_id
        self.name = name
        self.label = f"{portfolio_id}: {name}"
        self.rebalancing = rebalancing

        self.tickers_names = { ticker: TICKERS[ticker][0] for ticker in weights }
        self.tickers_classes = { self.tickers_names[ticker]: TICKERS[ticker][1] for ticker in weights }
        self.weights = pd.Series({ self.tickers_names[ticker]: weight for ticker, weight in weights.items() })
        self.tickers_returns = returns[self.weights.index]

        self.returns, self.weight_history = self.calculate_portfolio_returns()

    @classmethod
    def from_config(cls, portfolio_id, returns, rebalancing=REBALANCING):
        config = PORTFOLIOS[portfolio_id]
        return cls(portfolio_id=portfolio_id, name=config["name"], weights=config["weights"], returns=returns, rebalancing=rebalancing)

    def __repr__(self):
        weights = ", ".join(f"{name} {w:.0%}" for name, w in self.weights.items()) 
        return f"{self.label:32s} [{weights}]"

    def find_rebalancing(self):
        dates = self.tickers_returns.index
        if self.rebalancing is None:
            return np.zeros(len(dates), dtype=bool)
        if self.rebalancing == "D":
            return np.ones(len(dates), dtype=bool)

        periods = dates.to_period(self.rebalancing)

        return np.append(periods[1:] != periods[:-1], False)

    def calculate_portfolio_returns(self):
        target_weights = self.weights.to_numpy()
        daily_returns = self.tickers_returns.to_numpy()

        rebalancing_days = self.find_rebalancing()
        curr = target_weights.copy()
        portfolio_returns, weight_history = [], []

        for day in range(len(daily_returns)):
            weight_history.append(curr)
            r = curr @ daily_returns[day]
            portfolio_returns.append(r)
            curr = curr * (1 + daily_returns[day]) / (1 + r)

            if rebalancing_days[day]:
                curr = target_weights.copy()

        dates = self.tickers_returns.index
        return (pd.Series(portfolio_returns, index=dates, name=self.label), pd.DataFrame(weight_history, index=dates, columns=self.weights.index))

    def get_metrics(self,start=None, end=None):
        return Metrics(self.returns.loc[start:end])

    def calculate_covariance_matrix(self):
        return self.tickers_returns.cov() * TRADING_DAYS

    def calculate_risk_contribution(self):
        w = self.weights.values
        cov = self.calculate_covariance_matrix().values
        portfolio_variance = w @ cov @ w
        return pd.Series(w * (cov @ w) / portfolio_variance, index=self.weights.index)

    def calculate_diversification_ratio(self):
        w = self.weights.values
        cov = self.calculate_covariance_matrix().values
        volatilities = np.sqrt(np.diag(cov))
        return (w @ volatilities) / np.sqrt(w @ cov @ w)


class PlotMaster:
    def __init__(self, portfolios, plots_dir=PLOTS_DIR, show=False):
        self.portfolios = portfolios
        self.plots_dir = plots_dir
        self.show = show

    def save(self, fig, filename):
        fig.tight_layout()
        fig.savefig(self.plots_dir / filename, dpi=150)
        if self.show:
            plt.show()
        plt.close(fig)

    def plot_prices(self, prices, normalize=True, benchmark_prices=None):
        fig, ax = plt.subplots(figsize=(10, 5))

        data = prices.copy()
        if benchmark_prices is not None:
            data[BENCHMARK_NAME] = benchmark_prices
        data = data.dropna()

        if normalize:
            data = data / data.iloc[0] * 100

        for name in data.columns:
            if name == BENCHMARK_NAME:
                ax.plot(data[name], color="black", ls="--", lw=1.5, label=name)
            else:
                ax.plot(data[name], label=name, lw=1.2)

        if normalize:
            ax.axhline(100, color="grey", linewidth=0.8, linestyle="--")

        ax.legend(ncol=2, fontsize=8)
        ax.grid(alpha=0.3)
        self.save(fig, "kursverlauf.png" if normalize else "kursverlauf_absolut.png") 

    def plot_wealth_index(self, start=None, end=None, benchmark_returns=None):
        fig, ax = plt.subplots(figsize=(10, 5))
        for p in self.portfolios.values():
            ax.plot(p.get_metrics(start, end).calculate_wealth_index(), label=p.label)
        if benchmark_returns is not None:
            wealth = Metrics(benchmark_returns.loc[start:end]).calculate_wealth_index()
            ax.plot(wealth, color="black", ls="--", label=BENCHMARK_NAME)

        ax.axhline(1, color="grey", linewidth=0.8, linestyle="--")
        ax.set_ylabel("Vermögen in €")
        ax.legend()
        ax.grid(alpha=0.3)
        self.save(fig, "wertentwicklung.png")

    def plot_period_performance(self, period="2022", benchmark_returns=None):
        start, end = PERIODS[period]
        fig, ax = plt.subplots(figsize=(10, 5))
        for p in self.portfolios.values():
            ax.plot(p.get_metrics(start, end).calculate_wealth_index() * 100, label=p.label)
        if benchmark_returns is not None:
            wealth = Metrics(benchmark_returns.loc[start:end]).calculate_wealth_index() * 100
            ax.plot(wealth, color="black", ls="--", label=BENCHMARK_NAME)

        ax.axhline(100, color="grey", linewidth=0.8, linestyle="--")
        ax.legend()
        ax.grid(alpha=0.3)
        self.save(fig, f"kursentwicklung_{period.replace('–', '-')}.png")

    def plot_drawdown(self, start=None, end=None, benchmark_returns=None):
        fig, ax = plt.subplots(figsize=(10, 5))
        for p in self.portfolios.values():
            drawdown = p.get_metrics(start, end).calculate_drawdown()
            ax.plot(drawdown, label=p.label)
        if benchmark_returns is not None:
            drawdown = Metrics(benchmark_returns.loc[start:end]).calculate_drawdown()
            ax.plot(drawdown, color="black", ls="--", label=BENCHMARK_NAME)

        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.legend()
        ax.grid(alpha=0.3)
        self.save(fig, "drawdown.png")

    def plot_risk_contribution(self):
        fig, axes = plt.subplots(1, len(self.portfolios), figsize=(14, 4), sharey=True)
        for ax, p in zip(axes, self.portfolios.values()):
            data = pd.DataFrame({
                "Gewicht": p.weights,
                "Risikobeitrag": p.calculate_risk_contribution(),
            })
            data.plot.bar(ax=ax, rot=45)
            ax.set_title(p.label)
            ax.set_ylim(top=0.55)
            ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
            ax.grid(alpha=0.3, axis="y")
        self.save(fig, "risikobeitrag.png")

    def plot_correlation_matrix(self, C, title="Korrelationsmatrix"):
        fig, ax = plt.subplots(figsize=(7, 6))
        img = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(C.columns)), C.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(C.index)), C.index)
        for i in range(len(C.index)):
            for j in range(len(C.columns)):
                v = C.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(img, ax=ax)
        ax.set_title(title)
        self.save(fig, title.replace(" ", "_").replace("–", "-") + ".png")

    def plot_rolling_correlation(self, returns, tickers, window=ROLLING_WINDOW):
        stocks = self.portfolios["A"].returns
        fig, ax = plt.subplots(figsize=(11, 5))
        for ticker in tickers:
            rolling_corr = stocks.rolling(window).corr(returns[ticker])
            ax.plot(rolling_corr, label=f"Aktien / {ticker}")
        ax.axhline(0, color="black", lw=0.8)
        ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"), color="grey", alpha=0.15, label="2022")
        ax.set_ylim(-1, 1)
        ax.set_title(f"Rollierende Korrelation mit dem Aktienportfolio ({window} Handelstage)")
        ax.set_ylabel("Korrelation")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        self.save(fig, "rollierende_korrelation.png")

    def plot_efficient_frontier(self, opt,  benchmark_returns=None, n_points=50):
        ef_vols, ef_rets = opt.efficient_frontier(n_points)
        mvp_ret, mvp_vol = opt.portfolio_performance(opt.optimize_for_min_volatility())
        msr_ret, msr_vol = opt.portfolio_performance(opt.optimize_for_max_sharpe_ratio())

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(ef_vols, ef_rets, "r--", lw=3, label="Effizienzlinie")
        ax.scatter(msr_vol, msr_ret, c="lime", s=200, marker="*", zorder=3, label="Max. Sharpe")
        ax.scatter(mvp_vol, mvp_ret, c="blue", s=200, marker="*", zorder=3, label="Min. Varianz")

        for p, color in zip(self.portfolios.values(), plt.cm.tab10.colors[2:]):
            w = p.weights.reindex(opt.tickers).fillna(0).values
            r, v = opt.portfolio_performance(w)
            ax.scatter(v, r, color=color, s=90, edgecolor="black", zorder=3, label=p.label)

        if  benchmark_returns is not None:
            b_ret =  benchmark_returns.mean() * TRADING_DAYS
            b_vol =  benchmark_returns.std() * np.sqrt(TRADING_DAYS)
            ax.scatter(b_vol, b_ret, color="black", marker="D", s=90, zorder=3, label=BENCHMARK_NAME)
            ax.axvline(b_vol, color="black", lw=0.8, ls=":")

        fmt = plt.matplotlib.ticker.PercentFormatter(1.0)
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Volatilität p.a.")
        ax.set_ylabel("Rendite p.a.")
        ax.set_title(f"Effizienzlinie vs. {BENCHMARK_NAME}")
        ax.legend(ncol=2, loc="lower right", fontsize=8, )
        ax.grid(alpha=0.3)
        self.save(fig, "effizienzlinie.png")

    def plot_out_of_sample(self, oos_portfolios, benchmark_returns=None, title="Out-of-Sample-Test"):
        fig, ax = plt.subplots(figsize=(10, 5))
        for p in oos_portfolios.values():
            ax.plot(p.get_metrics().calculate_wealth_index(), label=p.label)
        if benchmark_returns is not None:
            ax.plot(Metrics(benchmark_returns).calculate_wealth_index(),
                    color="black", ls="--", label=BENCHMARK_NAME)
        ax.axhline(1, color="grey", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_ylabel("Vermögen in €")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.save(fig, "out_of_sample.png")

    def plot_weight_drift(self, returns, portfolio_id="C", frequencies=(None, REBALANCING)):
        titles = {None: "ohne Rebalancing", "D": "täglich", "M": "monatlich",
                  "Q": "quartalsweise", "Y": "jährlich"}
        fig, axes = plt.subplots(1, len(frequencies), figsize=(14, 4.5), sharey=True)
        for ax, freq in zip(axes, frequencies):
            p = PortfolioBuilder.from_config(portfolio_id, returns, rebalancing=freq)
            w = p.weight_history
            ax.stackplot(w.index, w.T.values, labels=w.columns, alpha=0.85)
            ax.set_title(f"{p.label}: {titles[freq]}")
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
        self.save(fig, f"gewichtsdrift_{portfolio_id}.png")
        
                
class PeriodAnalyser:
    def __init__(self, portfolios, returns, periods=PERIODS, benchmark_returns=None):
        self.portfolios = portfolios
        self.returns = returns
        self.periods = periods
        self.benchmark_returns = benchmark_returns

    def build_periods_df(self):
        rows = {}
        for period, (start, end) in self.periods.items():
            for p in self.portfolios.values():
                rows[(period, p.portfolio_id)] = p.get_metrics(start, end).get_summary()
            if self.benchmark_returns is not None:
                rows[(period, BENCHMARK_NAME)] = Metrics(self.benchmark_returns.loc[start:end]).get_summary()
        periods_df = pd.DataFrame(rows).T
        periods_df.index.names = ["Periode", "Portfolio"]
        return periods_df 

    def calculate_correlation_matrices(self):
        return { period: self.returns.loc[start:end].corr() for period, (start, end) in self.periods.items()}

class RebalancingAnalyser:
    def __init__(self, returns, frequencies=(None, "Y", "Q", "M")):
        self.returns = returns
        self.frequencies = frequencies

    def build_rebalancing_df(self):
        rows = {}
        for pid in PORTFOLIOS:
            for freq in self.frequencies:
                p = PortfolioBuilder.from_config(pid, self.returns, rebalancing=freq)
                rows[(pid, freq or "keine")] = p.get_metrics().get_summary()
        df = pd.DataFrame(rows).T
        df.index.names = ["Portfolio", "Rebalancing"]
        return df

class MarkowitzOptimizer:
    def __init__(self, returns, risk_free_rate=None):
        self.tickers = returns.columns
        self.mean_returns = returns.mean() * TRADING_DAYS
        self.cov_matrix = returns.cov() * TRADING_DAYS
        if risk_free_rate is None:
            risk_free_rate = get_risk_free_rate(returns.index).mean()
        self.risk_free_rate = risk_free_rate

    def portfolio_performance(self, weights):
        p_return =  np.dot(weights, self.mean_returns)
        p_volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        return p_return, p_volatility

    def neg_sharpe_ratio(self, weights):
        p_ret, p_vol = self.portfolio_performance(weights)
        return -(p_ret - self.risk_free_rate) / p_vol

    def volatility(self, weights):
        return self.portfolio_performance(weights)[1]

    def optimize(self, objective, extra_constraints=()):
        n = len(self.tickers)
        initial_weights = np.full(n, 1.0 / n)
        bounds = tuple((0,1) for _ in range(n))
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra_constraints]

        res = minimize(objective, initial_weights, method="SLSQP", bounds=bounds, constraints=constraints)
        if not res.success:
            raise RuntimeError
        return res.x

    def optimize_for_target_return(self, target):
        cons = [{"type": "eq", "fun": lambda w: self.portfolio_performance(w)[0] - target}]
        return self.optimize(self.volatility, cons)

    def efficient_frontier(self, n_points=50):
        mvp_return, _ = self.portfolio_performance(self.optimize_for_min_volatility())
        vols, rets = [], []
        for target in np.linspace(mvp_return, self.mean_returns.max(), n_points):
            try:
                w = self.optimize_for_target_return(target)
            except RuntimeError:
                continue
            r, v = self.portfolio_performance(w)
            vols.append(v)
            rets.append(r)
        return np.array(vols), np.array(rets) 

    def optimize_for_min_volatility(self):
        return self.optimize(self.volatility)
        
    def optimize_for_max_sharpe_ratio(self):
        return self.optimize(self.neg_sharpe_ratio)


class OutOfSampleTest:
    def __init__(self, returns, train_period=TRAIN_PERIOD, test_period=TEST_PERIOD, benchmark_returns=None, min_weight=1e-4):
        self.returns = returns
        self.train_period = train_period
        self.test_period = test_period
        self.benchmark_returns = benchmark_returns
        self.min_weight = min_weight
        self.opt = MarkowitzOptimizer(returns.loc[train_period[0]:train_period[1]])

    def calculate_optimized_weights(self):
        n = len(self.opt.tickers)
        weights = pd.DataFrame({
            "MSR": self.opt.optimize_for_max_sharpe_ratio(),
            "MVP": self.opt.optimize_for_min_volatility(),
            "1/N": np.full(n, 1 / n),
        }, index=self.opt.tickers)

        weights = weights.where(weights > self.min_weight, 0)
        return weights / weights.sum()

    def build_portfolios(self, start, end):
        period_returns = self.returns.loc[start:end]
        names = {"MSR": "Max. Sharpe (optimiert)",
                 "MVP": "Min. Varianz (optimiert)",
                 "1/N": "Gleichgewichtet"}
        portfolios = {}

        for pid, w in self.calculate_optimized_weights().items():
            w = w[w > 0]
            weights = {NAME_TO_TICKER[name]: x for name, x in w.items()}
            portfolios[pid] = PortfolioBuilder(pid, names[pid], weights, period_returns)
        for pid in PORTFOLIOS:
            portfolios[pid] = PortfolioBuilder.from_config(pid, period_returns)
        return portfolios

    def run(self):
        results = {}
        for phase, (start, end) in {"Training": self.train_period, "Test": self.test_period}.items():
            portfolios = self.build_portfolios(start, end)
            table = pd.DataFrame({pid: p.get_metrics().get_summary() for pid, p in portfolios.items()})
            if self.benchmark_returns is not None:
                table[BENCHMARK_NAME] = Metrics(self.benchmark_returns.loc[start:end]).get_summary()
            results[phase] = table.T
        return pd.concat(results, names=["Phase", "Portfolio"])

        
if __name__ == "__main__":
    # ========== Data ========== 
    loader = DataLoader()
    prices = loader.load_prices()
    returns = loader.calculate_returns(prices)

    benchmark = DataLoader(tickers={BENCHMARK: (BENCHMARK_NAME, "Benchmark")}, cache_name="benchmark_prices.csv")
    benchmark_prices = benchmark.load_prices()[BENCHMARK_NAME]
    benchmark_returns = benchmark.calculate_returns(benchmark.load_prices()[BENCHMARK_NAME])
    benchmark_returns = benchmark_returns.reindex(returns.index).dropna()

    # ========== Portfolio ========== 
    portfolios = {portfolio_id: PortfolioBuilder.from_config(portfolio_id, returns) for portfolio_id in PORTFOLIOS}
    for p in portfolios.values():
        print(p) 

    # ========== Tables ========== 
    summary = pd.DataFrame({name: Metrics(returns[name]).get_summary() for name in returns.columns})
    summary.to_csv(TABLES_DIR / "summary.csv")

    comparison = pd.DataFrame({ p.label: p.get_metrics().get_summary() for p in portfolios.values() })
    comparison.loc["Diversifikationsquote"] = [p.calculate_diversification_ratio() for p in portfolios.values()]
    comparison[BENCHMARK_NAME] = Metrics(benchmark_returns).get_summary()
    comparison.to_csv(TABLES_DIR / "comparison.csv")

    periods_analyser = PeriodAnalyser(portfolios, returns, benchmark_returns=benchmark_returns)
    periods_df = periods_analyser.build_periods_df()
    periods_df.to_csv(TABLES_DIR / "periods.csv")

    rabalancing_df = RebalancingAnalyser(returns).build_rebalancing_df()
    rabalancing_df.to_csv(TABLES_DIR / "rebalancing.csv")

    # ========== plots ========== 
    plotter = PlotMaster(portfolios, show=False)

    plotter.plot_prices(prices, normalize=True, benchmark_prices=benchmark_prices)
    plotter.plot_wealth_index(benchmark_returns=benchmark_returns)
    plotter.plot_drawdown(benchmark_returns=benchmark_returns)
    plotter.plot_period_performance("2022", benchmark_returns=benchmark_returns)
    plotter.plot_risk_contribution()

    plotter.plot_correlation_matrix(returns.corr())
    for period, matrix in periods_analyser.calculate_correlation_matrices().items():
        plotter.plot_correlation_matrix(matrix, title=f"Korrelationsmatrix {period}")

    plotter.plot_rolling_correlation(returns, ["Bundesanleihen", "Gold", "Rohstoff-Index"])

    opt = MarkowitzOptimizer(returns)
    plotter.plot_efficient_frontier(opt, benchmark_returns)

    plotter.plot_weight_drift(returns, "B")

    # ========== OOS ========== 
    oos = OutOfSampleTest(returns, benchmark_returns=benchmark_returns)
    oos.calculate_optimized_weights().to_csv(TABLES_DIR / "oos_gewichte.csv")
    oos_results = oos.run()
    oos_results.to_csv(TABLES_DIR / "out_of_sample.csv")

    start, end = oos.test_period
    plotter.plot_out_of_sample(oos.build_portfolios(start, end), benchmark_returns.loc[start:end], title="Out-of-Sample 2023–2025 (Gewichte aus 2021–2022)")