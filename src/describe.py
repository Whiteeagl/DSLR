from dataclasses import dataclass, field
from sys import argv
from pandas import read_csv, errors, DataFrame
from DataManagement.stats import Stats, ALL_COLUMNS


@dataclass(kw_only=True)
class Describe:
    csv_file: str
    df_original: DataFrame = field(init=False, repr=False, compare=False)
    clean_data: dict[str, list[float]] = field(init=False)

    def __post_init__(self):
        """
        Initialise ce qui n'est pas défini dans le constructeur.
        Ici, tous les éléments déclarés avec field(init=False, ...)
        """

        try:
            # On extrait les données du CSV et on écarte la première colonne (index)
            self.df_original = read_csv(self.csv_file, index_col=0)

        except (FileNotFoundError, errors.EmptyDataError) as e:  # en cas d'erreur...
            raise ValueError(f"{self.csv_file} : {e}") from e

        self.clean_data = Stats(self.df_original)


    def to_dataframe(self) -> DataFrame:
        """Crée et renvoie un nouveau DataFrame pandas à partir des métriques calculées"""

        _stats = {
            "Count": self.clean_data.count(column=ALL_COLUMNS),
            "Mean": self.clean_data.mean(column=ALL_COLUMNS),
            "Std": self.clean_data.std(column=ALL_COLUMNS),
            "Min": self.clean_data.min(column=ALL_COLUMNS),
            "25%": self.clean_data.quantile(q=0.25, column=ALL_COLUMNS),
            "50%": self.clean_data.quantile(q=0.50, column=ALL_COLUMNS),
            "75%": self.clean_data.quantile(q=0.75, column=ALL_COLUMNS),
            "Max": self.clean_data.max(column=ALL_COLUMNS)
        }

        _bonus_stats = {
            "NaN_count": self.clean_data.missing(),
            "Low_bound": self.clean_data.lower_bound(column=ALL_COLUMNS),
            "Upp_bound": self.clean_data.upper_bound(column=ALL_COLUMNS),
            "Outliers_count": self.clean_data.outliers_count(columns=ALL_COLUMNS)
        }

        stats = DataFrame(_stats, index=self.clean_data.keys()).T
        bonus_stats = DataFrame(_bonus_stats, index=self.clean_data.keys()).T

        return {"Stn" : stats, "Stb" : bonus_stats}


if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table
    from rich import box

    if len(argv) != 2:
        raise ValueError(f"Usage: python {argv[0]} <dataset.csv>")

    d = Describe(csv_file=argv[1])
    res = d.to_dataframe()
    console = Console()

    def print_styled_table(df, title: str, accent_color: str):
        # On transpose (.T) pour que les matières soient en lignes : ça tient sur n'importe quel écran !
        df_t = df.T
        table = Table(
            title=title,
            box=box.ROUNDED,
            header_style=f"bold {accent_color}",
            border_style="bright_black",
            row_styles=["none", "dim"],  # Alterne légèrement la luminosité des lignes
        )

        table.add_column("📚 Feature", style="bold white", no_wrap=True)
        for col in df_t.columns:
            table.add_column(str(col), justify="right", style=accent_color)

        for idx, row in df_t.iterrows():
            formatted_vals = [
                f"{val:.0f}" if col in ("Count", "NaN_count", "Outliers_count") else f"{val:.2f}"
                for col, val in row.items()
            ]
            table.add_row(str(idx), *formatted_vals)

        console.print()
        console.print(table)

    print_styled_table(res["Stn"], "📊 Describe — Statistiques Principales", "cyan")
    print_styled_table(res["Stb"], "✨ Bonus — Valeurs Manquantes & Outliers", "magenta")
    console.print()
