import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from macro import HOUSE_COLORS
from DataManagement.stats import Stats
from DataManagement.normalize import Normalize


class Histogram:
    """Visualisation des notes par maison sous forme d'histogrammes."""

    HOUSE_COLUMN = "Hogwarts House"

    def __init__(self, df: pd.DataFrame, bins: int = 25):
        self.df = df
        self.bins = bins
        self._df_group = self._get_dico()

    # ==========================================================================
    #                              API PUBLIQUE
    # ==========================================================================

    def draw(self, houses: list | None = None) -> None:
        """
        Affiche un histogramme (un sous-graphe par cours) pour les maisons données.
        Si `houses` est None ou vide, toutes les maisons du dataset sont utilisées.
        """

        houses = self._resolve_houses(houses)
        courses = list(self._df_group.columns)

        fig = plt.figure(figsize=(14, 8))
        self._render_grid(fig, courses, houses, cols=4)
        plt.show()


    def draw_homogeneite(self) -> None:
        """
        Calcule l'homogénéité de chaque cours, affiche un tableau comparatif
        et le plus homogène avec un bouton pour révéler les autres.
        """

        all_std = {c: self._compute_std_from_mean(c) for c in self._df_group.columns}

        self._print_homogeneite_table(all_std)

        ranked = sorted(all_std, key=lambda k: sum(all_std[k]))
        self._create_interactive_histogram(ranked)


    # FONCTION FAITE PAR L'IA
    @staticmethod
    def _print_homogeneite_table(all_std: dict[str, list[float]]) -> None:
        """Affiche un tableau stylisé et lisible (du moins au plus homogène)."""

        RESET = "\033[0m"
        BOLD = "\033[1m"
        DIM = "\033[2m"
        UNDERLINE = "\033[4m"
        BORDER = "\033[38;2;110;118;129m"
        GOLD = "\033[38;2;255;215;0m"

        GREEN = (90, 175, 65)       # min (très homogène)
        YELLOW = (245, 195, 65)     # milieu
        RED = (235, 95, 95)         # max (très dispersé)

        def gradient(ratio: float) -> tuple[int, int, int]:
            """Dégradé fluide Vert (0.0) -> Jaune (0.5) -> Rouge (1.0)."""
            if ratio <= 0.5:
                t = ratio * 2
                c1, c2 = GREEN, YELLOW
            else:
                t = (ratio - 0.5) * 2
                c1, c2 = YELLOW, RED
            return tuple(round(a + (b - a) * t) for a, b in zip(c1, c2))

        # Tri décroissant : le plus homogène (score le plus faible) arrive en bas
        rows = sorted(
            ((course, s[0], s[1], s[0] + s[1]) for course, s in all_std.items()),
            key=lambda r: r[3],
            reverse=True,
        )
        n = len(rows)

        col_min = {i: min(r[i] for r in rows) for i in (1, 2, 3)}
        col_max = {i: max(r[i] for r in rows) for i in (1, 2, 3)}

        rank_w = max(2, len(str(n)) + 1)
        name_w = max(len("Cours"), *(len(r[0]) for r in rows))
        col_w = 10
        bar_w = 12

        def fmt_val(value: float, idx: int) -> str:
            lo, hi = col_min[idx], col_max[idx]
            ratio = 0.0 if hi == lo else (value - lo) / (hi - lo)
            r, g, b = gradient(ratio)
            style = f"{BOLD}{UNDERLINE}" if value == lo else ""
            return f"{style}\033[38;2;{r};{g};{b}m{value:>{col_w}.4f}{RESET}"

        def fmt_bar(value: float) -> str:
            lo, hi = col_min[3], col_max[3]
            ratio = 0.0 if hi == lo else (value - lo) / (hi - lo)
            homogeneity = 1.0 - ratio

            if value == lo:
                # Seul le #1 a 12/12 blocs et le vert vif éclatant
                r, g, b = (30, 255, 80)
                filled = bar_w
            else:
                r, g, b = gradient(ratio)
                # Entre 1 bloc min (Divination) et 11 blocs max (Arithmancy)
                filled = max(1, min(bar_w - 1, round(homogeneity * bar_w)))

            bar = "█" * filled + "░" * (bar_w - filled)
            return f"\033[38;2;{r};{g};{b}m{bar}{RESET}"


        # Construction des bordures
        widths = [rank_w, name_w, col_w, col_w, col_w, bar_w]
        top_border = f"{BORDER}╭" + "┬".join("─" * (w + 2) for w in widths) + f"╮{RESET}"
        mid_border = f"{BORDER}├" + "┼".join("─" * (w + 2) for w in widths) + f"┤{RESET}"
        bot_border = f"{BORDER}╰" + "┴".join("─" * (w + 2) for w in widths) + f"╯{RESET}"
        sep = f"{BORDER}│{RESET}"

        header = (
            f"{sep} {BOLD}{'#':>{rank_w}}{RESET} "
            f"{sep} {BOLD}{'Cours':<{name_w}}{RESET} "
            f"{sep} {BOLD}{'mean.std':>{col_w}}{RESET} "
            f"{sep} {BOLD}{'std.std':>{col_w}}{RESET} "
            f"{sep} {BOLD}{'Total':>{col_w}}{RESET} "
            f"{sep} {BOLD}{'Homogénéité':<{bar_w}}{RESET} {sep}"
        )

        print(f"\n{BOLD}📊 Analyse d'homogénéité des cours entre maisons{RESET}")
        print(f"{DIM}   0.0000 = parfaitement homogène · trié du moins au plus homogène{RESET}\n")
        print(top_border)
        print(header)
        print(mid_border)

        for idx, (course, m, s, t) in enumerate(rows):
            rank = n - idx
            is_winner = rank == 1

            rank_str = f"{GOLD}{BOLD}★ 1{RESET}" if is_winner else f"{DIM}{rank:>{rank_w}}{RESET}"
            # Alignement manuel pour compenser l'étoile si gagnant
            if is_winner:
                rank_cell = f"{GOLD}{BOLD}{'★ 1':>{rank_w}}{RESET}"
                course_cell = f"{GOLD}{BOLD}{course:<{name_w}}{RESET}"
            else:
                rank_cell = f"{DIM}{rank:>{rank_w}}{RESET}"
                course_cell = f"{course:<{name_w}}"

            print(
                f"{sep} {rank_cell} "
                f"{sep} {course_cell} "
                f"{sep} {fmt_val(m, 1)} "
                f"{sep} {fmt_val(s, 2)} "
                f"{sep} {fmt_val(t, 3)} "
                f"{sep} {fmt_bar(t)} {sep}"
            )

        print(bot_border)

        winner_name, _, _, winner_score = rows[-1]
        print(
            f"\n{GOLD}{BOLD}🏆 Cours le plus homogène :{RESET} {BOLD}{winner_name}{RESET} "
            f"{DIM}(score total : {winner_score:.4f}){RESET}"
        )
        print(
            f"{DIM}   Légende : {RESET}\033[38;2;0;230;110m{UNDERLINE}vert souligné{RESET}"
            f"{DIM} = min colonne · barre pleine = homogénéité maximale{RESET}\n"
        )


    # ==========================================================================
    #                           PRÉPARATION DES DONNÉES
    # ==========================================================================

    def _get_dico(self) -> pd.DataFrame:
        """Regroupe les notes numériques par maison en supprimant les NaN."""

        houses = self.df[self.HOUSE_COLUMN]
        course_df = self.df.select_dtypes(include="number")
        return course_df.groupby(houses).agg(lambda col: col.dropna().tolist())


    def _resolve_houses(self, houses: list | None) -> list:
        """Retourne les maisons demandées, ou toutes celles du dataset par défaut."""

        if not houses:
            return list(self.df[self.HOUSE_COLUMN].dropna().unique())
        return list(houses)

    # ==========================================================================
    #                            ANALYSE STATISTIQUE
    # ==========================================================================

    def _compute_std_from_mean(self, course: str) -> list[float]:
        """Écart-type des moyennes et des dispersions entre les maisons."""

        df_course = (
            self._df_group[course].explode().astype(float).reset_index(name="score")
        )

        stats_global = Stats(data=df_course)
        normalizer = Normalize(algo="standard").fit(stats_global.stack())

        house_metrics = {
            house: [s.mean(), s.std()]
            for house, scores in self._df_group[course].items()
            if (
                s := Stats(pd.DataFrame(normalizer.transform(data=scores))).stack()
            )
            is not None
        }

        values = np.array(list(house_metrics.values()))
        means_across_houses = Stats(values[:, 0]).stack()
        stds_across_houses = Stats(values[:, 1]).stack()

        return [means_across_houses.std(), stds_across_houses.std()]

    # ==========================================================================
    #                              TRACÉ MATPLOTLIB
    # ==========================================================================

    def _draw_course(
        self,
        ax,
        course: str,
        houses: list,
        title: str,
        detailed: bool,
    ) -> None:
        """Trace l'histogramme d'un cours pour les maisons données."""

        for house in houses:
            scores = self.df[self.df[self.HOUSE_COLUMN] == house][course].dropna()
            ax.hist(
                scores,
                bins=self.bins,
                alpha=0.5,
                label=house,
                color=HOUSE_COLORS.get(house),
                edgecolor="black",
                linewidth=0.5,
            )

        ax.set_title(title, fontsize=13 if detailed else 10)
        if detailed:
            ax.set_xlabel("Score")
            ax.set_ylabel("Nombre d'élèves")
            ax.legend()


    def _render_grid(self, fig, courses: list, houses: list, cols: int = 4) -> None:
        """Dispose tous les cours en grille avec une légende commune."""

        rows = math.ceil(len(courses) / cols)
        handles, labels = [], []

        for idx, course in enumerate(courses):
            ax = fig.add_subplot(rows, cols, idx + 1)
            self._draw_course(ax, course, houses, course, detailed=False)
            if idx == 0:
                handles, labels = ax.get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            frameon=True,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.99),
        )
        fig.subplots_adjust(top=0.90, bottom=0.08, hspace=0.75, wspace=0.30)


    def _create_interactive_histogram(
        self, courses: list | str, show_all: bool = False
    ) -> None:
        """Affiche le cours #1 avec un bouton pour basculer vers la grille complète."""

        if isinstance(courses, str):
            courses = [courses]

        houses = list(HOUSE_COLORS.keys())
        fig = plt.figure(figsize=(10, 6))
        state = {"expanded": show_all}

        # render
        def render() -> None:

            for ax in list(fig.axes):
                if ax is not btn_ax:
                    fig.delaxes(ax)
            fig.legends.clear()

            if not state["expanded"]:
                ax = fig.add_subplot(1, 1, 1)
                self._draw_course(ax, courses[0], houses, f"#1 - {courses[0]}", True)
                btn.label.set_text(f"Afficher les {len(courses) - 1} autres cours")
                fig.subplots_adjust(top=0.90, bottom=0.16)
            else:
                cols = 4
                rows = math.ceil(len(courses) / cols)
                handles, labels = [], []
                for idx, course in enumerate(courses):
                    ax = fig.add_subplot(rows, cols, idx + 1)
                    self._draw_course(
                        ax, course, houses, f"#{idx + 1} - {course}", False
                    )
                    if idx == 0:
                        handles, labels = ax.get_legend_handles_labels()

                fig.legend(
                    handles,
                    labels,
                    loc="upper center",
                    ncol=4,
                    frameon=True,
                    fontsize=9,
                    bbox_to_anchor=(0.5, 0.99),
                )
                btn.label.set_text("Revenir au #1 uniquement")
                fig.subplots_adjust(top=0.90, bottom=0.12, hspace=0.75, wspace=0.30)

            fig.canvas.draw_idle()

        # toggle
        def toggle(event) -> None:
            state["expanded"] = not state["expanded"]
            render()

        btn_ax = fig.add_axes([0.35, 0.02, 0.3, 0.05])
        btn = Button(btn_ax, "", color="#e0e0e0", hovercolor="#c8e6c9")
        btn.on_clicked(toggle)

        render()
        plt.show()
