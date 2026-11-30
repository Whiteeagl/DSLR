import sys
import pandas as pd
import numpy as np

from DataManagement.data_preprocessor import DataPreprocessor
from DataManagement.stats import Stats


def _print_banner(title: str, subtitle: str = "") -> None:
    RESET, BOLD, DIM, CYAN = "\033[0m", "\033[1m", "\033[2m", "\033[96m"
    print(f"\n{BOLD}{CYAN}▶ {title}{RESET} {DIM}{subtitle}{RESET}\n")


def _print_card(title: str, color: str, df_slice: pd.DataFrame, meta: str, precision: int = 2) -> None:
    RESET, BOLD, DIM, YELLOW = "\033[0m", "\033[1m", "\033[2m", "\033[93m"

    formatted = df_slice.copy()
    for col in formatted.columns:
        formatted[col] = formatted[col].apply(
            lambda x: f"{x:.{precision}f}" if isinstance(x, (int, float, np.number)) and pd.notna(x)
            else ("NaN" if pd.isna(x) else str(x))
        )

    col_widths = {
        col: max(len(str(col)), formatted[col].str.len().max(), 6)
        for col in formatted.columns
    }
    total_width = sum(col_widths.values()) + 3 * len(col_widths) - 1
    total_width = max(total_width, len(title) + 4, len(meta) + 4)

    top_border    = f"{DIM}┌{'─' * total_width}┐{RESET}"
    mid_border    = f"{DIM}├{'─' * total_width}┤{RESET}"
    bottom_border = f"{DIM}└{'─' * total_width}┘{RESET}"

    print(top_border)
    print(f"{DIM}│{RESET} {color}{BOLD}{title:<{total_width - 2}}{RESET} {DIM}│{RESET}")
    print(f"{DIM}│{RESET} {DIM}{meta:<{total_width - 2}}{RESET} {DIM}│{RESET}")
    print(mid_border)

    headers = " │ ".join(f"{BOLD}{str(c):>{col_widths[c]}}{RESET}" for c in formatted.columns)
    print(f"{DIM}│{RESET} {headers:<{total_width - 2 + 8 * len(formatted.columns)}} {DIM}│{RESET}")
    print(mid_border)

    for _, row in formatted.iterrows():
        cells = []
        for c in formatted.columns:
            val = row[c]
            if val == "NaN":
                cells.append(f"{YELLOW}{val:>{col_widths[c]}}{RESET}")
            else:
                cells.append(f"{val:>{col_widths[c]}}")
        row_str = f" {DIM}│{RESET} ".join(cells)
        invisible_chars = (
            sum(len(YELLOW) + len(RESET) for c in formatted.columns if row[c] == "NaN")
            + (len(formatted.columns) - 1) * (len(DIM) + len(RESET))
        )
        print(f"{DIM}│{RESET} {row_str:<{total_width - 2 + invisible_chars}} {DIM}│{RESET}")

    print(bottom_border + "\n")


def _print_missing_summary(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    RESET, BOLD, DIM, YELLOW, GREEN, RED = "\033[0m", "\033[1m", "\033[2m", "\033[93m", "\033[92m", "\033[91m"

    missing_before = df_before.isnull().sum()
    missing_after = df_after.isnull().sum()
    cols_with_na = missing_before[missing_before > 0].index.tolist()

    if not cols_with_na:
        print(f"{GREEN}✔ Aucune valeur manquante détectée dans le dataset initial.{RESET}\n")
        return

    summary_df = pd.DataFrame({
        "Colonne": cols_with_na,
        "NaN Avant": [int(missing_before[c]) for c in cols_with_na],
        "NaN Après": [int(missing_after[c]) if c in missing_after else 0 for c in cols_with_na],
    })

    col_w = max(summary_df["Colonne"].str.len().max(), 10)
    width = col_w + 24

    print(f"{DIM}┌{'─' * width}┐{RESET}")
    print(f"{DIM}│{RESET} {BOLD}{'BILAN DES VALEURS MANQUANTES':<{width - 2}}{RESET} {DIM}│{RESET}")
    print(f"{DIM}├{'─' * width}┤{RESET}")
    print(
        f"{DIM}│{RESET} {BOLD}{'Colonne':<{col_w}}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Avant':>8}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Après':>8}{RESET} {DIM}│{RESET}"
    )
    print(f"{DIM}├{'─' * width}┤{RESET}")

    for _, r in summary_df.iterrows():
        after_color = GREEN if r["NaN Après"] == 0 else RED
        print(
            f"{DIM}│{RESET} {r['Colonne']:<{col_w}} {DIM}│{RESET} "
            f"{YELLOW}{r['NaN Avant']:>8}{RESET} {DIM}│{RESET} "
            f"{after_color}{r['NaN Après']:>8}{RESET} {DIM}│{RESET}"
        )

    print(f"{DIM}└{'─' * width}┘{RESET}\n")


def _print_outliers_summary(df_before: pd.DataFrame, cleaner) -> None:
    RESET, BOLD, DIM, MAGENTA, GREEN, YELLOW = "\033[0m", "\033[1m", "\033[2m", "\033[95m", "\033[92m", "\033[93m"

    rows = []
    total_outliers = 0

    for col in cleaner.columns:
        b1, b2 = cleaner.bounds[col]
        fill_val = cleaner.fill_values[col]
        # Valeurs non-NaN qui tombent hors de [b1, b2]
        series = df_before[col].dropna()
        n_out = int((~series.between(b1, b2)).sum())
        total_outliers += n_out
        rows.append({
            "Colonne": col,
            "Outliers": n_out,
            "Borne Inf": f"{b1:.2f}",
            "Borne Sup": f"{b2:.2f}",
            "Médiane": f"{fill_val:.2f}",
        })

    col_w = max(max(len(r["Colonne"]) for r in rows), 10)
    # Largeur : 1 + col_w + 3 + 8 + 3 + 10 + 3 + 10 + 3 + 9 + 1 = col_w + 51
    width = col_w + 51

    print(f"{DIM}┌{'─' * width}┐{RESET}")
    print(f"{DIM}│{RESET} {MAGENTA}{BOLD}{'BILAN DES OUTLIERS DÉGAGÉS (Méthode IQR)':<{width - 2}}{RESET} {DIM}│{RESET}")
    print(f"{DIM}│{RESET} {DIM}{f'Total outliers remplacés par la médiane : {total_outliers}':<{width - 2}}{RESET} {DIM}│{RESET}")
    print(f"{DIM}├{'─' * width}┤{RESET}")
    print(
        f"{DIM}│{RESET} {BOLD}{'Colonne':<{col_w}}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Outliers':>8}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Borne Inf':>10}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Borne Sup':>10}{RESET} {DIM}│{RESET} "
        f"{BOLD}{'Médiane':>9}{RESET} {DIM}│{RESET}"
    )
    print(f"{DIM}├{'─' * width}┤{RESET}")

    for r in rows:
        out_color = YELLOW if r["Outliers"] > 0 else GREEN
        print(
            f"{DIM}│{RESET} {r['Colonne']:<{col_w}} {DIM}│{RESET} "
            f"{out_color}{r['Outliers']:>8}{RESET} {DIM}│{RESET} "
            f"{r['Borne Inf']:>10} {DIM}│{RESET} "
            f"{r['Borne Sup']:>10} {DIM}│{RESET} "
            f"{r['Médiane']:>9} {DIM}│{RESET}"
        )

    print(f"{DIM}└{'─' * width}┘{RESET}\n")


def test_preprocessor_pipeline(csv_file: str = "datasets/dataset_train.csv", n_rows: int = 5, max_cols: int = 6) -> None:
    RESET, BOLD, GREEN = "\033[0m", "\033[1m", "\033[92m"
    CYAN, YELLOW = "\033[96m", "\033[93m"

    _print_banner("TEST PIPELINE : DataPreprocessor", f"({csv_file})")

    # 1. Chargement
    data_load = pd.read_csv(csv_file, index_col=0)
    all_num_cols = data_load.select_dtypes(include=[np.number]).columns
    num_cols = all_num_cols[:max_cols]

    meta_raw = (
        f"Shape: {data_load.shape}  •  "
        f"Colonnes: {len(data_load.columns)} ({len(all_num_cols)} num.)  •  "
        f"NaN totaux: {int(data_load.isnull().sum().sum())}"
    )
    _print_card("1. DONNÉES ORIGINALES (Aperçu)", YELLOW, data_load[num_cols].head(n_rows), meta_raw, precision=2)

    # 2. Fit & Transform en une seule passe
    preprocessor = DataPreprocessor()
    train_transform = preprocessor.fit_transform(Stats(data_load))["features"]

    if isinstance(train_transform, np.ndarray):
        df_clean_view = pd.DataFrame(train_transform[:, :len(num_cols)], columns=num_cols)
        nan_remaining = int(np.isnan(train_transform).sum())
        cols_match = all_num_cols[:train_transform.shape[1]]
        df_for_summary = pd.DataFrame(train_transform, columns=cols_match)
    else:
        print(train_transform)
        df_clean_view = train_transform[num_cols]
        nan_remaining = int(train_transform.isnull().sum().sum())
        df_for_summary = train_transform

    meta_clean = f"Shape: {train_transform.shape}  •  NaN restants: {nan_remaining}"
    _print_card("2. DONNÉES NETTOYÉES & TRANSFORMÉES", CYAN, df_clean_view.head(n_rows), meta_clean, precision=4)

    # 3. Bilan comparatif des NaN & Outliers dégagés
    _print_missing_summary(data_load, df_for_summary)
    _print_outliers_summary(data_load, preprocessor.cleaner)

    # 4. Validation finale
    assert nan_remaining == 0, f"Échec : {nan_remaining} valeurs manquantes restantes !"
    print(f"{GREEN}{BOLD}✔ SUCCÈS :{RESET} {GREEN}Pipeline validé (0 valeur manquante restante).{RESET}\n")


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "datasets/dataset_train.csv"
    test_preprocessor_pipeline(csv_path)
