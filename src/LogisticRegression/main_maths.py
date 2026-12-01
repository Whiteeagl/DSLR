import numpy as np
from LogisticRegression.maths import external_mean, calculate_z, sigmoid, binary_cross_entropy


if __name__ == "__main__":

    # ==========================================
    # COULEURS ANSI
    # ==========================================

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[38;2;80;190;220m"
    GREEN = "\033[38;2;90;200;120m"
    GOLD = "\033[38;2;255;200;70m"
    RED = "\033[38;2;235;95;95m"
    BORDER = "\033[38;2;110;118;129m"

    def title(text):
        print(f"\n{CYAN}{BOLD}{'═' * 58}{RESET}")
        print(f"{CYAN}{BOLD}  {text}{RESET}")
        print(f"{CYAN}{BOLD}{'═' * 58}{RESET}")

    def result(label, value):
        print(f"  {DIM}{label:<25}{RESET} {GREEN}{value}{RESET}")

    # ==========================================
    # DONNEES DE TEST
    # ==========================================

    X = np.array([
        [0.80, 0.75, 0.70, 0.85],
        [0.90, 0.85, 0.80, 0.90],
        [0.75, 0.80, 0.65, 0.70],
        [0.85, 0.90, 0.75, 0.80],
        [0.30, 0.40, 0.35, 0.45]
    ])

    weights = np.array([2.0, 1.5, 1.0, 2.5])
    bias = -3.0

    y_true = np.array([
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Gryffindor",
        "Slytherin"
    ])

    house = "Gryffindor"

    # ==========================================
    # TEST 1 : EXTERNAL MEAN
    # ==========================================

    title("TEST 1 - EXTERNAL MEAN")

    values = np.array([10, 15, 13, 9, 3])
    mean = external_mean(values, len(values))

    result("Values:", values)
    result("Mean:", f"{mean:.4f}")
    result("Expected:", f"{np.mean(values):.4f}")

    # ==========================================
    # TEST 2 : CALCULATE Z
    # ==========================================

    title("TEST 2 - CALCULATE Z")

    z = calculate_z(X, weights, bias)

    result("X shape:", X.shape)
    result("Weights:", weights)
    result("Bias:", bias)
    result("Z:", np.round(z, 4))

    # ==========================================
    # TEST 3 : SIGMOID
    # ==========================================

    title("TEST 3 - SIGMOID")

    predictions = sigmoid(z)

    result("Z:", np.round(z, 4))
    result("Probabilities:", np.round(predictions, 4))

    print(f"\n  {DIM}Verification : toutes les probabilites "
          f"sont comprises entre 0 et 1.{RESET}")

    valid = np.all((predictions >= 0) & (predictions <= 1))

    status = f"{GREEN}PASS{RESET}" if valid else f"{RED}FAIL{RESET}"
    print(f"  Sigmoid validation: {status}")

    # ==========================================
    # TEST 4 : BINARY CROSS ENTROPY
    # ==========================================

    title("TEST 4 - BINARY CROSS ENTROPY")

    cost = binary_cross_entropy(y_true, predictions, house)

    result("Target house:", house)
    result("Real labels:", y_true)
    result("Predictions:", np.round(predictions, 4))
    result("Binary Cross-Entropy:", f"{cost:.6f}")

    # ==========================================
    # TABLEAU RECAPITULATIF
    # ==========================================

    title("RECAPITULATIF DES TESTS")

    tests = [
        ("external_mean", mean == np.mean(values)),
        ("calculate_z", z.shape == (len(X),)),
        ("sigmoid", valid),
        ("binary_cross_entropy", np.isfinite(cost))
    ]

    print(f"\n  {BORDER}┌────────────────────────────┬──────────┐{RESET}")
    print(f"  {BORDER}│{RESET} {BOLD}{'Fonction':<26}{RESET} {BORDER}│{RESET} {BOLD}{'Status':^8}{RESET} {BORDER}│{RESET}")
    print(f"  {BORDER}├────────────────────────────┼──────────┤{RESET}")

    for name, passed in tests:
        status = f"{GREEN}{BOLD}PASS{RESET}" if passed else f"{RED}{BOLD}FAIL{RESET}"
        print(f"  {BORDER}│{RESET} {name:<26} {BORDER}│{RESET} {status:^17} {BORDER}│{RESET}")

    print(f"  {BORDER}└────────────────────────────┴──────────┘{RESET}")

    passed_count = sum(passed for _, passed in tests)

    print(f"\n  {GOLD}{BOLD}{passed_count}/{len(tests)} TESTS VALIDES{RESET}")
    print(f"{DIM}  Fin des tests mathematiques.{RESET}\n")
