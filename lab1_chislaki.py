from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

def _validate_parameters(a: int, b: int, c: int) -> None:
    if not all(isinstance(v, int) for v in (a, b, c)):
        raise TypeError("a, b и c должны быть целыми числами")
    if b < 2:
        raise ValueError("По условию b должно быть не меньше 2")

def count_naive(a: int, b: int, c: int) -> int:

    _validate_parameters(a, b, c)
    target = c % b
    total = 0

    for y in range(b):
        value = 1
        for _ in range(y):
            value = (value * a) % b
        if value == target:
            total += 1

    return total

def count_fastpow(a: int, b: int, c: int) -> int:

    _validate_parameters(a, b, c)
    target = c % b
    return sum(pow(a, y, b) == target for y in range(b))

def count_iter(a: int, b: int, c: int) -> int:

    _validate_parameters(a, b, c)
    target = c % b
    value = 1
    total = 0

    for _ in range(b):
        if value == target:
            total += 1
        value = (value * a) % b

    return total

K_DEFAULT = 500

def sparse_indices(b: int, k: int = K_DEFAULT) -> list[int]:

    if b < 2:
        raise ValueError("b должно быть не меньше 2")
    if k < 1:
        raise ValueError("k должно быть положительным")
    if k == 1:
        return [0]
    return sorted({(i * (b - 1)) // (k - 1) for i in range(k)})

def count_sp_naive(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:

    _validate_parameters(a, b, c)
    target = c % b
    total = 0

    for y in sparse_indices(b, k):
        value = 1
        for _ in range(y):
            value = (value * a) % b
        if value == target:
            total += 1

    return total

def count_sp_fastpow(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:

    _validate_parameters(a, b, c)
    target = c % b
    return sum(pow(a, y, b) == target for y in sparse_indices(b, k))

def count_sp_iter(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:

    _validate_parameters(a, b, c)
    selected = set(sparse_indices(b, k))
    target = c % b
    value = 1
    total = 0

    for y in range(b):
        if y in selected and value == target:
            total += 1
        value = (value * a) % b

    return total

def admissible_perturbations(a: int, b: int, c: int) -> list[dict]:

    _validate_parameters(a, b, c)
    result = []

    for delta in (-1, 1):
        result.append({
            "name": f"a{delta:+d}",
            "a2": (a + delta) % b,
            "b2": b,
            "c2": c,
            "changed_parameter": "a",
            "delta": delta,
        })

    for delta in (-1, 1):
        result.append({
            "name": f"c{delta:+d}",
            "a2": a,
            "b2": b,
            "c2": (c + delta) % b,
            "changed_parameter": "c",
            "delta": delta,
        })

    for delta in (-1, 1):
        b2 = b + delta
        if b2 >= 2:
            result.append({
                "name": f"b{delta:+d}",
                "a2": a % b2,
                "b2": b2,
                "c2": c % b2,
                "changed_parameter": "b",
                "delta": delta,
            })

    return result

def sensitivity_value(
    p: tuple[int, int, int],
    p2: tuple[int, int, int],
    n: int | None = None,
    n2: int | None = None,
) -> float:

    a, b, c = p
    a2, b2, c2 = p2
    if n is None:
        n = count_iter(a, b, c)
    if n2 is None:
        n2 = count_iter(a2, b2, c2)

    relative_parameter_change = max(
        abs(a2 - a) / max(abs(a), 1),
        abs(b2 - b) / max(abs(b), 1),
        abs(c2 - c) / max(abs(c), 1),
    )
    if relative_parameter_change == 0:
        return 0.0

    relative_output_change = abs(n2 - n) / max(abs(n), 1)
    return relative_output_change / relative_parameter_change

def strict_relative_sensitivity(n: int, n2: int, parameter_change: float) -> float:

    if n == 0:
        return 0.0 if n2 == 0 else math.inf
    if parameter_change == 0:
        return 0.0
    return (abs(n2 - n) / abs(n)) / parameter_change

def sensitivity_analysis(a: int, b: int, c: int) -> dict:
    _validate_parameters(a, b, c)
    p = (a, b, c)
    n = count_iter(a, b, c)
    rows = []

    for item in admissible_perturbations(a, b, c):
        p2 = (item["a2"], item["b2"], item["c2"])
        n2 = count_iter(*p2)
        dp = max(
            abs(p2[i] - p[i]) / max(abs(p[i]), 1)
            for i in range(3)
        )
        s_reg = sensitivity_value(p, p2, n, n2)
        s_strict = strict_relative_sensitivity(n, n2, dp)

        rows.append({
            "a": a, "b": b, "c": c,
            "perturbation": item["name"],
            "a2": p2[0], "b2": p2[1], "c2": p2[2],
            "N": n, "N2": n2,
            "parameter_relative_change": dp,
            "S_regularized": s_reg,
            "S_strict": s_strict,
        })

    kappa = max((row["S_regularized"] for row in rows), default=0.0)
    return {"N": n, "rows": rows, "kappa_lab": kappa}

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def timed_call(function: Callable, args: tuple, repeats: int = 1) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)

def save_plot(path: Path) -> None:
    if plt is not None:
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()

def correctness_experiment(output: Path) -> list[dict]:
    
    
    
    cases = [
        (2, 7, 4, 2, 2),
        (2, 7, 3, 0, 0),
        (3, 11, 1, 3, 1),
        (0, 7, 0, 6, 1),
        (0, 7, 1, 1, 1),
    ]
    rows = []

    print("\nПРОВЕРОЧНАЯ ТАБЛИЦА ИЗ УСЛОВИЯ")
    for a, b, c, expected, pdf_expected in cases:
        values = (
            count_naive(a, b, c),
            count_fastpow(a, b, c),
            count_iter(a, b, c),
        )
        ok = values == (expected, expected, expected)
        rows.append({
            "a": a, "b": b, "c": c,
            "mathematical_N": expected,
            "pdf_N": pdf_expected,
            "count_naive": values[0],
            "count_fastpow": values[1],
            "count_iter": values[2],
            "matches_definition": ok,
            "pdf_discrepancy": expected != pdf_expected,
        })
        note = f"; в PDF указано {pdf_expected}" if expected != pdf_expected else ""
        print(f"(a,b,c)=({a},{b},{c}): {values}, по определению {expected}{note} — {'OK' if ok else 'ОШИБКА'}")
        assert ok, f"Ошибка алгоритмов на точке {(a, b, c)}"

    write_csv(output / "correctness.csv", rows)
    return rows

def complexity_table(output: Path) -> list[dict]:
    rows = [
        {
            "algorithm": "count_naive",
            "full_range": "O(b^2)",
            "sparse_range": "O(k*b)",
            "explanation": "Для каждого выбранного y выполняется y умножений",
        },
        {
            "algorithm": "count_fastpow",
            "full_range": "O(b log b)",
            "sparse_range": "O(k log b)",
            "explanation": "Быстрое модульное возведение в степень для каждого y",
        },
        {
            "algorithm": "count_iter",
            "full_range": "O(b)",
            "sparse_range": "O(b)",
            "explanation": "Один проход по всему диапазону y",
        },
    ]
    write_csv(output / "complexity.csv", rows)
    print("\nАНАЛИЗ СЛОЖНОСТИ")
    for row in rows:
        print(f"{row['algorithm']:16s} полный: {row['full_range']:10s} разреженный: {row['sparse_range']}")
    return rows

def full_benchmark_experiment(output: Path, max_seconds: float = 60.0) -> list[dict]:
    b_values = [100, 300, 1000, 3000, 10_000]
    algorithms = [
        ("count_naive", count_naive),
        ("count_fastpow", count_fastpow),
        ("count_iter", count_iter),
    ]
    rows = []

    print("\nЗАМЕРЫ ПОЛНОЙ МОДЕЛИ (a=2, c=1)")
    for b in b_values:
        for name, function in algorithms:
            
            if name == "count_naive":
                if b <= 300:
                    estimate = timed_call(count_naive, (2, b, 1))
                else:
                    
                    base_b = 300
                    base_t = timed_call(count_naive, (2, base_b, 1))
                    estimate = base_t * (b / base_b) ** 2
            elif name == "count_fastpow":
                estimate = 0.0
            else:
                estimate = 0.0

            if estimate > max_seconds:
                elapsed = None
                status = "не выполнять (>60 c по оценке)"
            else:
                elapsed = timed_call(function, (2, b, 1))
                status = "измерено"

            rows.append({
                "a": 2, "b": b, "c": 1,
                "algorithm": name,
                "seconds": elapsed if elapsed is not None else "",
                "estimated_seconds": estimate,
                "status": status,
            })
            print(f"b={b:5d} {name:14s}: {elapsed if elapsed is not None else status}")

    write_csv(output / "full_benchmarks.csv", rows)

    
    slope_rows = []
    for name in (item[0] for item in algorithms):
        selected = [r for r in rows if r["algorithm"] == name and r["seconds"] != ""]
        if len(selected) >= 2:
            xs = [math.log(r["b"]) for r in selected]
            ys = [math.log(float(r["seconds"])) for r in selected]
            x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
            denominator = sum((x - x_mean) ** 2 for x in xs)
            slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
            intercept = y_mean - slope * x_mean
            predicted_1e5 = math.exp(intercept + slope * math.log(100_000))
            slope_rows.append({
                "algorithm": name,
                "loglog_slope": slope,
                "estimated_seconds_b_1e5": predicted_1e5,
            })
    write_csv(output / "full_benchmark_slopes.csv", slope_rows)

    naive_1e4 = next((float(r["seconds"]) for r in rows
                      if r["algorithm"] == "count_naive" and r["b"] == 10_000 and r["seconds"] != ""), None)
    iter_1e4 = next((float(r["seconds"]) for r in rows
                     if r["algorithm"] == "count_iter" and r["b"] == 10_000 and r["seconds"] != ""), None)
    with (output / "full_benchmark_analysis.txt").open("w", encoding="utf-8") as file:
        file.write("Наклоны логарифмических аппроксимаций и экстраполяция на b=100000\n")
        for row in slope_rows:
            file.write(f"{row['algorithm']}: slope={row['loglog_slope']:.4f}; "
                       f"estimated_seconds_b_1e5={row['estimated_seconds_b_1e5']:.6g}\n")
        if naive_1e4 is not None and iter_1e4:
            file.write(f"count_naive/count_iter при b=10000: {naive_1e4 / iter_1e4:.2f} раз\n")
        file.write("Замер count_naive при b=100000 не проводится: ожидаемое время "
                   "значительно больше, чем при b=10000, из-за квадратичной сложности.\n")

    if plt is not None:
        for name in (item[0] for item in algorithms):
            selected = [r for r in rows if r["algorithm"] == name and r["seconds"] != ""]
            if selected:
                plt.loglog(
                    [r["b"] for r in selected],
                    [float(r["seconds"]) for r in selected],
                    marker="o",
                    label=name,
                )
        plt.xlabel("b")
        plt.ylabel("Время, секунды")
        plt.title("Время работы алгоритмов полной модели")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        save_plot(output / "full_benchmark.png")

    return rows

def perturbation_experiments(output: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    selected_points = []

    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            if a >= b:
                continue
            for c in range(b):
                result = sensitivity_analysis(a, b, c)
                n = result["N"]
                n_c_plus = count_iter(a, b, (c + 1) % b)
                rows.append({
                    "a": a, "b": b, "c": c,
                    "N": n,
                    "N_c_plus_1": n_c_plus,
                    "N_a_minus_1": count_iter((a - 1) % b, b, c),
                    "N_a_plus_1": count_iter((a + 1) % b, b, c),
                    "N_b_minus_1": count_iter(a % (b - 1), b - 1, c % (b - 1)) if b - 1 >= 2 else "",
                    "N_b_plus_1": count_iter(a % (b + 1), b + 1, c % (b + 1)),
                })

    
    candidates = []
    for b in (7, 11, 13, 17, 19):
        for a in range(b):
            for c in range(b):
                candidates.append((a, b, c, count_iter(a, b, c)))

    zero = [x for x in candidates if x[3] == 0]
    positive = [x for x in candidates if x[3] > 0]
    selected_points.extend(zero[:5])
    selected_points.extend(positive[:5])

    kappa_rows = []
    for a, b, c, n in selected_points:
        result = sensitivity_analysis(a, b, c)
        kappa_rows.append({
            "a": a, "b": b, "c": c,
            "N": n,
            "kappa_lab": result["kappa_lab"],
        })

    write_csv(output / "parameter_perturbations.csv", rows)
    write_csv(output / "kappa_10_points.csv", kappa_rows)

    
    zero_to_positive = []
    for a, b, c, n in candidates:
        if n != 0:
            continue
        for item in admissible_perturbations(a, b, c):
            p2 = (item["a2"], item["b2"], item["c2"])
            n2 = count_iter(*p2)
            if n2 > 0:
                p = (a, b, c)
                dp = max(
                    abs(p2[i] - p[i]) / max(abs(p[i]), 1)
                    for i in range(3)
                )
                zero_to_positive.append({
                    "a": a, "b": b, "c": c,
                    "a2": p2[0], "b2": p2[1], "c2": p2[2],
                    "perturbation": item["name"],
                    "N": n, "N2": n2,
                    "strict_S": "infinity",
                    "regularized_S": sensitivity_value(p, p2, n, n2),
                    "parameter_relative_change": dp,
                })
                break
        if len(zero_to_positive) >= 3:
            break

    write_csv(output / "zero_to_positive_examples.csv", zero_to_positive)
    return rows, kappa_rows

def small_domain_experiment(output: Path) -> dict:
    histogram: dict[int, int] = {}
    per_b_rows = []
    total_zero = 0
    total_two_or_more = 0
    max_kappa = (-1.0, None)
    stable_point = None

    for b in range(2, 51):
        changed = 0
        points = 0

        for a in range(b):
            for c in range(b):
                n = count_iter(a, b, c)
                histogram[n] = histogram.get(n, 0) + 1
                points += 1

                if n == 0:
                    total_zero += 1
                if n >= 2:
                    total_two_or_more += 1

                result = sensitivity_analysis(a, b, c)
                if result["kappa_lab"] > max_kappa[0]:
                    max_kappa = (result["kappa_lab"], (a, b, c, n))

                if any(row["N2"] != n for row in result["rows"]):
                    changed += 1
                elif stable_point is None:
                    stable_point = (a, b, c, n)

        per_b_rows.append({
            "b": b,
            "total_points": points,
            "changed_points": changed,
            "changed_fraction": changed / points if points else 0.0,
        })

    histogram_rows = [
        {"N": n, "frequency": frequency}
        for n, frequency in sorted(histogram.items())
    ]
    write_csv(output / "small_domain_histogram.csv", histogram_rows)
    write_csv(output / "small_domain_by_b.csv", per_b_rows)

    if plt is not None:
        plt.bar([r["N"] for r in histogram_rows], [r["frequency"] for r in histogram_rows])
        plt.xlabel("Количество решений N")
        plt.ylabel("Частота")
        plt.title("Распределение N при 2 ≤ b ≤ 50")
        save_plot(output / "small_domain_histogram.png")

        plt.plot(
            [r["b"] for r in per_b_rows],
            [r["changed_fraction"] for r in per_b_rows],
            marker=".",
        )
        plt.xlabel("b")
        plt.ylabel("Доля точек с ΔN ≠ 0")
        plt.title("Доля чувствительных точек в зависимости от b")
        plt.grid(True, alpha=0.3)
        save_plot(output / "small_domain_changed_fraction.png")

    summary = {
        "zero_points": total_zero,
        "two_or_more_points": total_two_or_more,
        "max_kappa": max_kappa[0],
        "max_kappa_point": max_kappa[1],
        "stable_point": stable_point,
    }

    with (output / "small_domain_summary.txt").open("w", encoding="utf-8") as file:
        for key, value in summary.items():
            file.write(f"{key}: {value}\n")

    print("\nМИНИ-ИССЛЕДОВАНИЕ b <= 50")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary

def sparse_correctness_experiment(output: Path) -> list[dict]:
    rows = []
    test_values = [
        (2, 7, 4),
        (3, 11, 1),
        (5, 101, 7),
        (17, 1000, 3),
        (123, 10000, 456),
        (321, 100000, 789),
    ]

    for a, b, c in test_values:
        n1 = count_sp_naive(a, b, c)
        n2 = count_sp_fastpow(a, b, c)
        n3 = count_sp_iter(a, b, c)
        ok = n1 == n2 == n3
        rows.append({
            "a": a, "b": b, "c": c,
            "count_sp_naive": n1,
            "count_sp_fastpow": n2,
            "count_sp_iter": n3,
            "passed": ok,
        })
        assert ok, f"Несовпадение разреженных алгоритмов для {(a, b, c)}"

    write_csv(output / "sparse_correctness.csv", rows)
    print("\nПРОВЕРКА РАЗРЕЖЕННЫХ АЛГОРИТМОВ")
    for row in rows:
        print(f"b={row['b']}: Nsp={row['count_sp_naive']} — OK")
    return rows

def sparse_benchmark_experiment(output: Path, max_seconds: float = 60.0) -> list[dict]:
    b_values = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    algorithms = [
        ("count_sp_naive", count_sp_naive),
        ("count_sp_fastpow", count_sp_fastpow),
        ("count_sp_iter", count_sp_iter),
    ]
    rows = []

    print("\nЗАМЕРЫ РАЗРЕЖЕННОЙ МОДЕЛИ (k=500)")
    for b in b_values:
        a, c, k = 2, 1, K_DEFAULT
        for name, function in algorithms:
            
            if name == "count_sp_iter":
                estimate = b * 1.0e-7
            elif name == "count_sp_naive":
                estimate = k * (b - 1) * 2.0e-8
            else:
                estimate = k * max(1, math.log2(b)) * 2.0e-7

            if estimate > max_seconds:
                elapsed = ""
                status = "не выполнять (>60 c по оценке)"
            else:
                elapsed = timed_call(function, (a, b, c, k))
                status = "измерено"

            rows.append({
                "a": a, "b": b, "c": c, "k": k,
                "algorithm": name,
                "seconds": elapsed,
                "estimated_seconds": estimate,
                "status": status,
            })
            print(f"b={b:<16d} {name:17s}: {elapsed if elapsed != '' else status}")

    write_csv(output / "sparse_benchmarks.csv", rows)
    return rows

def sparse_sensitivity(a: int, b: int, c: int, k: int = K_DEFAULT) -> dict:
    n = count_sp_fastpow(a, b, c, k)
    p = (a, b, c)
    rows = []

    for item in admissible_perturbations(a, b, c):
        p2 = (item["a2"], item["b2"], item["c2"])
        n2 = count_sp_fastpow(*p2, k)
        s = sensitivity_value(p, p2, n, n2)
        rows.append({
            "a": a, "b": b, "c": c,
            "perturbation": item["name"],
            "a2": p2[0], "b2": p2[1], "c2": p2[2],
            "Nsp": n, "Nsp2": n2,
            "S_regularized": s,
        })

    return {
        "Nsp": n,
        "kappa_lab": max((row["S_regularized"] for row in rows), default=0.0),
        "rows": rows,
    }

def sparse_sensitivity_experiment(output: Path) -> list[dict]:
    rows = []
    for b in (10**6, 10**9, 10**12):
        
        for a in (2, 17, 12345):
            result = sparse_sensitivity(a, b, 1)
            rows.append({
                "a": a, "b": b, "c": 1,
                "Nsp": result["Nsp"],
                "kappa_lab": result["kappa_lab"],
            })

    write_csv(output / "sparse_sensitivity.csv", rows)
    print("\nЧУВСТВИТЕЛЬНОСТЬ РАЗРЕЖЕННОЙ МОДЕЛИ")
    for row in rows:
        print(row)
    return rows

def explain_sparse_billion(output: Path) -> str:

    b = 10**12
    k = K_DEFAULT
    indices = sparse_indices(b, k)
    report = (
        f"b={b}, k={k}\n"
        f"|Y(b)|={len(indices)}\n"
        f"первые индексы: {indices[:5]}\n"
        f"последние индексы: {indices[-5:]}\n"
        "Проверка Nsp для нескольких a при c=1:\n"
    )
    for a in (0, 1, 2, 17, 12345, b - 1):
        report += f"a={a}: Nsp={count_sp_fastpow(a, b, 1, k)}\n"
    report += (
        "\nПроверка формулировки задания: при a=1 имеем 1^y ≡ 1 (mod b) "
        "для каждого y из Y(b), поэтому Nsp=|Y(b)|=500. Следовательно, "
        "утверждение «Nsp=1 для любого a» противоречит разрешённому диапазону "
        "a∈{0,...,b-1}; это нужно отдельно согласовать с преподавателем.\n"
    )

    (output / "sparse_b_1e12_c1.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    return report

def run_all(output: Path, run_expensive: bool = True) -> None:
    output.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("ЛАБОРАТОРНАЯ РАБОТА №1")
    print("Число обусловленности и чувствительность дискретной модели")
    print("=" * 72)

    correctness_experiment(output)
    complexity_table(output)
    full_benchmark_experiment(output)

    perturbation_experiments(output)
    small_domain_experiment(output)

    sparse_correctness_experiment(output)
    sparse_benchmark_experiment(output)
    sparse_sensitivity_experiment(output)
    explain_sparse_billion(output)

    print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ В:", output.resolve())
    if plt is None:
        print("Для построения графиков установи matplotlib: python3 -m pip install matplotlib")
    print("Работа завершена.")

def main() -> None:
    parser = argparse.ArgumentParser(description="Лабораторная работа №1")
    parser.add_argument("--a", type=int, default=3, help="Параметр a для индивидуального анализа")
    parser.add_argument("--b", type=int, default=11, help="Параметр b для индивидуального анализа")
    parser.add_argument("--c", type=int, default=1, help="Параметр c для индивидуального анализа")
    parser.add_argument("--k", type=int, default=K_DEFAULT, help="Размер разреженного набора")
    parser.add_argument("--output", type=Path, default=Path("lab1_results"))
    parser.add_argument("--quick", action="store_true", help="Необязательный флаг для будущего сокращённого режима")
    args = parser.parse_args()

    _validate_parameters(args.a, args.b, args.c)
    if args.k < 1:
        parser.error("--k должно быть положительным")

    run_all(args.output)

if __name__ == "__main__":
    main()
