
import time
import math
import argparse


# 1. ПОЛНАЯ МОДЕЛЬ
# Подсчёт количества решений сравнения:
# a^y == c (mod b), где y от 0 до b - 1

def count_naive(a, b, c):
    if b <= 0:
        raise ValueError("b должно быть положительным")

    count = 0

    for y in range(b):
        value = 1

        for _ in range(y):
            value = (value * a) % b

        if value == c % b:
            count += 1

    return count


def count_fastpow(a, b, c):
    if b <= 0:
        raise ValueError("b должно быть положительным")

    count = 0

    for y in range(b):
        if pow(a, y, b) == c % b:
            count += 1

    return count


def count_iter(a, b, c):
    if b <= 0:
        raise ValueError("b должно быть положительным")

    count = 0
    value = 1
    target = c % b

    for _ in range(b):
        if value == target:
            count += 1

        value = (value * a) % b

    return count



# 2. РАЗРЕЖЕННАЯ МОДЕЛЬ
# Проверяются только k равномерно распределённых индексов


def sparse_indices(b, k=500):
    if b <= 0:
        raise ValueError("b должно быть положительным")

    if k <= 0:
        raise ValueError("k должно быть положительным")

    if b == 1:
        return [0]

    indices = {
        (i * (b - 1)) // (k - 1)
        for i in range(k)
    } if k > 1 else {0}

    return sorted(indices)


def count_sp_naive(a, b, c, k=500):
    indices = sparse_indices(b, k)
    count = 0

    for y in indices:
        value = 1

        for _ in range(y):
            value = (value * a) % b

        if value == c % b:
            count += 1

    return count


def count_sp_fastpow(a, b, c, k=500):
    indices = sparse_indices(b, k)
    target = c % b

    return sum(
        1 for y in indices
        if pow(a, y, b) == target
    )


def count_sp_iter(a, b, c, k=500):
    indices = sparse_indices(b, k)
    target = c % b

    count = 0
    value = 1
    current_index = 0

    for y in indices:
        while current_index < y:
            value = (value * a) % b
            current_index += 1

        if value == target:
            count += 1

    return count



# 3. ИССЛЕДОВАНИЕ ЧУВСТВИТЕЛЬНОСТИ

def relative_parameter_change(old, new):
    denominator = abs(old)

    if denominator == 0:
        return 0.0 if new == old else float("inf")

    return abs(new - old) / denominator


def sensitivity(a, b, c, da=1, db=1, dc=1):
    original = count_iter(a, b, c)

    changed_a = count_iter(a + da, b, c)
    changed_b = count_iter(a, b + db, c)
    changed_c = count_iter(a, b, c + dc)

    changes = [
        ("a", original, changed_a, da, a),
        ("b", original, changed_b, db, b),
        ("c", original, changed_c, dc, c)
    ]

    results = []

    for name, old_result, new_result, delta, old_parameter in changes:
        result_change = relative_parameter_change(
            old_result, new_result
        )

        parameter_change = relative_parameter_change(
            old_parameter, old_parameter + delta
        )

        if parameter_change == 0:
            kappa = 0.0
        else:
            kappa = result_change / parameter_change

        results.append((name, old_result, new_result, kappa))

    return results



# 4. ЗАМЕР ВРЕМЕНИ ВЫПОЛНЕНИЯ


def benchmark(function, *args, repeats=3):
    """Возвращает среднее время выполнения алгоритма."""
    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        end = time.perf_counter()

        times.append(end - start)

    return sum(times) / len(times)



# 5. ПРОВЕРКА КОРРЕКТНОСТИ АЛГОРИТМОВ


def test_algorithms():
    test_cases = [
        (3, 11, 1),
        (0, 7, 0),
        (1, 10, 1),
        (2, 13, 4),
        (5, 17, 8),
        (7, 20, 9)
    ]

    print("\nПРОВЕРКА АЛГОРИТМОВ")
    print("-" * 60)

    for a, b, c in test_cases:
        result1 = count_naive(a, b, c)
        result2 = count_fastpow(a, b, c)
        result3 = count_iter(a, b, c)

        assert result1 == result2 == result3

        print(
            f"a={a}, b={b}, c={c}: "
            f"N={result1} — OK"
        )

    print("Все тесты полного перебора пройдены.")


# 6. СРАВНЕНИЕ ПОЛНОЙ И РАЗРЕЖЕННОЙ МОДЕЛЕЙ


def compare_models(a, b, c, k=500):
    full = count_iter(a, b, c)

    sparse1 = count_sp_naive(a, b, c, k)
    sparse2 = count_sp_fastpow(a, b, c, k)
    sparse3 = count_sp_iter(a, b, c, k)

    print("\nСРАВНЕНИЕ МОДЕЛЕЙ")
    print("-" * 60)
    print(f"Полная модель:             {full}")
    print(f"Разреженная (naive):       {sparse1}")
    print(f"Разреженная (fastpow):     {sparse2}")
    print(f"Разреженная (iter):        {sparse3}")
    print(f"Количество проверок:       {len(sparse_indices(b, k))}")



# 7. ИЗМЕРЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ


def run_benchmarks(a, b, c, k=500):
    algorithms = [
        ("Полная naive", count_naive, (a, b, c)),
        ("Полная fastpow", count_fastpow, (a, b, c)),
        ("Полная iter", count_iter, (a, b, c)),
        ("Разреженная naive", count_sp_naive, (a, b, c, k)),
        ("Разреженная fastpow", count_sp_fastpow, (a, b, c, k)),
        ("Разреженная iter", count_sp_iter, (a, b, c, k))
    ]

    print("\nЗАМЕРЫ ВРЕМЕНИ")
    print("-" * 60)

    for name, function, args in algorithms:
        elapsed = benchmark(function, *args)

        print(f"{name:25s}: {elapsed:.6f} сек.")



# 8. ОСНОВНАЯ ПРОГРАММА


def main():
    parser = argparse.ArgumentParser(
        description="Лабораторная работа №1"
    )

    parser.add_argument("--a", type=int, default=3)
    parser.add_argument("--b", type=int, default=11)
    parser.add_argument("--c", type=int, default=1)
    parser.add_argument("--k", type=int, default=500)

    args = parser.parse_args()

    a = args.a
    b = args.b
    c = args.c
    k = args.k

    if b <= 0:
        parser.error("Параметр b должен быть положительным")

    if k <= 0:
        parser.error("Параметр k должен быть положительным")

    print("=" * 60)
    print("ЛАБОРАТОРНАЯ РАБОТА №1")
    print("Исследование числа решений сравнения")
    print("a^y == c (mod b)")
    print("=" * 60)

    print(f"\nИсходные параметры: a={a}, b={b}, c={c}, k={k}")

    test_algorithms()

    compare_models(a, b, c, k)

    run_benchmarks(a, b, c, k)

    print("\nЧУВСТВИТЕЛЬНОСТЬ")
    print("-" * 60)

    for name, old, new, kappa in sensitivity(a, b, c):
        print(
            f"Параметр {name}: "
            f"N было {old}, стало {new}, "
            f"коэффициент = {kappa:.6f}"
        )

    print("\nРабота программы завершена.")


if __name__ == "__main__":
    main()
