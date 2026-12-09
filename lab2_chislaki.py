"""
Лабораторная работа №2. Поиск минимума без производной.

Методы: равномерная сетка, дихотомия, золотое сечение,
Фибоначчи и самостоятельная реализация метода Брента.

Запуск:
    python3 lab2_chislaki.py

Результаты сохраняются в lab2_results/.
"""

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUT = Path("lab2_results")
OUT.mkdir(exist_ok=True)

GRID_CAP = 100_000
C = 0.37
R = 0.4


@dataclass
class Result:
    method: str
    x: float
    fx: float
    a: float
    b: float
    iterations: int
    nf: int
    reason: str
    history: list = field(default_factory=list)

    @property
    def length(self):
        return self.b - self.a


def fib_numbers(limit):
    """Числа Фибоначчи F[0]=0, F[1]=1 до достижения limit."""
    f = [0, 1]
    while f[-1] < limit:
        f.append(f[-1] + f[-2])
    return f


def run_search(func, left, right, eps=1e-4, method="golden",
               budget=None, delta=None):
    """
    Общий интерфейс поиска.

    Nf считает только реальные вызовы func. Значения концов вычисляются
    первыми. При бюджете N резервируется место для двух концов и одной
    финальной точки; внутренний поиск расходует не более N-3 вызовов.
    """
    if not left < right:
        raise ValueError("Требуется left < right")
    if eps <= 0:
        raise ValueError("eps должно быть положительным")
    if budget is not None and budget < 2:
        raise ValueError("Бюджет должен быть не меньше двух")

    a, b = float(left), float(right)
    cache = {}
    nf = 0
    history = []
    iterations = 0
    reason = "точность"
    step_types = []

    def ev(x):
        nonlocal nf
        x = float(x)
        if x not in cache:
            if budget is not None and nf >= budget:
                raise RuntimeError("budget")
            cache[x] = float(func(x))
            nf += 1
        return cache[x]

    fa, fb = ev(a), ev(b)
    history.append({
        "k": 0, "a": a, "b": b, "L": b-a,
        "c": "", "d": "", "fc": "", "fd": "", "step": "start", "decision": ""
    })

    def append_history(c="", d="", fc="", fd="", step="", decision=""):
        history.append({
            "k": iterations, "a": a, "b": b, "L": b-a,
            "c": c, "d": d, "fc": fc, "fd": fd, "step": step,
            "decision": decision
        })

    def can_start(points):
        """Не начинать шаг, если он нарушит резерв N-3."""
        if budget is None:
            return True
        new_count = len({float(x) for x in points if float(x) not in cache})
        return nf + new_count <= max(2, budget - 1)

    def finish():
        """Возвращает середину последнего интервала, если бюджет позволяет."""
        nonlocal reason
        xmid = (a+b)/2
        if xmid in cache:
            fx = cache[xmid]
        elif budget is None or nf < budget:
            fx = ev(xmid)
        else:
                                                                          
                                                                           
            xmid, fx = min(cache.items(), key=lambda item: item[1])
            if reason == "точность":
                reason = "бюджет: нет вызова для финальной середины"
        return Result(method, xmid, fx, a, b, iterations, nf,
                      reason, history)

                       
    if method == "grid":
        if budget is None:
            n_intervals = max(1, math.ceil((b-a)/eps))
            node_count = n_intervals + 1
            if node_count > GRID_CAP:
                reason = f"превышен лимит {GRID_CAP} узлов"
                return Result(method, (a+b)/2, float("nan"), a, b,
                              0, nf, reason, history)
        else:
                                                                 
                                                                          
            node_count = max(2, budget-1)
            n_intervals = node_count-1

        xs = np.linspace(a, b, n_intervals+1)
        vals = [ev(x) for x in xs[1:-1]]
        vals = [fa] + vals + [fb]
        j = int(np.argmin(vals))

                                                                         
                                                                            
        if j == 0:
            a = b = float(xs[0])
            xhat = float(xs[0])
        elif j == n_intervals:
            a = b = float(xs[-1])
            xhat = float(xs[-1])
        else:
            a, b = float(xs[j-1]), float(xs[j+1])
            xhat = float(xs[j])
        iterations = 1
        append_history(float(xs[j]), "", vals[j], "", "grid")
                                                                         
        return Result(method, xhat, float(vals[j]), a, b,
                      iterations, nf, "сетка", history)

               
    if method == "dichotomy":
        dlt = float(delta if delta is not None else min(eps, (b-a)/4))
        if dlt <= 0 or dlt >= b-a:
            raise ValueError("delta должно лежать между 0 и длиной интервала")
        while b-a > 2*eps:
            c = (a+b-dlt)/2
            d = (a+b+dlt)/2
            if not can_start((c, d)):
                reason = "бюджет"
                break
            try:
                fc, fd = ev(c), ev(d)
            except RuntimeError:
                reason = "бюджет"
                break
            if fc <= fd:
                b = d
            else:
                a = c
            iterations += 1
            append_history(c, d, fc, fd, "dichotomy")
        else:
            reason = "точность"
        return finish()

                     
    if method == "golden":
        q = (math.sqrt(5)-1)/2
        c = b-q*(b-a)
        d = a+q*(b-a)
        if not can_start((c, d)):
            reason = "бюджет"
            return finish()
        try:
            fc, fd = ev(c), ev(d)
        except RuntimeError:
            reason = "бюджет"
            return finish()

        while b-a > 2*eps:
            if budget is not None and nf >= budget-1:
                reason = "бюджет"
                break
            decision = "left" if fc <= fd else "right"
            if fc <= fd:
                b, d, fd = d, c, fc
                c = b-q*(b-a)
                try:
                    fc = ev(c)
                except RuntimeError:
                    reason = "бюджет"
                    break
            else:
                a, c, fc = c, d, fd
                d = a+q*(b-a)
                try:
                    fd = ev(d)
                except RuntimeError:
                    reason = "бюджет"
                    break
            iterations += 1
            append_history(c, d, fc, fd, "golden", decision)
        else:
            reason = "точность"
        return finish()

                                                                 
    if method == "fibonacci":
        f = fib_numbers((b-a)/(2*eps))
        n = len(f)-1
        if n < 3:
            n = 3
            f = [0, 1, 1, 2]

        c = a + f[n-2]/f[n]*(b-a)
        d = a + f[n-1]/f[n]*(b-a)
        if not can_start((c, d)):
            reason = "бюджет"
            return finish()
        try:
            fc, fd = ev(c), ev(d)
        except RuntimeError:
            reason = "бюджет"
            return finish()

        k = n
        while k > 2 and b-a > 2*eps:
            if budget is not None and nf >= budget-1:
                reason = "бюджет"
                break
            decision = "left" if fc <= fd else "right"
            if fc <= fd:
                b, d, fd = d, c, fc
                k -= 1
                c = a + f[k-2]/f[k]*(b-a)
                try:
                    fc = ev(c)
                except RuntimeError:
                    reason = "бюджет"
                    break
            else:
                a, c, fc = c, d, fd
                k -= 1
                d = a + f[k-1]/f[k]*(b-a)
                try:
                    fd = ev(d)
                except RuntimeError:
                    reason = "бюджет"
                    break
            iterations += 1
            append_history(c, d, fc, fd, "fibonacci")

                                                                
                                                                               
        if reason != "бюджет" and b-a > 2*eps:
            tiny = max(1e-14*(b-a), np.finfo(float).eps*max(1.0, abs(a), abs(b)))
            mid = (a+b)/2
            c = max(a, mid-tiny)
            d = min(b, mid+tiny)
            if c == d:
                reason = "округление на последнем шаге Фибоначчи"
            elif not can_start((c, d)):
                reason = "бюджет"
            else:
                try:
                    fc, fd = ev(c), ev(d)
                    if fc <= fd:
                        b = d
                    else:
                        a = c
                    iterations += 1
                    append_history(c, d, fc, fd, "fibonacci-last")
                except RuntimeError:
                    reason = "бюджет"

        if reason != "бюджет":
            reason = "точность" if b-a <= 2*eps else "последний шаг Фибоначчи"
        return finish()

                                                                 
    if method == "brent":
        x = w = v = (a+b)/2
        fx = fw = fv = ev(x)
        d = e = 0.0
        golden = 0.3819660112501051

        while b-a > 2*eps:
            if budget is not None and nf >= budget-1:
                reason = "бюджет"
                break
            midpoint = (a+b)/2
            tol = 1e-12*abs(x) + 1e-14
            use_parabola = False
            u = None

                                                                 
            if len({x, w, v}) == 3 and abs(e) > tol:
                den = (x-w)*(x-v)*(w-v)
                if den != 0:
                    qa = (v*(fw-fx) + w*(fx-fv) + x*(fv-fw))/den
                    qb = (v*v*(fx-fw) + w*w*(fv-fx) + x*x*(fw-fv))/den
                    if abs(qa) > 1e-30:
                        candidate = -qb/(2*qa)
                                                                          
                        if (a+tol < candidate < b-tol and
                                abs(candidate-x) < 0.5*abs(e)):
                            u = candidate
                            use_parabola = True

            if use_parabola:
                e, d = d, u-x
                if abs(d) < tol:
                    d = math.copysign(tol, midpoint-x)
                u = x+d
                step_type = "parabola"
            else:
                e = (b-x) if x < midpoint else (a-x)
                d = golden*e
                u = x+d
                step_type = "golden-fallback"

            if abs(u-x) < tol:
                u = x + math.copysign(tol, midpoint-x)
            if not a < u < b or u == x:
                reason = "округление: нет допустимого шага Брента"
                break
            try:
                fu = ev(u)
            except RuntimeError:
                reason = "бюджет"
                break

            if fu <= fx:
                if u < x:
                    b = x
                else:
                    a = x
                v, w, x = w, x, u
                fv, fw, fx = fw, fx, fu
            else:
                if u < x:
                    a = u
                else:
                    b = u
                if fu <= fw or w == x:
                    v, w = w, u
                    fv, fw = fw, fu
                elif fu <= fv or v == x or v == w:
                    v, fv = u, fu

            iterations += 1
            step_types.append(step_type)
            append_history(u, "", fu, "", step_type)

        else:
            reason = "точность"
        return finish()

    raise ValueError(f"Неизвестный метод: {method}")


def funcs(c=C, r=R):
    return {
        "f1": lambda x: x,
        "f2": lambda x: -x,
        "f3": lambda x: (x-c)**2,
        "f4": lambda x: abs(x-c),
        "f5": lambda x: (x-c)**4,
        "f6": lambda x: max(abs(x-c)-r, 0.0)**2,
    }


def minset_info(name, c=C, r=R):
    if name == "f1":
        return -2.0, -2.0, lambda x: abs(x+2)
    if name == "f2":
        return 2.0, 2.0, lambda x: abs(x-2)
    if name in ("f3", "f4", "f5"):
        return c, c, lambda x: abs(x-c)
    if name == "f6":
        left, right = c-r, c+r
        return left, right, lambda x: max(left-x, 0.0, x-right)
    raise ValueError(name)


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_history(path, rows):
    write_csv(path, rows)


def experiment_lengths():
    """Длины и коэффициенты сокращения для трёх последовательных методов."""
    f = funcs()["f3"]
    methods = ["dichotomy", "golden", "fibonacci"]
    all_rows = []

    for method in methods:
        result = run_search(f, -2, 2, eps=1e-5,
                            method=method, delta=1e-5)
        previous = None
        for item in result.history:
            length = item["L"]
            ratio = "" if previous is None else length/previous
            all_rows.append({
                "method": method, "k": item["k"],
                "L": length, "ratio": ratio,
                "step": item["step"]
            })
            previous = length

        plt.semilogy(
            [item["L"] for item in result.history],
            label=method
        )

    plt.xlabel("Итерация k")
    plt.ylabel("Длина интервала Lk")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT/"lengths.png", dpi=160)
    plt.close()

    for method in methods:
        rows = [r for r in all_rows
                if r["method"] == method and r["ratio"] != ""]
        plt.plot([r["k"] for r in rows],
                 [r["ratio"] for r in rows], ".-", label=method)
    plt.xlabel("Итерация k")
    plt.ylabel("L(k+1)/L(k)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT/"ratios.png", dpi=160)
    plt.close()
    write_csv(OUT/"length_history.csv", all_rows)


def experiment_accuracy():
    methods = ["grid", "dichotomy", "golden", "fibonacci"]
    rows = []
    functions = funcs()

    for name, f in functions.items():
        _, _, distance = minset_info(name)
        fstar = 0.0 if name in ("f3", "f4", "f5", "f6") else (
            -2.0 if name in ("f1", "f2") else None
        )
        for eps in (1e-2, 1e-4, 1e-6):
            for method in methods:
                result = run_search(f, -2, 2, eps, method,
                                    delta=eps)
                exceeded = result.reason.startswith("превышен лимит")
                if exceeded:
                    xhat = ex = ef = ""
                else:
                    xhat = result.x
                    ex = distance(result.x)
                    ef = result.fx - fstar
                rows.append({
                    "function": name, "method": method, "eps": eps,
                    "Nf": result.nf, "iterations": result.iterations,
                    "L": result.length, "xhat": xhat,
                    "Ex": ex, "Ef": ef, "stop": result.reason,
                    "grid_theoretical_nodes": (
                        math.ceil(4/eps)+1 if method == "grid" else ""
                    )
                })
    write_csv(OUT/"accuracy.csv", rows)

                                                      
    for name in functions:
        plt.figure()
        for method in methods:
            subset = [r for r in rows
                      if r["function"] == name and r["method"] == method]
            plt.loglog([r["eps"] for r in subset],
                       [r["Nf"] for r in subset], ".-", label=method)
        plt.xlabel("Требуемая eps_x")
        plt.ylabel("Число вычислений Nf")
        plt.title(name)
        plt.legend()
        plt.grid(True, which="both")
        plt.tight_layout()
        plt.savefig(OUT/f"cost_{name}.png", dpi=140)
        plt.close()


def experiment_special():
    methods = ["grid", "dichotomy", "golden", "fibonacci"]
    cases = {
        "f0": lambda x: 1.0,
        "boundary": lambda x: (x-2.0)**2
    }
    rows = []
    for name, f in cases.items():
        for method in methods:
            result = run_search(f, -2, 2, 1e-4, method, delta=1e-4)
            rows.append({
                "function": name, "method": method,
                "Nf": result.nf, "iterations": result.iterations,
                "L": result.length, "xhat": result.x,
                "fx": result.fx, "stop": result.reason
            })
    write_csv(OUT/"special.csv", rows)


def experiment_budgets():
    methods = ["grid", "dichotomy", "golden", "fibonacci"]
    functions = funcs()
    rows = []

    for name in ("f3", "f6"):
        _, _, distance = minset_info(name)
        for budget in (10, 20, 40):
            for method in methods:
                result = run_search(
                    functions[name], -2, 2, eps=1e-12,
                    method=method, budget=budget, delta=1e-12
                )
                rows.append({
                    "function": name, "method": method,
                    "budget": budget, "Nf": result.nf,
                    "iterations": result.iterations,
                    "L": result.length, "xhat": result.x,
                    "Ex": distance(result.x), "Ef": result.fx,
                    "stop": result.reason
                })

    write_csv(OUT/"budgets.csv", rows)

    for name in ("f3", "f6"):
        for metric in ("Ex", "Ef", "L"):
            plt.figure()
            for method in methods:
                subset = [r for r in rows
                          if r["function"] == name and r["method"] == method]
                plt.loglog(
                    [r["Nf"] for r in subset],
                    [max(float(r[metric]), 1e-18) for r in subset],
                    ".-", label=method
                )
            plt.xlabel("Фактические затраты Nf")
            plt.ylabel(metric)
            plt.title(f"{name}: {metric} от затрат")
            plt.legend()
            plt.grid(True, which="both")
            plt.tight_layout()
            plt.savefig(OUT/f"budget_{name}_{metric}.png", dpi=140)
            plt.close()


def experiment_nonunimodal():
    g = lambda x: min((x-1.2)**2, (x+0.8)**2+0.15)
    gx = np.linspace(-2, 2, 1000)
    plt.figure()
    plt.plot(gx, [g(x) for x in gx])
    plt.xlabel("x")
    plt.ylabel("g(x)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT/"nonunimodal.png", dpi=160)
    plt.close()

    methods = ["grid", "dichotomy", "golden", "fibonacci"]
    rows = []
    histories = []
    for interval in [(-2, 2), (0.5, 2)]:
        for method in methods:
            result = run_search(g, *interval, eps=1e-4,
                                method=method, delta=1e-4)
            global_minimizer = 1.2
            first_excluded = ""
            previous_contains = True
            for item in result.history:
                contains = item["a"]-1e-14 <= global_minimizer <= item["b"]+1e-14
                excluded_now = previous_contains and not contains
                if excluded_now and first_excluded == "":
                    first_excluded = item["k"]
                histories.append({
                    "interval": str(interval), "method": method,
                    "k": item["k"], "a": item["a"], "b": item["b"],
                    "L": item["L"], "c": item["c"], "d": item["d"],
                    "fc": item["fc"], "fd": item["fd"],
                    "step": item["step"], "decision": item.get("decision", ""),
                    "contains_global_1_2": contains,
                    "first_exclusion": excluded_now
                })
                previous_contains = contains

            rows.append({
                "interval": str(interval), "method": method,
                "Nf": result.nf, "iterations": result.iterations,
                "L": result.length, "xhat": result.x,
                "Ex_to_1.2": abs(result.x-1.2),
                "Ef_global": result.fx,
                "first_exclusion_step": first_excluded,
                "stop": result.reason
            })

    write_csv(OUT/"nonunimodal.csv", rows)
    save_history(OUT/"nonunimodal_history.csv", histories)


def experiment_scaling():
    """Масштабирование отдельно для f3 и f5, включая сравнение ветвей."""
    rows = []
    functions = funcs()
    params = [(1e-12, 0.0), (1e-12, 1e16),
              (1.0, 0.0), (1.0, 1e16),
              (1e12, 0.0), (1e12, 1e16)]

    for name in ("f3", "f5"):
        base = functions[name]
        baseline = run_search(base, -2, 2, 1e-6, "golden")
        baseline_decisions = [
            h.get("decision", "") for h in baseline.history
            if h.get("step") == "golden"
        ]

        for A, B in params:
            scaled = lambda x, A=A, B=B: A*base(x)+B
            result = run_search(scaled, -2, 2, 1e-6, "golden")
                                                                       
                                         
            scaled_decisions = [
                h.get("decision", "") for h in result.history
                if h.get("step") == "golden"
            ]
            rows.append({
                "function": name, "A": A, "B": B,
                "Nf": result.nf, "iterations": result.iterations,
                "L": result.length, "xhat": result.x,
                "base_f_at_x": base(result.x),
                "scaled_value": result.fx,
                "stop": result.reason,
                "same_decision_sequence_as_base": (
                    scaled_decisions == baseline_decisions
                ),
                "first_different_decision": next((i for i, pair in enumerate(
                    zip(baseline_decisions, scaled_decisions), start=1
                ) if pair[0] != pair[1]), ""),
                "same_final_interval_as_base": (
                    abs(result.a-baseline.a) < 1e-12 and
                    abs(result.b-baseline.b) < 1e-12
                )
            })
    write_csv(OUT/"scaling.csv", rows)


def experiment_brent():
    rows = []
    functions = funcs()
    for name in ("f3", "f4", "f5"):
        for eps in (1e-4, 1e-6):
            for method in ("golden", "brent"):
                result = run_search(functions[name], -2, 2, eps, method)
                rows.append({
                    "function": name, "eps": eps, "method": method,
                    "Nf": result.nf, "iterations": result.iterations,
                    "L": result.length, "xhat": result.x,
                    "Ex": abs(result.x-C), "Ef": result.fx,
                    "stop": result.reason,
                    "parabolic_steps": sum(
                        h["step"] == "parabola" for h in result.history
                    ),
                    "golden_fallback_steps": sum(
                        h["step"] == "golden-fallback" for h in result.history
                    )
                })
    write_csv(OUT/"brent.csv", rows)


def main():
    experiment_lengths()
    experiment_accuracy()
    experiment_special()
    experiment_budgets()
    experiment_nonunimodal()
    experiment_scaling()
    experiment_brent()

    print("Готово. Результаты сохранены в:", OUT.resolve())
    print("Созданы таблицы:")
    for filename in (
        "accuracy.csv", "special.csv", "budgets.csv",
        "nonunimodal.csv", "nonunimodal_history.csv",
        "scaling.csv", "brent.csv", "length_history.csv"
    ):
        print(" -", filename)


if __name__ == "__main__":
    main()
