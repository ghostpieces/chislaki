
import math
import csv
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("lab2_results")
OUT.mkdir(exist_ok=True)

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
    def length(self): return self.b-self.a

def run_search(f, a, b, eps=1e-4, method="golden", budget=None, delta=None):
    """Методы без встроенных оптимизаторов. Кэш учитывает только реальные вызовы f."""
    cache = {}
    nf = 0
    finalizing = False
    def ev(x):
        nonlocal nf
        x = float(x)
        if x not in cache:
            # Один вызов оставляем для итоговой середины (кроме сетки).
            limit = budget if (budget is None or finalizing) else max(2, budget-1)
            if budget is not None and nf >= limit:
                raise RuntimeError("budget")
            cache[x] = float(f(x)); nf += 1
        return cache[x]
    fa, fb = ev(a), ev(b)
    hist = [{"k":0,"a":a,"b":b,"L":b-a,"c":None,"d":None}]
    it = 0
    reason = "точность"

    def finish(a,b):
        nonlocal finalizing
        x=(a+b)/2
        finalizing = True
        try: fx=ev(x)
        except RuntimeError:
            # При исчерпании бюджета возвращаем лучшую уже вычисленную точку
            x,fx=min(cache.items(), key=lambda z:z[1])
        return Result(method,x,fx,a,b,it,nf,reason,hist)

    if method == "grid":
        finalizing = True  # сетка возвращает уже вычисленный узел и не требует финального вызова
        # Для точности достаточно шага <= eps: скобка вокруг лучшего узла имеет длину <=2eps.
        if budget is None:
            n=max(1, math.ceil((b-a)/eps))
            needed=n+1
            if needed > 100000:
                reason="превышен лимит 100000 узлов"
                return Result(method,a,fa,a,b,0,nf,reason,hist)
        else:
            n=max(1,budget-1)
            needed=n+1
            if needed>budget: n=budget-1
        xs=np.linspace(a,b,n+1)
        vals=[ev(x) for x in xs[1:-1]]
        vals=[fa]+vals+[fb]
        j=int(np.argmin(vals))
        lo=xs[max(0,j-1)]; hi=xs[min(n,j+1)]
        hist.append({"k":1,"a":float(lo),"b":float(hi),"L":float(hi-lo),"c":float(xs[j]),"d":None})
        it=1; a=float(lo); b=float(hi)
        reason="сетка: шаг <= eps" if budget is None else ("сетка: исчерпан бюджет" if b-a>2*eps else "сетка")
        # Для сетки оценка — уже вычисленный лучший узел, дополнительный вызов не нужен.
        xhat=float(xs[j]); fxhat=float(vals[j])
        return Result(method,xhat,fxhat,a,b,it,nf,reason,hist)

    if method == "dichotomy":
        dlt = float(delta if delta is not None else eps)
        while b-a > 2*eps:
            c=(a+b-dlt)/2; d=(a+b+dlt)/2
            new_points=len(set((c,d))-set(cache))
            if budget is not None and nf+new_points>max(2,budget-1):
                reason="бюджет"; break
            try: fc,fd=ev(c),ev(d)
            except RuntimeError:
                reason="бюджет"; break
            if fc <= fd: b=d
            else: a=c
            it+=1; hist.append({"k":it,"a":a,"b":b,"L":b-a,"c":c,"d":d})
        else: reason="точность"
        if reason=="точность" and b-a>2*eps: reason="остановка"
        return finish(a,b)

    if method == "golden":
        q=(math.sqrt(5)-1)/2
        c=b-q*(b-a); d=a+q*(b-a)
        if budget is not None and nf+len(set((c,d))-set(cache))>max(2,budget-1):
            reason="бюджет"; return finish(a,b)
        try: fc,fd=ev(c),ev(d)
        except RuntimeError:
            reason="бюджет"; return finish(a,b)
        while b-a > 2*eps:
            if budget is not None and nf>=max(2,budget-1):
                reason="бюджет"; break
            if fc <= fd:
                b,d,fd=d,c,fc
                c=b-q*(b-a)
                try: fc=ev(c)
                except RuntimeError: reason="бюджет"; break
            else:
                a,c,fc=c,d,fd
                d=a+q*(b-a)
                try: fd=ev(d)
                except RuntimeError: reason="бюджет"; break
            it+=1; hist.append({"k":it,"a":a,"b":b,"L":b-a,"c":c,"d":d})
        else: reason="точность"
        return finish(a,b)

    if method == "fibonacci":
        # F_n — минимальное число Фибоначчи, для которого исходная длина/F_n <= 2 eps.
        F=[0,1]
        while F[-1] < (b-a)/(2*eps):
            F.append(F[-1]+F[-2])
        n=len(F)-1
        if n<3: n=3; F=[0,1,1,2]
        # Последовательность с повторным использованием одной из пробных точек.
        c=a+F[n-2]/F[n]*(b-a); d=a+F[n-1]/F[n]*(b-a)
        if budget is not None and nf+len(set((c,d))-set(cache))>max(2,budget-1):
            reason="бюджет"; return finish(a,b)
        try: fc,fd=ev(c),ev(d)
        except RuntimeError:
            reason="бюджет"; return finish(a,b)
        for k in range(n,2,-1):
            if b-a <= 2*eps: break
            if budget is not None and nf>=max(2,budget-1):
                reason="бюджет"; break
            if fc <= fd:
                b,d,fd=d,c,fc
                if k-1 >= 2:
                    c=a+F[k-3]/F[k-1]*(b-a)
                    try: fc=ev(c)
                    except RuntimeError: reason="бюджет"; break
            else:
                a,c,fc=c,d,fd
                d=a+F[k-2]/F[k-1]*(b-a)
                try: fd=ev(d)
                except RuntimeError: reason="бюджет"; break
            it+=1; hist.append({"k":it,"a":a,"b":b,"L":b-a,"c":c,"d":d})
        if reason!="бюджет": reason="точность" if b-a<=2*eps else "последний шаг Фибоначчи"
        return finish(a,b)

    if method == "brent":
        # Брент: параболическая интерполяция по x,w,v; иначе шаг золотого сечения.
        x=w=v=(a+b)/2
        fx=fw=fv=ev(x)
        d=e=0.0
        golden=0.3819660112501051
        while b-a > 2*eps:
            if budget is not None and nf>=max(2,budget-1):
                reason="бюджет"; break
            m=0.5*(a+b); tol=1e-12*abs(x)+1e-14
            use_parabola=False
            if abs(e)>tol and len({x,w,v})==3:
                # Вершина интерполяционного многочлена через три различные точки.
                den=(x-w)*(x-v)*(w-v)
                if den != 0:
                    A=(v*(fw-fx)+w*(fx-fv)+x*(fv-fw))/den
                    B=(v*v*(fx-fw)+w*w*(fv-fx)+x*x*(fw-fv))/den
                    if abs(A)>1e-30:
                        u=-B/(2*A)
                        if a+tol < u < b-tol and abs(u-x)<0.5*abs(e):
                            use_parabola=True
            if use_parabola:
                e,d=d,u-x
                u=u if abs(u-x)>=tol else x+math.copysign(tol, m-x)
                step_type="парабола"
            else:
                e=(b-x) if x<m else (a-x)
                d=golden*e
                u=x+d
                step_type="золото"
            if abs(u-x)<tol: u=x+math.copysign(tol, (u-x) if u!=x else (m-x))
            try: fu=ev(u)
            except RuntimeError: reason="бюджет"; break
            if fu <= fx:
                if u < x: b=x
                else: a=x
                v,w,x=w,x,u
                fv,fw,fx=fw,fx,fu
            else:
                if u < x: a=u
                else: b=u
                if fu <= fw or w==x:
                    v,w=w,u; fv,fw=fw,fu
                elif fu <= fv or v==x or v==w:
                    v=u; fv=fu
            it+=1; hist.append({"k":it,"a":a,"b":b,"L":b-a,"c":u,"d":None,"step":step_type})
        else: reason="точность"
        return finish(a,b)
    raise ValueError(method)

def minset_info(name,c=0.37,r=0.4):
    if name=="f1": return -2.0,-2.0,lambda x:abs(x+2)
    if name=="f2": return 2.0,2.0,lambda x:abs(x-2)
    if name in ("f3","f4","f5"): return c,c,lambda x:abs(x-c)
    if name=="f6": return c-r,c+r,lambda x:max(c-r-x,0,x-(c+r))
    return None

def funcs(c=0.37,r=0.4):
    return {
      "f1":lambda x:x, "f2":lambda x:-x,
      "f3":lambda x:(x-c)**2, "f4":lambda x:abs(x-c),
      "f5":lambda x:(x-c)**4, "f6":lambda x:max(abs(x-c)-r,0)
    }

def write_csv(path, rows):
    if not rows: return
    with open(path,"w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def experiment_lengths():
    f=lambda x:(x-0.37)**2
    methods=["dichotomy","golden","fibonacci"]
    allrows=[]
    for method in methods:
        res=run_search(f,-2,2,eps=1e-5,method=method,delta=1e-5)
        for h in res.history:
            if h["k"]>0:
                prev=next((z["L"] for z in reversed(res.history[:res.history.index(h)]) if z["L"] is not None),None)
                allrows.append({"method":method,"k":h["k"],"L":h["L"],"ratio":h["L"]/prev if prev else ""})
        plt.semilogy([z["L"] for z in res.history],label=method)
    plt.xlabel("Итерация k"); plt.ylabel("Длина интервала Lk"); plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(OUT/"lengths.png",dpi=160); plt.close()
    for method in methods:
        rows=[r for r in allrows if r["method"]==method and r["ratio"]!=""]
        plt.plot([r["k"] for r in rows],[r["ratio"] for r in rows],".-",label=method)
    plt.xlabel("Итерация k"); plt.ylabel("L(k+1)/L(k)"); plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(OUT/"ratios.png",dpi=160); plt.close()
    write_csv(OUT/"length_history.csv",allrows)

def main():
    # Задание 3
    experiment_lengths()

    # Задание 4.2: точность
    methods=["grid","dichotomy","golden","fibonacci"]
    rows=[]
    for name,f in funcs().items():
        lo,hi,dist=minset_info(name)
        for eps in (1e-2,1e-4,1e-6):
            for method in methods:
                res=run_search(f,-2,2,eps,method,delta=eps)
                fstar=min(f(-2.0),f(2.0),f(0.37)) if name!="f6" else 0.0
                # Если сетка превысила лимит, численный ответ не выдаётся:
                # в таблице остаются только стоимость старта, исходный интервал
                # и теоретическое число требуемых узлов.
                exceeded = method=="grid" and res.reason.startswith("превышен лимит")
                ex="" if exceeded else dist(res.x)
                ef="" if exceeded else res.fx-fstar
                rows.append({"function":name,"method":method,"eps":eps,"Nf":res.nf,
                    "L":res.length,"xhat":"" if exceeded else res.x,"Ex":ex,"Ef":ef,"stop":res.reason,
                    "grid_theoretical_nodes":math.ceil(4/eps)+1 if method=="grid" else ""})
    write_csv(OUT/"accuracy.csv",rows)

    # f0 и граничный минимум
    special=[]
    for name,f in [("f0",lambda x:1.0),("boundary",(lambda x:(x-2)**2))]:
        for method in methods:
            r=run_search(f,-2,2,1e-4,method,delta=1e-4)
            special.append({"function":name,"method":method,"Nf":r.nf,"L":r.length,"xhat":r.x,"fx":r.fx,"stop":r.reason})
    write_csv(OUT/"special.csv",special)

    # Задание 4.3: общий бюджет
    budgets=[]
    for name,f in [("f3",funcs()["f3"]),("f6",funcs()["f6"])]:
        lo,hi,dist=minset_info(name)
        for N in (10,20,40):
            for method in methods:
                r=run_search(f,-2,2,eps=1e-12,method=method,budget=N,delta=1e-12)
                budgets.append({"function":name,"method":method,"budget":N,"Nf":r.nf,
                    "L":r.length,"xhat":r.x,"Ex":dist(r.x),"Ef":r.fx,"stop":r.reason})
    write_csv(OUT/"budgets.csv",budgets)

    # Графики Nf и ошибок от затрат
    for name in funcs():
        rr=[r for r in rows if r["function"]==name]
        for method in methods:
            q=[r for r in rr if r["method"]==method]
            plt.loglog([r["eps"] for r in q],[r["Nf"] for r in q],".-",label=method)
        plt.xlabel("Требуемая eps_x"); plt.ylabel("Число вычислений Nf"); plt.legend(); plt.grid(True,which="both")
        plt.tight_layout(); plt.savefig(OUT/f"cost_{name}.png",dpi=140); plt.close()
    for name in ("f3","f6"):
        for metric in ("Ex","Ef","L"):
            for method in methods:
                q=[r for r in budgets if r["function"]==name and r["method"]==method]
                plt.loglog([r["Nf"] for r in q],[max(r[metric],1e-18) for r in q],".-",label=method)
            plt.xlabel("Nf"); plt.ylabel(metric); plt.legend(); plt.grid(True,which="both")
            plt.tight_layout(); plt.savefig(OUT/f"budget_{name}_{metric}.png",dpi=140); plt.close()

    # Задание 5: функция с двумя впадинами
    g=lambda x:min((x-1.2)**2,(x+0.8)**2+0.15)
    gx=np.linspace(-2,2,1000)
    plt.plot(gx,[g(x) for x in gx]); plt.xlabel("x"); plt.ylabel("g(x)"); plt.grid(True); plt.tight_layout()
    plt.savefig(OUT/"nonunimodal.png",dpi=160); plt.close()
    nonuni=[]
    for interval in [(-2,2),(0.5,2)]:
        for method in methods:
            r=run_search(g,*interval,eps=1e-4,method=method,delta=1e-4)
            nonuni.append({"interval":str(interval),"method":method,"Nf":r.nf,"L":r.length,
                "xhat":r.x,"Ex_to_1.2":abs(r.x-1.2),"Ef":r.fx,"stop":r.reason})
    write_csv(OUT/"nonunimodal.csv",nonuni)

    # Задание 6: масштабирование для золотого сечения
    scale=[]
    base=lambda x:(x-0.37)**2
    for A in (1e-12,1.0,1e12):
        for B in (0.0,1e16):
            r=run_search(lambda x,A=A,B=B:A*base(x)+B,-2,2,1e-6,"golden")
            scale.append({"A":A,"B":B,"Nf":r.nf,"L":r.length,"xhat":r.x,
                          "base_f_at_x":base(r.x),"scaled_value":r.fx,"stop":r.reason})
    write_csv(OUT/"scaling.csv",scale)

    # Задание 7: Brent vs golden
    br=[]
    for name in ("f3","f4","f5"):
        f=funcs()[name]
        for eps in (1e-4,1e-6):
            for method in ("golden","brent"):
                r=run_search(f,-2,2,eps,method)
                br.append({"function":name,"eps":eps,"method":method,"Nf":r.nf,
                    "L":r.length,"xhat":r.x,"Ex":abs(r.x-0.37),"Ef":r.fx,
                    "stop":r.reason,"parabolic_steps":sum(h.get("step")=="парабола" for h in r.history)})
    write_csv(OUT/"brent.csv",br)

    print("Готово. CSV и графики сохранены в",OUT.resolve())
    for fn in ("accuracy.csv","budgets.csv","nonunimodal.csv","scaling.csv","brent.csv"):
        print("\\n"+fn)
        with open(OUT/fn,encoding="utf-8-sig") as f:
            print("".join(f.readlines()[:8]))

if __name__=="__main__":
    main()
