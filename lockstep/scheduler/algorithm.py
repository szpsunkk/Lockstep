import itertools
import random


def schedule_cost(choice, order, w):
    t, cost = (0.0, 0.0)
    for i in order:
        p, q = choice[i]
        t += p
        cost += w[i] * (t + q)
    for i, (p, q) in enumerate(choice):
        if p == 0:
            cost += w[i] * q
    return cost


def brute_force(cands, w):
    best = float("inf")
    for choice in itertools.product(*cands):
        hub = [i for i, (p, _) in enumerate(choice) if p > 0]
        for order in itertools.permutations(hub):
            best = min(best, schedule_cost(choice, order, w))
    return best


def algorithm1(cands, w):
    n = len(cands)
    hub = [(i, p, q) for i in range(n) for p, q in cands[i] if p > 0]
    hub.sort(key=lambda c: c[1] / w[c[0]], reverse=True)
    inf = float("inf")
    F = [inf] * (1 << n)
    F[0] = 0.0
    par = [None] * (1 << n)
    W = [sum((w[i] for i in range(n) if D >> i & 1)) for D in range(1 << n)]
    for i, p, q in hub:
        for D in range(1 << n):
            if D >> i & 1 or F[D] == inf:
                continue
            c = F[D] + p * (w[i] + W[D]) + w[i] * q
            E = D | 1 << i
            if c < F[E]:
                F[E], par[E] = (c, (D, i, (p, q)))
    best_local = [min((q for p, q in cands[i] if p == 0), default=inf) for i in range(n)]
    G = [
        F[D] + sum((w[i] * best_local[i] for i in range(n) if not D >> i & 1))
        for D in range(1 << n)
    ]
    D_star = min(range(1 << n), key=lambda D: G[D])
    choice = [None] * n
    D = D_star
    while D:
        D_prev, i, cand = par[D]
        choice[i] = cand
        D = D_prev
    for i in range(n):
        if choice[i] is None:
            choice[i] = (0, best_local[i])
    order = sorted((i for i in range(n) if choice[i][0] > 0), key=lambda i: choice[i][0] / w[i])
    return (choice, order, G[D_star])


def random_instance(rng, n):
    cands = []
    for _ in range(n):
        c = [
            (rng.choice([1, 2, 3, 5, 8]) * rng.random(), rng.random() * 4)
            for _ in range(rng.randint(1, 3))
        ]
        if rng.random() < 0.8:
            c.append((0, rng.random() * 12))
        cands.append(c)
    w = [rng.choice([1, 2, 3]) for _ in range(n)]
    return (cands, w)


def check_algorithm1(trials=3000, seed=1):
    rng = random.Random(seed)
    worst = 0.0
    for _ in range(trials):
        cands, w = random_instance(rng, rng.randint(1, 5))
        opt = brute_force(cands, w)
        choice, order, table = algorithm1(cands, w)
        got = schedule_cost(choice, order, w)
        assert abs(got - opt) <= 1e-09 * max(1.0, opt), (cands, w, got, opt)
        assert got <= table + 1e-09, (got, table)
        worst = max(worst, abs(got - opt))
    print(f"Algorithm 1 matched brute force on {trials} random instances (max gap {worst:.2e})")


def check_partition_cost(trials=500, seed=2):
    rng = random.Random(seed)
    for _ in range(trials):
        n = rng.randint(1, 7)
        a = [rng.randint(1, 9) for _ in range(n)]
        if sum(a) % 2:
            a[0] += 1
        A = sum(a) // 2
        for mask in range(1 << n):
            H = [i for i in range(n) if mask >> i & 1]
            choice = [(a[i], 0) if i in H else (0, a[i] / 2 + A) for i in range(n)]
            cost = schedule_cost(choice, H, a)
            P = sum((a[i] for i in H))
            formula = 0.5 * (P - A) ** 2 + 0.5 * sum((x * x for x in a)) + 1.5 * A * A
            assert abs(cost - formula) < 1e-09, (a, H, cost, formula)
    print(f"Partition construction cost formula holds on {trials} random instances")


def pipelined_finish(jobs, t_gpu=0.0, t_link=0.0):
    done = []
    for chunks in jobs:
        for g, x in chunks:
            t_gpu += g
            t_link = max(t_link, t_gpu) + x
        done.append(t_link)
    return done


def check_single_queue_conservative(trials=3000, seed=3):
    rng = random.Random(seed)
    for _ in range(trials):
        jobs = [
            [
                (rng.random() * rng.choice([0.1, 1, 3]), rng.random() * rng.choice([0.1, 1, 3]))
                for _ in range(rng.randint(1, 6))
            ]
            for _ in range(rng.randint(1, 6))
        ]
        p = [pipelined_finish([chunks])[0] for chunks in jobs]
        single_queue = list(itertools.accumulate(p))
        overlapped = pipelined_finish(jobs)
        for got, bound in zip(overlapped, single_queue):
            assert got <= bound + 1e-09, (jobs, overlapped, single_queue)
    print(
        f"Overlapping hub jobs never finished a job later than the single queue on {trials} instances"
    )
