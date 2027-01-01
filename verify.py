#!/usr/bin/env python3
"""Exact finite checks for the infinite-round LOCC construction.

Run with Python 3.8 or later. All computations use the standard library.
No dense global Choi matrix is needed. Large blocks are stored through local
Gram data and scalars. The program never attempts a general membership test.
"""
import os
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import ceil, isqrt, prod

os.environ["OMP_NUM_THREADS"] = "1"

Z, ONE, HALF = F(0), F(1), F(1, 2)
tests = 0


def check(value, why):
    global tests
    if not value:
        raise AssertionError(why)
    tests += 1


def add(a, b):
    if len(a) != len(b):
        raise ValueError("length")
    return tuple(x+y for x, y in zip(a, b))


def mul(c, a):
    return tuple(c*x for x in a)


def sub(a, b):
    return add(a, mul(-1, b))


def tensor(a, b):
    return tuple(x*y for x in a for y in b)


def basis(n, i):
    return tuple(F(i == k) for k in range(n))


def uniform(n):
    return (F(1, n),)*n


def mean(rows):
    it = iter(rows)
    c, x = next(it)
    s = mul(c, x)
    for c, x in it:
        s = add(s, mul(c, x))
    return s


def matrix(n, fun):
    return tuple(tuple(F(fun(i, j)) for j in range(n)) for i in range(n))


def eye(n):
    return matrix(n, lambda i, j: int(i == j))


def bilinear(a, b):
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise ValueError("incompatible matrix sizes")
    return sum(x*y for row, other in zip(a, b) for x, y in zip(row, other))


def trace(a):
    return sum(a[i][i] for i in range(len(a)))


@lru_cache(None)
def four(x):
    """Descending greedy search with backtracking, exact for every nonnegative rational."""
    x = F(x)
    if x < 0:
        raise ValueError("negative pivot")
    if not x:
        return (Z,)*4
    num = x.numerator*x.denominator
    factor = ONE/x.denominator
    while num % 4 == 0:
        num //= 4
        factor *= 2
    # Enumerate descending decompositions by the total shortfall of the
    # first two terms from their greedy choices. The third loop is small
    # for near-greedy trials. No table of pair sums is stored.
    a0 = isqrt(num)
    for gap in range(2*a0+1):
        for da in range(min(gap, a0)+1):
            a = a0-da
            rem = num-a*a
            b = isqrt(rem)-(gap-da)
            if b < 0:
                continue
            last = rem-b*b
            for c in range(isqrt(last), -1, -1):
                d = isqrt(last-c*c)
                if c*c+d*d == last:
                    return mul(factor, (a, b, c, d))
    raise AssertionError("four squares")


@lru_cache(None)
def gram(e):
    """Rational 4r by r factor for the real symmetric matrices in the fixture."""
    r = len(e)
    rest, rows = e, []
    for i in range(r):
        v = rest[i]
        if v[i] < 0 or (not v[i] and any(v)):
            raise ValueError("not positive semidefinite")
        u = mul(ONE/v[i], v) if v[i] else (Z,)*r
        rows.extend(mul(w, u) for w in four(v[i]))
        rest = matrix(r, lambda j, k: rest[j][k]-v[j]*u[k])
    check(len(rows) == 4*r and all(type(v) is F for row in rows for v in row),
          "rational Gram size")
    check(matrix(r, lambda i, j: sum(row[i]*row[j] for row in rows)) == e,
          "L^T L")
    return tuple(rows)


def point_purification(diag):
    # Distinct output index for each reference basis value.
    check(sum(diag) == 1 and min(diag) > 0, "point reference")
    local = tuple(four(x) for x in diag)
    check(tuple(sum(a*a for a in v) for v in local) == diag, "rational purification")
    return local


def encode(counter):
    return tuple(y for c in counter for y in (F(1, 2**c), F(1, 4**c)))


def vertices(bounds):
    return product(*(tuple(dict.fromkeys((a, b))) for a, b in bounds))


def interpolate(bounds, z):
    if len(bounds) != len(z):
        raise ValueError("incorrect box dimension")
    check(all(a <= x <= b for (a, b), x in zip(bounds, z)), "true guard")
    out = []
    for v in vertices(bounds):
        w = ONE
        for a_b, x, y in zip(bounds, z, v):
            a, b = a_b
            if a != b:
                w *= (x-a)/(b-a) if y == b else (b-x)/(b-a)
        if w:
            out.append((w, v))
    check(sum(w for w, _ in out) == 1 and mean(out) == z, "box interpolation")
    return out


class Coordinates:
    def __init__(self, origin, n, apex):
        self.origin = origin
        self.size = len(origin)
        self.scale = 2*self.size**2*(2*n+10)
        self.root = (apex,)+mul(1-apex, uniform(self.size))

    def gamma(self, a):
        d = self.size
        if len(a) != d:
            raise ValueError("incorrect payload dimension")
        # Drop the initial tag's mass (or vertex zero on Bob's side).
        t = tuple(F(1, d)+(a[i]-self.origin[i])/self.scale for i in range(1, d))
        return t+(1-sum(t),)

    def diag(self, full):
        d = self.size+1
        if len(full) != d:
            raise ValueError("incorrect simplex dimension")
        return tuple((2+x-y)/(2*d) for x, y in zip(full, self.root))

    def payload(self, a):
        return self.diag((Z,)+self.gamma(a))


UNIT = (Z, ONE)
FIFTH, QUARTER = F(1, 5), F(1, 4)
ZERO7 = (Z,)*7


def pos(m, i=0, a=Z, b=Z, c=Z):
    y = [Z]*6
    for j, v in enumerate((a, b, c)):
        y[(i+j) % 6] = F(v)
    return (F(m), *y)


def terminal_cycle():
    rows = [pos(0, i, 1, v, -2) for i in range(6) for v in UNIT]
    rows += [pos(0, i, a, b) for i in range(6)
             for a, b in product((QUARTER, ONE), repeat=2)]
    rows += [pos(0, 1, -1), pos(1, 0, 1, -1), pos(1), pos(1, 1, 1)]
    check(len(rows) == len(set(rows)) == 40, "guard alphabet")
    return tuple(rows)


T = terminal_cycle()


def barriers(x):
    xx = tuple(x) * 2
    return tuple(v for i in range(6) for v in (
        abs(x[i]*xx[i+3]), max(Z, -x[i])*abs(xx[i+1]),
        max(Z, x[i])*max(Z, -xx[i+1]-2*x[i-1])))


def cycle_joint(row):
    m, *x = row
    return tensor((ONE, m, *x[::2]), (ONE, *x[1::2]))


def zero_control():
    for m, *x in T:
        if m == 0:
            check(not any(barriers(x)), "zero-marker separate convex tests")
            if not any(x[::2]) or not any(x[1::2]):
                check(sum(x) == -1, "axis terminal strictly negative sum")
    # Finite sign stress test. For each nonzero frozen side, exhibit a
    # functional strictly positive on every admissible nonzero moving side.
    grid = (-2, -1, 0, 1, 2)
    for x in product(grid, repeat=6):
        if any(barriers(x)):
            continue
        for parity in range(2):
            if not any(x[parity::2]) or not any(x[1-parity::2]):
                continue
            i = next(j for j in range(parity, 6, 2) if x[j])
            prev, nxt = x[i-1], x[(i+1) % 6]
            check(x[(i+3) % 6] == 0 and prev >= 0 and 3*prev+nxt > 0,
                  "one-sided pointed cone at a nonzero coordinate")
    # Independent qualitative control. The quantitative proof uses growth().
    # Dropping the third barrier permits a spurious negative successor.
    bad = pos(0, 0, ONE, -ONE)[1:]
    check(any(barriers(bad)[2::3]) and not any(barriers(bad)[::3]+barriers(bad)[1::3]),
          "third barrier detects a false split")
    check(not any(barriers(ZERO7[1:])), "zero is invisible to separate tests alone")


def split(root, children, actor):
    check(sum(w for w, _ in children) == 1 and min(w for w, _ in children) >= 0,
          "guard conditional probabilities")
    check(mean(children) == root, "guard split mean")
    inactive = (2, 4, 6) if actor == 0 else (0, 1, 3, 5)
    check(all(root[j] == leaf[j] for _, leaf in children for j in inactive),
          "one coordinate block at a time")


@lru_cache(None)
def guard(t):
    """Construct the finite law in the strict positivity lemma, including all splits."""
    check(0 < t <= FIFTH, "strict guard input")
    root = pos(t, 0, t)
    s = t/(1-t)
    lo, hi = pos(t, 0, t, -1), pos(t, 0, t, s)
    split(root, [(t, lo), (1-t, hi)], 1)
    neg = [(t, pos(1, 0, 1, -1)), (1-t, pos(0, 1, -1))]
    split(lo, neg, 0)
    one, live = pos(1, 1, s), pos(0, 0, s, s)
    split(hi, [(t, one), (1-t, live)], 0)
    special = [(1-s, pos(1)), (s, pos(1, 1, 1))]
    split(one, special, 1)
    law = [(t*w, x) for w, x in neg]+[((1-t)*t*w, x) for w, x in special]
    mass = (1-t)**2
    i, a, b = 0, s, s
    while min(a, b) < QUARTER:
        check(a < QUARTER, "advance the smaller adjacent coordinate")
        grown = 2*a/(1-a)
        test = pos(0, i, 1, b, -2)
        nxt = pos(0, i+1, b, grown)
        split(live, [(a, test), (1-a, nxt)], i % 2)
        ends = [(1-b, pos(0, i, 1, 0, -2)), (b, pos(0, i, 1, 1, -2))]
        split(test, ends, 1-i % 2)
        law.extend((mass*a*w, x) for w, x in ends)
        mass *= 1-a
        i, a, b, live = (i+1) % 6, b, grown, nxt
    ca = [((ONE-a)/(ONE-QUARTER), QUARTER), ((a-QUARTER)/(ONE-QUARTER), ONE)]
    cb = [((ONE-b)/(ONE-QUARTER), QUARTER), ((b-QUARTER)/(ONE-QUARTER), ONE)]
    split(live, [(w, pos(0, i, v, b)) for w, v in ca], i % 2)
    for w, v in ca:
        children = [(u, pos(0, i, v, z)) for u, z in cb]
        split(pos(0, i, v, b), children, 1-i % 2)
        law.extend((w*u*mass, x) for u, x in children)
    check(all(x in T and w >= 0 for w, x in law) and sum(w for w, _ in law) == 1,
          "all guard leaves labeled")
    check(mean((w, cycle_joint(x)) for w, x in law) == cycle_joint(root),
          "guard full mixed moments")
    return tuple((w, x) for w, x in law if w)


def cycle_controls():
    zero_control()
    for k in [0, 1, 2, 3, 4, 7, 13, 32, 64, 127]:
        t = FIFTH / (2**k)
        guard(t)
        w = t
        for _ in range(k):
            check(0 < w <= HALF, "postponement legal")
            w *= 2
        check(w == FIFTH and w*8 > 1, "finite postponement bound")
    for t in (F(1, 7), F(7, 65), F(1, 9), F(11, 155)):
        guard(t)
    # Averages alone can see a valid zero-mean combination at the origin.
    # The growth estimate rules out splitting to it.
    law = []
    for i in range(6):
        law.append((F(1, 8), pos(0, i, 1, F(1, 3), -2)))
        law.append((F(1, 24), pos(0, i, 1, 1)))
    check(mean((w, cycle_joint(x)) for w, x in law) == cycle_joint(ZERO7),
          "zero-root signed and mixed moments can balance")
    # Replace the interpolated heads by actual terminal points.
    actual = [(F(2-v, 24), pos(0, i, 1, v, -2)) for i in range(6) for v in UNIT]
    actual += law[1::2]
    check(all(x in T for _, x in actual) and
          mean((w, cycle_joint(x)) for w, x in actual) == cycle_joint(ZERO7),
          "spurious balanced law uses genuine terminals")
    print("Guard: 40 terminals,", guard.cache_info().currsize,
          "positive inputs, sign grid and false zero-root law checked", flush=True)


class Fixture:
    """One counter. Choose k, count back down, start the next choice."""
    def __init__(self):
        self.r = 3
        # Real vertices 0=B, 1=U, 2=countdown. Last vertex = guard sink.
        instructions = [(0, 1, 'begin'), (1, 1, 'wait'), (1, 2, 'end'),
                        (2, 0, 'zero'), (2, 2, 'pos')]
        self.sink = 3+2*len(instructions)
        self.q = self.sink+1+3
        self.edges = [None]
        self.inc = defaultdict(list)
        self.inc[0].append(0)
        self.lookup = {}
        for j, (u, v, op) in enumerate(instructions):
            h = 3+2*j
            for src, dst, a in [(u, h, op), (h, h+1, 'relay'), (h+1, v, 'relay')]:
                f = len(self.edges)
                box = [UNIT, UNIT, UNIT]
                if a == 'begin':
                    box[2] = (Z, Z)
                    box.append((Z, FIFTH))
                if a == 'wait':
                    box[2] = (Z, HALF)
                if a == 'zero':
                    box[0] = (ONE, ONE)
                if a == 'pos':
                    box[0:2] = [(Z, HALF), (Z, QUARTER)]
                self.edges.append((src, dst, a, tuple(box)))
                self.lookup[src, a] = f
                self.inc[dst].append(f)
        self.ell = len(self.edges)
        self.p = 5*(self.ell+1)
        self.mix = matrix(3, lambda i, j: F(i == j, 3))
        pairs = [frozenset((i, j)) for i, j, _, _ in self.edges[1:]]
        pairs.append(frozenset((0, self.sink)))
        check(all(len(a) == 2 for a in pairs) and len(set(pairs)) == self.ell,
              "simple graph without opposed edges")
        self.labels = {}
        self.make_labels()

    def P(self, h, z):
        xx, uu, w = z
        return self.block(h, (ONE, ONE, xx, uu, w))

    def block(self, h, data):
        return (Z,)*(5*h)+tuple(data)+(Z,)*(self.p-5*h-5)

    def D(self, t):
        return self.block(self.ell, (ONE, t, t, Z, Z))

    def bob(self, i):
        return basis(self.q, i)

    def G(self, key, sig):
        _, f, w = key
        return self.block(f, (ONE, 2*sig[1][1], 2*sig[1][2], 2*sig[2][2], w))

    def sigma(self, z):
        a, aa, _ = z
        check(aa == a*a and aa <= 1, "counter equality")
        s = (((1-aa)/2, Z, Z), (Z, HALF, a/2), (Z, a/2, aa/2))
        check(trace(s) == ONE, "supported edge extension")
        gram(s)
        return s

    def update(self, f, z):
        a, aa, w = z[:3]
        op = self.edges[f][2]
        if op == 'begin':
            return a, aa, z[3]
        if op == 'wait':
            return a/2, aa/4, w*2
        if op == 'end':
            return a, aa, Z
        if op == 'pos':
            return 2*a, 4*aa, w
        return a, aa, w

    def Q(self, h, f, data):
        doubled = mul(2, self.P(h, data[:3]))
        succ = self.P(f, self.update(f, data))
        if self.edges[f][2] == 'begin':
            succ = mul(HALF, add(succ, self.D(data[3])))
        return sub(doubled, succ)

    def make_labels(self):
        lab = self.labels
        for f, (i, j, op, box) in enumerate(self.edges[1:], 1):
            for h in self.inc[i]:
                for data in vertices(box):
                    lab['Q', h, f, data] = self.Q(h, f, data), self.bob(i)
            test_b = sub(mul(2, self.bob(i)), self.bob(j))
            for w in UNIT:
                key = ('G', f, w)
                lab[key] = self.G(key, self.mix), test_b
        test_b = sub(mul(2, self.bob(0)), self.bob(self.sink))
        for t in (Z, FIFTH):
            lab['D', t] = self.D(t), test_b
        for row in T:
            a = self.block(self.ell, (ONE, row[0], *row[1::2]))
            b = self.bob(self.sink)[:-3]+row[2::2]
            lab['T', row] = a, b
        for a, b in lab.values():
            check(sum(a[::5]) == sum(b[:-3]) == 1, "graph normalization")
            for h in range(self.ell+1):
                if not any(a[5*h:5*h+5]):
                    continue
                allowed = ((0,) if h == 0 else
                           ((0, self.sink) if h == self.ell else self.edges[h][:2]))
                check(all(k in allowed or v == 0 for k, v in enumerate(b[:-3])),
                      "tag incidence")
                check(h == self.ell or not any(b[-3:]), "odd-coordinate confinement")

    def lap(self, start_tag, k, stop_after_waits=False):
        """Contributions, tail probability, state after one choice or k delays."""
        steps = ['begin'] + ['wait']*k
        if not stop_after_waits:
            steps.extend(['end']+['pos']*k+['zero'])
        h, i, data = start_tag, 0, (ONE, ONE, Z)
        mass, records = ONE, []
        t = FIFTH/2**k
        for op, phase in product(steps, range(3)):
            action = op if phase == 0 else 'relay'
            f = self.lookup[i, action]
            _, j, _, box = self.edges[f]
            begin = action == 'begin'
            z = data+(t,) if begin else data
            qparts = interpolate(box, z)
            child = self.update(f, z)
            ca, cb = self.P(h, data), self.bob(i)
            qa = mean((w, self.labels['Q', h, f, u][0]) for w, u in qparts)
            check(qa == self.Q(h, f, z), "full list interpolation")
            for w, u in qparts:
                records.append((mass*w/2, ('Q', h, f, u), None))
            next_a = self.P(f, child)
            next_b = self.bob(j)
            test_b = self.labels['G', f, Z][1]
            sig = self.sigma(child)
            w2 = child[2]
            continuation = F(1, 8) if begin else QUARTER
            for prob, endpoint in [(1-w2, Z), (w2, ONE)]:
                if prob:
                    records.append((mass*continuation*prob, ('G', f, endpoint), sig))
            check(0 <= w2 <= 1 and mean((prob, self.G(('G', f, ep), sig))
                  for prob, ep in [(1-w2, Z), (w2, ONE)]) == next_a, "scalar interpolation")
            stopped = [(HALF, qa, cb), (continuation, next_a, next_b),
                       (continuation, next_a, test_b)]
            if begin:
                sib_a = self.D(t)
                end_b = self.bob(self.sink)
                edge_b = self.labels['D', Z][1]
                stopped.extend([(F(1, 8), sib_a, end_b), (F(1, 8), sib_a, edge_b)])
                for prob, endpoint in [(1-5*t, Z), (5*t, FIFTH)]:
                    if prob:
                        records.append((mass*prob/8, ('D', endpoint), None))
                for prob, terminal in guard(t):
                    records.append((mass*prob/8, ('T', terminal), None))
                check((5*t)*FIFTH == t and next_a[5*f+4] == sib_a[-4] == t,
                      "same scalar for program and strict test")
            check(mean((w, a) for w, a, _ in stopped) == ca, "exit Alice moment")
            check(mean((w, b) for w, _, b in stopped) == cb, "exit Bob moment")
            # For every non-base vertex preserve full conditional Alice moment.
            for index in ([j, self.sink] if begin else [j]):
                check(mean((w*b[index], a) for w, a, b in stopped) == (Z,)*self.p,
                      "matching stopped mixed moments")
            mass *= continuation
            h, i, data = f, j, child
        check(sum(w for w, _, _ in records)+mass == 1, "single lap mass conservation")
        check(mass == F(1, 2*4**(3*len(steps))), "exact ordinary tail")
        if stop_after_waits:
            check(i == 1 and data == encode([k])+(FIFTH,) and mass <= QUARTER**k,
                  "closure prefix with incomplete first choice")
        else:
            check(i == 0 and data == (ONE, ONE, Z), "returns to begin")
        return records, mass, h

    def periodic(self, k):
        first, rem, h = self.lap(0, k)
        period, ratio, after = self.lap(h, k)
        check(h == after and ratio == rem, "period verified")
        records = first+[(w*rem/(1-ratio), key, sig) for w, key, sig in period]
        check(sum(w for w, _, _ in records) == 1, "infinite law summed exactly")
        law = defaultdict(list)
        for w, key, sig in records:
            check(w > 0 and key in self.labels, "actual positive terminal")
            law[key].append((w, sig))
        return law

    def effects(self, key, A):
        r = self.r
        diag = {}
        for i in range(r):
            for j in range(i, r):
                vec = basis(r, i) if i == j else add(basis(r, i), basis(r, j))
                sig = matrix(r, lambda k, l: vec[k]*vec[l]/(1+(i != j)))
                diag[i, j] = A.payload(self.G(key, sig))

        def functional(k, i, j):
            if i == j:
                return diag[i, i][k]
            return diag[min(i, j), max(i, j)][k]-(diag[i, i][k]+diag[j, j][k])/2

        effects = [matrix(r, lambda i, j: functional(k, i, j)) for k in range(self.p+1)]
        for e in effects:
            gram(e)
        check(matrix(r, lambda i, j: sum(e[i][j] for e in effects)) == eye(r), "W isometry")
        return effects


def arm(u, a):
    return (u,)+mul(1-u, a)


def residual_psd(s):
    """For the fixture the only possible off-diagonal pair is (1,2)."""
    check(s[0][1] == s[1][0] == s[0][2] == s[2][0] == 0 and s[1][2] == s[2][1],
          "symmetric block form")
    check(trace(s) == 1 and min(s[i][i] for i in range(3)) > 0 and
          s[1][1]*s[2][2] > s[1][2]**2, "positive definite residual")


def channel():
    program = Fixture()
    labels = program.labels
    for k in (0, 1, 4, 17):
        program.lap(0, k, True)
    for k in (0, 1, 2, 5):
        program.periodic(k)
    law = program.periodic(3)
    r, p, q, count = program.r, program.p, program.q, len(labels)
    tau = F(1, 16*count*p*q)
    lam, rho = tau/(2*r), tau/(8*r)
    A = Coordinates(program.P(0, (ONE, ONE, Z)), 1, HALF)
    B = Coordinates(program.bob(0), 1, lam/2)
    check(A.diag(A.root) == uniform(p+1) and B.diag(B.root) == uniform(q+1),
          "maximally mixed roots")
    check((p+1, q+1, count, 2+count+q+p*q) == (86, 18, 224, 1688),
          "one-counter signature and flag count")
    print("Program: 5 periodic laws, 4 unfinished prefixes,", count, "graph labels", flush=True)
    R = uniform(p*q)
    ca, cb, effects = {}, {}, {}
    for key, (a, b) in labels.items():
        ca[key], cb[key] = A.gamma(a), B.gamma(b)
        check(min(ca[key]) >= F(1, 2*p) and min(cb[key]) >= F(1, 2*q), "simplex margin")
        point_purification(B.payload(b))
        if key[0] == 'G':
            ef = program.effects(key, A)
            effects[key] = ef
            check(tuple(bilinear(e, program.mix) for e in ef) == A.payload(a),
                  "projector marginal")
        else:
            point_purification(A.payload(a))
    check(len(effects) == 30, "two endpoint effects per ordinary edge")
    print("Channel: rational point factors and", len(effects), "range isometries", flush=True)
    # No dense global state or array of all corner tensors is allocated.
    # Group rows with the same Bob vector to compute sum_j a_j (x) b_j.
    def product_sum(rows):
        sums = defaultdict(lambda: (Z,)*p)
        for w, a, b in rows:
            sums[b] = add(sums[b], mul(w, a))
        return mean((ONE, tensor(a, b)) for b, a in sums.items())
    total = product_sum((tau, ca[j], cb[j]) for j in labels)
    budget = sub(total, mul(rho, R))
    U = tuple(sum(budget[k::q]) for k in range(q))
    S = sub(mul(1-lam, R), mul(2, budget))
    check(min(budget+U+S) > 0 and lam/2+rho+count*tau+sum(U)+sum(S) == 1, "flag weights")
    aa, bb = basis(p+1, 0), basis(q+1, 0)
    a_base, b_half = arm(Z, uniform(p)), arm(HALF, uniform(q))
    al = [arm(HALF, basis(p, l)) for l in range(p)]
    bk = [arm(Z, basis(q, k)) for k in range(q)]
    for v in [aa, a_base]+al:
        point_purification(A.diag(v))
    for v in [bb, b_half]+bk:
        point_purification(B.diag(v))
    # Assemble in full barycentric coordinates. Each S label only has
    # two nonzero entries. Convert all corner products to physical margins.
    raw = list(add(mul(lam/2, tensor(aa, b_half)), mul(rho, tensor(a_base, bb))))
    for k in range(q):
        raw[k+1] += U[k]
        for l in range(p):
            raw[k+1] += S[l*q+k]/2
            raw[(l+1)*(q+1)+k+1] += total[l*q+k]+S[l*q+k]/2
    check(tuple(raw) == tensor(A.root, B.root), "full flag tensor")
    # Apply the two affine maps columnwise to this tensor.
    a_cols = [A.diag(basis(p+1, i)) for i in range(p+1)]
    b_cols = [B.diag(basis(q+1, i)) for i in range(q+1)]
    first = [mean((raw[i*(q+1)+j], a_cols[i]) for i in range(p+1)) for j in range(q+1)]
    physical = tuple(v for l in range(p+1) for v in
                     mean((first[j][l], b_cols[j]) for j in range(q+1)))
    check(physical == uniform((p+1)*(q+1)), "joint Choi trace preservation")
    residual, used_law = [], []
    for key, (a, b) in labels.items():
        terms = law.get(key, [])
        weight = sum((w for w, _ in terms), Z)
        y = tau-rho*weight
        check(y >= 7*tau/8 > 0, "residual mass margin")
        if key in effects:
            used = matrix(r, lambda i, j: sum(w*s[i][j] for w, s in terms))
            sig = matrix(r, lambda i, j: (tau*program.mix[i][j]-rho*used[i][j])/y)
            residual_psd(sig)
            check(matrix(r, lambda i, j: y*sig[i][j]+rho*used[i][j])
                  == matrix(r, lambda i, j: tau*program.mix[i][j]), "edge block identity")
            a = program.G(key, sig)
            check(tuple(bilinear(e, sig) for e in effects[key]) == A.payload(a),
                  "exact residual reference")
            used_law.extend((w, A.gamma(program.G(key, s)), cb[key]) for w, s in terms)
        else:
            check(y+rho*weight == tau, "point block identity")
            used_law.append((weight, ca[key], cb[key]))
        residual.append((y, A.gamma(a), cb[key]))
    check(product_sum(used_law) == R, "graph mixed moments including the infinite tail")
    check(product_sum(residual) == budget, "residual tensor identity")
    s0 = sum(y for y, a, b in residual)
    keep = 2*s0*p*q/(1-lam)
    check(0 < keep < 1 and s0 == tau*count-rho, "thinning probability")
    uncaught = []
    u_run = (Z,)*q
    for y, a, b in residual:
        wa, wb = F(1, p), F(1, q)
        fa = mul(F(1, p-1), sub((ONE,)*p, a))
        fb = mul(F(1, q-1), sub((ONE,)*q, b))
        check(min(fa+fb) >= 0 and mean([(wa, a), (1-wa, fa)]) == uniform(p)
              and mean([(wb, b), (1-wb, fb)]) == uniform(q), "proposal means")
        for first_a, prob_a, pa in [(True, wa, a), (False, 1-wa, fa)]:
            for first_b, prob_b, pb in [(True, wb, b), (False, 1-wb, fb)]:
                prob = (1-lam)*y/s0*prob_a*prob_b
                if first_a and first_b:
                    check(prob*keep/2 == y, "exact residual weight")
                    u_run = add(u_run, mul(prob*keep/2, b))
                    prob *= 1-keep
                uncaught.append((prob, pa, pb))
    check(u_run == U and product_sum(uncaught) == S, "all fallback labels and masses")
    print("Channel: {} flags, input {} x {}, all residual and proposal identities".format(
        2+count+q+p*q, p+1, q+1), flush=True)


def variance_controls():
    # A wrong zero-branch mixture reproduces both raw moments of c=1.
    wrong = (F(1, 3), Z)
    check(mean([(QUARTER, (ONE, ONE)), (1-QUARTER, wrong)]) == (HALF, QUARTER),
          "counterfeit first and second moments")
    check(wrong[0] <= HALF and wrong[1] <= QUARTER, "legal positive-branch box")
    try:
        gram(((ONE, 2*wrong[0]), (2*wrong[0], 4*wrong[1])))
    except ValueError:
        check(True, "PSD test rejects false successor")
    else:
        raise AssertionError("indefinite test accepted")
    vals = (Z, QUARTER, HALF, ONE)
    for x, y, p in product(vals, repeat=3):
        for a, b in product((Z, F(1, 16)), repeat=2):
            avg = p*x+(1-p)*y
            d = p*(x*x+a)+(1-p)*(y*y+b)-avg*avg
            check(d == p*(a+(x-avg)**2)+(1-p)*(b+(y-avg)**2) and d >= 0,
                  "variance decomposition")
            if not d:
                check((not p or (not a and x == avg)) and
                      (p == 1 or (not b and y == avg)), "equality forces both counters")
    for alpha, zeta in [(ONE, HALF), (Z, ONE), (Z, Z), (ONE, Z), (HALF, Z)]:
        check(alpha*(zeta-HALF) <= 0, "first flag selector")
    # The two cut masses agree, but the data need not. The mixed moment detects it.
    check(F(1, 8)*HALF-F(1, 8)*ONE != 0, "test and crossing cannot fake equal means")


def quantitative_controls():
    c = F(35, 32)
    check(2*c*(1-F(3, 3)+F(3, 5)-F(1, 7)) == 1, "kernel normalization")
    check((2*c)**2 < 100 and 2*c*(6+F(36, 3)+F(30, 5)) < 100, "Hessian constants")
    for dims in ((1,), (1, 1), (2, 2), (2, 7, 3), (86, 18), (5, 2, 3, 8, 1)):
        k, D, d = len(dims), prod(dims), max(dims)
        m = max(1, d*d-1)
        for eps in (F(1, 10), F(1, 1024), F(8), F(1, 3**63)):
            eta = min(ONE, eps/(2*D))
            t = eta/(4*k)
            h = t/(2*d*m)
            n = ceil(200*k*m/(eta*h*h))
            K = 100*m/(n*h*h)
            check(h*h*m <= (t/(2*d))**2 and D*k*(K+2*t) <= eps/2,
                  "noise margin and round approximation")
            check(n+k-1 >= k and D*eta <= eps/2, "bracket width")
    # Identity-flag threshold. Bracket the minimum from both sides.
    for a in (F(1, 256), HALF, ONE, F(4, 3), F(7, 4), F(99, 50)):
        h = 2
        while 2*(1-F(1, h)) <= a:
            h += 1
        p = a/(2*(1-F(1, h)))
        check(0 < p < 1 and p*(1-F(1, h)+(h-1)*F(1, h)) == a,
              "classically correlated substitute eigenvalues")
        for s in [p, p/2, (p+1)/2] + [F(j, 64) for j in range(65)]:
            lb = abs(p-s)+p+s-2*s/h
            check((lb == a if s == p else lb > a), "identity-flag unique minimum")
            check(lb-a == (2*(p-s)/h if s <= p else 2*(s-p)*(1-F(1, h))),
                  "threshold one-sided slopes")
        for n in (1, 2, 5, 20):
            check(sum((1-p)*p**j for j in range(n))+p**n == 1, "retry mass")
    # Cost lemma and tail inversion, on an exactly geometric stopping law.
    for cost in (lambda n: F(n), lambda n: F(3, 2)**n,
                 lambda n: F(sum(2**j < n for j in range(1, n+1)))):
        prev = Z
        for n in range(1, 21):
            live = QUARTER**n
            stopped = sum(3*QUARTER**j for j in range(1, n+1))
            expected = sum(3*QUARTER**j*cost(j) for j in range(1, n+1))+live*cost(n)
            check(stopped+live == 1 and expected >= prev and live*cost(n) <= expected,
                  "truncated costs and residual bound")
            prev = expected
    for j in range(1, 9):
        check(QUARTER**(2**j) <= HALF**j, "computable schedule")
    check(sum(QUARTER**(2**j) for j in range(1, 9)) < 1,
          "deadline-count penalty")
    print("Controls: variance, 24 multipartite moduli, 6 thresholds and costs", flush=True)


def ring_controls():
    # Restricted-growth strings enumerate partitions without permuting groups.
    def partitions(n, part=(0,)):
        if len(part) == n:
            yield part
        else:
            for k in range(max(part)+2):
                yield from partitions(n, part+(k,))

    checked = 0
    for k, bell in enumerate((2, 5, 15, 52, 203, 877, 4140), 2):
        count = 0
        for grouping in partitions(k):
            count += 1
            if max(grouping) == 0:
                continue
            crossings = [(i, (i+1) % k) for i in range(k)
                         if grouping[i] != grouping[(i+1) % k]]
            check(len(crossings) >= 2 and
                  set(grouping[i] for i, _ in crossings) == set(grouping),
                  "every group has an outgoing crossing port")
            checked += 1
        check(count == bell, "partition count")
    print("Ring: {} nontrivial partitions for 2 through 8 parties".format(checked), flush=True)


def rank(rows):
    """Exact elimination on a small rectangular array."""
    rows = list(rows)
    k = 0
    for j in range(len(rows[0])):
        indices = [i for i in range(k, len(rows)) if rows[i][j]]
        if not indices:
            continue
        i = indices[0]
        rows[k], rows[i] = rows[i], rows[k]
        pivot = mul(ONE/rows[k][j], rows[k])
        for i in range(k+1, len(rows)):
            rows[i] = sub(rows[i], mul(rows[i][j], pivot))
        k += 1
    return k


def small_channel():
    """Exact complex arithmetic using pairs of rationals. Local basis is (ref, out)."""
    q = F(3, 4)
    zero, one = (Z, Z), (ONE, Z)

    def plus(z, w):
        return z[0]+w[0], z[1]+w[1]

    def times(z, w):
        return z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0]

    def scale(t, z):
        return t*z[0], t*z[1]

    def outer(z, w):
        return times(z, (w[0], -w[1]))

    for dim in (2, 3):
        # Sparse coordinates of the four local vectors before applying H.
        if dim == 2:
            e = [{(0, 0): one}, {(0, 0): (Z, F(4, 3)), (0, 1): (F(7, 3), Z)},
                 {(1, 1): (F(1, 3), Z)}, {(1, 0): (F(37, 260), Z), (1, 1): (F(16, 260), Z)}]
            H = ((F(1, 5), F(-7, 5)), (Z, ONE))
            alpha2 = F(455, 16)
        else:
            e = [{(0, 0): one}, {(0, 1): (F(4, 3), Z)},
                 {(1, 2): (F(5, 3), Z)}, {(1, 1): (F(25, 16), Z)}]
            H = ((F(1, 5), Z), (Z, F(1, 5)))
            alpha2 = F(7)
        f = []
        for vec in e:
            col = defaultdict(lambda: zero)
            for (x, i), z in vec.items():
                for y in range(2):
                    if H[y][x]:
                        col[y, i] = plus(col[y, i], scale(H[y][x], z))
            f.append(col)
        # Each generator has entries polynomial in s. Add all outer products
        # in the physical basis, summing geometric series monomial by monomial.
        J = defaultdict(lambda: zero)
        def add_block(vec, weight, series):
            for (a, b, h), z in vec.items():
                for (c, d, k), w in vec.items():
                    den = 1-q**(h+k) if series else ONE
                    val = scale(weight/den, outer(z, w))
                    J[a, b, c, d] = plus(J[a, b, c, d], val)

        def gen(swapped):
            vec = defaultdict(lambda: zero)
            for i, j in product(range(2), range(3)):
                for a, z in f[3*i].items():
                    for b, w in f[j].items():
                        key = (b, a, i+j+1) if swapped else (a, b, i+j+1)
                        val = scale(q**j if swapped else ONE, times(z, w))
                        vec[key] = plus(vec[key], val)
            return vec

        def marginal(vec):
            m = defaultdict(lambda: zero)
            for (i, a), z in vec.items():
                for (j, b), w in vec.items():
                    if a == b:
                        m[i, j] = plus(m[i, j], outer(z, w))
            return m

        def local(s, live):
            vec = defaultdict(lambda: zero)
            powers = [(0, 0), (1, 1), (2, 2)] if live else [(0, 1), (3, 2)]
            for i, k in powers:
                for a, z in f[i].items():
                    vec[a] = plus(vec[a], scale(s**k, z))
            return vec

        for k in (0, 1, 2, 7, 12, 32):
            s = q**k
            R, nxt = marginal(local(s, True)), marginal(local(q*s, True))
            diff = marginal(local(s, False))
            for ij in product(range(2), repeat=2):
                check(scale(9, R[ij]) == plus(scale(9, nxt[ij]), scale(alpha2, diff[ij])),
                      "unnormalized one-party split")
                if k == 0:
                    check(scale(9, R[ij]) == (one if ij[0] == ij[1] else zero),
                          "maximally mixed local root")
        def real_rank(rows):
            # Rank over Q(i) via the real representation of a complex matrix.
            top = [tuple(z[0] for z in row)+tuple(-z[1] for z in row) for row in rows]
            bottom = [tuple(z[1] for z in row)+tuple(z[0] for z in row) for row in rows]
            return rank(top+bottom)
        for swapped in (False, True):
            g = gen(swapped)
            support = sorted(set((a, b) for a, b, _ in g))
            check(real_rank([[g.get((a, b, j), zero) for j in range(1, 5)]
                             for a, b in support]) == 8, "four independent coefficient vectors")
            for s in (ONE, q, q**5):
                direct = defaultdict(lambda: zero)
                a, b = local(s, False), local(q*s if swapped else s, True)
                for ix, z in a.items():
                    for iy, w in b.items():
                        if swapped:
                            direct[iy, ix] = times(w, z)
                        else:
                            direct[ix, iy] = times(z, w)
                got = defaultdict(lambda: zero)
                for (ix, iy, j), z in g.items():
                    got[ix, iy] = plus(got[ix, iy], scale(s**j, z))
                check(all(got[j] == direct[j] for j in set(got) | set(direct)),
                      "direct physical prefix coefficient")
            add_block(g, 9*alpha2/4, True)
        norm2 = sum(outer(z, z)[0] for z in e[1].values())
        add_block({(a, b, 0): times(z, w) for a, z in e[1].items()
                   for b, w in e[1].items()}, (F(9, 50)/norm2)**2, False)
        ref = defaultdict(lambda: zero)
        for (a, b, c, d), z in J.items():
            if a[1] == c[1] and b[1] == d[1]:
                pair = (2*a[0]+b[0], 2*c[0]+d[0])
                ref[pair] = plus(ref[pair], z)
        check(all(ref[i, j] == (F(i == j, 4), Z) for i, j in product(range(4), repeat=2)),
              "full Choi partial trace")
        check(all(z[1] == 0 for z in J.values()) == (dim == 3), "coefficient field")
        occupied = sorted(set((a,b) for a,b,c,d in J))
        check(real_rank([[J[a,b,c,d] for c,d in occupied] for a,b in occupied]) == 16,
              "full Choi rank eight")
    print("Qubit inputs: two and three output levels, exact joint references and ranks", flush=True)


def growth(x):
    norms = [sum(map(abs, x[j::2])) for j in range(2)]
    penalty = Z
    for i, a in enumerate(x):
        form = 5*x[i-1]+x[(i+1) % 6] if a > 0 else x[i-1]
        penalty += abs(a)*max(0, norms[1-i % 2]-form)
    return prod(norms), penalty


def growth_controls():
    for m, *x in T:
        v, f = growth(x)
        check(f <= 2*m and 1+sum(x) <= 3*(v > 0)+2*m, "sink bound")
        check(not v or v >= F(1, 16), "positive terminal cost")
    grid = (-2, -1, 0, 1, 2)
    for x in product(grid, repeat=6):
        v, f = growth(x)
        for actor in range(2):
            # Two equiprobable moves with mean x, changing a whole triple.
            def move(sign):
                return tuple(a+sign*(j-2) if j % 2 == actor else a for j, a in enumerate(x))
            (v1, f1), (v2, f2) = growth(move(1)), growth(move(-1))
            check(2*f <= f1+f2 and v1+v2 <= 10*v+f1+f2, "cyclic form estimate")
    for k in (2, 4, 16, 256, 65536):
        m = k//4
        t = ONE/2**k
        balance = -t/4 + t/8 + t/8
        check(balance == 0 and 5**m*t <= (F(5, 16))**m, "wait and side budget")
        if k >= 16:
            check(5**m*t < F(1, 60), "forced tail constant")
    print("Cost: six-coordinate growth potential and forced waits", flush=True)



def thinning_controls():
    # A positive wait with zero scalar can coexist with the correct end.
    # The penalty is paid through the smaller starting mean t, not by
    # treating the positive crossing probability of the end as fixed.
    for k, loss in product((0, 2, 4, 16, 256), (0, 1, 7, 64, 513)):
        p = F(1, 2**loss)
        t = p*FIFTH/2**k
        scalar = t*2**k
        check(mean([(p, (FIFTH,)), (1-p, (Z,))]) == (scalar,),
              "one end and a zero-mean wait")
        check(t*2**k <= p and 1/t >= 2**(loss+k), "loss and forced waits share the budget")
        if p < 1:
            check(p/4 < QUARTER and (1-p)/4 > 0, "end crossing can lose mass")
        m = 0
        while 5**(2*(m+1))*t <= 1:
            m += 1
        check((5**m*t)**2 <= t and 5**(2*m+2)*t > 1, "tail at the logarithmic deadline")
        if t <= F(1, 3600):
            check(F(1, 30)-5**m*t >= F(1, 60), "positive conditional unfinished mass")
    for u, v in ((1, 2), (2, 3), (7, 8), (3, 7), (9, 10)):
        h, prev, total = 1, 0, 0
        for i in range(7):
            k = 2**h
            if prev:
                check(prev**v <= k**u < (2**u)*prev**v, "rational exponent rounding")
                check(k >= 2*prev and prev <= total < 2*prev, "stage growth")
            total += k
            h, prev = (v*h+u-1)//u, k
    print("Stages: variable end probabilities and rounded exponents", flush=True)


def check_sink():
    """The three labels of the extra sink, before local isometries."""
    q, d, s = F(3, 4), F(5, 4), HALF
    delta = ONE-q*q

    def B(t):
        return ONE+t*t+t**4

    def row(t):
        return B(t), t*t+t**4, t**4

    def block(t, swapped):
        # Both arrays use the two-dimensional factor first. The entries are
        # coefficient times t**degree. The exit probability includes delta*t*t.
        c = q if swapped else ONE
        data = [(d**i*c**j, i+j) for i, j in product(range(2), range(3))]
        def entry(i, j):
            a, l = data[i]
            b, k = data[j]
            h = 2+l+k
            return delta*a*b*t**h/((ONE-q**h)*B(s)**2)
        return matrix(6, entry)

    def local_stats(i):
        a, b = divmod(i, 3)
        return (ONE, ONE, a), (ONE, int(b > 0), int(b == 2))

    check(delta*d*d == ONE-q**4, "exit normalization")
    check(mul(ONE/B(s), row(s)) == (ONE, F(5, 21), F(1, 21)), "new sink root")
    totals = [Z]*9
    totals[0] = ONE/B(s)**2
    for swapped in (False, True):
        J = block(s, swapped)
        check(rank(J) == 4 and trace(J) > 0, "exit range rank")
        c = q if swapped else ONE
        for l in range(6):
            check(c*J[3][l] == d*J[1][l] and c*J[4][l] == d*J[2][l],
                  "joint range equations")
            a, b = local_stats(l)
            totals = add(totals, mul(J[l][l], tensor(b, a) if swapped else tensor(a, b)))
        for j in (0, 1, 2, 5, 24):
            t = s*q**j
            a, b = (ONE, d*t), (ONE, c*t, (c*t)**2)
            exit_row = (ONE+(d*t)**2, ONE+(d*t)**2, (d*t)**2)
            check(sub(row(t), row(q*t)) == mul(delta*t*t, exit_row), "local sink split")
            v = tensor(a, b)
            cur, nxt = block(t, swapped), block(q*t, swapped)
            check(all(cur[k][l]-nxt[k][l] == delta*t*t*v[k]*v[l]/B(s)**2
                      for k, l in product(range(6), repeat=2)), "exit matrix recursion")
    check(totals == mul(ONE/B(s)**2, tensor(row(s), row(s))), "all joint coordinate moments")
    check(totals[1]+totals[3] == F(10, 21) < 1 and ONE/B(s)**2 == F(256, 441),
          "forced origin and live mass")
    print("Extra sink: both rational blocks and all joint coordinate moments", flush=True)



def bell_controls():
    """Contract the Bell bra on O,B with a fresh pair on B,C, using real Paulis."""
    paulis = (eye(2), ((Z, ONE), (ONE, Z)), ((ONE, Z), (Z, -ONE)),
              ((Z, -ONE), (ONE, Z)))
    # Store sqrt(2) times each Bell vector. The B coordinate is the second index.
    vectors = [tuple(u[b][o] for o, b in product(range(2), repeat=2)) for u in paulis]
    check(matrix(4, lambda i, j: HALF*sum(v[i]*v[j] for v in vectors)) == eye(4),
          "normalized Bell projectors resolve the identity")
    for u, v in zip(paulis, vectors):
        # Kraus matrix from O to C before feedback. The two normalizations give 1/2.
        raw = matrix(2, lambda c, o: HALF*sum(v[2*o+b]*int(b == c) for b in range(2)))
        check(raw == matrix(2, lambda c, o: HALF*u[c][o]), "Bell contraction order")
        corrected = matrix(2, lambda i, j: sum(u[c][i]*raw[c][j] for c in range(2)))
        check(corrected == matrix(2, lambda i, j: HALF*int(i == j)),
              "transpose correction including XZ")
        for i, j in product(range(2), repeat=2):
            check(matrix(2, lambda a, b: corrected[a][i]*corrected[b][j]) ==
                  matrix(2, lambda a, b: QUARTER*int((a, b) == (i, j))),
                  "one quarter of each matrix unit, including coherences")
    # Public defaulting at a readout, including ties and zero-probability outcomes.
    laws = [(F(i, 4), F(j, 4), F(4-i-j, 4)) for i in range(5) for j in range(5-i)]
    for p, q in product(laws, repeat=2):
        a = p.index(max(p))
        err = ONE-sum(x*y for x, y in zip(p, q))
        check(p[a] >= 1-err and 1-p[a]*q[a] <= 2*err, "public choice bound")
    print("Bell readout: four local corrections, matrix units and public choices", flush=True)


def nine_answers():
    """Exact normalized reference blocks of the public qutrit example."""
    q, d = F(3, 4), F(5, 4)
    delta = ONE-q*q
    total = defaultdict(F)
    total[0, 0] = F(1, 9)
    check(rank(matrix(9, lambda i, j: total[i, j])) == 1, "origin block rank")
    for rev in (False, True):
        c = q if rev else ONE
        for r, s in product((-1, 1), repeat=2):
            out = defaultdict(F)
            for a, b, g in product((-1, 1), repeat=3):
                if (a*b, a*b*g) != (r, s):
                    continue
                rows = [(3*(i+1)+j, i+j, x*y)
                        for i, x in enumerate((ONE, a*d))
                        for j, y in enumerate((ONE, b*c, g*c*c))]
                for k, h, x in rows:
                    for l, m, y in rows:
                        out[k, l] += delta*x*y/(72*(ONE-q**(h+m+2)))
            for l in range(9):
                check(c*out[6, l] == r*d*out[4, l] and c*out[7, l] == s*d*out[5, l],
                      "signed range equations")
                check(all(out[k, l] == 0 for k in range(3)), "last two coordinates only")
            block = matrix(9, lambda k, l: out[k, l])
            check(block == tuple(zip(*block)) and trace(block) > 0, "symmetric exit block")
            check(rank(block) == 4, "public exit rank")
            for (k, l), x in out.items():
                if rev:
                    k, l = 3*(k%3)+k//3, 3*(l%3)+l//3
                total[k, l] += x
    check(all(total[k, l] == F(k == l, 9) for k, l in product(range(9), repeat=2)),
          "public measurement completeness")
    print("Qutrit measurement: ranks 1 and 4 (eight exits), signed ranges and normalization",
          flush=True)



def main():
    check(os.environ.get('OMP_NUM_THREADS') == '1', "single-thread run")
    small_channel()
    check_sink()
    bell_controls()
    nine_answers()
    growth_controls()
    thinning_controls()
    cycle_controls()
    variance_controls()
    quantitative_controls()
    ring_controls()
    channel()
    print("PASS | {} exact checks | {} square decompositions | {} Gram factors".format(
        tests, four.cache_info().currsize, gram.cache_info().currsize))
    print("Finite witnesses and rational identities only. See the paper for the infinite arguments.")


if __name__ == '__main__':
    main()

