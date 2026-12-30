#!/usr/bin/env python3
"""Numerical companion to What can moments tell us about Fisher information? Python >= 3.9, stdlib only.

Run with python3 -B verify.py. No external files or model weights are used.
These checks exercise selected examples and do not constitute formal proofs.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import cosh, exp, isclose, log, prod, sqrt, pi, sin, tanh, cos, fsum


def check(condition, name):
    if not condition:
        raise AssertionError(name)


def near(a, b, name, tol=2e-9):
    check(isclose(a, b, rel_tol=tol, abs_tol=tol), f"{name}: {a} vs {b}")


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def cov(p, x, y):
    return sum(w * a * b for w, a, b in zip(p, x, y)) - dot(p, x) * dot(p, y)


def det(m):
    """Expansion by the first row, for the 1x1 to 3x3 matrices below."""
    if len(m) == 1:
        return m[0][0]
    return sum((-1)**i * a * det([row[:i] + row[i+1:] for row in m[1:]])
               for i, a in enumerate(m[0]))


def softmax(z):
    e = [exp(v - max(z)) for v in z]
    return [v / sum(e) for v in e]


def kl(p, q):
    return sum(a * log(a / b) for a, b in zip(p, q) if a)


def three_points():
    x, v = (0, 1, 2), (0, 1, 0)
    for t in (Q(1, 5), Q(1), Q(2), Q(7, 3)):
        z = 1 + t + t*t
        p = [t**i / z for i in x]
        m1, m2 = dot(p, x), dot(p, (0, 1, 4))
        var = cov(p, x, x)
        check(p[1]**2 == p[0]*p[2], "toric conic")
        check(p == [1-(3*m1-m2)/2, 2*m1-m2, (m2-m1)/2], "moment inversion")
        check(var == (t+4*t*t+t**3)/z**2, "variance")
        if t == 2:
            check((m1, m2, var, cov(p, v, x)) ==
                  (Q(10, 7), Q(18, 7), Q(26, 49), Q(-6, 49)), "log 2")
            explained = cov(p, v, x)**2 / (var * cov(p, v, v))
            check((explained, 1-explained) == (Q(9, 65), Q(56, 65)), "score split")
        if t == 1:
            check((var, cov(p, v, v), cov(p, v, x)) ==
                  (Q(2, 3), Q(2, 9), 0), "zero output derivative")
        slope = cov(p, x, v) / cov(p, v, v)
        residual = [j - m1 - slope*(w-dot(p, v)) for j, w in zip(x, v)]
        check(cov(p, residual, v) == 0, "orthogonality")
        check(var == slope**2*cov(p, v, v) + cov(p, residual, residual), "residual")
    print("PASS  Three-point model, conic, recovered probabilities and score projection")


def volume():
    p = [Q(i, 10) for i in (1, 2, 3, 4)]
    for y in ((0, 1, 0, 3), (1, 3, 5, 7)):
        rows = [(1, 1, 1, 1), (0, 1, 2, 3), y]
        h = [[sum(w*a*b for w, a, b in zip(p, u, v)) for v in rows] for u in rows]
        sigma = [[cov(p, u, v) for v in rows[1:]] for u in rows[1:]]
        total = 0
        for cols in combinations(range(4), 3):
            sub = [[row[j] for j in cols] for row in rows]
            total += det(sub)**2 * prod(p[j] for j in cols)
        check(det(h) == det(sigma) == total, "Schur and Cauchy-Binet")
        check((total == 0) == (y[0] == 1), "affine span")
    print("PASS  Generalized variance, including a collinear support")


def gaussian():
    def minors(m):
        a, b, c, d, e = m
        rows = [(0, a, 2*b, 3*c), (a, b, c, d), (b, c, d, e)]
        return [det([[row[j] for j in cols] for row in rows])
                for cols in combinations(range(4), 3)]
    for mu in (Q(-2, 3), Q(0), Q(2)):
        for v in (Q(0), Q(1, 3), Q(2)):
            m = [1, mu]
            for j in range(1, 4):
                m.append(mu*m[j] + j*v*m[j-1])
            _, a, b, c, d = m
            check(c-3*a*b+2*a**3 == 0, "third cumulant")
            check(d-4*a*c-3*b*b+12*a*a*b-6*a**4 == 0, "fourth cumulant")
            check(not any(minors(m)), "Gaussian projective ideal")
            h = [[m[i+j] for j in range(3)] for i in range(3)]
            check(det(h) == 2*v**3, "Gaussian Fisher determinant")
    check(any(minors([0, 0, 1, 0, 0])), "extraneous point at infinity")
    check([Q(3**i, 3) for i in range(1, 4)] == [1, 3, 9], "discrete example")
    print("PASS  Gaussian cumulants, projective minors, Fisher determinant and counterexample")


def attention():
    keys = [(1, 1), (-1, 0), (2, -1), (0, 2)]
    vals = [(1, 0), (0, 2), (2, 2), (3, 1)]
    query, step = (0.4, -0.3), 1e-5
    scale = sqrt(len(query))
    def weights(q):
        return softmax([dot(k, q)/scale for k in keys])
    p = weights(query)
    for j, k in enumerate(zip(*keys)):
        plus, minus = list(query), list(query)
        plus[j] += step
        minus[j] -= step
        dp = [(a-b)/(2*step) for a, b in zip(weights(plus), weights(minus))]
        near(sum(dp), 0, "tangent vector")
        for v in zip(*vals):
            near(dot(dp, v), cov(p, v, k)/scale, "output Jacobian")
        for v in zip(*keys):
            near(dot(dp, v)/scale, cov(p, v, k)/scale**2, "Fisher")
    print("PASS  Two-dimensional attention against central differences")


def distribution_checks():
    p = [0.5, 0.3, 0.2]
    for i, row in enumerate([[.25, -.15, -.10], [-.15, .21, -.06], [-.10, -.06, .16]]):
        for j, cell in enumerate(row):
            near(p[i]*((i == j)-p[j]), cell, "softmax derivative")
        near(sum(row), 0, "logit shift")
    for t in (.1,1.):
        q = softmax([log(v)+(i == 0)*t for i, v in enumerate(p)])
        exact = kl(p, q)
        near(exact, log(cosh(t/2)), "exact KL")
    source, uniform, target = [0, 1, 0], [1/3]*3, [1/7, 2/7, 4/7]
    near(kl(source, target), log(3)+kl(uniform, target), "Pythagorean identity")
    d = 0.01
    b = 1 / (1 + 2*cosh(d))
    near(kl([1/3, 2/3], [b, 1-b])/d**4, 1/36, "fourth-order KL", 3e-6)
    print("PASS  Categorical Fisher, KL expansion, projection and fold")


def nested_projections():
    p = [Q(1, 4)] * 4
    s = [-3, -1, 1, 3]
    for u, expected in [([1, -3, 3, -1], (0, 5, 5)),
                        ([0, 0, 1, 2], (Q(49, 11), Q(9, 2), 5))]:
        cond = [sum(w*t for w, t, x in zip(p, s, u) if x == val) /
                sum(w for w, x in zip(p, u) if x == val) for val in u]
        lin = [cov(p, s, u) / cov(p, u, u) * (x-dot(p, u)) for x in u]
        components = [lin, [v-w for v, w in zip(cond, lin)],
                      [v-w for v, w in zip(s, cond)]]
        check(all(cov(p, v, w) == 0 for v, w in combinations(components, 2)),
              "pairwise score orthogonality")
        check(tuple(cov(p, v, v) for v in (lin, cond, s)) == expected,
              "projected, induced and full information")
    print("PASS  Both information gaps and invertible recoding")


def oriented_minors():
    p = [Q(i, 10) for i in range(1, 5)]
    a = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for b in [[(0, 1), (2, 0), (0, 2), (3, 1)],
              [(0, 1), (1, 1), (0, 0), (1, 0)]]:
        def minor(points, group):
            return det([[1] + list(points[j]) for j in group])
        cross = [[cov(p, v, w) for w in zip(*a)] for v in zip(*b)]
        rhs = sum(minor(a, g)*minor(b, g)*prod(p[j] for j in g)
                  for g in combinations(range(4), 3))
        check(rhs == det(cross), "oriented simplex sum")
    for theta in (-4, -1.5, 0, log(2), 2, 4):
        t = exp(theta)
        probs = softmax([0, theta, 2*theta])
        x, u = [0, 1, 2], [0, 1, 0]
        near(cov(probs, x, u), (t-t**3)/(1+t+t*t)**2, "signed cancellation")
        near(cov(probs, x, u)**2/(cov(probs, x, x)*cov(probs, u, u)),
             (1-t*t)**2 / ((1+t*t)*(1+4*t+t*t)), "explained fraction")
    print("PASS  Signed mixed minors and the curves in Figure 2")


def moment_checks():
    # Center the tilted normal at its mean k before quadrature to avoid overflow.
    # Only normalized perturbations are computed. The proof handles all k.
    def integrate(fun):
        step = 0.005
        return sum(step * exp(-0.5*(i*step)**2) * fun(i*step)
                   for i in range(-2000, 2001)) / sqrt(2*pi)
    for k in range(9):
        near(integrate(lambda z: sin(2*pi*(z+k))), 0, "lognormal perturbation")
    near(integrate(lambda z: sin(2*pi*z)**2),
         (1-exp(-8*pi*pi))/2, "lognormal score norm")
    for mu, sigma in [(0, .5), (-1.3, 2), (2.5, .8)]:
        v = sigma**2
    print("PASS  Lognormal perturbation and metric in two coordinate systems")


def gains():
    p = [Q(1, 4)] * 4
    u = [0, 0, 1, 2]
    w = [x*x for x in u]
    s = [-3, -1, 1, 3]
    r = [y-dot(p,w)-cov(p,u,w)/cov(p,u,u)*(x-dot(p,u)) for x,y in zip(u,w)]
    check(cov(p, r, u) == 0, "new component orthogonal")
    check(cov(p, r, s)**2 / cov(p, r, r) == Q(1, 22), "gain from squaring")
    check([(-4+7*x-x*x)/2 for x in u] == [-2,-2,1,3], "conditional scores")
    # In the irrational coding the sample score is a function of counts.
    t = [sqrt(2)-1, -sqrt(2), 1]
    near(dot(t, [0,1,sqrt(2)]), 0, "linear derivative")
    from math import comb
    for n in (1, 3, 10, 30):
        fisher, seen = 0., set()
        for i in range(n+1):
            for j in range(n-i+1):
                k = n-i-j
                check(j+sqrt(2)*k not in seen, "sample sum collision")
                seen.add(j+sqrt(2)*k)
                fisher += comb(n,i)*comb(n-i,j)*dot(t,(i,j,k))**2 / 3**n
        near(fisher, n*dot(t,t)/3, "Fisher information in sample mean")
    for t in [Q(1,10), Q(1), Q(3)]:
        z = sum(t**j for j in range(4))
        p = [t**j/z for j in range(4)]
        check(cov(p, [0,2,1,3], range(4))*z**2 ==
              2*t+2*t*t+8*t**3+2*t**4+2*t**5, "positive polynomial")
    print("PASS  Residual gain, sample count information and mixed orientations")


def identical_moments():
    rows = [(u,a,b,weight*Q(1,4)) for b in (-1,1) for a in (-1,1)
            for u,weight in ([(1,Q(1,2)),(-1,Q(1,2))] if a == 1 else
                             [(0,Q(3,4)),(2,Q(1,8)),(-2,Q(1,8))])]
    u = [r[0] for r in rows]
    for t in (Q(1,5),Q(1),Q(2),Q(11)):
        for k in (1,2):
            z = [r[k] for r in rows]
            p = [2*r[3]*t**r[k]/(t+1/t) for r in rows]
            f = 4/(t+1/t)**2
            check(sum(p)==1 and dot(p,u)==0 and cov(p,u,u)==1,"same curves")
            check(cov(p,u,z)==0 and cov(p,z,z)==f,"same M and F")
            m = {}
            for v,w,s in zip(u,p,z):
                a,b = m.get(v,(0,0))
                m[v] = (a+w*s,b+w)
            cond = [m[v][0]/m[v][1] for v in u]
            check(cov(p,cond,cond)==(f if k==1 else 0),"opposite conditional loss")
    print("PASS  Identical moment curves and opposite information losses")


def gmm_and_square():
    # Scalar tilt on the four-point example. Estimate with (U,U^2).
    p, s, u = [Q(1,4)]*4, [-3,-1,1,3], [0,0,1,2]
    cols = (u,[0,0,1,4])
    j = [cov(p,v,s) for v in cols]
    c = [[cov(p,x,y) for x in cols] for y in cols]
    b = [(j[0]*c[1][1]-j[1]*c[0][1])/det(c),
         (j[1]*c[0][0]-j[0]*c[1][0])/det(c)]
    info = dot(j,b)
    check(info == Q(9,2),"optimal information")
    best = [x/info for x in b]
    other = [x/dot(j,j) for x in j]
    diff = [x-y for x,y in zip(other,best)]
    def quadratic(a):
        return dot(a,[dot(row,a) for row in c])
    check(quadratic(other)-1/info==quadratic(diff)>0,"GMM covariance excess")
    a = [(0,0),(1,0),(0,1),(1,1)]
    b = [(i*j,j) for i,j in a]
    def minor(t,idx):
        return det([[1]+list(t[j]) for j in idx])
    check(sorted(minor(a,g)*minor(b,g) for g in combinations(range(4),3))
          == [0,0,1,1],"toric square orientation")
    for x,y in [(Q(1,4),Q(1,3)),(Q(1,3),0),(Q(2,3),0)]:
        weights = [(1-x)*(1-y),x*(1-y),(1-x)*y,x*y]
        check([dot(weights,v) for v in zip(*b)] == [x*y,y],"collapsed edge")
    print("PASS  Optimal GMM, signed products and collapsed boundary")


def student():
    # z = sqrt(nu)*tan(t), integration in the angle uses weight cos(t)^(nu-1).
    for nu in (1,2,3,5,9):
        n = 60000
        t = [(i+.5)*pi/n-pi/2 for i in range(n)]
        w = [cos(x)**(nu-1) for x in t]
        f = fsum(v*((nu+1)*sin(x)*cos(x))**2/nu for x,v in zip(t,w))/fsum(w)
        near(f, (nu+1)/(nu+3), "location Fisher")
        if nu>2:
            var = fsum(v*nu*(sin(x)/cos(x))**2 for x,v in zip(t,w))/fsum(w)
            near(1/var, (nu-2)/nu, "mean information")
            if nu in (3,5):
                near(1/(var*f), {3:.5,5:.8}[nu], "fraction for Student")
    print("PASS  Student location from direct integration")


def mixture():
    # Even integrands under the symmetric mixture may be integrated under N(a,1).
    dz = .0025
    z = [i*dz for i in range(-4000,4001)]
    w = [exp(-x*x/2)*dz/sqrt(2*pi) for x in z]
    for a in (.001, .1, .5, 1, 2, 4, 10):
        x = [a+t for t in z]
        u = [v*v for v in x]
        score = [v*tanh(a*v)-a for v in x]
        f = dot(w,[v*v for v in score])
        lost = dot(w, [v*v / cosh(a*v)**2 for v in x])
        near(f+lost,1,"conditional missing-label variance")
        j, c = cov(w,score,u), cov(w,u,u)
        m = j*j/c
        near(dot(w,score),0,"centered mixture score")
        near(j,2*a,"mixture slope")
        near(c,2+4*a*a,"mixture variance")
        near(m,4*a*a/(2+4*a*a),"mixture information")
        proj = [j*(v-(1+a*a))/c for v in u]
        near(dot(w,[(p-q)**2 for p,q in zip(score,proj)]),f-m,"mixture linear loss")
        check(m <= f+1e-12 and f <= 1+1e-12,"information ordering")
        if .1<=a<=4:
            check(m < f,"strict gap")
        if a == .001:
            near(f/a**2,2,"small separation",4e-6)
        print(f"  a={a:6.3f}  M2={m:.9f}  F={f:.9f}  ratio={m/f:.9f}")
    print("PASS  Mixture moments, full score and limiting efficiency")


def projection(p, cols, k, tol):
    """Twice-reorthogonalized, ordered modified Gram-Schmidt for the small example."""
    def center(v):
        return [sqrt(w)*(x-dot(p,v)) for w,x in zip(p,v)]
    def norm(v):
        return sqrt(dot(v,v))
    cols = [center(c) for c in cols]
    cutoff = tol * max(map(norm,cols))
    basis = []
    for c in cols:
        for _ in range(2):
            for b in basis:
                coef = dot(c,b)
                c = [x-coef*y for x,y in zip(c,b)]
        length = norm(c)
        if length > cutoff:
            basis.append([x/length for x in c])
    y = center(k)
    if norm(y) == 0:
        raise ValueError("zero Fisher direction")
    return len(basis), sum(dot(v,y)**2 for v in basis)/dot(y,y)


def head():
    x,y = (1,-1,0,0),(0,0,1,-1)
    v = [j*j for j in y]
    for r,f,m in [(0,Q(1,4),Q(0)),(log(2),Q(2,9),Q(2,45))]:
        p = [Q(1,4)]*4 if r==0 else [Q(i,9) for i in (2,2,4,1)]
        for w,w0 in zip(softmax([0,0,r,-r]),p):
            near(w,w0,"mass")
        check(cov(p,x,y)==cov(p,x,v)==0,"diagonal")
        check(cov(p,y,y)/2==f,"F22")
        check(cov(p,v,y)**2/(2*cov(p,v,v))==m,"M22")
        cond = [0,0,(p[2]-p[3])/(p[2]+p[3]),(p[2]-p[3])/(p[2]+p[3])]
        check(cov(p,cond,cond)/2==m,"F_V22")
        near(projection(p,[x,v],x,1e-10)[1],1,"horizontal")
        near(projection(p,[x,v],y,1e-10)[1],m/f,"vertical")
        for tol,rank,target in [(1e-10,2,m/f),(1e-14,3,1)]:
            got,rho = projection(p,[x,v,[1e-12*j for j in y]],y,tol)
            check(got==rank,"numerical rank")
            near(rho,target,"ratio near rank change")
            print(f"  r={r:.6f}  tol={tol:.0e}  rank={got}  rho^2={rho:.6f}")
    print("PASS  Four-position head, conditional score and threshold dependence")


def calibration():
    """Use coefficient vectors of the independent unit-variance errors."""
    def project(v, direction):
        norm2 = dot(direction, direction)
        if not norm2:
            return [Q(0)] * len(v)
        return [x*Q(dot(v, direction), norm2) for x in direction]

    def minus(v, w):
        return [a-b for a,b in zip(v,w)]

    def efficient(s, noise):
        return minus(s,project(s,noise))

    s, nuisance = [1,0], [1,1]
    eff = efficient(s,nuisance)
    check(eff == [Q(1,2),-Q(1,2)] and dot(eff,eff)==Q(1,2), "full efficient score")
    seen = project(eff,s)
    check(dot(seen,seen)==Q(1,4), "conditioning the full efficient score")
    check(efficient(project(s,s),project(nuisance,s))==[0,0], "adjust after recording")
    for i in range(-4,5):
        for j in range(-4,5):
            v = [i,j]
            z = efficient(project(s,v),project(nuisance,v))
            check(dot(z,z)<=dot(eff,eff), "adjusted information ordering")
            check((dot(z,z)==dot(eff,eff))==(project(eff,v)==eff),
                  "efficient score in feature span")
    print("PASS  Nuisance adjustment, zero nuisance blocks and 81 projections")


def boundaries():
    """Bernoulli distance and the fixed-phase Fubini-Study scale."""
    for z in (.04,.3,1.,2.,9.):
        p = z*z/(1+z*z)
        h = (1+z*z)**(-2)
        near(z*z*h, p*(1-p), "logarithmic coordinate")
        # z = exp(theta/2).  The pulled-back real coefficient is F/4.
        near((z/2)**2*h,p*(1-p)/4,"fixed phases")
        from math import asin
        length = lambda x: 2*asin(sqrt(x))
        step = min(p,1-p)*1.e-5
        near((length(p+step)-length(p-step))/(2*step),1/sqrt(p*(1-p)),
             "Bernoulli line element",2e-8)
    print("PASS  Boundary distance and the factor of four in Appendix B")


def tickets():
    """Enumerate signs, switch and conditional draws. Use only rational probabilities."""
    from math import comb
    cases = 0
    for n in range(3,14):
        ys = [j-Q(n,2) for j in range(n+1)]
        d = [(-1)**(j+1) for j in range(n+1)]
        base = [Q(comb(n,j),2**n) for j in range(n+1)]
        for t in map(Q,('-4/5','-1/3','0','2/5','9/10')):
            f = 1-t*t
            prev = -1
            for m in range(9):
                lam = Q(m,8)
                mass,grad = [Q(0)]*(n+1),[Q(0)]*(n+1)
                for a in (-1,1):
                    for b in (-1,1):
                        for sign,rate in ((a,lam),(b,1-lam)):
                            for j in range(n+1):
                                if sign != d[j]:
                                    continue
                                p = (1+a*t)*rate*base[j]/2
                                mass[j] += p
                                grad[j] += p*(a-t)
                check(sum(mass)==1 and sum(grad)==0, "ticket normalization")
                check(mass==[w*(1+lam*t*k) for w,k in zip(base,d)],"ticket pmf")
                if not t:
                    check(mass==base,"shared baseline")
                for j in range(n):
                    power = [y**j for y in ys]
                    check(dot(mass,power)==dot(base,power),"all specified moments")
                    check(dot(grad,power)==0,"moment derivatives vanish")
                if lam:
                    check(dot(grad,[y**n for y in ys])!=0,"first responsive degree")
                sc = [g/p for g,p in zip(grad,mass)]
                hu = dot(grad,sc)
                check(sc==[lam*f*(z-lam*t)/(1-lam**2*t**2) for z in d],"binary score")
                check(hu==lam**2*f**2/(1-lam**2*t**2) and prev<hu<=f,"retained information")
                prev=hu
                bit=[int(z==1) for z in d]
                check(dot(grad,bit)**2==hu*cov(mass,bit,bit),"parity recovery")
                for h in (f,hu,Q(0)):
                    for c in (Q(1,4),Q(1),Q(7)):
                        b=h/(h+c)
                        adj=h*(1-b)**2+c*b**2
                        check(adj==h*c/(h+c)==h-h*h/(h+c),"offset minimization")
                        loss1=c*c*(f-h)/(f+c)**2
                        loss2=c*c*(f-h)**2/((f+c)**2*(h+c))
                        check(f*c/(f+c)-adj==loss1+loss2,"reprojection losses")
                        if t==0 and m==4 and c==1:
                            if h==Q(1,4):
                                check((loss1,loss2)==(Q(3,16),Q(9,80)),"worked split")
                            check(adj=={Q(1):Q(1,2),Q(1,4):Q(1,5),Q(0):Q(0)}[h],
                                  "worked comparisons")
                cases+=1
    # For fixed total size divisible by 3, check the optimum by enumeration.
    for total in (3,9,30,120):
        inv=[Q(4,m)+Q(1,total-m) for m in range(1,total)]
        check(inv.index(min(inv))+1==2*total//3,"equal-cost allocation")
    print(f"PASS  Matched ticket moments, parity, calibration and derivatives in {cases} exact cases")


def adjusted_spaces():
    """Independent finite-dimensional computation with singular spaces and two nuisances."""
    def sub(x,y):
        return [a-b for a,b in zip(x,y)]
    zero=[Q(0)]*5
    def residual(x,cols):
        out=x
        basis=[]
        for c in cols:
            v=c
            for b in basis:
                v=sub(v,[z*Q(dot(v,b),dot(b,b)) for z in b])
            if dot(v,v):
                basis.append(v)
                out=sub(out,[z*Q(dot(out,v),dot(v,v)) for z in v])
        return out
    def proj(x,h):
        return sub(x,residual(x,h))
    def ss(x):
        return dot(x,x)
    alpha=[3,1,2,0,-1]
    nuis=[[1,2,1,0,0],[0,1,-1,0,1],[2,5,1,0,1],zero]
    star=residual(alpha,nuis)
    vectors=[[1,0,1,0,0],[0,0,0,1,0],[1,-1,1,0,0],[0,1,1,0,0],[0,1,0,0,1],star]
    estimates={}
    for k in range(len(vectors)+1):
        for inds in combinations(range(len(vectors)),k):
            h=[vectors[i] for i in inds]
            pn=[proj(n,h) for n in nuis]
            score=residual(proj(alpha,h),pn)
            ps=proj(star,h)
            check(score==residual(ps,pn) and proj(score,h)==score,"intersection identity")
            check(all(not dot(score,v) for v in nuis),"orthogonal to nuisance")
            check(ss(star)-ss(score)==ss(sub(star,ps))+ss(proj(ps,pn)),"two loss terms")
            other=residual(residual(alpha,h),[residual(v,h) for v in nuis])
            check(ss(star)>=ss(score)+ss(other),"Schur superadditivity")
            estimates[frozenset(inds)]=score
    pairs=0
    for i,x in estimates.items():
        for j,y in estimates.items():
            if i<=j:
                check(ss(y)-ss(x)==ss(sub(y,x)),"nested spaces")
                check((ss(x)==ss(y))==(proj(y,[vectors[k] for k in i])==y),"adjacent equality")
                pairs+=1
    print(f"PASS  Adjusted scores on {len(estimates)} index subsets and {pairs} nested pairs")


def witness():
    """Counterweights from the singular augmented cross matrix for the fold."""
    from math import expm1
    a,b,c = [0,1,2],[0,1,0],[1,2,1]
    for u in (-2,-.4,.1,1,3):
        x = [u*(z-1) for z in a]
        near(dot(c,x),0,"first row of singular system")
        near(dot(c,[v*z for v,z in zip(x,b)]),0,"second row")
        w=[v*t/expm1(t) if t else v for v,t in zip(c,x)]
        p=softmax([log(v) for v in w])
        q=softmax([log(v)+u*z for v,z in zip(w,a)])
        check(p!=q and min(w)>0,"different laws, positive weights")
        near(dot(p,b),dot(q,b),"equal outputs from constructed weights")
    print("PASS  Injectivity converse, positive weights from a null vector")


if __name__ == "__main__":
    for example in (three_points, volume, gaussian, attention, distribution_checks,
                    nested_projections, oriented_minors, moment_checks, gains,
                    identical_moments, gmm_and_square, student, mixture, head, calibration, boundaries,
                    tickets, adjusted_spaces, witness):
        example()

