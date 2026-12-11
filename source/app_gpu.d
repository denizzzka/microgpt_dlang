/*
GPU tensor version of microgpt. See README.md for details and run instructions.
*/

import gemm;
import pukan;
import pukan.graphics.common.frame_bindings: frameSetBindings;
import pukan.vulkan.bindings;
import pukan.vulkan.requirements: Requirements;

import std.algorithm;
import std.array;
import std.conv;
import std.datetime.stopwatch;
import std.exception;
import std.file;
import std.math;
import std.net.curl;
import std.random;
import std.stdio;
import std.string;
import std.uni;
import std.utf;

version(linux)
{
    import etc.linux.memoryerror;
}

// Box-Muller normal sampler, copied verbatim from app.d (RNG consumption parity)
float randomGauss(RNG)(ref RNG rng, float std)
{
    import std.math.exponential: logf = log;

    const u1 = uniform!("(]")(0.0f, 1.0f, rng);
    const u2 = uniform!("(]")(0.0f, 1.0f, rng);
    const z = sqrt(-2.0f * logf(u1)) * cos(2.0f * PI * u2);

    return z * std;
}

/// Allocate a nout x nin row-major float matrix, gauss-initialized like app.d
float[] allocMat(uint nout, uint nin, ref MinstdRand0 rng)
{
    auto a = new float[nout * nin];

    foreach(i; 0 .. nout)
        foreach(j; 0 .. nin)
            a[i * nin + j] = randomGauss(rng, 0.08f);

    return a;
}

/// Engine: wraps the matmul primitive (Vulkan Gemm or CPU fallback)
struct Engine
{
    bool useGpu;
    LogicalDevice device;
    PipelineFactory pipelines;

    float[] mm(const float[] A, const float[] B, uint M, uint N, uint K)
    {
        auto C = new float[M * N];

        if(useGpu)
        {
            auto g = gemm(M, N, K);
            g.setA(A);
            g.setB(B);
            g.run();
            //submit waits on its fence, so nothing is in flight and pukan's
            //deferred release queue can be drained right away
            device.flushRetired(0);
            C[] = g.downloadC();
        }
        else
        {
            // same ascending-k accumulation order as the GPU shader / app.d fold
            foreach(i; 0 .. M)
                foreach(j; 0 .. N)
                {
                    float acc = 0;
                    foreach(k; 0 .. K)
                        acc += A[i * K + k] * B[k * N + j];
                    C[i * N + j] = acc;
                }
        }

        return C;
    }

    private Gemm gemm(uint M, uint N, uint K)
    {
        const ulong key = (cast(ulong) M << 40) | (cast(ulong) N << 20) | K;

        if(auto p = key in thePool)
            return *p;

        auto g = Gemm.create(device, pipelines, M, N, K);
        auto cZero = new float[M * N];
        cZero[] = 0; // D float[].init == NaN; the shader does beta*C so it must be 0
        g.setC(cZero);
        thePool[key] = g;
        return g;
    }

    void cleanup()
    {
        foreach(g; thePool)
            destroy(g);
        thePool = null;
    }
}

/// Process-global GEMM pool: one Engine per process, so sharing is unambiguous.
__gshared Gemm[ulong] thePool;

/// Model parameters, flat in exactly the app.d `params` order
struct Net
{
    uint V, E = 16, BS = 16, nH = 4, hd, E4 = 64, nL = 1;
    float[] params;
    size_t oWte, oWpe, oLm;
    size_t[6][] oLayer; // wq, wk, wv, wo, fc1, fc2 per layer

    void init(uint vocab, ref MinstdRand0 rng)
    {
        V = vocab;
        hd = E / nH;

        oWte = params.length; params ~= allocMat(V, E, rng);
        oWpe = params.length; params ~= allocMat(BS, E, rng);
        oLm  = params.length; params ~= allocMat(V, E, rng);

        foreach(li; 0 .. nL)
        {
            size_t[6] o6;
            o6[0] = params.length; params ~= allocMat(E,  E,  rng);
            o6[1] = params.length; params ~= allocMat(E,  E,  rng);
            o6[2] = params.length; params ~= allocMat(E,  E,  rng);
            o6[3] = params.length; params ~= allocMat(E,  E,  rng);
            o6[4] = params.length; params ~= allocMat(E4, E,  rng);
            o6[5] = params.length; params ~= allocMat(E,  E4, rng);
            oLayer ~= o6;
        }
    }

    float[] wte()          { return params[oWte .. oWte + V * E]; }
    float[] wpe()          { return params[oWpe .. oWpe + BS * E]; }
    float[] lm()           { return params[oLm  .. oLm  + V * E]; }
    float[] wq(size_t li)  { const o = oLayer[li][0]; return params[o .. o + E * E]; }
    float[] wk(size_t li)  { const o = oLayer[li][1]; return params[o .. o + E * E]; }
    float[] wv(size_t li)  { const o = oLayer[li][2]; return params[o .. o + E * E]; }
    float[] wo(size_t li)  { const o = oLayer[li][3]; return params[o .. o + E * E]; }
    float[] f1(size_t li)  { const o = oLayer[li][4]; return params[o .. o + E4 * E]; }
    float[] f2(size_t li)  { const o = oLayer[li][5]; return params[o .. o + E * E4]; }
}

// ---- small tensor helpers (all float32, mirroring app.d op order) ----

/// src is rows x cols row-major; returns cols x rows (transpose)
float[] tp(const float[] src, uint rows, uint cols)
{
    auto d = new float[rows * cols];

    foreach(r; 0 .. rows)
        foreach(c; 0 .. cols)
            d[c * rows + r] = src[r * cols + c];

    return d;
}

/// row-wise rmsnorm (per-row sum in ascending order, /E, then (ms+eps)^-0.5)
float[] rmsRows(const float[] A, uint n, uint E)
{
    auto y = new float[n * E];

    foreach(p; 0 .. n)
    {
        float ms = 0;
        foreach(e; 0 .. E)
            ms += A[p * E + e] * A[p * E + e];
        ms *= pow(cast(float) E, -1.0f);

        const float s = pow(ms + 1e-5f, -0.5f);
        foreach(e; 0 .. E)
            y[p * E + e] = A[p * E + e] * s;
    }

    return y;
}

/// rmsnorm backward for one row length E:  dx = dy*s - (sum dy*x)*(ms+eps)^-1.5*x/E
float[] rmsBwd(const float[] x, const float[] dy, uint E)
{
    float ms = 0;
    foreach(e; 0 .. E)
        ms += x[e] * x[e];
    ms *= pow(cast(float) E, -1.0f);

    float ts = 0;
    foreach(e; 0 .. E)
        ts += dy[e] * x[e];

    const float s = pow(ms + 1e-5f, -0.5f);
    const float c = ts * pow(ms + 1e-5f, -1.5f) * pow(cast(float) E, -1.0f);

    auto dx = new float[E];
    foreach(e; 0 .. E)
        dx[e] = dy[e] * s - c * x[e];

    return dx;
}

float[] rmsBwdRows(const float[] x, const float[] dy, uint E)
{
    const uint n = cast(uint) (x.length / E);
    auto dx = new float[n * E];

    foreach(p; 0 .. n)
        dx[p * E .. p * E + E] = rmsBwd(x[p * E .. p * E + E], dy[p * E .. p * E + E], E);

    return dx;
}

/// copy column block [hs..hs+hd) of an (n x E) matrix into a compact (n x hd) buffer
float[] extCols(const float[] src, uint n, uint E, uint hs, uint hd)
{
    auto dst = new float[n * hd];

    foreach(p; 0 .. n)
        foreach(j; 0 .. hd)
            dst[p * hd + j] = src[p * E + hs + j];

    return dst;
}

void scatterAdd(ref float[] dst, const float[] src, uint n, uint E, uint hs, uint hd)
in(dst.length == n * E)
in(src.length == n * hd)
{
    foreach(p; 0 .. n)
        foreach(j; 0 .. hd)
            dst[p * E + hs + j] += src[p * hd + j];
}

void addInto(float[] dst, const float[] src)
in(dst.length == src.length)
{
    foreach(i; 0 .. dst.length)
        dst[i] += src[i];
}

/// activations saved by forward for the backward pass
struct Saves
{
    uint n;
    size_t[] toks, tgt;
    float[] x0, xM, Logits, Probs;
    float[] loss;
    float[][] Xr, Xn, Q, K, V, P, Xattn, X1, Xn1, H, X2;
}

float forward(Engine e, ref Net nt, const size_t[] toks, ref Saves sv)
{
    const uint n = cast(uint) toks.length;
    const E = nt.E;
    const V = nt.V;
    const nH = nt.nH;
    const hd = nt.hd;
    const E4 = nt.E4;
    const float divider = pow(cast(float) hd, 0.5f);

    sv.n = n;

    // token + position embedding
    auto x0 = new float[n * E];
    foreach(p; 0 .. n)
        foreach(j; 0 .. E)
            x0[p * E + j] = nt.wte[toks[p] * E + j] + nt.wpe[p * E + j];

    auto xm = rmsRows(x0, n, E);
    sv.x0 = x0;
    sv.xM = xm;

    auto xr = xm;
    foreach(li; 0 .. nt.nL)
    {
        auto xn = rmsRows(xr, n, E);

        auto Q = e.mm(xn, tp(nt.wq(li), E, E), n, E, E);
        auto K = e.mm(xn, tp(nt.wk(li), E, E), n, E, E);
        auto Vc = e.mm(xn, tp(nt.wv(li), E, E), n, E, E);

        // multi-head causal attention
        auto P = new float[nH * n * n];
        auto xattn = new float[n * E];

        foreach(h; 0 .. nH)
        {
            const uint hs = h * hd;
            const size_t pKey = cast(size_t) h * n * n;
            auto Ph = P[pKey .. pKey + n * n];
            auto qh = extCols(Q, n, E, hs, hd);
            auto kh = extCols(K, n, E, hs, hd);
            auto vh = extCols(Vc, n, E, hs, hd);

            // S = Q_h @ K_h^T
            auto S = e.mm(qh, tp(kh, n, hd), n, n, hd);

            // softmax over positions 0..p (future masked with -inf -> exp -> 0)
            foreach(p_; 0 .. n)
            {
                float m = 0;
                bool first = true;
                foreach(t; 0 .. p_ + 1)
                {
                    const float l = S[p_ * n + t] / divider;
                    if(first || l > m)
                    {
                        m = l;
                        first = false;
                    }
                }

                float total = 0;
                auto exs = new float[n];
                foreach(t; 0 .. n)
                {
                    float ex = 0;
                    if(t <= p_)
                        ex = exp(S[p_ * n + t] / divider - m);
                    exs[t] = ex;
                    total += ex;
                }

                const float inv = pow(total, -1.0f);
                foreach(t; 0 .. n)
                    Ph[p_ * n + t] = exs[t] * inv;
            }

            // O = P_h @ V_h
            auto O = e.mm(Ph, vh, n, hd, n);

            foreach(p_; 0 .. n)
                foreach(j; 0 .. hd)
                    xattn[p_ * E + hs + j] = O[p_ * hd + j];
        }

        // projection + residual
        auto z1 = e.mm(xattn, tp(nt.wo(li), E, E), n, E, E);
        auto x1 = new float[n * E];
        foreach(i; 0 .. n * E)
            x1[i] = z1[i] + xr[i];

        // MLP: rmsnorm, ReLU(fc1), fc2, residual
        auto xn1 = rmsRows(x1, n, E);
        auto h0 = e.mm(xn1, tp(nt.f1(li), E4, E), n, E4, E);
        auto H = new float[n * E4];
        foreach(i; 0 .. n * E4)
            H[i] = h0[i] < 0 ? 0 : h0[i];

        auto z2 = e.mm(H, tp(nt.f2(li), E, E4), n, E, E4);
        auto x2 = new float[n * E];
        foreach(i; 0 .. n * E)
            x2[i] = z2[i] + x1[i];

        sv.Xr ~= xr;
        sv.Xn ~= xn;
        sv.Q ~= Q;
        sv.K ~= K;
        sv.V ~= Vc;
        sv.P ~= P;
        sv.Xattn ~= xattn;
        sv.X1 ~= x1;
        sv.Xn1 ~= xn1;
        sv.H ~= H;
        sv.X2 ~= x2;

        xr = x2;
    }

    // lm_head
    auto logits = e.mm(xr, tp(nt.lm, V, E), n, V, E);

    auto probs = new float[n * V];
    float[] losses = new float[n];

    foreach(p; 0 .. n)
    {
        float m = logits[p * V];
        foreach(v; 1 .. V)
            m = max(m, logits[p * V + v]);

        float total = 0;
        auto exs = new float[V];
        foreach(v; 0 .. V)
        {
            exs[v] = exp(logits[p * V + v] - m);
            total += exs[v];
        }

        const float inv = pow(total, -1.0f);
        foreach(v; 0 .. V)
            probs[p * V + v] = exs[v] * inv;

        losses[p] = -log(probs[p * V + sv.tgt[p]]);
    }

    float loss = 0;
    foreach(p; 0 .. n)
        loss += losses[p];
    loss *= pow(cast(float) n, -1.0f);

    sv.Logits = logits;
    sv.Probs = probs;
    sv.loss = losses;

    return loss;
}

/// logits-only forward (inference / sampling)
float[] inferenceLogits(Engine e, ref Net nt, const size_t[] toks)
{
    const uint n = cast(uint) toks.length;
    const E = nt.E;
    const nH = nt.nH;
    const hd = nt.hd;
    const E4 = nt.E4;
    const float divider = pow(cast(float) hd, 0.5f);

    auto x0 = new float[n * E];
    foreach(p; 0 .. n)
        foreach(j; 0 .. E)
            x0[p * E + j] = nt.wte[toks[p] * E + j] + nt.wpe[p * E + j];

    auto xr = rmsRows(x0, n, E);

    foreach(li; 0 .. nt.nL)
    {
        auto xn = rmsRows(xr, n, E);

        auto Q = e.mm(xn, tp(nt.wq(li), E, E), n, E, E);
        auto K = e.mm(xn, tp(nt.wk(li), E, E), n, E, E);
        auto Vc = e.mm(xn, tp(nt.wv(li), E, E), n, E, E);

        auto xattn = new float[n * E];

        foreach(h; 0 .. nH)
        {
            const uint hs = h * hd;
            auto qh = extCols(Q, n, E, hs, hd);
            auto kh = extCols(K, n, E, hs, hd);
            auto vh = extCols(Vc, n, E, hs, hd);

            auto S = e.mm(qh, tp(kh, n, hd), n, n, hd);
            auto P = new float[n * n];

            foreach(p_; 0 .. n)
            {
                float m = 0;
                bool first = true;
                foreach(t; 0 .. p_ + 1)
                {
                    const float l = S[p_ * n + t] / divider;
                    if(first || l > m)
                    {
                        m = l;
                        first = false;
                    }
                }

                float total = 0;
                auto exs = new float[n];
                foreach(t; 0 .. n)
                {
                    float ex = 0;
                    if(t <= p_)
                        ex = exp(S[p_ * n + t] / divider - m);
                    exs[t] = ex;
                    total += ex;
                }

                const float inv = pow(total, -1.0f);
                foreach(t; 0 .. n)
                    P[p_ * n + t] = exs[t] * inv;
            }

            auto O = e.mm(P, vh, n, hd, n);
            foreach(p_; 0 .. n)
                foreach(j; 0 .. hd)
                    xattn[p_ * E + hs + j] = O[p_ * hd + j];
        }

        auto z1 = e.mm(xattn, tp(nt.wo(li), E, E), n, E, E);
        auto x1 = new float[n * E];
        foreach(i; 0 .. n * E)
            x1[i] = z1[i] + xr[i];

        auto xn1 = rmsRows(x1, n, E);
        auto h0 = e.mm(xn1, tp(nt.f1(li), E4, E), n, E4, E);
        auto H = new float[n * E4];
        foreach(i; 0 .. n * E4)
            H[i] = h0[i] < 0 ? 0 : h0[i];

        auto z2 = e.mm(H, tp(nt.f2(li), E, E4), n, E, E4);
        auto x2 = new float[n * E];
        foreach(i; 0 .. n * E)
            x2[i] = z2[i] + x1[i];

        xr = x2;
    }

    return e.mm(xr, tp(nt.lm, nt.V, E), n, nt.V, E);
}

void backward(Engine e, ref Net nt, ref Saves sv, float[] grads)
{
    grads[] = 0;

    const uint n = sv.n;
    const E = nt.E;
    const V = nt.V;
    const nH = nt.nH;
    const hd = nt.hd;
    const E4 = nt.E4;
    const float nInv = pow(cast(float) n, -1.0f);
    const float divider = pow(cast(float) hd, 0.5f);
    const float invDivider = pow(divider, -1.0f);
    const size_t nn = cast(size_t) n * n;

    // dlogits = (probs - onehot) / n   (softmax + CE backward)
    auto dlogits = new float[n * V];
    foreach(p; 0 .. n)
        foreach(v; 0 .. V)
            dlogits[cast(size_t) p * V + v] =
                (sv.Probs[cast(size_t) p * V + v] - (v == sv.tgt[p] ? 1.0f : 0.0f)) * nInv;

    // lm_head block
    auto xf = sv.X2[$ - 1];
    auto dX = e.mm(dlogits, nt.lm, n, E, V);
    auto dWlm = e.mm(tp(dlogits, n, V), xf, V, E, n);
    addInto(grads[nt.oLm .. nt.oLm + V * E], dWlm);

    foreach_reverse(li; 0 .. nt.nL)
    {
        auto xr = sv.Xr[li];
        auto xn = sv.Xn[li];
        auto Q = sv.Q[li];
        auto K = sv.K[li];
        auto Kv = sv.V[li];
        auto P = sv.P[li];
        auto xattn = sv.Xattn[li];
        auto x1 = sv.X1[li];
        auto xn1 = sv.Xn1[li];
        auto H = sv.H[li];

        // ---- MLP ----
        auto dH = e.mm(dX, nt.f2(li), n, E4, E);
        auto dWf2 = e.mm(tp(dX, n, E), H, E, E4, n);
        addInto(grads[nt.oLayer[li][5] .. nt.oLayer[li][5] + E * E4], dWf2);

        auto dHr = new float[n * E4];
        foreach(i; 0 .. n * E4)
            dHr[i] = H[i] > 0 ? dH[i] : 0.0f;

        auto dXn1 = e.mm(dHr, nt.f1(li), n, E, E4);
        auto dWf1 = e.mm(tp(dHr, n, E4), xn1, E4, E, n);
        addInto(grads[nt.oLayer[li][4] .. nt.oLayer[li][4] + E4 * E], dWf1);

        auto dXN1 = rmsBwdRows(x1, dXn1, E);
        auto dX1 = new float[n * E];
        foreach(i; 0 .. n * E)
            dX1[i] = dX[i] + dXN1[i];

        // ---- attention ----
        auto dXattn = e.mm(dX1, nt.wo(li), n, E, E);
        auto dWo = e.mm(tp(dX1, n, E), xattn, E, E, n);
        addInto(grads[nt.oLayer[li][3] .. nt.oLayer[li][3] + E * E], dWo);

        auto dQf = new float[n * E];
        auto dKf = new float[n * E];
        auto dVf = new float[n * E];
        dQf[] = 0; dKf[] = 0; dVf[] = 0;

        foreach(h; 0 .. nH)
        {
            const size_t hs = cast(size_t) h * hd;
            const size_t pOff = cast(size_t) h * nn;

            auto Ph = P[pOff .. pOff + nn];
            auto dOh = extCols(dXattn, n, E, cast(uint) hs, hd);
            auto vh = extCols(Kv, n, E, cast(uint) hs, hd);
            auto kh = extCols(K, n, E, cast(uint) hs, hd);
            auto qh = extCols(Q, n, E, cast(uint) hs, hd);

            // dP = dO @ V^T
            auto dPm = e.mm(dOh, tp(vh, n, hd), n, n, hd);

            // softmax backward: dS = P*(dP - rowsum(P*dP))
            auto dS = new float[n * n];
            foreach(p_; 0 .. n)
            {
                float ssum = 0;
                foreach(t; 0 .. n)
                    ssum += Ph[p_ * n + t] * dPm[p_ * n + t];
                foreach(t; 0 .. n)
                    dS[p_ * n + t] = Ph[p_ * n + t] * (dPm[p_ * n + t] - ssum);
            }

            // scale: forward logits = S/divider
            foreach(i; 0 .. n * n)
                dS[i] *= invDivider;

            auto dQh = e.mm(dS, kh, n, hd, n);
            auto dKh = e.mm(tp(dS, n, n), qh, n, hd, n);
            auto dVh = e.mm(tp(Ph, n, n), dOh, n, hd, n);

            scatterAdd(dQf, dQh, n, E, cast(uint) hs, hd);
            scatterAdd(dKf, dKh, n, E, cast(uint) hs, hd);
            scatterAdd(dVf, dVh, n, E, cast(uint) hs, hd);
        }

        auto dwq = e.mm(tp(dQf, n, E), xn, E, E, n);
        auto dwk = e.mm(tp(dKf, n, E), xn, E, E, n);
        auto dwv = e.mm(tp(dVf, n, E), xn, E, E, n);
        addInto(grads[nt.oLayer[li][0] .. nt.oLayer[li][0] + E * E], dwq);
        addInto(grads[nt.oLayer[li][1] .. nt.oLayer[li][1] + E * E], dwk);
        addInto(grads[nt.oLayer[li][2] .. nt.oLayer[li][2] + E * E], dwv);

        // backprop through the Q/K/V projections into xn, then rmsnorm backward
        auto dLq = e.mm(dQf, nt.wq(li), n, E, E);
        auto dLk = e.mm(dKf, nt.wk(li), n, E, E);
        auto dLv = e.mm(dVf, nt.wv(li), n, E, E);
        auto dLxn = new float[n * E];
        foreach(i; 0 .. n * E)
            dLxn[i] = dLq[i] + dLk[i] + dLv[i];

        auto dXrN = rmsBwdRows(xr, dLxn, E);
        auto dXr = new float[n * E];
        foreach(i; 0 .. n * E)
            dXr[i] = dX1[i] + dXrN[i];

        dX = dXr;
    }

    // module rmsnorm backward: xM = rmsnorm(x0), dy = dX (gradient into xM)
    auto dX0 = rmsBwdRows(sv.x0, dX, E);

    // embedding gradients
    foreach(p; 0 .. n)
        foreach(j; 0 .. E)
        {
            grads[nt.oWte + sv.toks[p] * E + j] += dX0[cast(size_t) p * E + j];
            grads[nt.oWpe + cast(size_t) p * E + j] += dX0[cast(size_t) p * E + j];
        }
}

void adam(ref Net nt, size_t step, const float[] grads, ref float[] m, ref float[] v, size_t numSteps)
{
    const float lr = 0.01f, b1 = 0.85f, b2 = 0.99f, epsAdam = 1e-8f;
    const float lr_t = lr * (1.0f - cast(float) step / cast(float) numSteps);

    foreach(i; 0 .. nt.params.length)
    {
        m[i] = b1 * m[i] + (1.0f - b1) * grads[i];
        v[i] = b2 * v[i] + (1.0f - b2) * grads[i] ^^ 2;

        const float m_hat = m[i] / (1 - b1 ^^ (step + 1));
        const float v_hat = v[i] / (1 - b2 ^^ (step + 1));

        nt.params[i] -= lr_t * m_hat / (v_hat ^^ 0.5f + epsAdam);
    }
}

size_t weightedRandomIdx(F)(const float[] weights, ref F rng)
{
    float sum = 0;
    foreach(w; weights)
        sum += w;

    float r = uniform!"[]"(0.0f, sum, rng);
    float curr = 0;

    foreach(i, w; weights)
    {
        curr += w;
        if(r <= curr)
            return i;
    }

    assert(0);
}

int main(string[] args)
{
    version(linux)
        registerMemoryAssertHandler();

    bool useGpu = true;
    int stepLimit = -1;
    foreach(i; 0 .. args.length)
    {
        const a = args[i];
        if(a == "--cpu")
            useGpu = false;
        else if(a == "--steps" && i + 1 < args.length)
            stepLimit = to!int(args[i + 1]);
    }

    Engine eng;
    eng.useGpu = useGpu;

    alias appRequirements = Requirements!(Gemm);

    Instance vk;
    if(useGpu)
    {
        const(char*)[] extension_list;
        vk = new Instance("microgpt-gpu", 1, extension_list);

        auto selected = vk.findSuitablePhysicalDevice!appRequirements;
        eng.device = selected.createLogicalDevice();
        eng.pipelines = new PipelineFactory(eng.device, frameSetBindings, null, false);
    }

    scope(exit)
    {
        eng.cleanup(); // Gemms must go before their PipelineFactory and LogicalDevice
        if(eng.pipelines)
            destroy(eng.pipelines);
        if(eng.device)
            destroy(eng.device);
        if(vk)
            destroy(vk);
    }

    // ---- dataset (verbatim from app.d) ----
    const filename = "names.txt";
    auto rng = MinstdRand0(42);

    if(!filename.exists)
        download(`https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt`, filename);

    const dstring[] docs = readText(filename)
        .toUTF32
        .splitLines
        .map!(e => std.uni.toLower(e))
        .array
        .randomShuffle(rng);

    writeln("num docs: ", docs.length);

    const dstring uchars = docs.join.dup.sort.uniq.array;
    const BOS = uchars.length;
    const vocab_size = uchars.length + 1;
    writeln("vocab size: ", vocab_size);

    // ---- model ----
    Net net;
    net.init(cast(uint) vocab_size, rng);
    writeln("num params: ", net.params.length);
    writeln(useGpu ? "backend: Vulkan Gemm (GPU)" : "backend: CPU fallback Gemm");

    auto grads = new float[net.params.length];
    auto m = new float[net.params.length];
    m[] = 0;
    auto v2 = new float[net.params.length];
    v2[] = 0;

    // ---- training ----
    const num_steps = 1000;
    auto sw = StopWatch(AutoStart.no);
    sw.start();

    foreach(step; 0 .. num_steps)
    {
        auto doc = docs[step % docs.length];
        size_t[] tokens = [BOS];
        foreach(ch; doc)
        {
            auto r = uchars.countUntil(ch);
            enforce(r + 1, "index not found for char: " ~ ch.to!string);
            tokens ~= r;
        }
        tokens ~= BOS;

        const n = min(net.BS, tokens.length - 1);
        assert(n > 0);

        auto toks = tokens[0 .. n];
        auto tgts = tokens[1 .. n + 1];

        Saves sv;
        sv.toks = toks.dup;
        sv.tgt = tgts.dup;

        const float loss = forward(eng, net, toks, sv);
        backward(eng, net, sv, grads);
        adam(net, step, grads, m, v2, num_steps);

        if(stepLimit > 0 && step + 1 >= stepLimit)
        {
            writefln("step %4d / %4d | loss %.4f", step + 1, num_steps, loss);
            return 0;
        }

        writef("step %4d / %4d | loss %.4f        \r", step + 1, num_steps, loss);
        if(step % 25 == 24)
            stdout.flush();
    }

    sw.stop();
    writefln("\nelapsed(us): %s", sw.peek().total!"usecs");

    // ---- inference (verbatim from app.d) ----
    const float temperature = 0.5;
    writefln("\n--- inference (new, hallucinated names) ---");

    foreach(sample_idx; 0 .. 20)
    {
        size_t[] tokens = [BOS];
        size_t token_id = BOS;
        string sample;

        foreach(pos_id; 0 .. net.BS)
        {
            auto logits = inferenceLogits(eng, net, tokens);
            const size_t rowStart = cast(size_t) (tokens.length - 1) * net.V;

            auto probs = new float[net.V];
            float mx = logits[rowStart] / temperature;
            foreach(v; 1 .. net.V)
            {
                const float lv = logits[rowStart + v] / temperature;
                mx = max(mx, lv);
            }

            float total = 0;
            auto exs = new float[net.V];
            foreach(v; 0 .. net.V)
            {
                exs[v] = exp(logits[rowStart + v] / temperature - mx);
                total += exs[v];
            }

            const float inv = pow(total, -1.0f);
            foreach(v; 0 .. net.V)
                probs[v] = exs[v] * inv;

            token_id = weightedRandomIdx(probs, rng);

            if(token_id == BOS)
                break;

            sample ~= uchars[token_id];
            tokens ~= token_id;
        }

        writefln("sample %2d: %s", sample_idx + 1, sample);
    }

    stdout.flush();
    return 0;
}