/*
All-resident GPU version of microgpt: params, activations, gradients and the
Adam state stay in Vulkan memory. A training step records every GEMM and every
elementwise kernel into one command buffer, so it needs a single submit.
Only tokens go up and the scalar loss comes back.
*/

import gpu_kernels;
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

enum uint E = 16;
enum uint BS = 16;
enum uint nH = 4;
enum uint hd = E / nH;
enum uint E4 = 64;
enum uint nL = 1;
enum float epsRms = 1e-5f;

float randomGauss(RNG)(ref RNG rng, float std)
{
    import std.math.exponential: logf = log;

    const u1 = uniform!("(]")(0.0f, 1.0f, rng);
    const u2 = uniform!("(]")(0.0f, 1.0f, rng);
    const z = sqrt(-2.0f * logf(u1)) * cos(2.0f * PI * u2);
    return z * std;
}

float[] allocMat(uint nout, uint nin, ref MinstdRand0 rng)
{
    auto a = new float[nout * nin];
    foreach(i; 0 .. nout)
        foreach(j; 0 .. nin)
            a[i * nin + j] = randomGauss(rng, 0.08f);
    return a;
}

/// Every live tensor. Sizes are maxima; the actual row count n is passed to kernels.
struct B
{
    GBuf tok, tgt, loss;
    GBuf x0, xm, xn;
    GBuf Q, K, Vc, P, S, PT, O, qh, kh, kht, vh, vht, xattn;
    GBuf z1, x1, xn1, h0, H, z2, x2, logits, probs;
    GBuf dlogits, dlogitsT, dX, dXT, dX0, dH, dHr, dHrT, dXn1, dX1, dX1T, dXattn;
    GBuf dOh, dPm, dS, dST, dQh, dKh, dVh;
    GBuf dQf, dKf, dVf, dQfT, dKfT, dVfT, dLq, dLk, dLv, dLxn, dXrN, dXr;
    GBuf dWlm, dWf2, dWf1, dWo, dWq, dWk, dWv;
    GBuf wtQ, wtK, wtV, wtO, wtF1, wtF2, wtLm;

    static B make(LogicalDevice dev, uint V, size_t numParams)
    {
        B b;
        b.tok       = new GBuf(dev, BS);
        b.tgt       = new GBuf(dev, BS);
        b.loss      = new GBuf(dev, BS);
        b.x0        = new GBuf(dev, BS * E);
        b.xm        = new GBuf(dev, BS * E);
        b.xn        = new GBuf(dev, BS * E);
        b.Q         = new GBuf(dev, BS * E);
        b.K         = new GBuf(dev, BS * E);
        b.Vc        = new GBuf(dev, BS * E);
        b.P         = new GBuf(dev, nH * BS * BS);
        b.S         = new GBuf(dev, nH * BS * BS);
        b.PT        = new GBuf(dev, nH * BS * BS);
        b.O         = new GBuf(dev, nH * BS * hd);
        b.qh        = new GBuf(dev, nH * BS * hd);
        b.kh        = new GBuf(dev, nH * BS * hd);
        b.kht       = new GBuf(dev, nH * hd * BS);
        b.vh        = new GBuf(dev, nH * BS * hd);
        b.vht       = new GBuf(dev, nH * hd * BS);
        b.xattn     = new GBuf(dev, BS * E);
        b.z1        = new GBuf(dev, BS * E);
        b.x1        = new GBuf(dev, BS * E);
        b.xn1       = new GBuf(dev, BS * E);
        b.h0        = new GBuf(dev, BS * E4);
        b.H         = new GBuf(dev, BS * E4);
        b.z2        = new GBuf(dev, BS * E);
        b.x2        = new GBuf(dev, BS * E);
        b.logits    = new GBuf(dev, BS * V);
        b.probs     = new GBuf(dev, BS * V);
        b.dlogits   = new GBuf(dev, BS * V);
        b.dlogitsT  = new GBuf(dev, V * BS);
        b.dX        = new GBuf(dev, BS * E);
        b.dXT       = new GBuf(dev, E * BS);
        b.dX0       = new GBuf(dev, BS * E);
        b.dH        = new GBuf(dev, BS * E4);
        b.dHr       = new GBuf(dev, BS * E4);
        b.dHrT      = new GBuf(dev, E4 * BS);
        b.dXn1      = new GBuf(dev, BS * E);
        b.dX1       = new GBuf(dev, BS * E);
        b.dX1T      = new GBuf(dev, E * BS);
        b.dXattn    = new GBuf(dev, BS * E);
        b.dOh       = new GBuf(dev, nH * BS * hd);
        b.dPm       = new GBuf(dev, nH * BS * BS);
        b.dS        = new GBuf(dev, nH * BS * BS);
        b.dST       = new GBuf(dev, nH * BS * BS);
        b.dQh       = new GBuf(dev, nH * BS * hd);
        b.dKh       = new GBuf(dev, nH * BS * hd);
        b.dVh       = new GBuf(dev, nH * BS * hd);
        b.dQf       = new GBuf(dev, BS * E);
        b.dKf       = new GBuf(dev, BS * E);
        b.dVf       = new GBuf(dev, BS * E);
        b.dQfT      = new GBuf(dev, E * BS);
        b.dKfT      = new GBuf(dev, E * BS);
        b.dVfT      = new GBuf(dev, E * BS);
        b.dLq       = new GBuf(dev, BS * E);
        b.dLk       = new GBuf(dev, BS * E);
        b.dLv       = new GBuf(dev, BS * E);
        b.dLxn      = new GBuf(dev, BS * E);
        b.dXrN      = new GBuf(dev, BS * E);
        b.dXr       = new GBuf(dev, BS * E);
        b.dWlm      = new GBuf(dev, V * E);
        b.dWf2      = new GBuf(dev, E * E4);
        b.dWf1      = new GBuf(dev, E4 * E);
        b.dWo       = new GBuf(dev, E * E);
        b.dWq       = new GBuf(dev, E * E);
        b.dWk       = new GBuf(dev, E * E);
        b.dWv       = new GBuf(dev, E * E);
        b.wtQ       = new GBuf(dev, E * E);
        b.wtK       = new GBuf(dev, E * E);
        b.wtV       = new GBuf(dev, E * E);
        b.wtO       = new GBuf(dev, E * E);
        b.wtF1      = new GBuf(dev, E * E4);
        b.wtF2      = new GBuf(dev, E4 * E);
        b.wtLm      = new GBuf(dev, E * V);
        return b;
    }

    void release()
    {
        foreach(ref g; this.tupleof)
            if(g)
                destroy(g);
    }
}

/// Offsets into the flat parameter vector (app.d order).
struct ParamsLayout
{
    uint V;
    size_t oWte, oWpe, oLm, oWq, oWk, oWv, oWo, oF1, oF2;
    size_t len;

    static ParamsLayout make(uint V)
    {
        ParamsLayout l;
        l.V = V;
        l.oWte = 0;
        l.oWpe = l.oWte + V * E;
        l.oLm  = l.oWpe + BS * E;
        l.oWq  = l.oLm + V * E;
        l.oWk  = l.oWq + E * E;
        l.oWv  = l.oWk + E * E;
        l.oWo  = l.oWv + E * E;
        l.oF1  = l.oWo + E * E;
        l.oF2  = l.oF1 + E4 * E;
        l.len  = l.oF2 + E * E4;
        return l;
    }
}

enum G : size_t
{
    q, k, v,
    sBase,
    oBase   = sBase + nH,
    z1      = oBase + nH,
    h0, z2, logits,
    dX, dWlm, dH, dWf2, dXn1, dWf1, dXattn, dWo,
    dpBase,
    dqBase  = dpBase + nH,
    dkBase  = dqBase + nH,
    dvBase  = dkBase + nH,
    dWq     = dvBase + nH,
    dWk, dWv, dLq, dLk, dLv,
    count,
}

enum W : size_t
{
    zeroGrads,
    zeroQf, zeroKf, zeroVf,
    zeroXattn,
    embedSum, rms0, rms1,
    exqBase,
    exkBase  = exqBase + nH,
    exvBase  = exkBase + nH,
    trKBase  = exvBase + nH,
    smBase   = trKBase + nH,
    scBase   = smBase + nH,
    add1     = scBase + nH,
    rmsn1, relu, add2, softmaxCe,
    dlogits, trDlogits, trDX, trDHr,
    reluBwd, rmsBwdN1, addX1, trX1,
    exDoBase,
    trVBase  = exDoBase + nH,
    smBwdBase = trVBase + nH,
    trSBase  = smBwdBase + nH,
    trPBase  = trSBase + nH,
    scqBase  = trPBase + nH,
    sckBase  = scqBase + nH,
    scvBase  = sckBase + nH,
    trQf     = scvBase + nH,
    trKf, trVf,
    addLq1, addLq2, rmsBwdXr, addXr, rmsBwdX0,
    embedWte, embedWpe,
    adam,
    trWBase,
    count = trWBase + 7,
}

final class Runner
{
    LogicalDevice device;
    PipelineFactory pipelines;
    CommandPool cmdPool;
    VkCommandBuffer cmd;

    B b;
    ParamsLayout pl;

    GBuf params, grads, mBuf, vBuf;

    GpuGemm[G.count] gm;
    EwKernel[W.count] ew;

    this(LogicalDevice dev, PipelineFactory pipes, uint V, ParamsLayout layout)
    {
        device = dev;
        pipelines = pipes;
        pl = layout;
        b = B.make(dev, V, pl.len);
        params = new GBuf(dev, pl.len);
        grads  = new GBuf(dev, pl.len);
        mBuf   = new GBuf(dev, pl.len);
        vBuf   = new GBuf(dev, pl.len);

        cmdPool = device.createCommandPool();
        cmd = cmdPool.allocateBuffers(1)[0];

        buildKernels();
    }

    ~this()
    {
        foreach(ref g; gm)
            if(g) destroy(g);
        foreach(ref k; ew)
            if(k) destroy(k);
        if(cmdPool) destroy(cmdPool);
        if(params) destroy(params);
        if(grads) destroy(grads);
        if(mBuf) destroy(mBuf);
        if(vBuf) destroy(vBuf);
        b.release();
    }

    private GpuGemm addG(GBuf a, size_t ao, GBuf cBuf, size_t co, GBuf outBuf, size_t oo)
    {
        auto g = new GpuGemm(device, pipelines);
        g.bind(0, a, ao);
        g.bind(1, cBuf, co);
        g.bind(2, outBuf, oo);
        return g;
    }

    private EwKernel addW(GBuf a, size_t ao, GBuf bBuf, size_t bo, GBuf dst, size_t dstOff, GBuf d, size_t doff)
    {
        auto k = new EwKernel(device, pipelines);
        k.bind(0, a, ao);
        k.bind(1, bBuf, bo);
        k.bind(2, dst, dstOff);
        k.bind(3, d, doff);
        return k;
    }

    private void buildKernels()
    {
        gm[G.q]  = addG(b.xn, 0, b.wtQ, 0, b.Q, 0);
        gm[G.k]  = addG(b.xn, 0, b.wtK, 0, b.K, 0);
        gm[G.v]  = addG(b.xn, 0, b.wtV, 0, b.Vc, 0);
        foreach(h; 0 .. nH)
        {
            gm[G.sBase + h] = addG(b.qh, h * BS * hd, b.kht, h * hd * BS, b.S, h * BS * BS);
            gm[G.oBase + h] = addG(b.P,  h * BS * BS, b.vh, h * BS * hd, b.O, h * BS * hd);
        }
        gm[G.z1]     = addG(b.xattn, 0, b.wtO, 0, b.z1, 0);
        gm[G.h0]     = addG(b.xn1, 0, b.wtF1, 0, b.h0, 0);
        gm[G.z2]     = addG(b.H, 0, b.wtF2, 0, b.z2, 0);
        gm[G.logits] = addG(b.x2, 0, b.wtLm, 0, b.logits, 0);

        gm[G.dX]   = addG(b.dlogits, 0, params, pl.oLm, b.dX, 0);
        gm[G.dWlm] = addG(b.dlogitsT, 0, b.x2, 0, grads, pl.oLm);
        gm[G.dH]   = addG(b.dX, 0, params, pl.oF2, b.dH, 0);
        gm[G.dWf2] = addG(b.dXT, 0, b.H, 0, grads, pl.oF2);
        gm[G.dXn1] = addG(b.dHr, 0, params, pl.oF1, b.dXn1, 0);
        gm[G.dWf1] = addG(b.dHrT, 0, b.xn1, 0, grads, pl.oF1);
        gm[G.dXattn] = addG(b.dX1, 0, params, pl.oWo, b.dXattn, 0);
        gm[G.dWo]  = addG(b.dX1T, 0, b.xattn, 0, grads, pl.oWo);
        foreach(h; 0 .. nH)
        {
            gm[G.dpBase + h] = addG(b.dOh, h * BS * hd, b.vht, h * hd * BS, b.dPm, h * BS * BS);
            gm[G.dqBase + h] = addG(b.dS, h * BS * BS, b.kh, h * BS * hd, b.dQh, h * BS * hd);
            gm[G.dkBase + h] = addG(b.dST, h * BS * BS, b.qh, h * BS * hd, b.dKh, h * BS * hd);
            gm[G.dvBase + h] = addG(b.PT, h * BS * BS, b.dOh, h * BS * hd, b.dVh, h * BS * hd);
        }
        gm[G.dWq] = addG(b.dQfT, 0, b.xn, 0, grads, pl.oWq);
        gm[G.dWk] = addG(b.dKfT, 0, b.xn, 0, grads, pl.oWk);
        gm[G.dWv] = addG(b.dVfT, 0, b.xn, 0, grads, pl.oWv);
        gm[G.dLq] = addG(b.dQf, 0, params, pl.oWq, b.dLq, 0);
        gm[G.dLk] = addG(b.dKf, 0, params, pl.oWk, b.dLk, 0);
        gm[G.dLv] = addG(b.dVf, 0, params, pl.oWv, b.dLv, 0);

        ew[W.zeroGrads]  = addW(grads, 0, grads, 0, grads, 0, grads, 0);
        ew[W.zeroQf]     = addW(b.dQf, 0, b.dQf, 0, b.dQf, 0, b.dQf, 0);
        ew[W.zeroKf]     = addW(b.dKf, 0, b.dKf, 0, b.dKf, 0, b.dKf, 0);
        ew[W.zeroVf]     = addW(b.dVf, 0, b.dVf, 0, b.dVf, 0, b.dVf, 0);
        ew[W.zeroXattn]  = addW(b.xattn, 0, b.xattn, 0, b.xattn, 0, b.xattn, 0);
        ew[W.embedSum]   = addW(params, pl.oWte, params, pl.oWpe, b.x0, 0, b.tok, 0);
        ew[W.rms0]       = addW(b.x0, 0, b.x0, 0, b.xm, 0, b.x0, 0);
        ew[W.rms1]       = addW(b.xm, 0, b.xm, 0, b.xn, 0, b.xm, 0);
        foreach(h; 0 .. nH)
        {
            ew[W.exqBase + h] = addW(b.Q, 0, b.Q, 0, b.qh, h * BS * hd, b.Q, 0);
            ew[W.exkBase + h] = addW(b.K, 0, b.K, 0, b.kh, h * BS * hd, b.K, 0);
            ew[W.exvBase + h] = addW(b.Vc, 0, b.Vc, 0, b.vh, h * BS * hd, b.Vc, 0);
            ew[W.trKBase + h] = addW(b.kh, h * BS * hd, b.kh, 0, b.kht, h * hd * BS, b.kh, 0);
            ew[W.smBase + h]  = addW(b.S, h * BS * BS, b.S, 0, b.P, h * BS * BS, b.S, 0);
            ew[W.scBase + h]  = addW(b.O, h * BS * hd, b.O, 0, b.xattn, 0, b.O, 0);
        }
        ew[W.add1]      = addW(b.z1, 0, b.xm, 0, b.x1, 0, b.z1, 0);
        ew[W.rmsn1]     = addW(b.x1, 0, b.x1, 0, b.xn1, 0, b.x1, 0);
        ew[W.relu]      = addW(b.h0, 0, b.h0, 0, b.H, 0, b.h0, 0);
        ew[W.add2]      = addW(b.z2, 0, b.x1, 0, b.x2, 0, b.z2, 0);
        ew[W.softmaxCe] = addW(b.logits, 0, b.loss, 0, b.probs, 0, b.tgt, 0);
        ew[W.dlogits]   = addW(b.probs, 0, b.probs, 0, b.dlogits, 0, b.tgt, 0);
        ew[W.trDlogits] = addW(b.dlogits, 0, b.dlogits, 0, b.dlogitsT, 0, b.dlogits, 0);
        ew[W.trDX]      = addW(b.dX, 0, b.dX, 0, b.dXT, 0, b.dX, 0);
        ew[W.trDHr]     = addW(b.dHr, 0, b.dHr, 0, b.dHrT, 0, b.dHr, 0);
        ew[W.reluBwd]   = addW(b.H, 0, b.dH, 0, b.dHr, 0, b.H, 0);
        ew[W.rmsBwdN1]  = addW(b.x1, 0, b.dXn1, 0, b.dXrN, 0, b.x1, 0);
        ew[W.addX1]     = addW(b.dX, 0, b.dXrN, 0, b.dX1, 0, b.dX, 0);
        ew[W.trX1]      = addW(b.dX1, 0, b.dX1, 0, b.dX1T, 0, b.dX1, 0);
        foreach(h; 0 .. nH)
        {
            ew[W.exDoBase + h]  = addW(b.dXattn, 0, b.dXattn, 0, b.dOh, h * BS * hd, b.dXattn, 0);
            ew[W.trVBase + h]   = addW(b.vh, h * BS * hd, b.vh, 0, b.vht, h * hd * BS, b.vh, 0);
            ew[W.smBwdBase + h] = addW(b.P, h * BS * BS, b.dPm, h * BS * BS, b.dS, h * BS * BS, b.P, 0);
            ew[W.trSBase + h]   = addW(b.dS, h * BS * BS, b.dS, 0, b.dST, h * BS * BS, b.dS, 0);
            ew[W.trPBase + h]   = addW(b.P, h * BS * BS, b.P, 0, b.PT, h * BS * BS, b.P, 0);
            ew[W.scqBase + h]   = addW(b.dQh, h * BS * hd, b.dQh, 0, b.dQf, 0, b.dQh, 0);
            ew[W.sckBase + h]   = addW(b.dKh, h * BS * hd, b.dKh, 0, b.dKf, 0, b.dKh, 0);
            ew[W.scvBase + h]   = addW(b.dVh, h * BS * hd, b.dVh, 0, b.dVf, 0, b.dVh, 0);
        }
        ew[W.trQf] = addW(b.dQf, 0, b.dQf, 0, b.dQfT, 0, b.dQf, 0);
        ew[W.trKf] = addW(b.dKf, 0, b.dKf, 0, b.dKfT, 0, b.dKf, 0);
        ew[W.trVf] = addW(b.dVf, 0, b.dVf, 0, b.dVfT, 0, b.dVf, 0);
        ew[W.addLq1]    = addW(b.dLq, 0, b.dLk, 0, b.dLxn, 0, b.dLq, 0);
        ew[W.addLq2]    = addW(b.dLxn, 0, b.dLv, 0, b.dLxn, 0, b.dLxn, 0);
        ew[W.rmsBwdXr]  = addW(b.xm, 0, b.dLxn, 0, b.dXrN, 0, b.xm, 0);
        ew[W.addXr]     = addW(b.dX1, 0, b.dXrN, 0, b.dXr, 0, b.dX1, 0);
        ew[W.rmsBwdX0]  = addW(b.x0, 0, b.dXr, 0, b.dX0, 0, b.x0, 0);
        ew[W.embedWte]  = addW(b.dX0, 0, grads, 0, grads, 0, b.tok, 0);
        ew[W.embedWpe]  = addW(b.dX0, 0, grads, 0, grads, 0, b.dX0, 0);
        ew[W.adam]      = addW(params, 0, grads, 0, mBuf, 0, vBuf, 0);

        ew[W.trWBase + 0] = addW(params, pl.oWq, params, 0, b.wtQ, 0, params, 0);
        ew[W.trWBase + 1] = addW(params, pl.oWk, params, 0, b.wtK, 0, params, 0);
        ew[W.trWBase + 2] = addW(params, pl.oWv, params, 0, b.wtV, 0, params, 0);
        ew[W.trWBase + 3] = addW(params, pl.oWo, params, 0, b.wtO, 0, params, 0);
        ew[W.trWBase + 4] = addW(params, pl.oF1, params, 0, b.wtF1, 0, params, 0);
        ew[W.trWBase + 5] = addW(params, pl.oF2, params, 0, b.wtF2, 0, params, 0);
        ew[W.trWBase + 6] = addW(params, pl.oLm, params, 0, b.wtLm, 0, params, 0);
    }

    void barrier()
    {
        VkMemoryBarrier bar = {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            srcAccessMask: VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &bar, 0, null, 0, null,
        );
    }

    void runGemm(size_t idx, uint M, uint N, uint K, float alpha = 1.0f, float beta = 0.0f)
    {
        gm[idx].record(cmd, M, N, K, alpha, beta);
        barrier();
    }

    void runEw(size_t idx, EwOp op, uint n, uint d1 = 0, uint d2 = 0,
               float f1 = 0, float f2 = 0, float f3 = 0, float f4 = 0,
               float f5 = 0, float f6 = 0, uint i1 = 0)
    {
        EwParams p;
        p.op = op; p.n = n; p.d1 = d1; p.d2 = d2;
        p.f1 = f1; p.f2 = f2; p.f3 = f3; p.f4 = f4; p.f5 = f5; p.f6 = f6;
        p.i1 = i1;
        ew[idx].record(cmd, p);
        barrier();
    }

    void begin()
    {
        VkCommandBufferBeginInfo bi = {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkBeginCommandBuffer(cmd, &bi).vkCheck;
    }

    void endAndSubmit()
    {
        vkEndCommandBuffer(cmd).vkCheck;
        VkSubmitInfo si = {
            sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount: 1,
            pCommandBuffers: &cmd,
        };
        auto fence = device.createFence;
        scope(exit) destroy(fence);
        vkResetFences(device, 1, fence.fence.vkPtr).vkCheck;
        device.submitQueue(si, fence.fence.vk);
        vkWaitForFences(device.device, 1, fence.fence.vkPtr, VK_TRUE, ulong.max).vkCheck;
        device.flushRetired(0);
    }

    void recordForward(uint n)
    {
        const uint nE = n * E;
        const float divider = pow(cast(float) hd, 0.5f);

        runEw(W.zeroXattn, EwOp.zero, BS * E);
        runEw(W.embedSum, EwOp.embedSum, nE, E);
        runEw(W.rms0, EwOp.rmsFwd, n, E, 0, epsRms);
        runEw(W.rms1, EwOp.rmsFwd, n, E, 0, epsRms);

        runGemm(G.q, n, E, E);
        runGemm(G.k, n, E, E);
        runGemm(G.v, n, E, E);

        foreach(h; 0 .. nH)
        {
            runEw(W.exqBase + h, EwOp.extract, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
            runEw(W.exkBase + h, EwOp.extract, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
            runEw(W.exvBase + h, EwOp.extract, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
        }
        foreach(h; 0 .. nH)
            runEw(W.trKBase + h, EwOp.transpose, BS * hd, BS, hd);
        foreach(h; 0 .. nH)
        {
            runGemm(G.sBase + h, n, BS, hd);
            runEw(W.smBase + h, EwOp.softmaxCausal, n, BS, 0, divider);
            runGemm(G.oBase + h, n, hd, BS);
            runEw(W.scBase + h, EwOp.scatter, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
        }

        runGemm(G.z1, n, E, E);
        runEw(W.add1, EwOp.add, nE);
        runEw(W.rmsn1, EwOp.rmsFwd, n, E, 0, epsRms);
        runGemm(G.h0, n, E4, E);
        runEw(W.relu, EwOp.relu, n * E4);
        runGemm(G.z2, n, E, E4);
        runEw(W.add2, EwOp.add, nE);
        runGemm(G.logits, n, pl.V, E);
        runEw(W.softmaxCe, EwOp.softmaxCe, n, pl.V, 0, 0, 1.0f);
    }

    void recordBackward(uint n, size_t step)
    {
        const uint nE = n * E;
        const float nInv = 1.0f / cast(float) n;
        const float divider = pow(cast(float) hd, 0.5f);
        const float invDivider = 1.0f / divider;

        runEw(W.zeroGrads, EwOp.zero, cast(uint) pl.len);
        runEw(W.zeroQf, EwOp.zero, BS * E);
        runEw(W.zeroKf, EwOp.zero, BS * E);
        runEw(W.zeroVf, EwOp.zero, BS * E);

        runEw(W.dlogits, EwOp.dlogits, n * pl.V, pl.V, 0, nInv);
        runEw(W.trDlogits, EwOp.transpose, n * pl.V, n, pl.V);

        runGemm(G.dX, n, E, pl.V);
        runGemm(G.dWlm, pl.V, E, n);
        runEw(W.trDX, EwOp.transpose, nE, n, E);

        runGemm(G.dH, n, E4, E);
        runEw(W.reluBwd, EwOp.reluBwd, n * E4);
        runEw(W.trDHr, EwOp.transpose, n * E4, n, E4);

        runGemm(G.dWf2, E, E4, n);
        runGemm(G.dWf1, E4, E, n);
        runGemm(G.dXn1, n, E, E4);
        runEw(W.rmsBwdN1, EwOp.rmsBwd, n, E, 0, epsRms);
        runEw(W.addX1, EwOp.add, nE);
        runEw(W.trX1, EwOp.transpose, nE, n, E);

        runGemm(G.dXattn, n, E, E);
        runGemm(G.dWo, E, E, n);

        foreach(h; 0 .. nH)
        {
            runEw(W.exDoBase + h, EwOp.extract, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
            runEw(W.trVBase + h, EwOp.transpose, BS * hd, BS, hd);
        }
        foreach(h; 0 .. nH)
            runGemm(G.dpBase + h, n, BS, hd);
        foreach(h; 0 .. nH)
        {
            runEw(W.smBwdBase + h, EwOp.softmaxBwd, n, BS, 0, invDivider);
            runEw(W.trSBase + h, EwOp.transpose, BS * BS, BS, BS);
            runEw(W.trPBase + h, EwOp.transpose, BS * BS, BS, BS);
        }
        foreach(h; 0 .. nH)
        {
            runGemm(G.dqBase + h, n, hd, BS);
            runGemm(G.dkBase + h, n, hd, BS);
            runGemm(G.dvBase + h, n, hd, BS);
        }
        foreach(h; 0 .. nH)
        {
            runEw(W.scqBase + h, EwOp.scatter, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
            runEw(W.sckBase + h, EwOp.scatter, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
            runEw(W.scvBase + h, EwOp.scatter, n * hd, E, hd, 0, 0, 0, 0, 0, 0, h * hd);
        }
        runEw(W.trQf, EwOp.transpose, nE, n, E);
        runEw(W.trKf, EwOp.transpose, nE, n, E);
        runEw(W.trVf, EwOp.transpose, nE, n, E);

        runGemm(G.dWq, E, E, n);
        runGemm(G.dWk, E, E, n);
        runGemm(G.dWv, E, E, n);
        runGemm(G.dLq, n, E, E);
        runGemm(G.dLk, n, E, E);
        runGemm(G.dLv, n, E, E);

        runEw(W.addLq1, EwOp.add, nE);
        runEw(W.addLq2, EwOp.add, nE);
        runEw(W.rmsBwdXr, EwOp.rmsBwd, n, E, 0, epsRms);
        runEw(W.addXr, EwOp.add, nE);
        runEw(W.rmsBwdX0, EwOp.rmsBwd, n, E, 0, epsRms);

        runEw(W.embedWte, EwOp.embedWte, pl.V * E, E, n, 0, 0, 0, 0, 0, 0, cast(uint) pl.oWte);
        runEw(W.embedWpe, EwOp.embedWpe, nE, 0, 0, 0, 0, 0, 0, 0, 0, cast(uint) pl.oWpe);
    }

    void recordAdam(uint step, uint numSteps)
    {
        const float lr = 0.01f, b1 = 0.85f, b2 = 0.99f, epsAdam = 1e-8f;
        const float lrT = lr * (1.0f - cast(float) step / cast(float) numSteps);
        runEw(W.adam, EwOp.adam, cast(uint) pl.len, 0, 0,
              b1, b2, pow(b1, cast(float) step + 1.0f), pow(b2, cast(float) step + 1.0f),
              lrT, epsAdam);

        runEw(W.trWBase + 0, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 1, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 2, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 3, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 4, EwOp.transpose, E4 * E, E4, E);
        runEw(W.trWBase + 5, EwOp.transpose, E * E4, E, E4);
        runEw(W.trWBase + 6, EwOp.transpose, pl.V * E, pl.V, E);
    }

    void initialTransposes()
    {
        begin();
        runEw(W.trWBase + 0, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 1, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 2, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 3, EwOp.transpose, E * E, E, E);
        runEw(W.trWBase + 4, EwOp.transpose, E4 * E, E4, E);
        runEw(W.trWBase + 5, EwOp.transpose, E * E4, E, E4);
        runEw(W.trWBase + 6, EwOp.transpose, pl.V * E, pl.V, E);
        endAndSubmit();
    }
}

int main(string[] args)
{
    version(linux)
        registerMemoryAssertHandler();

    int stepLimit = -1;
    foreach(i; 0 .. args.length)
        if(args[i] == "--steps" && i + 1 < args.length)
            stepLimit = to!int(args[i + 1]);

    const char*[] ext;
    auto vk = new Instance("microgpt-all", 1, ext);
    alias reqs = Requirements!(GpuGemm, EwKernel);
    auto selected = vk.findSuitablePhysicalDevice!reqs;
    auto device = selected.createLogicalDevice();
    auto pipelines = new PipelineFactory(device, frameSetBindings, null, false);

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

    const dstring uchars = docs.join.dup.sort.uniq.array;
    const size_t BOS = uchars.length;
    const uint V = cast(uint) (uchars.length + 1);
    auto pl = ParamsLayout.make(V);

    auto r = new Runner(device, pipelines, V, pl);
    scope(exit) destroy(vk);
    scope(exit) destroy(device);
    scope(exit) destroy(pipelines);
    scope(exit) destroy(r);

    // initialise the parameter buffer exactly like app.d
    auto hostParams = new float[pl.len];
    foreach(i; 0 .. V * E) hostParams[i] = randomGauss(rng, 0.08f);
    foreach(i; 0 .. BS * E) hostParams[pl.oWpe + i] = randomGauss(rng, 0.08f);
    foreach(i; 0 .. V * E) hostParams[pl.oLm + i] = randomGauss(rng, 0.08f);
    foreach(off; [pl.oWq, pl.oWk, pl.oWv, pl.oWo])
        foreach(i; 0 .. E * E) hostParams[off + i] = randomGauss(rng, 0.08f);
    foreach(i; 0 .. E4 * E) hostParams[pl.oF1 + i] = randomGauss(rng, 0.08f);
    foreach(i; 0 .. E * E4) hostParams[pl.oF2 + i] = randomGauss(rng, 0.08f);
    r.params.host[] = hostParams[];
    r.initialTransposes();

    writeln("num docs: ", docs.length);
    writeln("vocab size: ", V);
    writeln("num params: ", pl.len);
    writeln("backend: Vulkan all-resident");
    stdout.flush();

    const uint numSteps = 1000;
    auto sw = StopWatch(AutoStart.no);
    sw.start();

    foreach(step; 0 .. numSteps)
    {
        auto doc = docs[step % docs.length];
        size_t[] tokens = [BOS];
        foreach(ch; doc)
        {
            const p = uchars.countUntil(ch);
            enforce(p + 1, "index not found");
            tokens ~= cast(size_t) p;
        }
        tokens ~= BOS;
        const uint n = cast(uint) min(BS, tokens.length - 1);
        assert(n > 0);

        foreach(i; 0 .. n)
        {
            r.b.tok.host[i] = cast(float) tokens[i];
            r.b.tgt.host[i] = cast(float) tokens[i + 1];
        }

        r.begin();
        r.recordForward(n);
        r.recordBackward(n, step);
        r.recordAdam(step, numSteps);
        r.endAndSubmit();

        float loss = 0;
        foreach(i; 0 .. n) loss += r.b.loss.host[i];
        loss /= cast(float) n;

        if(stepLimit > 0 && step + 1 >= stepLimit)
        {
            writefln("step %4d / %4d | loss %.4f", step + 1, numSteps, loss);
            return 0;
        }
        writef("step %4d / %4d | loss %.4f        \r", step + 1, numSteps, loss);
        if(step % 25 == 24)
            stdout.flush();
    }

    sw.stop();
    writefln("\nelapsed(us): %s", sw.peek().total!"usecs");

    // inference: forward only, sample from the last position
    const float temperature = 0.5f;
    writefln("\n--- inference (new, hallucinated names) ---");
    foreach(sample_idx; 0 .. 20)
    {
        size_t[] tokens = [BOS];
        string sample;
        foreach(pos; 0 .. BS)
        {
            const uint n = cast(uint) tokens.length;
            foreach(i; 0 .. n) r.b.tok.host[i] = cast(float) tokens[i];
            r.begin();
            r.recordForward(n);
            r.endAndSubmit();

            const size_t row = (n - 1) * V;
            auto probs = r.b.logits.host[row .. row + V].dup;
            float mx = -float.infinity;
            foreach(v; 0 .. V) mx = max(mx, probs[v] / temperature);
            float total = 0;
            foreach(ref p; probs)
            {
                p = exp(p / temperature - mx);
                total += p;
            }
            foreach(ref p; probs) p /= total;

            float rr = uniform!("[]")(0.0f, 1.0f, rng);
            float acc = 0;
            size_t tokenId = V - 1;
            foreach(v; 0 .. V)
            {
                acc += probs[v];
                if(rr <= acc) { tokenId = v; break; }
            }
            if(tokenId == BOS) break;
            sample ~= uchars[tokenId];
            tokens ~= tokenId;
        }
        writefln("sample %2d: %s", sample_idx + 1, sample);
    }

    stdout.flush();
    return 0;
}
