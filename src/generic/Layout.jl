# Table layout of the generic recursion: dependency closure of the observed windows, run-based tables,
# chunks and levels for the threaded fill. Port of Layout::build, ho_close and ho_prefix_lower of
# higher_order.cpp.
#
# A window (x_1, ..., x_d) is split into a prefix (x_1, ..., x_pd), pd = d - 1, and the run coordinate x_d.
# The table P~ is stored as runs: one contiguous run over x_d (length plen) per needed prefix. A prefix is
# identified by its offset po = sum_j c_j pstr_j (0-based, coordinate j = 0..pd-1 at position j + 1 of the
# vectors ext, pstr). The recursion of a cell uses the coordinate j(prefix) chosen by a rule (see ho_rule),
# so only prefixes reachable from the observed ones are needed (the closure).

# chunk of the threaded pass: about this many inner-loop terms; at most about HO_LEVEL_CHUNKS per level
const HO_CHUNK_WORK = 2.0e4
const HO_LEVEL_CHUNKS = 128
# a covariate-path thread needs about this many cells of the windows
const HO_COV_THREAD_CELLS = 1.0e4
# terms of a pass per thread at least (smaller passes use fewer threads)
const HO_THREAD_WORK = 2.0e6
# a level with fewer terms than this is run by the calling task (spawning costs more)
const HO_LEVEL_PAR_WORK = 1.0e5
# prefix offset spaces up to this size get a dense index (else a Dict)
const HO_DENSE_INDEX = Ref(1 << 24)
# memory limit that the layout checks apply (bytes)
const HO_MEM_LIMIT = Ref(HO_MEM_CAP)
# memory budget of the simulators for the cache and the table workspaces together (bytes)
const HO_SIM_BUDGET = Ref(HO_MEM_CAP)
# share of the assessment budget that the workspaces of the workers hold together
const HO_WORK_SHARE = 0.85

"""
    ho_mem_limit(bytes)

Set the memory limit of the table checks (HO_MEM_LIMIT) and return the previous value (as ho_mem_limit of the R
package): `bytes <= 0` the default HO_MEM_CAP, never below it and not above 40 percent of the physical memory; a
negative argument sets exactly `-bytes` (tests). The limit is global: concurrent calls share it.
"""
function ho_mem_limit(bytes::Real)
    old = HO_MEM_LIMIT[]
    if bytes < 0
        HO_MEM_LIMIT[] = -float(bytes)
        return old
    end
    lim = bytes > 0 ? float(bytes) : HO_MEM_CAP
    lim = min(lim, 0.4 * Float64(Sys.total_memory()))
    HO_MEM_LIMIT[] = max(lim, HO_MEM_CAP)
    return old
end

# run f() with the limit of ho_mem_limit(bytes); the previous value is restored on exit
function ho_with_mem_limit(f, bytes::Real)
    old = ho_mem_limit(bytes)
    try
        return f()
    finally
        HO_MEM_LIMIT[] = old
    end
end

"""
    HOMemGate(hard, share)

Budget shared by concurrent workers (MemGate of higher_order.cpp): `hard` is the largest request that is granted
when nothing else is held, `hard * share` the budget of all workers. A worker waits until its request fits.
"""
mutable struct HOMemGate
    cond::Threads.Condition
    hard::Float64
    cap::Float64
    free::Float64
end
HOMemGate(hard::Real, share::Real) = HOMemGate(Threads.Condition(), float(hard), float(hard) * share, float(hard) * share)

function ho_gate_acquire!(g::HOMemGate, bytes::Real)
    lock(g.cond)
    try
        while g.free < min(bytes, g.cap)
            wait(g.cond)
        end
        g.free -= bytes
    finally
        unlock(g.cond)
    end
    return nothing
end

function ho_gate_release!(g::HOMemGate, bytes::Real)
    lock(g.cond)
    try
        g.free += bytes
        notify(g.cond)
    finally
        unlock(g.cond)
    end
    return nothing
end

function ho_check_limit(bytes::Real, p::Int; atleast::Bool = false)
    bytes > HO_MEM_LIMIT[] && throw(ErrorException("coconots: the order-$p recursion needs " *
        (atleast ? "at least " : "about ") * "$(round(bytes / 1e9; digits = 3)) GB for one evaluation, above the " *
        "cap of $(HO_MEM_LIMIT[] / 1e9) GB (the counts are too large for this order)"))
    return nothing
end

# Coordinate (0-based; pd if the prefix is zero) that the recursion uses at the cells of the run of prefix c:
# the first nonzero entry (rule 0), the largest (rule 1: Poisson, one term per set) or the smallest positive
# entry (rule 2); ties go to the first. P~(x) does not depend on the choice.
function ho_rule(c::AbstractVector{Int}, pd::Int, rule::Int)
    j = pd
    @inbounds for i in 0:(pd - 1)
        c[i + 1] == 0 && continue
        if j == pd || (rule == 1 ? c[i + 1] > c[j + 1] : (rule == 2 && c[i + 1] < c[j + 1]))
            j = i
        end
    end
    return j
end
# Poisson (K = 1): largest; GP: smallest positive for the single windows of the covariate path, first nonzero
# for the shared tables
ho_rule_for(K::Int, single::Bool) = K == 1 ? 1 : (single ? 2 : 0)

# inner-loop terms of the forward recursion at the run of length len of prefix c
function ho_run_work(c::AbstractVector{Int}, pd::Int, rule::Int, K::Int, len::Int)
    j = ho_rule(c, pd, rule)
    j == pd && return Float64(len) * min(len, K)
    t = 1.0
    for sub in 0:((1 << (pd - 1)) - 1)
        mn = c[j + 1]
        b = 0
        for i in 0:(pd - 1)
            i == j && continue
            (sub >> b) & 1 == 1 && (mn = min(mn, c[i + 1]))
            b += 1
        end
        t += 2.0 * min(mn, K)
    end
    return len * t
end

# run lengths by prefix offset: dense vector (offset + 1) or Dict
@inline lenget(m::Vector{UInt8}, k::Int) = @inbounds m[k + 1]
@inline lenset!(m::Vector{UInt8}, k::Int, v::UInt8) = (@inbounds m[k + 1] = v; nothing)
@inline lenget(m::Dict{Int, UInt8}, k::Int) = get(m, k, 0x00)
@inline lenset!(m::Dict{Int, UInt8}, k::Int, v::UInt8) = (m[k] = v; nothing)

"""
    ho_close(pd, ext, pstr, K, rule, opo, olen, plen, base = -1.0, ord = 0)

Dependency closure of observed prefixes opo (offsets) with run lengths olen: the prefixes needed are those
reachable by y -> y - k 1_S', S' a set of prefix coordinates containing the leader j(y), k <= K. The run of a
dependency is as long as the longest run of the prefixes depending on it. plen (run length by offset, zero
for absent prefixes on entry) gets the run lengths; returns the needed prefixes by level (coordinate sum),
ascending offsets. Only steps k = 1 are taken (the step k is the step 1 repeated k times, as in C++).
base >= 0: stop with the memory error as soon as base plus the bytes counted so far exceed the limit.
"""
function ho_close(pd::Int, ext::Vector{Int}, pstr::Vector{Int}, K::Int, rule::Int, opo::AbstractVector{Int},
        olen::AbstractVector{Int}, plen, base::Float64 = -1.0, ord::Int = 0)
    maxlev = 0
    for j in 1:pd
        maxlev += ext[j] - 1
    end
    lv = [Int32[] for _ in 0:maxlev]
    c = zeros(Int, 5)
    for i in eachindex(opo)
        po = opo[i]
        lp = lenget(plen, po)
        if lp == 0
            r = po
            s = 0
            for j in 1:pd
                s += r ÷ pstr[j]
                r %= pstr[j]
            end
            push!(lv[s + 1], po)
        end
        lenset!(plen, po, UInt8(max(Int(lp), olen[i])))
    end
    bytes = 0.0
    oth = zeros(Int, 5)
    for l in maxlev:-1:1
        cur = lv[l + 1]
        for q in eachindex(cur)
            po = Int(cur[q])
            len = lenget(plen, po)
            bytes += 12.0 + 8.0 * len
            base >= 0.0 && base + bytes > HO_MEM_LIMIT[] && ho_check_limit(base + bytes, ord)
            r = po
            for i in 1:pd
                c[i] = r ÷ pstr[i]
                r %= pstr[i]
            end
            j = ho_rule(c, pd, rule)
            no = 0
            for i in 0:(pd - 1)
                i != j && (oth[(no += 1)] = i)
            end
            for sub in 0:((1 << (pd - 1)) - 1)
                mn = c[j + 1]
                ss = pstr[j + 1]
                cnt = 1
                for b in 0:(pd - 2)
                    if (sub >> b) & 1 == 1
                        mn = min(mn, c[oth[b + 1] + 1])
                        ss += pstr[oth[b + 1] + 1]
                        cnt += 1
                    end
                end
                min(mn, K) < 1 && continue
                par = po - ss
                lq = lenget(plen, par)
                lq == 0 && push!(lv[l - cnt + 1], par)
                lq < len && lenset!(plen, par, len)
            end
        end
    end
    for l in 0:maxlev
        sort!(lv[l + 1])
    end
    return lv
end

# Lower bound of the number of prefixes of the closure of the window prefix c0 (see the C++ source for the
# argument): the states reached by steps of the leader alone, with any of the other coordinates taken along.
function ho_prefix_lower(c0::AbstractVector{Int}, pd::Int, rule::Int)
    c = collect(c0[1:pd])
    if rule == 1
        total = 0.0
        while true
            M = maximum(c; init = 0)
            M == 0 && return total + 1.0
            g = count(==(M), c)
            m = maximum((x for x in c if x != M); init = 0)
            for tau in 0:(g * (M - m) - 1)
                t = 1.0
                for x in c
                    x < M && (t *= min(tau, x) + 1.0)
                end
                total += t
            end
            for i in 1:pd
                c[i] == M && (c[i] = m)
            end
        end
    end
    j = ho_rule(c, pd, rule)
    j == pd && return 1.0
    n = 0.0
    for r in 0:(c[j + 1] - 1)
        t = 1.0
        for i in 0:(pd - 1)
            i != j && (t *= min(r, c[i + 1]) + 1.0)
        end
        n += t
    end
    layer = 1.0
    for i in 0:(pd - 1)
        i != j && (layer *= min(c[j + 1], c[i + 1]) + 1.0)
    end
    c[j + 1] = 0
    return n + max(layer, ho_prefix_lower(c, pd, rule))
end

"""
    HOLayout

Run-based table layout of the order-p recursion on the closure of the observed windows (ho_layout), a dense
box (ho_box_layout), or one window of the covariate path (ho_set_window!).
"""
mutable struct HOLayout
    d::Int
    pd::Int
    rl::Int
    maxlen::Int
    npref::Int
    ncells::Int
    dense::Bool
    hashed::Bool
    rule::Int
    ext::Vector{Int}
    pstr::Vector{Int}
    work::Float64
    chk::Float64
    pstart::Vector{Int32}
    plen::Vector{UInt8}
    hstart::Dict{Int, Int32}
    hlen::Dict{Int, UInt8}
    pref::Vector{Int32}          # needed prefixes by level (general layouts)
    cpos::Vector{Int}            # chunk c (0-based) = prefix positions cpos[c+1]..cpos[c+2]-1 (0-based positions)
    clev::Vector{Int}            # level l (0-based) = chunks clev[l+1]..clev[l+2]-1
    cwork::Vector{Float64}       # terms of chunk c (index c + 1)
    corder::Vector{Int}          # the chunks of every level, most expensive first (same ranges as clev)
    lwork::Vector{Float64}       # terms of level l
    wcell::Vector{Int}           # distinct windows (0-based cell, ascending)
    wcnt::Vector{Int}            # and their multiplicities
end

HOLayout() = HOLayout(0, 0, 0, 0, 0, 0, false, false, 0, zeros(Int, 5), zeros(Int, 5), 0.0, 0.0, Int32[], UInt8[],
    Dict{Int, Int32}(), Dict{Int, UInt8}(), Int32[], Int[], Int[], Float64[], Int[], Float64[], Int[], Int[])

ho_nchunks(L::HOLayout) = length(L.cpos) - 1

# bytes held by the index structures of the layout
function ho_layout_bytes(L::HOLayout)
    return 4.0 * (length(L.pstart) + length(L.pref) + length(L.wcell) + length(L.wcnt) + length(L.cpos) +
                  length(L.clev)) + length(L.plen) + 16.0 * (length(L.hstart))
end

function ho_strides!(L::HOLayout)
    L.pd = L.d - 1
    if L.pd > 0
        L.pstr[L.pd] = 1
        for j in (L.pd - 1):-1:1
            L.pstr[j] = L.pstr[j + 1] * L.ext[j + 1]
        end
        L.npref = L.pstr[1] * L.ext[1]
    else
        L.npref = 1
    end
    L.rl = L.ext[L.pd + 1]
    return L
end

# run start (0-based cell) and length of prefix po (length 0: not in the closure)
@inline function ho_run(L::HOLayout, po::Int)
    if L.dense
        return (po * L.rl, L.rl)
    elseif L.hashed
        l = get(L.hlen, po, 0x00)
        return l == 0 ? (-1, 0) : (Int(L.hstart[po]), Int(l))
    end
    return (Int(@inbounds L.pstart[po + 1]), Int(@inbounds L.plen[po + 1]))
end

@inline function ho_decode!(L::HOLayout, po::Int, c::Vector{Int})
    for j in 1:L.pd
        c[j] = po ÷ L.pstr[j]
        po -= c[j] * L.pstr[j]
    end
    return c
end

"""
    ho_box_layout(ext)

Dense box 0..ext[j]-1 in every coordinate (runs of equal length, one chunk): the layout of ho_table.
"""
function ho_box_layout(ext::AbstractVector{Int})
    L = HOLayout()
    L.d = length(ext)
    cells = 1.0
    for j in 1:L.d
        L.ext[j] = ext[j]
        cells *= ext[j]
    end
    ho_check_limit(cells * 8.0, L.d - 1)
    ho_strides!(L)
    L.dense = true
    L.maxlen = L.rl
    L.ncells = Int(cells)
    L.cpos = [0, L.npref]
    L.clev = [0, 1]
    L.cwork = [0.0]
    L.corder = [0]
    L.lwork = [0.0]
    L.wcell = [L.ncells - 1]
    L.wcnt = [1]
    return L
end

"""
    ho_layout(d, win, K, ord; single = false, extra = 0.0)

Layout of the closure of the nw observed windows (rows of the nw x d matrix win) of the order-ord model; K is
the largest weight index used (1 for Poisson); single: rule of the single windows of the simulators; extra:
bytes already held by the caller (counted against the memory limit).
"""
function ho_layout(d::Int, win::AbstractMatrix{Int}, K::Int, ord::Int; single::Bool = false, extra::Float64 = 0.0)
    L = HOLayout()
    L.d = d
    L.rule = ho_rule_for(K, single)
    nw = size(win, 1)
    fill!(L.ext, 1)
    for j in 1:d
        L.ext[j] = maximum(@view win[:, j]) + 1
    end
    ho_strides!(L)
    pd = L.pd
    L.hashed = L.npref > HO_DENSE_INDEX[]
    key = zeros(Int, nw)
    olen = zeros(Int, nw)
    for i in 1:nw
        po = 0
        for j in 1:pd
            po += win[i, j] * L.pstr[j]
        end
        key[i] = po
        olen[i] = win[i, pd + 1] + 1
    end
    # refuse at once what the check after the closure would refuse (lower bound, see C++)
    fixed = extra + (L.hashed ? 0.0 : 5.0 * L.npref) + 8.0 * nw
    if pd > 0 && fixed + 8.0 * L.npref * L.rl > HO_MEM_LIMIT[]
        lp = 0.0
        lc = 0.0
        c = zeros(Int, 5)
        for i in 1:nw
            r = key[i]
            for j in 1:pd
                c[j] = r ÷ L.pstr[j]
                r %= L.pstr[j]
            end
            n = ho_prefix_lower(c, pd, L.rule)
            lp = max(lp, n)
            lc = max(lc, n * olen[i])
        end
        ho_check_limit(fixed + 12.0 * lp + 8.0 * lc, ord; atleast = true)
    end
    plen = L.hashed ? Dict{Int, UInt8}() : zeros(UInt8, L.npref)
    lv = ho_close(pd, L.ext, L.pstr, K, L.rule, key, olen, plen, fixed, ord)
    L.pref = Int32[]
    cells = 0.0
    L.maxlen = 0
    for l in eachindex(lv), po in lv[l]
        push!(L.pref, po)
        len = Int(lenget(plen, Int(po)))
        cells += len
        L.maxlen = max(L.maxlen, len)
    end
    L.chk = extra + 4.0 * (L.hashed ? 0.0 : L.npref) + 8.0 * (cells + nw) + 20.0 * length(L.pref)
    ho_check_limit(L.chk, ord)
    L.ncells = Int(cells)
    at = 0
    if L.hashed
        L.hlen = plen
        for po in L.pref
            L.hstart[Int(po)] = at
            at += Int(plen[Int(po)])
        end
    else
        L.plen = plen
        L.pstart = fill(Int32(-1), L.npref)
        for po in L.pref
            L.pstart[Int(po) + 1] = at
            at += Int(plen[Int(po) + 1])
        end
    end
    # chunks of about HO_CHUNK_WORK terms inside every level, at most about HO_LEVEL_CHUNKS per level
    wk = zeros(length(L.pref))
    c = zeros(Int, 5)
    L.work = 0.0
    for k in eachindex(L.pref)
        _, len = ho_run(L, Int(L.pref[k]))
        ho_decode!(L, Int(L.pref[k]), c)
        wk[k] = ho_run_work(c, pd, L.rule, K, len)
        L.work += wk[k]
    end
    L.cpos = [0]
    L.clev = [0]
    L.cwork = Float64[]
    L.lwork = Float64[]
    k = 0
    for l in eachindex(lv)
        cw = 0.0
        for i in eachindex(lv[l])
            cw += wk[k + i]
        end
        lw = cw
        cw = max(HO_CHUNK_WORK, cw / HO_LEVEL_CHUNKS)
        cum = 0.0
        for i in eachindex(lv[l])
            k += 1
            cum += wk[k]
            if cum >= cw || i == length(lv[l])
                push!(L.cpos, k)
                push!(L.cwork, cum)
                cum = 0.0
            end
        end
        push!(L.clev, length(L.cpos) - 1)
        push!(L.lwork, lw)
    end
    L.corder = zeros(Int, ho_nchunks(L))
    for l in 1:(length(L.clev) - 1)
        r = (L.clev[l] + 1):L.clev[l + 1]
        L.corder[r] = sortperm(@view(L.cwork[r]); rev = true, alg = MergeSort) .+ (L.clev[l] - 1)
    end
    # distinct windows with multiplicities
    cell = zeros(Int, nw)
    for i in 1:nw
        st, _ = ho_run(L, key[i])
        cell[i] = st + win[i, pd + 1]
    end
    sort!(cell)
    L.wcell = Int[]
    L.wcnt = Int[]
    i = 1
    while i <= nw
        j = i + 1
        while j <= nw && cell[j] == cell[i]
            j += 1
        end
        push!(L.wcell, cell[i])
        push!(L.wcnt, j - i)
        i = j
    end
    return L
end

"""
    HOWinSet

Closures of the single windows of the covariate path, built once per problem: the needed prefixes (by level) and
run lengths of window i at off[i]+1..off[i+1].
"""
struct HOWinSet
    po::Vector{Int32}
    len::Vector{UInt8}
    off::Vector{Int}
    cells::Vector{Int}
    maxcells::Int
    maxnpref::Int
    totcells::Float64
end

ho_winset_bytes(W::HOWinSet) = 5.0 * length(W.po) + 8.0 * length(W.off)

function ho_winset(d::Int, win::AbstractMatrix{Int}, K::Int)
    pd = d - 1
    nw = size(win, 1)
    po = Int32[]
    len = UInt8[]
    off = [0]
    cellsw = zeros(Int, nw)
    maxcells = 0
    maxnpref = 0
    tot = 0.0
    for i in 1:nw
        np = 1.0
        for j in 1:pd
            np *= win[i, j] + 1.0
        end
        np * 5.0 > HO_MEM_LIMIT[] && throw(ErrorException("coconots: the index map of one window exceeds the memory cap"))
        maxnpref = max(maxnpref, Int(np))
    end
    plen = zeros(UInt8, maxnpref)
    ext = zeros(Int, 5)
    pstr = zeros(Int, 5)
    rule = ho_rule_for(K, true)
    for i in 1:nw
        for j in 1:d
            ext[j] = win[i, j] + 1
        end
        if pd > 0
            pstr[pd] = 1
            for j in (pd - 1):-1:1
                pstr[j] = pstr[j + 1] * ext[j + 1]
            end
        end
        key = 0
        for j in 1:pd
            key += win[i, j] * pstr[j]
        end
        lv = ho_close(pd, ext, pstr, K, rule, [key], [win[i, d] + 1], plen)
        cells = 0
        for l in eachindex(lv), q in lv[l]
            push!(po, q)
            push!(len, plen[Int(q) + 1])
            cells += plen[Int(q) + 1]
            plen[Int(q) + 1] = 0
        end
        cells * 8.0 > HO_MEM_LIMIT[] && throw(ErrorException("coconots: the table of one window exceeds the memory cap"))
        cellsw[i] = cells
        maxcells = max(maxcells, cells)
        tot += cells
        push!(off, length(po))
    end
    return HOWinSet(po, len, off, cellsw, maxcells, maxnpref, tot)
end

# the tables of one window of the covariate path: closure of window i of W, plen/pstart reused between windows
function ho_set_window!(L::HOLayout, d::Int, win, i::Int, W::HOWinSet, K::Int)
    L.d = d
    L.dense = false
    L.hashed = false
    L.rule = ho_rule_for(K, true)
    for j in 1:d
        L.ext[j] = win[i, j] + 1
    end
    ho_strides!(L)
    if length(L.plen) < W.maxnpref
        L.plen = zeros(UInt8, W.maxnpref)
        L.pstart = zeros(Int32, W.maxnpref)
    end
    a, b = W.off[i] + 1, W.off[i + 1]
    n = b - a + 1
    resize!(L.pref, n)
    at = 0
    L.maxlen = 0
    @inbounds for k in 1:n
        po = W.po[a + k - 1]
        len = W.len[a + k - 1]
        L.pref[k] = po
        L.plen[po + 1] = len
        L.pstart[po + 1] = at
        at += len
        L.maxlen = max(L.maxlen, Int(len))
    end
    L.ncells = at
    L.cpos = [0, n]
    L.clev = [0, 1]
    L.cwork = [0.0]
    L.corder = [0]
    L.lwork = [0.0]
    key = 0
    for j in 1:L.pd
        key += win[i, j] * L.pstr[j]
    end
    L.wcell = [Int(L.pstart[key + 1]) + win[i, L.pd + 1]]
    L.wcnt = [1]
    return L
end

function ho_clear_window!(L::HOLayout)
    @inbounds for po in L.pref
        L.plen[po + 1] = 0
    end
    return L
end
