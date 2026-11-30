// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// Commit-then-challenge settlement of per-round Shapley estimates (accuracy utility).
/// Lifecycle of round r:
///   1. commitRound (server): root of the per-example output rows, hash of aggregation weights. The rows hold, for every
///      validation example, the label and the quantised logits q_i and curvature vectors g_i of all n clients; they
///      fully determine the surrogate game. Seed source: client nonces (commitNonce / revealNonce) or, with
///      commitRoundBeacon, the hash of a block fixed at commitment time (fixSeed); either way the seed is unknown
///      when the server commits.
///   2. postEstimate (server): values (fixed point, 1e-6), gain, trace root, statistics root and the round parameters
///      (T residual permutations, Ts surrogate permutations, m validation examples, budget B, correct counts v0, vN).
///      Budget balance is checked on-chain.
///   3. challenge window: anyone can submit a one-transaction fraud proof. Every step from the committed rows and model
///      utilities to the posted values is covered:
///        challengePerm      a committed permutation differs from Fisher-Yates(keccak(seed, tag, t));
///        challengeFit       committed curvatures violate the normal equations of the fit on the committed LOO logits;
///        challengeCell/Set  a committed surrogate correctness bit differs from its integer recomputation from a row;
///        challengeLeafPop   a statistics leaf uses a correct-count that differs from the popcount of a committed bit map;
///        challengeLeafShape a statistics leaf is malformed, misplaced, or ends a residual permutation at v != vN;
///        challengeNode      an internal node of the statistics tree is not the sum of its children;
///        challengeBudget    T differs from the budget rule (recomputed from the seed);
///        challengeAggregate a posted value differs by more than one unit from the aggregation of the root statistics
///                           (combination weight, shrinkage target, James-Stein factor), recomputed on-chain.
///      A valid proof voids the round and pays the server's bond to the challenger.
///   4. finalize (anyone): after the window, credits the values.
/// Statistics tree: positional binary tree of depth D = ceil(log2 L) over L canonical leaves (then empty leaves).
///   leaf  j = keccak(0x10, j, payload)           (vector derived on-chain from the payload)
///   inner   = keccak(0x11, left, right, keccak(vec)), vec = 8n+2 big-endian int64, the sum of the children's vectors.
///   vector blocks (n each): Phi_calm, Phi_oa, R1, R2, Q11, Q22, Q12, Pq; then sN_calm, sN_oa.
///   leaves, exact mode (n <= 12): CALM sets mask 1..2^n-1, OA sets, then residual permutations t = 0..T-1;
///          sampled mode: CALM antithetic pairs t = 0..Ts/2-1, OA pairs, then residual permutations.
contract CalmLedger {
    address public immutable server;
    uint256 public immutable window;
    uint256 public bond;
    mapping(address => int256) public credit;
    mapping(address => bool) public isClient;

    struct Round {
        bytes32 outputsRoot; bytes32 weightsHash; bytes32 seed; bytes32 traceRoot; bytes32 valuesDigest; bytes32 statsRoot;
        uint64 n; uint64 K; uint64 postedAt; uint64 beaconBlock; uint32 nCommitted; uint32 nRevealed; bool seedFinal; bool voided; bool done;
    }
    struct Params { uint32 T; uint32 Ts; uint32 m; uint32 B; uint32 v0; uint32 vN; }
    mapping(uint256 => Round) public rounds;
    mapping(uint256 => Params) public params;
    mapping(uint256 => mapping(address => bytes32)) public nonceHash;

    event Fraud(uint256 indexed round, address challenger, uint8 kind);

    constructor(address[] memory clients, uint256 window_) payable {
        server = msg.sender; window = window_; bond = msg.value;
        for (uint256 i = 0; i < clients.length; i++) isClient[clients[i]] = true;
    }

    modifier onlyServer() { require(msg.sender == server, "server"); _; }

    function commitRound(uint256 r, bytes32 outputsRoot, bytes32 weightsHash, uint64 n, uint64 K) external onlyServer {
        Round storage R = rounds[r];
        require(R.outputsRoot == 0, "committed");
        R.outputsRoot = outputsRoot; R.weightsHash = weightsHash; R.n = n; R.K = K;
    }

    /// beacon mode: the seed is the hash of block (commit block + delay), unknown at commitment time
    function commitRoundBeacon(uint256 r, bytes32 outputsRoot, bytes32 weightsHash, uint64 n, uint64 K, uint64 delay) external onlyServer {
        Round storage R = rounds[r];
        require(R.outputsRoot == 0 && delay > 0, "committed");
        R.outputsRoot = outputsRoot; R.weightsHash = weightsHash; R.n = n; R.K = K; R.beaconBlock = uint64(block.number) + delay;
    }

    function fixSeed(uint256 r) external {
        Round storage R = rounds[r];
        require(R.beaconBlock != 0 && !R.seedFinal && block.number > R.beaconBlock && block.number <= R.beaconBlock + 256, "beacon");
        R.seed = keccak256(abi.encodePacked(blockhash(R.beaconBlock), r)); R.seedFinal = true;
    }

    function commitNonce(uint256 r, bytes32 h) external {
        require(isClient[msg.sender] && rounds[r].outputsRoot != 0 && rounds[r].beaconBlock == 0 && nonceHash[r][msg.sender] == 0, "nonce");
        nonceHash[r][msg.sender] = h; rounds[r].nCommitted++;
    }

    function revealNonce(uint256 r, bytes32 nonce) external {
        Round storage R = rounds[r];
        require(!R.seedFinal && nonceHash[r][msg.sender] == keccak256(abi.encodePacked(nonce)), "reveal");
        nonceHash[r][msg.sender] = bytes32(uint256(1));
        R.seed = keccak256(abi.encodePacked(R.seed, nonce)); R.nRevealed++;
        if (R.nRevealed == R.nCommitted) R.seedFinal = true;
    }

    function postEstimate(uint256 r, int256[] calldata values, int256 gain, bytes32 traceRoot, bytes32 statsRoot, Params calldata P) external onlyServer {
        Round storage R = rounds[r];
        require(R.seedFinal && R.postedAt == 0, "state");
        require(values.length == R.n, "len");
        require(P.m > 0 && P.B >= 2 * R.n + 2 && (R.n <= 12 || (P.Ts >= 4 && P.Ts % 2 == 0)), "params");
        require(gain * int256(uint256(P.m)) == (int256(uint256(P.vN)) - int256(uint256(P.v0))) * 1e6, "gain");
        int256 s;
        for (uint256 i = 0; i < values.length; i++) s += values[i];
        require(s == gain, "budget balance");
        R.traceRoot = traceRoot; R.statsRoot = statsRoot; params[r] = P;
        R.valuesDigest = keccak256(abi.encode(values)); R.postedAt = uint64(block.number);
    }

    function finalize(uint256 r, address[] calldata clients, int256[] calldata values) external {
        Round storage R = rounds[r];
        require(R.postedAt != 0 && !R.voided && !R.done && block.number > R.postedAt + window, "window");
        require(keccak256(abi.encode(values)) == R.valuesDigest && clients.length == values.length, "digest");
        for (uint256 i = 0; i < values.length; i++) credit[clients[i]] += values[i];
        R.done = true;
    }

    // ------------------------------------------------------------------------------------------ fraud proofs: trace
    function _verify(bytes32 leaf, bytes32[] calldata proof, bytes32 root) internal pure returns (bool) {
        bytes32 h = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 p = proof[i];
            h = h < p ? keccak256(abi.encodePacked(h, p)) : keccak256(abi.encodePacked(p, h));
        }
        return h == root;
    }

    function permOf(bytes32 seed, uint8 tag, uint256 t, uint256 n) public pure returns (uint16[] memory p) {
        p = new uint16[](n);
        for (uint256 i = 0; i < n; i++) p[i] = uint16(i);
        for (uint256 j = n - 1; j > 0; j--) {
            uint256 k = uint256(keccak256(abi.encodePacked(seed, tag, t, j))) % (j + 1);
            (p[j], p[k]) = (p[k], p[j]);
        }
    }

    /// ptag 1: surrogate permutation t; ptag 3: its reversal (antithetic partner); ptag 2: residual permutation t
    function _permP(bytes32 seed, uint8 ptag, uint256 t, uint256 n) internal pure returns (uint16[] memory p) {
        if (ptag != 3) return permOf(seed, ptag, t, n);
        uint16[] memory a = permOf(seed, 1, t, n); p = new uint16[](n);
        for (uint256 i = 0; i < n; i++) p[i] = a[n - 1 - i];
    }

    function _open(uint256 r) internal view returns (Round storage R) {
        R = rounds[r];
        require(R.postedAt != 0 && !R.voided && !R.done && block.number <= R.postedAt + window, "closed");
    }

    function _fraud(uint256 r, uint8 kind) internal {
        rounds[r].voided = true; uint256 b = bond; bond = 0;
        emit Fraud(r, msg.sender, kind);
        (bool ok, ) = payable(msg.sender).call{value: b}(""); require(ok, "pay");
    }

    /// leaf = keccak(0x00, tag, t, perm)
    function challengePerm(uint256 r, uint8 tag, uint256 t, uint16[] calldata perm, bytes32[] calldata proof) external {
        Round storage R = _open(r);
        require(_verify(keccak256(abi.encodePacked(uint8(0), tag, t, perm)), proof, R.traceRoot), "leaf");
        uint16[] memory p = permOf(R.seed, tag, t, R.n);
        bool same = perm.length == p.length;
        for (uint256 i = 0; same && i < p.length; i++) same = (perm[i] == p[i]);
        require(!same, "no fraud");
        _fraud(r, 0);
    }

    struct Cell { uint8 ptag; uint8 kind; uint256 t; uint256 k; uint256 m; uint8 y; }

    /// cell leaf = keccak(0x01, ptag, kind, t, k, bitmap): bit m = surrogate (kind 0: CALM, 1: OA) prediction of example
    /// m correct for the prefix of length k+1 of permutation (ptag, t); row leaf = keccak(m, y, row), row = n*K int32
    /// logits followed by n*K int32 curvatures (big-endian, scale fixed off-chain); weights are integers.
    function challengeCell(uint256 r, Cell calldata c, bytes calldata bitmap, bytes32[] calldata pTrace,
                           bytes calldata row, bytes32[] calldata pRow, uint256[] calldata w) external {
        Round storage R = _open(r);
        require(_verify(keccak256(abi.encodePacked(uint8(1), c.ptag, c.kind, c.t, c.k, bitmap)), pTrace, R.traceRoot), "trace");
        require(_verify(keccak256(abi.encodePacked(c.m, c.y, row)), pRow, R.outputsRoot), "row");
        require(keccak256(abi.encodePacked(w)) == R.weightsHash, "weights");
        bool claimed = (uint8(bitmap[c.m >> 3]) >> (c.m & 7)) & 1 == 1;
        require(claimed != (_predict(R, _permP(R.seed, c.ptag, c.t, R.n), c.k + 1, row, w, c.kind == 1) == c.y), "no fraud");
        _fraud(r, 1);
    }

    /// exact mode (n <= 12): set leaf = keccak(0x02, kind, mask, bitmap) for every non-empty coalition `mask`
    function challengeSet(uint256 r, uint8 kind, uint256 mask, uint256 m, uint8 y, bytes calldata bitmap, bytes32[] calldata pTrace,
                          bytes calldata row, bytes32[] calldata pRow, uint256[] calldata w) external {
        Round storage R = _open(r);
        require(R.n <= 12 && mask != 0 && mask < (uint256(1) << R.n), "mask");
        require(_verify(keccak256(abi.encodePacked(uint8(2), kind, mask, bitmap)), pTrace, R.traceRoot), "trace");
        require(_verify(keccak256(abi.encodePacked(m, y, row)), pRow, R.outputsRoot), "row");
        require(keccak256(abi.encodePacked(w)) == R.weightsHash, "weights");
        uint16[] memory p = new uint16[](R.n); uint256 len;
        for (uint256 i = 0; i < R.n; i++) if ((mask >> i) & 1 == 1) p[len++] = uint16(i);
        bool claimed = (uint8(bitmap[m >> 3]) >> (m & 7)) & 1 == 1;
        require(claimed != (_predict(R, p, len, row, w, kind == 1) == y), "no fraud");
        _fraud(r, 2);
    }

    /// integer surrogate prediction for the coalition p[0..len-1] (oa: without the curvature term)
    function _predict(Round storage R, uint16[] memory p, uint256 len, bytes calldata row, uint256[] calldata w, bool oa) internal view returns (uint256 best) {
        uint256 K = R.K; uint256 go = oa ? 0 : uint256(R.n) * K * 4;
        uint256 WS;
        for (uint256 j = 0; j < len; j++) WS += w[p[j]];
        int256 bestScore = type(int256).min;
        for (uint256 cls = 0; cls < K; cls++) {
            int256 lin; int256 cur;
            for (uint256 j = 0; j < len; j++) {
                uint256 i = p[j];
                lin += int256(w[i]) * _i32(row, (i * K + cls) * 4);
                if (go != 0) cur += int256(w[i] * (WS - w[i])) * _i32(row, go + (i * K + cls) * 4);
            }
            // W_S^2 * z_k(S) = W_S * sum w_i q_ik - 1/2 sum w_i (W_S - w_i) g_ik ; compare 2x to stay integral
            int256 score = 2 * int256(WS) * lin - cur;
            if (score > bestScore) { bestScore = score; best = cls; }
        }
    }

    function _i32(bytes calldata b, uint256 o) internal pure returns (int256) {
        return int256(int32(uint32(bytes4(b[o:o + 4]))));
    }

    /// loo leaf (trace) = keccak(0x03, j, loo), loo = (n+1)*K int32 logits of example j for the coalitions N\{0}, ...,
    /// N\{n-1}, N (scale as the rows). Fraud: for class c the committed curvatures g_{.jc} of row j violate the normal
    /// equations of the fit, (M^T M + lambda I) g = M^T R with lambda = 1e-6, by more than the quantisation tolerance.
    function challengeFit(uint256 r, uint256 j, uint256 c, uint8 y, bytes calldata row, bytes32[] calldata pRow,
                          bytes calldata loo, bytes32[] calldata pLoo, uint256[] calldata w) external {
        Round storage R = _open(r);
        require(_verify(keccak256(abi.encodePacked(j, y, row)), pRow, R.outputsRoot), "row");
        require(_verify(keccak256(abi.encodePacked(uint8(3), j, loo)), pLoo, R.traceRoot), "loo");
        require(keccak256(abi.encodePacked(w)) == R.weightsHash, "weights");
        require(fitViolated(R.n, R.K, c, row, loo, w), "no fraud");
        _fraud(r, 8);
    }

    /// fixed point 1e18; M_ki = -a_ki(1-a_ki)/2 for the rows k = N\{0..n-1}, N; R_k = z_kc(L_k) - sum_i a_ki q_ic
    function fitViolated(uint256 n, uint256 K, uint256 c, bytes calldata row, bytes calldata loo, uint256[] calldata w) public pure returns (bool) {
        unchecked {
            int256 E = 1e18; uint256 WN;
            int256[] memory q = new int256[](n); int256[] memory gg = new int256[](n);
            for (uint256 i = 0; i < n; i++) { WN += w[i]; q[i] = _i32(row, (i * K + c) * 4); gg[i] = _i32(row, ((n + i) * K + c) * 4); }
            int256[] memory M = new int256[]((n + 1) * n); int256[] memory Rk = new int256[](n + 1);
            int256[] memory Sk = new int256[](n + 1); int256[] memory Mg = new int256[](n + 1);
            for (uint256 k = 0; k <= n; k++) {
                int256 Wk = int256(k < n ? WN - w[k] : WN); int256 oa; int256 s; int256 mg;
                for (uint256 i = 0; i < n; i++) {
                    if (i == k) continue;
                    int256 a = int256(w[i]) * E / Wk; int256 m_ = -(a * (E - a)) / (2 * E);
                    M[k * n + i] = m_; s += m_; oa += a * q[i]; mg += m_ * gg[i];
                }
                Rk[k] = _i32(loo, (k * K + c) * 4) * E - oa; Sk[k] = s; Mg[k] = mg;
            }
            for (uint256 i = 0; i < n; i++) {
                // tolerance: |A dg| <= 1/2 sum_l A_il (g rounded) plus |M^T dR| <= sum_k |M_ki| (logits rounded), plus slack
                int256 lhs = 1e12 * gg[i]; int256 rhs; int256 tol = 5e11 + 1e6;
                for (uint256 k = 0; k <= n; k++) {
                    int256 m_ = M[k * n + i];
                    if (m_ == 0) continue;
                    lhs += m_ * Mg[k] / E; rhs += m_ * Rk[k] / E; tol += m_ * Sk[k] / (2 * E) - m_;
                }
                if (lhs - rhs > tol || rhs - lhs > tol) return true;
            }
            return false;
        }
    }

    // ------------------------------------------------------------------------------------------ fraud proofs: statistics
    function _u32(bytes calldata b, uint256 k) internal pure returns (int256) { return int256(uint256(uint32(bytes4(b[4 * k:4 * k + 4])))); }
    function _e(bytes calldata v, uint256 k) internal pure returns (int256) { return int256(int64(uint64(bytes8(v[8 * k:8 * k + 8])))); }

    function layout(uint256 r) public view returns (uint256 Lsur, uint256 L, uint256 D) {
        Round storage R = rounds[r];
        Lsur = R.n <= 12 ? 2 * ((uint256(1) << R.n) - 1) : params[r].Ts;
        L = Lsur + params[r].T;
        while ((uint256(1) << D) < L) D++;
    }

    function _pop(bytes calldata b) internal pure returns (int256 c) {
        for (uint256 i = 0; i < b.length; i++) { uint8 x = uint8(b[i]); while (x != 0) { x &= x - 1; c++; } }
    }

    /// vector of leaf j (ok = false: malformed payload, or a residual permutation not ending at vN)
    function leafVec(uint256 r, uint256 j, bytes calldata pl) public view returns (int256[] memory v, bool ok) {
        Round storage R = rounds[r]; Params storage P = params[r];
        uint256 n = R.n; (uint256 Lsur, uint256 L, ) = layout(r);
        v = new int256[](8 * n + 2);
        if (j >= L) return (v, pl.length == 0);
        if (j < Lsur && n <= 12) {
            if (pl.length != 4) return (v, false);
            uint256 h = (uint256(1) << n) - 1; uint256 kind = j < h ? 0 : 1; uint256 mask = (j % h) + 1;
            int256 pop = _u32(pl, 0); uint256 s;
            for (uint256 i = 0; i < n; i++) if ((mask >> i) & 1 == 1) s++;
            int256 wIn = _fact(s - 1) * _fact(n - s); int256 wOut = s < n ? _fact(s) * _fact(n - 1 - s) : int256(0);
            for (uint256 i = 0; i < n; i++) v[kind * n + i] = ((mask >> i) & 1 == 1) ? wIn * pop : -wOut * pop;
            if (mask == h) v[8 * n + kind] = pop;
            return (v, true);
        }
        if (j < Lsur) {
            if (pl.length != 8 * n) return (v, false);
            uint256 half = P.Ts / 2; uint256 kind = j < half ? 0 : 1; uint256 t = j % half;
            uint16[] memory p = permOf(R.seed, 1, t, n);
            int256 prevA = int256(uint256(P.v0)); int256 prevB = prevA;
            for (uint256 k = 0; k < n; k++) {
                int256 a = _u32(pl, k); int256 b = _u32(pl, n + k);
                v[kind * n + p[k]] += a - prevA; v[kind * n + p[n - 1 - k]] += b - prevB; prevA = a; prevB = b;
            }
            if (kind == 0) for (uint256 i = 0; i < n; i++) v[7 * n + i] = v[i] * v[i];
            if (t == 0) v[8 * n + kind] = _u32(pl, n - 1);
            return (v, true);
        }
        if (pl.length != 12 * n || _u32(pl, n - 1) != int256(uint256(P.vN))) return (v, false);
        {
            uint16[] memory p = permOf(R.seed, 2, j - Lsur, n);
            int256 pr; int256 p0;
            for (uint256 k = 0; k < n; k++) {
                int256 vk = _u32(pl, k); int256 a = (vk - _u32(pl, n + k)) - pr; int256 b = (vk - _u32(pl, 2 * n + k)) - p0;
                pr += a; p0 += b; uint256 i = p[k];
                v[2 * n + i] = a; v[3 * n + i] = b; v[4 * n + i] = a * a; v[5 * n + i] = b * b; v[6 * n + i] = a * b;
            }
        }
        return (v, true);
    }

    function _fact(uint256 a) internal pure returns (int256 f) { f = 1; for (uint256 i = 2; i <= a; i++) f *= int256(i); }

    /// positional path from a node at depth sib.length with index idx to the statistics root; vh[l] = keccak(vec) of
    /// the ancestor l+1 levels up
    function _root(bytes32 h, uint256 idx, bytes32[] calldata sib, bytes32[] calldata vh) internal pure returns (bytes32) {
        for (uint256 l = 0; l < sib.length; l++) {
            h = (idx & 1) == 1 ? keccak256(abi.encodePacked(uint8(0x11), sib[l], h, vh[l])) : keccak256(abi.encodePacked(uint8(0x11), h, sib[l], vh[l]));
            idx >>= 1;
        }
        return h;
    }

    struct Path { uint256 idx; bytes32[] sib; bytes32[] vh; }

    function challengeLeafShape(uint256 r, Path calldata q, bytes calldata pl) external {
        Round storage R = _open(r);
        require(_root(keccak256(abi.encodePacked(uint8(0x10), q.idx, pl)), q.idx, q.sib, q.vh) == R.statsRoot, "path");
        (, , uint256 D) = layout(r);
        (, bool ok) = leafVec(r, q.idx, pl);
        require(q.sib.length != D || !ok, "no fraud");
        _fraud(r, 5);
    }

    /// which = 0: first pop block (CALM / pair member A), 1: second (OA / pair member B); k: position; the bit map is the
    /// committed one the canonical leaf refers to
    function challengeLeafPop(uint256 r, Path calldata q, bytes calldata pl, uint256 which, uint256 k, bytes calldata bitmap, bytes32[] calldata pTrace) external {
        Round storage R = _open(r);
        require(_root(keccak256(abi.encodePacked(uint8(0x10), q.idx, pl)), q.idx, q.sib, q.vh) == R.statsRoot, "path");
        (uint256 Lsur, uint256 L, uint256 D) = layout(r);
        require(q.sib.length == D && q.idx < L && which < 2 && k < R.n, "shape");
        uint256 n = R.n; bytes32 leaf; int256 claimed;
        if (q.idx < Lsur && n <= 12) {
            uint256 h = (uint256(1) << n) - 1;
            leaf = keccak256(abi.encodePacked(uint8(2), uint8(q.idx < h ? 0 : 1), (q.idx % h) + 1, bitmap)); claimed = _u32(pl, 0);
        } else if (q.idx < Lsur) {
            uint256 half = params[r].Ts / 2;
            leaf = keccak256(abi.encodePacked(uint8(1), uint8(which == 0 ? 1 : 3), uint8(q.idx < half ? 0 : 1), q.idx % half, k, bitmap));
            claimed = _u32(pl, which * n + k);
        } else {
            uint256 t = q.idx - Lsur;
            if (n <= 12) {
                uint16[] memory p = permOf(R.seed, 2, t, n); uint256 mask;
                for (uint256 i = 0; i <= k; i++) mask |= uint256(1) << p[i];
                leaf = keccak256(abi.encodePacked(uint8(2), uint8(which), mask, bitmap));
            } else {
                leaf = keccak256(abi.encodePacked(uint8(1), uint8(2), uint8(which), t, k, bitmap));
            }
            claimed = _u32(pl, (1 + which) * n + k);
        }
        require(_verify(leaf, pTrace, R.traceRoot), "trace");
        require(_pop(bitmap) != claimed, "no fraud");
        _fraud(r, 6);
    }

    struct Child { bytes32 a; bytes32 b; bytes data; }

    function challengeNode(uint256 r, Path calldata q, bytes calldata vec, Child calldata cl, Child calldata cr) external {
        Round storage R = _open(r);
        (, , uint256 D) = layout(r);
        bytes32 hl; bytes32 hr; int256[] memory vl; int256[] memory vr; bool ok = true;
        uint256 dim = 8 * R.n + 2;
        if (q.sib.length + 1 == D) {
            bool o1; bool o2;
            hl = keccak256(abi.encodePacked(uint8(0x10), 2 * q.idx, cl.data)); (vl, o1) = leafVec(r, 2 * q.idx, cl.data);
            hr = keccak256(abi.encodePacked(uint8(0x10), 2 * q.idx + 1, cr.data)); (vr, o2) = leafVec(r, 2 * q.idx + 1, cr.data);
            ok = o1 && o2;
        } else {
            hl = keccak256(abi.encodePacked(uint8(0x11), cl.a, cl.b, keccak256(cl.data)));
            hr = keccak256(abi.encodePacked(uint8(0x11), cr.a, cr.b, keccak256(cr.data)));
        }
        require(_root(keccak256(abi.encodePacked(uint8(0x11), hl, hr, keccak256(vec))), q.idx, q.sib, q.vh) == R.statsRoot, "path");
        bool fraud = q.sib.length >= D || !ok || vec.length != 8 * dim;
        if (!fraud && q.sib.length + 1 != D) fraud = cl.data.length != 8 * dim || cr.data.length != 8 * dim;
        for (uint256 i = 0; !fraud && i < dim; i++) {
            int256 a = q.sib.length + 1 == D ? vl[i] : _e(cl.data, i);
            int256 b = q.sib.length + 1 == D ? vr[i] : _e(cr.data, i);
            fraud = _e(vec, i) != a + b;
        }
        require(fraud, "no fraud");
        _fraud(r, 4);
    }

    /// T of the budget rule: residual permutations (tag 2) are taken in order while the distinct coalitions evaluated
    /// (empty, N, singletons, leave-one-outs, then new prefixes) stay within B
    function budgetT(uint256 r) public view returns (uint256 t) {
        Round storage R = rounds[r]; uint256 n = R.n; uint256 B = params[r].B;
        uint256 cnt = 2 * n + 2; uint256 P = 1;
        while (P < 4 * (B + n)) P <<= 1;
        uint256[] memory tab = new uint256[](P); uint256[] memory cand = new uint256[](n);   // open addressing; masks are non-zero
        unchecked {
            for (t = 0; ; t++) {
                uint16[] memory p = permOf(R.seed, 2, t, n); uint256 mask; uint256 nc; uint256 fresh;
                for (uint256 k = 0; k + 3 <= n; k++) {
                    mask |= uint256(1) << p[k];
                    if (k == 0) continue;
                    uint256 h = uint256(keccak256(abi.encodePacked(mask))) & (P - 1);
                    while (tab[h] != 0 && tab[h] != mask) h = (h + 1) & (P - 1);
                    if (tab[h] == 0) { cand[nc++] = mask; fresh++; }
                }
                if (cnt + fresh > B) return t;
                cnt += fresh;
                for (uint256 x = 0; x < nc; x++) {
                    uint256 h = uint256(keccak256(abi.encodePacked(cand[x]))) & (P - 1);
                    while (tab[h] != 0) h = (h + 1) & (P - 1);
                    tab[h] = cand[x];
                }
            }
        }
    }

    function challengeBudget(uint256 r) external {
        _open(r);
        require(budgetT(r) != params[r].T, "no fraud");
        _fraud(r, 7);
    }

    /// on-chain aggregation of the root statistics into values (1e18 = one utility unit)
    function aggregateOf(uint256 r, bytes calldata vec) public view returns (int256[] memory x) {
        Round storage R = rounds[r]; Params storage P = params[r];
        uint256 n = R.n; int256 N = int256(n); int256 Q = 1e18; int256 T = int256(uint256(P.T));
        int256 F = n <= 12 ? _fact(n) : int256(uint256(P.Ts));
        int256 v0 = int256(uint256(P.v0)); int256 gain = (int256(uint256(P.vN)) - v0) * Q;
        int256[] memory pb = new int256[](n); int256[] memory ob = new int256[](n);
        int256 gC = (_e(vec, 8 * n) - v0) * Q; int256 gO = (_e(vec, 8 * n + 1) - v0) * Q;
        {
            int256 sc; int256 so;
            for (uint256 i = 0; i < n; i++) { pb[i] = _e(vec, i) * Q / F; ob[i] = _e(vec, n + i) * Q / F; sc += pb[i]; so += ob[i]; }
            for (uint256 i = 0; i < n; i++) { pb[i] = pb[i] - sc / N + gC / N; ob[i] = ob[i] - so / N + gO / N; }
        }
        x = new int256[](n);
        if (T == 0) { for (uint256 i = 0; i < n; i++) x[i] = (pb[i] + (gain - gC) / N) / int256(uint256(P.m)); return x; }
        int256 al = Q; int256 Vf; int256 Vo; int256 Cc;
        if (T >= 2) {
            for (uint256 i = 0; i < n; i++) {
                int256 r1 = _e(vec, 2 * n + i); int256 r2 = _e(vec, 3 * n + i);
                Vf += T * _e(vec, 4 * n + i) - r1 * r1; Vo += T * _e(vec, 5 * n + i) - r2 * r2; Cc += T * _e(vec, 6 * n + i) - r1 * r2;
            }
            int256 den = Vf + Vo - 2 * Cc;
            if (den > 0) { al = (Vo - Cc) * Q / den; if (al < 0) al = 0; if (al > Q) al = Q; }
        }
        int256[] memory ue = new int256[](n); int256 a;
        {
            int256 dd; int256 nm;
            for (uint256 i = 0; i < n; i++) {
                int256 a1 = pb[i] + _e(vec, 2 * n + i) * Q / T; int256 a2 = ob[i] + _e(vec, 3 * n + i) * Q / T;
                ue[i] = (al * a1 + (Q - al) * a2) / Q;
                int256 to = ob[i] + (gain - gO) / N; int256 d = pb[i] + (gain - gC) / N - to;
                ob[i] = to; pb[i] = d; dd += d * d / Q; nm += (ue[i] - to) * d / Q;
            }
            if (dd > 0) { a = nm * Q / dd; if (a < 0) a = 0; if (a > Q) a = Q; }
        }
        int256 dv;
        for (uint256 i = 0; i < n; i++) { ob[i] = ob[i] + a * pb[i] / Q; pb[i] = ue[i] - ob[i]; dv += pb[i] * pb[i] / Q; }
        int256 c;
        if (T >= 2) {
            int256 noise = ((al * al / Q) * Vf + ((Q - al) * (Q - al) / Q) * Vo + (2 * al * (Q - al) / Q) * Cc) / (T * T * (T - 1));
            if (n > 12) {
                int256 k2 = int256(uint256(P.Ts / 2));
                for (uint256 i = 0; i < n; i++) noise += (k2 * _e(vec, 7 * n + i) - _e(vec, i) * _e(vec, i)) * Q / (4 * k2 * k2 * (k2 - 1));
            }
            if (dv > 0) { c = Q - noise * Q / dv; if (c < 0) c = 0; } else c = noise == 0 ? Q : int256(0);
        }
        for (uint256 i = 0; i < n; i++) x[i] = (ob[i] + c * pb[i] / Q) / int256(uint256(P.m));
    }

    function challengeAggregate(uint256 r, bytes32 hl, bytes32 hr, bytes calldata vec, int256[] calldata values) external {
        Round storage R = _open(r);
        require(keccak256(abi.encodePacked(uint8(0x11), hl, hr, keccak256(vec))) == R.statsRoot, "root");
        require(keccak256(abi.encode(values)) == R.valuesDigest, "values");
        bool fraud = vec.length != 8 * (8 * R.n + 2);
        if (!fraud) {
            int256[] memory x = aggregateOf(r, vec);
            for (uint256 i = 0; !fraud && i < x.length; i++) { int256 d = values[i] * 1e12 - x[i]; fraud = d > 1e12 || d < -1e12; }
        }
        require(fraud, "no fraud");
        _fraud(r, 3);
    }
}
