"""Chọn ngữ cảnh có chứng chỉ: surface / pairwise / joint, exact bằng Fraction.

Mô hình tự hình thức hoá (chỉ lấy cảm hứng từ abstract arXiv:2612.41020):
vũ trụ fact có trọng số hữu tỉ, mỗi message là một tập con fact (bitmask),
mục tiêu giữ lại f(S) = trọng số hợp của các message được chọn (hàm phủ,
đơn điệu submodular). Chọn đúng k message.

Ba mức truy vấn:
- surface: điểm từng message f({m}); ước lượng tập = tổng điểm đơn.
- pairwise: cộng điểm đơn, trừ trọng số giao từng cặp.
- joint: f(S) thật.

Đẳng thức bao hàm-loại trừ theo từng fact có số lần phủ c:
  surface đếm c, pairwise đếm c - C(c,2), joint đếm min(c,1).
Nên surface >= joint (bằng iff rời nhau), pairwise <= joint (bằng iff
không fact nào nằm trong >= 3 message đã chọn): redundancy bậc ba trở lên
là thứ pairwise không nhìn thấy đúng.
"""
from fractions import Fraction as F
from itertools import combinations


def wsum(mask, w):
    s = F(0)
    i = 0
    while mask:
        if mask & 1:
            s += w[i]
        mask >>= 1
        i += 1
    return s


def union_mask(msgs, S):
    u = 0
    for i in S:
        u |= msgs[i]
    return u


def fval(msgs, S, w):
    """Giá trị joint thật của tập message S."""
    return wsum(union_mask(msgs, S), w)


def surface_est(msgs, S, w):
    return sum((fval(msgs, (i,), w) for i in S), F(0))


def pairwise_est(msgs, S, w):
    s = surface_est(msgs, S, w)
    for a, b in combinations(S, 2):
        s -= wsum(msgs[a] & msgs[b], w)
    return s


def cover_counts(msgs, S, nfacts):
    counts = [0] * nfacts
    for i in S:
        m = msgs[i]
        j = 0
        while m:
            if m & 1:
                counts[j] += 1
            m >>= 1
            j += 1
    return counts


def optimum(msgs, k, w):
    """Joint optimum bằng liệt kê; trả (giá trị, tập)."""
    best, arg = None, None
    for S in combinations(range(len(msgs)), k):
        v = fval(msgs, S, w)
        if best is None or v > best:
            best, arg = v, S
    return best, arg


def topk_surface(msgs, k, w, scores=None):
    if scores is None:
        scores = [fval(msgs, (i,), w) for i in range(len(msgs))]
    order = sorted(range(len(msgs)), key=lambda i: (-scores[i], i))
    return tuple(sorted(order[:k]))


def pairwise_argmax(msgs, k, w):
    best, arg = None, None
    for S in combinations(range(len(msgs)), k):
        v = pairwise_est(msgs, S, w)
        if best is None or v > best:
            best, arg = v, S
    return arg


def greedy(msgs, k, w):
    S = []
    for _ in range(k):
        cand = max(
            (i for i in range(len(msgs)) if i not in S),
            key=lambda i: (fval(msgs, tuple(S + [i]), w), -i),
        )
        S.append(cand)
    return tuple(sorted(S))


def swap_certificate(msgs, S, w):
    """Chứng chỉ 1-swap: không một lần đổi một-vào-một-ra nào cải thiện f.

    Trả (chấp nhận?, mức cải thiện swap tốt nhất). Đây là chứng chỉ cục bộ
    do lab tự định nghĩa; abstract không công bố dạng chứng chỉ của CE.
    """
    S = set(S)
    v = fval(msgs, tuple(sorted(S)), w)
    best_gain = None
    for out in S:
        for inn in range(len(msgs)):
            if inn in S:
                continue
            T = tuple(sorted((S - {out}) | {inn}))
            gain = fval(msgs, T, w) - v
            if best_gain is None or gain > best_gain:
                best_gain = gain
    if best_gain is None:
        best_gain = F(0)
    return best_gain <= 0, best_gain


def marginal_bound(msgs, S, k, w):
    """Cận trên submodular: OPT <= f(S) + tổng k marginal ngoài lớn nhất.

    Chứng chỉ biên chấp nhận khi cận này bằng f(S) (mọi marginal ngoài = 0).
    """
    S = set(S)
    base = fval(msgs, tuple(sorted(S)), w)
    deltas = sorted(
        (fval(msgs, tuple(sorted(S | {i})), w) - base
         for i in range(len(msgs)) if i not in S),
        reverse=True,
    )
    return base + sum(deltas[:k], F(0))


def escalate(msgs, k, w, audit=True):
    """Chính sách leo thang: surface -> pairwise -> chứng chỉ swap -> audit.

    Đếm truy vấn: surface n điểm đơn; pairwise thêm C(n,2) giao cặp;
    chứng chỉ k*(n-k) lần đánh giá swap; audit C(n,k) lần đánh giá joint.
    Trả dict: tập cuối, giá trị, mức dừng, số truy vấn từng mức.
    """
    n = len(msgs)
    queries = {"surface": n, "pairwise": 0, "certificate": 0, "audit": 0}
    cand = topk_surface(msgs, k, w)
    level = "surface"
    pw = pairwise_argmax(msgs, k, w)
    queries["pairwise"] = n * (n - 1) // 2
    if pw != cand:
        cand = pw
        level = "pairwise"
    accept, _ = swap_certificate(msgs, cand, w)
    queries["certificate"] = k * (n - k)
    if accept:
        return {"set": cand, "value": fval(msgs, cand, w),
                "level": level + "+cert", "queries": queries}
    if not audit:
        return {"set": cand, "value": fval(msgs, cand, w),
                "level": level + "+rejected", "queries": queries}
    from math import comb
    queries["audit"] = comb(n, k)
    val, arg = optimum(msgs, k, w)
    return {"set": arg, "value": val, "level": "audit", "queries": queries}


# --- Nén so với chọn (omission vs compression) ---------------------------
# Mỗi fact j tốn c_j từ để truyền đạt; message chứa fact thì truyền được
# fact đó. Ngân sách B từ, tối đa k message.
# - joint: chọn <=k message và tập fact con của hợp của chúng, tổng chi phí
#   <= B, tối đa trọng số fact giữ lại.
# - select-first: chọn k message tối ưu phủ (không nhìn ngân sách từ),
#   rồi nén hợp của chúng xuống B từ tối ưu (knapsack fact).
# - compress-first: nén mỗi message xuống floor(B/k) từ (giữ fact mật độ
#   trọng số/chi phí cao nhất, hoà theo chỉ số), rồi chọn k message nén
#   tối ưu phủ trong ngân sách B.

def _knapsack_facts(facts, w, c, budget):
    """facts: list chỉ số fact; trả (trọng số tối ưu, tập fact giữ)."""
    best, arg = F(0), ()
    for r in range(len(facts) + 1):
        for T in combinations(facts, r):
            if sum(c[j] for j in T) <= budget:
                v = sum((w[j] for j in T), F(0))
                if v > best:
                    best, arg = v, T
    return best, arg


def joint_select_compress(msgs, k, w, c, budget, nfacts):
    best, arg = F(0), ((), ())
    for r in range(k + 1):
        for S in combinations(range(len(msgs)), r):
            u = union_mask(msgs, S)
            facts = [j for j in range(nfacts) if u >> j & 1]
            v, kept = _knapsack_facts(facts, w, c, budget)
            if v > best:
                best, arg = v, (S, kept)
    return best, arg


def select_first(msgs, k, w, c, budget, nfacts):
    _, S = optimum(msgs, k, w)
    u = union_mask(msgs, S)
    facts = [j for j in range(nfacts) if u >> j & 1]
    v, kept = _knapsack_facts(facts, w, c, budget)
    return v, (S, kept)


def compress_message(mask, w, c, cap, nfacts):
    facts = [j for j in range(nfacts) if mask >> j & 1]
    facts.sort(key=lambda j: (-(w[j] / c[j]), j))
    kept, spent = 0, 0
    for j in facts:
        if spent + c[j] <= cap:
            kept |= 1 << j
            spent += c[j]
    return kept


def compress_first(msgs, k, w, c, budget, nfacts):
    cap = budget // k
    cmsgs = [compress_message(m, w, c, cap, nfacts) for m in msgs]
    best, arg = F(0), ()
    for S in combinations(range(len(msgs)), k):
        if sum(sum(c[j] for j in range(nfacts) if cmsgs[i] >> j & 1)
               for i in S) <= budget:
            v = fval(cmsgs, S, w)
            if v > best:
                best, arg = v, S
    return best, arg
