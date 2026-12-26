"""Benchmark ctxcert-lab: 10 bảng, exact Fraction (census đều dùng đường
nguyên nhanh đã đối chiếu core trong test). Chạy: python3 -m benchmarks.bench
"""
import random
import time
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

from ctxcert.core import (
    compress_first, escalate, fval, greedy, joint_select_compress,
    marginal_bound, optimum, pairwise_argmax, pairwise_est, select_first,
    surface_est, swap_certificate, topk_surface,
)

FAMILY = [0b000110, 0b010010, 0b001110, 0b100110,
          0b000111, 0b000101, 0b011100]


def table1_uniform_census():
    print("== 1. Census đều: n=6 message 2-subset của 4 fact, k=3, "
          "46656 họ message ==")
    subsets = [(1 << a) | (1 << b) for a, b in combinations(range(4), 2)]
    cnt = 0
    surf_gap = pair_gap = greedy_gap = 0
    surf_eq = pair_eq = greedy_eq = 0
    cert_tot = cert_false = 0
    surf_over = pair_under = 0
    levels = {}
    for msgs in product(subsets, repeat=6):
        cnt += 1
        vals = {S: bin(msgs[S[0]] | msgs[S[1]] | msgs[S[2]]).count("1")
                for S in combinations(range(6), 3)}
        opt = max(vals.values())
        singles = [2] * 6  # mọi message đúng 2 fact trọng số 1
        surf_pick = (0, 1, 2)  # surface hoà hoàn toàn, phá hoà theo chỉ số
        # pairwise estimate nguyên: 6 - tổng giao cặp
        pair_est = {}
        for S in vals:
            inter = sum(bin(msgs[a] & msgs[b]).count("1")
                        for a, b in combinations(S, 2))
            pair_est[S] = 6 - inter
            surf_over += 6 - vals[S]
            pair_under += vals[S] - pair_est[S]
        pair_pick = max(pair_est, key=lambda S: (pair_est[S], tuple(-i for i in S)))
        # greedy nguyên
        chosen = []
        for _ in range(3):
            cand = max((i for i in range(6) if i not in chosen),
                       key=lambda i: (bin(
                           (msgs[chosen[0]] if chosen else 0) |
                           (msgs[chosen[1]] if len(chosen) > 1 else 0) |
                           msgs[i]).count("1"), -i))
            chosen.append(cand)
        greedy_pick = tuple(sorted(chosen))
        for name, pick in (("surf", surf_pick), ("pair", pair_pick),
                           ("greedy", greedy_pick)):
            gap = opt - vals[pick]
            if name == "surf":
                surf_gap += gap; surf_eq += gap == 0
            elif name == "pair":
                pair_gap += gap; pair_eq += gap == 0
            else:
                greedy_gap += gap; greedy_eq += gap == 0
        for S, v in vals.items():
            sset = set(S)
            if all(vals[tuple(sorted((sset - {o}) | {i}))] <= v
                   for o in S for i in range(6) if i not in sset):
                cert_tot += 1
                cert_false += v < opt
        # leo thang: pairwise pick luôn được chứng chỉ chấp nhận ở census này
        lvl = "surface+cert" if pair_pick == surf_pick else "pairwise+cert"
        levels[lvl] = levels.get(lvl, 0) + 1
    nsets = cnt * 20
    print(f"surface: gap TB {surf_gap/cnt:.4f}, tối ưu {surf_eq/cnt:.4f} "
          f"(hoà điểm hoàn toàn: surface không có tín hiệu)")
    print(f"pairwise: gap TB {pair_gap/cnt:.4f}, tối ưu {pair_eq/cnt:.4f}")
    print(f"greedy: gap TB {greedy_gap/cnt:.4f}, tối ưu {greedy_eq/cnt:.4f}")
    print(f"ước lượng trên mọi tập: surface thừa TB {surf_over/nsets:.4f}, "
          f"pairwise thiếu TB {pair_under/nsets:.4f}")
    print(f"chứng chỉ 1-swap: {cert_tot} tập được chấp nhận, "
          f"sai {cert_false}")
    print(f"leo thang dừng ở: {levels}")


def table2_weight_census():
    print("\n== 2. Census trọng số {1,2,3}^6 trên họ 7 message cố định, k=3 ==")
    cnt = 0
    agg = {k: F(0) for k in ("surf", "pair", "greedy", "esc", "noaudit")}
    eq = {k: 0 for k in ("surf", "pair", "greedy", "esc")}
    maxgap = {k: F(0) for k in ("surf", "pair", "greedy")}
    cert_tot = cert_false = 0
    cert_maxgap = F(0)
    levels = {}
    queries = F(0)
    for wv in product([1, 2, 3], repeat=6):
        w = [F(x) for x in wv]
        cnt += 1
        opt, _ = optimum(FAMILY, 3, w)
        for name, pick in (("surf", topk_surface(FAMILY, 3, w)),
                           ("pair", pairwise_argmax(FAMILY, 3, w)),
                           ("greedy", greedy(FAMILY, 3, w))):
            gap = opt - fval(FAMILY, pick, w)
            agg[name] += gap
            eq[name] += gap == 0
            maxgap[name] = max(maxgap[name], gap)
        for S in combinations(range(7), 3):
            accept, _ = swap_certificate(FAMILY, S, w)
            if accept:
                cert_tot += 1
                gap = opt - fval(FAMILY, S, w)
                if gap > 0:
                    cert_false += 1
                    cert_maxgap = max(cert_maxgap, gap)
        r = escalate(FAMILY, 3, w)
        levels[r["level"]] = levels.get(r["level"], 0) + 1
        agg["esc"] += opt - r["value"]
        eq["esc"] += r["value"] == opt
        queries += sum(r["queries"].values())
        agg["noaudit"] += opt - escalate(FAMILY, 3, w, audit=False)["value"]
    for name in ("surf", "pair", "greedy"):
        print(f"{name}: gap TB {float(agg[name]/cnt):.4f}, "
              f"max {maxgap[name]}, tối ưu {eq[name]/cnt:.4f}")
    print(f"chứng chỉ 1-swap: {cert_tot} tập chấp nhận, sai {cert_false} "
          f"({cert_false/cert_tot:.4f}), gap sai lớn nhất {cert_maxgap}")
    print(f"leo thang: mức dừng {levels}, gap TB {float(agg['esc']/cnt):.4f}, "
          f"tối ưu {eq['esc']/cnt:.4f}, truy vấn TB {float(queries/cnt):.2f}")
    print(f"leo thang không audit: gap TB {float(agg['noaudit']/cnt):.4f} "
          f"(= gap pairwise: audit là thứ duy nhất cứu)")


def table3_triple_blindness():
    print("\n== 3. Redundancy bậc ba: pairwise mù theo trọng số fact chung ==")
    print("A,B,C chứa fact chung W + fact riêng 1; D,E,F rời nhau cặp fact 2.")
    for W in (F(2), F(6), F(10), F(100)):
        w = [W, F(1), F(1), F(1)] + [F(2)] * 6
        msgs = [0b0000000011, 0b0000000101, 0b0000001001,
                0b0000110000, 0b0011000000, 0b1100000000]
        print(f"W={W}: joint ABC={fval(msgs,(0,1,2),w)} "
              f"pairwise_est ABC={pairwise_est(msgs,(0,1,2),w)} "
              f"surface_est ABC={surface_est(msgs,(0,1,2),w)} | "
              f"joint DEF={fval(msgs,(3,4,5),w)} "
              f"pairwise_est DEF={pairwise_est(msgs,(3,4,5),w)}")


def table4_greedy_trap():
    print("\n== 4. Bẫy greedy/surface, pairwise exact ==")
    for e in (F(1, 10), F(1, 100)):
        w = [F(1)] * 9 + [e]
        msgs = [0b0000000111, 0b0000111000, 0b0111000000, 0b1001001001]
        opt, _ = optimum(msgs, 3, w)
        print(f"e={e}: tối ưu {opt}, greedy {fval(msgs,greedy(msgs,3,w),w)}, "
              f"surface {fval(msgs,topk_surface(msgs,3,w),w)}, "
              f"pairwise {fval(msgs,pairwise_argmax(msgs,3,w),w)}")


def table5_stale_recap():
    print("\n== 5. Recap cũ (stale): surface/greedy bị lừa, pairwise đúng ==")
    print("R phủ 6 fact ở mức alpha (cũ), D1/D2 phủ 3 fact tươi mỗi cái, k=2.")
    print("giá trị: R+D1 = 3+3*alpha, D1+D2 = 6; điểm surface R = 6*alpha.")
    for alpha in (F(1), F(3, 4), F(1, 2), F(1, 3), F(1, 4)):
        surf_pick = "R+D1" if 6 * alpha >= 3 else "D1+D2"
        val_surf = 3 + 3 * alpha if surf_pick == "R+D1" else F(6)
        # pairwise_est R+D1 = 6a+3-3a = 3+3a (exact), D1+D2 = 6
        print(f"alpha={alpha}: surface chọn {surf_pick} giá trị {val_surf}, "
              f"gap {6 - val_surf}; pairwise_est R+D1={3+3*alpha} "
              f"D1+D2=6 -> pairwise chọn tối ưu")


def table6_compression():
    print("\n== 6. Chọn so với nén dưới ngân sách từ chung ==")
    w = [F(6), F(2), F(6), F(4), F(6), F(6), F(2)]
    c = [1, 4, 4, 4, 1, 4, 4]
    msgs = [82, 11, 100, 106, 49, 97]
    joint, jarg = joint_select_compress(msgs, 2, w, c, 6, 7)
    sel, _ = select_first(msgs, 2, w, c, 6, 7)
    comp, _ = compress_first(msgs, 2, w, c, 6, 7)
    print(f"ví dụ: joint {joint} {jarg}, select-first {sel}, "
          f"compress-first {comp}")
    random.seed(11)
    N = 400
    sg = cg = F(0)
    seq = ceq = 0
    worst_s = worst_c = F(0)
    for _ in range(N):
        nf = 7
        w = [F(random.randint(1, 6)) for _ in range(nf)]
        c = [random.randint(1, 4) for _ in range(nf)]
        msgs = []
        for _ in range(6):
            m = 0
            for j in random.sample(range(nf), random.randint(2, 4)):
                m |= 1 << j
            msgs.append(m)
        jv, _ = joint_select_compress(msgs, 2, w, c, 6, nf)
        sv, _ = select_first(msgs, 2, w, c, 6, nf)
        cv, _ = compress_first(msgs, 2, w, c, 6, nf)
        sg += jv - sv; cg += jv - cv
        seq += sv == jv; ceq += cv == jv
        worst_s = max(worst_s, jv - sv); worst_c = max(worst_c, jv - cv)
    print(f"ngẫu nhiên seed 11, {N} instance: select-first gap TB "
          f"{float(sg/N):.4f} tối ưu {seq/N:.4f} tệ nhất {worst_s}; "
          f"compress-first gap TB {float(cg/N):.4f} tối ưu {ceq/N:.4f} "
          f"tệ nhất {worst_c}")


def table7_judge_noise():
    print("\n== 7. Nhiễu judge trên điểm surface: census 3^6 mẫu nhiễu ==")
    msgs = [0b000111, 0b001011, 0b010101, 0b011010, 0b100110, 0b101001]
    w = [F(3), F(1), F(4), F(1), F(5), F(2)]
    opt, _ = optimum(msgs, 3, w)
    base = [fval(msgs, (i,), w) for i in range(6)]
    exact_gap = opt - fval(msgs, topk_surface(msgs, 3, w), w)
    cnt = eq = better = 0
    gap = F(0)
    worst = F(0)
    for eps in product([F(-1, 4), F(0), F(1, 4)], repeat=6):
        scores = [base[i] * (1 + eps[i]) for i in range(6)]
        g = opt - fval(msgs, topk_surface(msgs, 3, w, scores=scores), w)
        cnt += 1; gap += g; eq += g == 0; better += g < exact_gap
        worst = max(worst, g)
    print(f"tối ưu {opt}, surface exact gap {exact_gap}; nhiễu +-1/4: "
          f"tối ưu {eq/cnt:.4f}, gap TB {float(gap/cnt):.4f}, tệ nhất "
          f"{worst}, tốt hơn surface exact {better/cnt:.4f} mẫu")


def table8_query_cost():
    print("\n== 8. Chi phí truy vấn theo mức leo thang ==")
    for n, k in ((6, 3), (7, 3), (20, 5), (50, 10), (100, 10)):
        print(f"n={n} k={k}: surface {n}, pairwise +{n*(n-1)//2}, "
              f"chứng chỉ +{k*(n-k)}, audit +{comb(n,k)}, "
              f"greedy {k*n - k*(k-1)//2} marginal")


def table9_marginal_bound():
    print("\n== 9. Cận biên submodular so chứng chỉ swap (census trọng số) ==")
    cnt = bound_tight = bound_accept = swap_accept_opt = 0
    bound_slack = F(0)
    for wv in product([1, 2, 3], repeat=6):
        w = [F(x) for x in wv]
        opt, arg = optimum(FAMILY, 3, w)
        cnt += 1
        bound_slack += marginal_bound(FAMILY, arg, 3, w) - opt
        bound_tight += marginal_bound(FAMILY, arg, 3, w) == opt
        for S in combinations(range(7), 3):
            if marginal_bound(FAMILY, S, 3, w) == fval(FAMILY, S, w):
                bound_accept += 1
                assert fval(FAMILY, S, w) == opt  # chứng chỉ biên không sai
            accept, _ = swap_certificate(FAMILY, S, w)
            swap_accept_opt += accept and fval(FAMILY, S, w) == opt
    print(f"cận biên tại tối ưu: slack TB {float(bound_slack/cnt):.4f}, "
          f"chặt {bound_tight/cnt:.4f}; chứng chỉ biên chấp nhận "
          f"{bound_accept} tập (không tập nào sai); chứng chỉ swap chấp "
          f"nhận đúng {swap_accept_opt} tập tối ưu")


def table10_random_scale():
    print("\n== 10. Ngẫu nhiên seed 7: n=12, vũ trụ 10 fact, k=2..6 ==")
    random.seed(7)
    for k in (2, 3, 4, 5, 6):
        N = 300
        gaps = {name: F(0) for name in ("surf", "pair", "greedy", "esc")}
        cert_tot = cert_false = 0
        for _ in range(N):
            w = [F(random.randint(1, 4)) for _ in range(10)]
            msgs = []
            for _ in range(12):
                m = 0
                for j in random.sample(range(10), random.randint(2, 4)):
                    m |= 1 << j
                msgs.append(m)
            opt, _ = optimum(msgs, k, w)
            gaps["surf"] += opt - fval(msgs, topk_surface(msgs, k, w), w)
            gaps["pair"] += opt - fval(msgs, pairwise_argmax(msgs, k, w), w)
            gaps["greedy"] += opt - fval(msgs, greedy(msgs, k, w), w)
            gaps["esc"] += opt - escalate(msgs, k, w)["value"]
            pick = pairwise_argmax(msgs, k, w)
            accept, _ = swap_certificate(msgs, pick, w)
            cert_tot += accept
            cert_false += accept and fval(msgs, pick, w) < opt
        print(f"k={k}: gap TB surface {float(gaps['surf']/N):.3f} "
              f"pairwise {float(gaps['pair']/N):.3f} "
              f"greedy {float(gaps['greedy']/N):.3f} "
              f"leo thang {float(gaps['esc']/N):.3f}; chứng chỉ chấp "
              f"nhận pick pairwise {cert_tot}/{N}, sai {cert_false}")


if __name__ == "__main__":
    t0 = time.time()
    table1_uniform_census()
    table2_weight_census()
    table3_triple_blindness()
    table4_greedy_trap()
    table5_stale_recap()
    table6_compression()
    table7_judge_noise()
    table8_query_cost()
    table9_marginal_bound()
    table10_random_scale()
    print(f"\nTổng thời gian: {time.time()-t0:.1f} giây")
