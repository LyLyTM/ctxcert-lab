import unittest
from fractions import Fraction as F
from itertools import combinations, product

from ctxcert.core import (
    compress_first, cover_counts, escalate, fval, greedy,
    joint_select_compress, marginal_bound, optimum, pairwise_argmax,
    pairwise_est, select_first, surface_est, swap_certificate,
    topk_surface,
)

# Họ message cố định dùng cho census trọng số (7 message, 6 fact).
FAMILY = [0b000110, 0b010010, 0b001110, 0b100110,
          0b000111, 0b000101, 0b011100]


class TestHierarchy(unittest.TestCase):
    def test_surface_ge_joint_ge_pairwise(self):
        w = [F(3), F(1), F(4), F(1), F(5), F(2)]
        for S in combinations(range(7), 3):
            self.assertGreaterEqual(surface_est(FAMILY, S, w),
                                    fval(FAMILY, S, w))
            self.assertGreaterEqual(fval(FAMILY, S, w),
                                    pairwise_est(FAMILY, S, w))

    def test_equality_conditions(self):
        # Rời nhau: surface = joint. Không fact nào phủ >= 3 lần:
        # pairwise = joint.
        w = [F(1)] * 6
        disjoint = [0b000011, 0b001100, 0b110000]
        self.assertEqual(surface_est(disjoint, (0, 1, 2), w),
                         fval(disjoint, (0, 1, 2), w))
        pair_only = [0b000011, 0b000110, 0b001100]
        counts = cover_counts(pair_only, (0, 1, 2), 6)
        self.assertLessEqual(max(counts), 2)
        self.assertEqual(pairwise_est(pair_only, (0, 1, 2), w),
                         fval(pair_only, (0, 1, 2), w))
        triple = [0b000011, 0b000101, 0b001001]
        counts = cover_counts(triple, (0, 1, 2), 6)
        self.assertEqual(max(counts), 3)
        self.assertLess(pairwise_est(triple, (0, 1, 2), w),
                        fval(triple, (0, 1, 2), w))

    def test_pairwise_blind_to_triple_weight(self):
        # A,B,C cùng chứa fact chung trọng số W + fact riêng trọng số 1;
        # D,E,F rời nhau, mỗi cặp fact trọng số 2. Ước lượng pairwise của
        # ABC hằng số 3 theo W trong khi joint = W + 3.
        for W in (F(2), F(10), F(100)):
            w = [W, F(1), F(1), F(1)] + [F(2)] * 6
            msgs = [0b0000000011, 0b0000000101, 0b0000001001,
                    0b0000110000, 0b0011000000, 0b1100000000]
            self.assertEqual(pairwise_est(msgs, (0, 1, 2), w), F(3))
            self.assertEqual(fval(msgs, (0, 1, 2), w), W + 3)
        # W = 10: joint ABC = 13 > DEF = 12 nhưng ước lượng pairwise
        # đảo thứ hạng (3 < 12): pairwise xếp tập redundancy bậc ba
        # dưới tập rời nhau kém hơn thật.
        w = [F(10), F(1), F(1), F(1)] + [F(2)] * 6
        msgs = [0b0000000011, 0b0000000101, 0b0000001001,
                0b0000110000, 0b0011000000, 0b1100000000]
        self.assertGreater(fval(msgs, (0, 1, 2), w),
                           fval(msgs, (3, 4, 5), w))
        self.assertLess(pairwise_est(msgs, (0, 1, 2), w),
                        pairwise_est(msgs, (3, 4, 5), w))

    def test_pairwise_argmax_failure_certificate_audits(self):
        # Phản ví dụ explicit: pairwise argmax hụt 3 so tối ưu, chứng
        # chỉ swap bác bỏ nên leo thang audit khôi phục tối ưu.
        w = [F(3), F(3), F(4), F(4), F(1), F(3)]
        self.assertEqual(optimum(FAMILY, 3, w), (F(18), (3, 4, 6)))
        pick = pairwise_argmax(FAMILY, 3, w)
        self.assertEqual(fval(FAMILY, pick, w), F(15))
        accept, gain = swap_certificate(FAMILY, pick, w)
        self.assertFalse(accept)
        self.assertEqual(gain, F(2))
        result = escalate(FAMILY, 3, w)
        self.assertEqual(result["level"], "audit")
        self.assertEqual(result["value"], F(18))


class TestPolicies(unittest.TestCase):
    def test_greedy_trap_pairwise_exact(self):
        e = F(1, 10)
        w = [F(1)] * 9 + [e]
        msgs = [0b0000000111, 0b0000111000, 0b0111000000, 0b1001001001]
        self.assertEqual(optimum(msgs, 3, w)[0], F(9))
        self.assertEqual(fval(msgs, greedy(msgs, 3, w), w), F(71, 10))
        self.assertEqual(fval(msgs, topk_surface(msgs, 3, w), w), F(71, 10))
        self.assertEqual(fval(msgs, pairwise_argmax(msgs, 3, w), w), F(9))

    def test_marginal_bound_is_upper_bound(self):
        for wv in product([1, 2], repeat=6):
            w = [F(x) for x in wv]
            opt, _ = optimum(FAMILY, 3, w)
            for S in combinations(range(7), 3):
                self.assertGreaterEqual(marginal_bound(FAMILY, S, 3, w), opt)

    def test_weight_census_certificate_can_lie(self):
        # Census trọng số {1,2,3}^6 trên FAMILY: chứng chỉ 1-swap chấp
        # nhận cả tập không tối ưu; leo thang không audit để lại gap.
        cert_tot = cert_false = 0
        esc_gap = F(0)
        for wv in product([1, 2, 3], repeat=6):
            w = [F(x) for x in wv]
            opt, _ = optimum(FAMILY, 3, w)
            for S in combinations(range(7), 3):
                accept, _ = swap_certificate(FAMILY, S, w)
                if accept:
                    cert_tot += 1
                    if fval(FAMILY, S, w) < opt:
                        cert_false += 1
            esc_gap += opt - escalate(FAMILY, 3, w)["value"]
        self.assertEqual((cert_tot, cert_false), (2430, 972))
        self.assertEqual(esc_gap, F(348))

    def test_uniform_census_certificate_exact(self):
        # n=6 message 2-subset của 4 fact, k=3, trọng số đều: census
        # 46656 họ message (đường nguyên nhanh, đối chiếu core ở mẫu).
        subsets = [(1 << a) | (1 << b) for a, b in combinations(range(4), 2)]
        w = [F(1)] * 4
        sample = (subsets[0], subsets[1], subsets[2],
                  subsets[3], subsets[4], subsets[5])
        opt, _ = optimum(sample, 3, w)
        for S in combinations(range(6), 3):
            accept, _ = swap_certificate(sample, S, w)
            if accept:
                self.assertEqual(fval(sample, S, w), opt)
        cert_false = 0
        for msgs in product(subsets, repeat=6):
            vals = {S: bin(msgs[S[0]] | msgs[S[1]] | msgs[S[2]]).count("1")
                    for S in combinations(range(6), 3)}
            opt_i = max(vals.values())
            for S, v in vals.items():
                if v == opt_i:
                    continue
                sset = set(S)
                if all(vals[tuple(sorted((sset - {o}) | {i}))] <= v
                       for o in S for i in range(6) if i not in sset):
                    cert_false += 1
        self.assertEqual(cert_false, 0)


class TestCompression(unittest.TestCase):
    def test_omission_cannot_be_compressed_back(self):
        # Fact 0 trọng số 6 chi phí 1 chỉ nằm trong message 0 (kèm fact
        # rác đắt); chọn-trước bỏ message 0 nên nén không cứu được.
        w = [F(6), F(2), F(6), F(4), F(6), F(6), F(2)]
        c = [1, 4, 4, 4, 1, 4, 4]
        msgs = [82, 11, 100, 106, 49, 97]
        joint, _ = joint_select_compress(msgs, 2, w, c, 6, 7)
        sel, _ = select_first(msgs, 2, w, c, 6, 7)
        comp, _ = compress_first(msgs, 2, w, c, 6, 7)
        self.assertEqual(joint, F(18))
        self.assertLessEqual(sel, joint)
        self.assertLessEqual(comp, joint)
        self.assertGreater(joint, max(sel, comp))

    def test_joint_dominates_pipelines(self):
        w = [F(3), F(1), F(4), F(1), F(5)]
        c = [2, 1, 3, 1, 2]
        msgs = [0b00011, 0b00110, 0b01100, 0b11000, 0b10001]
        joint, _ = joint_select_compress(msgs, 2, w, c, 5, 5)
        sel, _ = select_first(msgs, 2, w, c, 5, 5)
        comp, _ = compress_first(msgs, 2, w, c, 5, 5)
        self.assertGreaterEqual(joint, sel)
        self.assertGreaterEqual(joint, comp)


class TestNoise(unittest.TestCase):
    def test_noisy_surface_census(self):
        msgs = [0b000111, 0b001011, 0b010101, 0b011010, 0b100110, 0b101001]
        w = [F(3), F(1), F(4), F(1), F(5), F(2)]
        opt, _ = optimum(msgs, 3, w)
        self.assertEqual(opt, F(16))
        # Surface exact tự nó đã hụt 2; nhiễu judge đôi khi sửa được.
        exact_pick = topk_surface(msgs, 3, w)
        self.assertEqual(opt - fval(msgs, exact_pick, w), F(2))
        base = [fval(msgs, (i,), w) for i in range(6)]
        eq = 0
        gap = F(0)
        for eps in product([F(-1, 4), F(0), F(1, 4)], repeat=6):
            scores = [base[i] * (1 + eps[i]) for i in range(6)]
            pick = topk_surface(msgs, 3, w, scores=scores)
            g = opt - fval(msgs, pick, w)
            gap += g
            eq += g == 0
        self.assertEqual(eq, 282)
        self.assertEqual(gap, F(726))


if __name__ == "__main__":
    unittest.main()
