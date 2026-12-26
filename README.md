# ctxcert-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) **chọn ngữ
cảnh có chứng chỉ theo phân cấp surface / pairwise / joint**: khi nào
điểm từng message đủ, khi nào phải nhìn cặp, và một chứng chỉ cục bộ
kiểu "không swap nào cải thiện" thật sự bảo đảm được gì.

Lấy cảm hứng từ abstract của *Surface, Pairwise, or Joint: When to
Escalate Context Selection under Reducible Uncertainty* (Guoquan Qi,
Zhilin He, Hongming Zhang, Bo Xu, arXiv:2612.41020, nộp 24/12/2026).
Lab chỉ đọc abstract nên **không tái lập** Certified Escalation gốc,
dạng chứng chỉ của bài báo hay số liệu accuracy/evidence retention;
mọi mô hình dưới đây do lab tự hình thức hoá để kiểm chứng exact các
cơ chế mà abstract khẳng định, trong census hữu hạn.

## Mô hình

Vũ trụ fact có trọng số hữu tỉ, mỗi message là một tập con fact,
mục tiêu giữ lại `f(S)` = trọng số hợp của `k` message được chọn (hàm
phủ, đơn điệu submodular). Ba mức truy vấn:

- **surface**: điểm từng message; ước lượng tập = tổng điểm đơn.
- **pairwise**: tổng điểm đơn trừ trọng số giao từng cặp.
- **joint**: `f(S)` thật, liệt kê mọi tập `k` message.

Theo từng fact được phủ `c` lần, surface đếm `c`, pairwise đếm
`c − C(c,2)`, joint đếm `min(c,1)`. Hệ quả exact: **surface ≥ joint**
(bằng iff các message rời nhau), **pairwise ≤ joint** (bằng iff không
fact nào nằm trong ≥ 3 message đã chọn). Redundancy bậc ba trở lên là
thứ pairwise không nhìn thấy đúng — và với `k ≤ 2` pairwise là exact
vì không thể có phủ ba lần.

Chính sách so sánh: top-k surface, argmax ước lượng pairwise, greedy
marginal, joint optimum, và **leo thang** surface → pairwise → chứng
chỉ 1-swap (không một lần đổi một-vào-một-ra nào cải thiện `f`) →
audit joint khi chứng chỉ bác bỏ. Chứng chỉ 1-swap và cận biên
submodular `OPT ≤ f(S) + tổng k marginal ngoài lớn nhất` là định
nghĩa của lab, không phải của bài báo.

## Phát hiện chính (benchmark 10 bảng, ~124 giây)

- **Census đều** (n=6 message 2-subset của 4 fact, k=3, 46.656 họ):
  surface hoà điểm hoàn toàn nên gap TB 0,4375, tối ưu 58,35%;
  **pairwise và greedy tối ưu 100%**; chứng chỉ 1-swap chấp nhận
  544.440 tập, **sai 0**. Ước lượng trên mọi tập: surface thừa TB
  2,5, pairwise thiếu TB 0,5.
- **Census trọng số** {1,2,3}^6 trên họ 7 message giàu redundancy
  bậc ba, k=3: surface tối ưu 4,39% (gap TB 1,377), pairwise 11,11%
  (gap TB 1,086, tệ nhất 3), greedy 64,47% (gap TB 0,421). Chứng chỉ
  1-swap chấp nhận 2.430 tập, **sai 972 = đúng 40%**, gap sai lớn
  nhất 3: chứng chỉ cục bộ không phải bảo đảm tối ưu. Leo thang dừng
  ở pairwise+cert 372/729, audit 354/729, gap TB còn 0,477 (toàn bộ
  do chấp nhận sai); **không audit thì gap = đúng gap pairwise** —
  audit là thứ duy nhất cứu, chứng chỉ chỉ quyết định khi nào gọi nó.
- **Pairwise mù theo trọng số**: A,B,C cùng chứa fact chung trọng số
  W cộng fact riêng 1, D,E,F rời nhau: `pairwise_est(ABC) = 3` hằng
  số theo W trong khi joint `= W+3`, surface `= 3W+3`. W=10: joint
  ABC 13 > DEF 12 nhưng pairwise xếp ABC (3) dưới DEF (12) — đảo thứ
  hạng, và mức mù tăng không chặn theo W.
- **Bẫy greedy/surface, pairwise exact**: bait phủ một ô của mỗi tập
  tối ưu cộng epsilon: greedy = surface = 7,1 so tối ưu 9
  (e=1/10), pairwise chọn đúng tối ưu.
- **Recap cũ (stale)**: recap phủ 6 fact ở mức alpha, hai detail phủ
  3 fact tươi, k=2. Surface/greedy chọn recap+detail khi
  alpha ≥ 1/2 nhưng chỉ tối ưu khi alpha = 1 (gap 1,5 tại
  alpha = 1/2); ước lượng pairwise của hai ứng viên đều exact nên
  pairwise chọn đúng mọi alpha.
- **Chọn so với nén**: ngân sách từ chung, mỗi fact tốn chi phí từ.
  Ví dụ exact: joint chọn+nén 18 so select-first 12 và
  compress-first 12 — fact bị bỏ lúc chọn không nén lại được.
  Ngẫu nhiên seed 11, 400 instance: select-first gap TB 0,200, tối
  ưu 88,75%; compress-first gap TB 1,483, tối ưu 42,75% — nén đều
  mọi message trước khi biết cần gì đắt hơn chọn trước rồi nén.
- **Nhiễu judge**: census 3^6 mẫu nhiễu ±1/4 trên điểm surface của
  một instance mà surface exact tự hụt 2: nhiễu đạt tối ưu 38,68%,
  gap TB 0,996, và **tốt hơn surface exact ở 61,73% mẫu** — khi mục
  tiêu surface vốn sai, nhiễu judge không đơn điệu có hại.
- **Chi phí truy vấn**: surface n, pairwise +C(n,2), chứng chỉ
  +k(n−k), audit +C(n,k) (n=50, k=10: 50 / 1.225 / 400 /
  10.272.278.170) — leo thang chỉ đáng giá nếu chứng chỉ hiếm khi
  bác bỏ và hiếm khi chấp nhận sai; census trọng số cho thấy cả hai
  đều không hiếm ở họ giàu redundancy.
- **Cận biên submodular** không bao giờ chấp nhận sai (chấp nhận khi
  mọi marginal ngoài bằng 0) nhưng ở census trọng số nó chỉ chặt vì
  tối ưu luôn phủ hết vũ trụ — chứng chỉ đúng mà tầm thường.
- **Ngẫu nhiên n=12, k=2..6**: pairwise gap TB 0 tại k=2 (exact theo
  lý thuyết), 0,017–0,090 tại k≥3; surface gap TB 1,263–3,900;
  greedy 0 tại k≥5 nhưng 0,527 tại k=3; leo thang gap TB ≤ 0,020.

## Chạy

```bash
python3 -m unittest discover -s tests   # 11 test
python3 -m benchmarks.bench             # 10 bảng, ~124 giây
```

## Giới hạn

Chỉ đọc abstract; không tái lập CE gốc, họ recap/copy-plus-recap
gốc, judge LLM hay benchmark agent. Hàm phủ là một lựa chọn hình
thức hoá của "thông tin nhiệm vụ giữ lại"; mục tiêu submodular tổng
quát, chi phí message dị thể, chọn thích ứng theo truy vấn và judge
nhiễu trên truy vấn pairwise/joint để dành v0.2.

---

*English summary: exact rational-arithmetic lab for certified context
selection. Coverage objective over weighted facts; surface scores
overestimate (equality iff disjoint), pairwise estimates underestimate
(equality iff no fact is covered 3+ times, hence exact for k≤2) and
are provably blind to the weight of triple-shared facts. A 1-swap
certificate is exact on a uniform census (544,440 accepted sets, 0
false) but accepts 40% false sets on a triple-redundancy-rich weight
census, so escalation only helps through its audit step. Selection
omission cannot be compressed back (18 vs 12/12 exact example);
compress-first loses more than select-first. Judge noise on surface
scores can beat exact surface when the surface objective itself is
wrong. Inspired by arXiv:2612.41020 (abstract only; the original CE
method and benchmarks are not reproduced).*
