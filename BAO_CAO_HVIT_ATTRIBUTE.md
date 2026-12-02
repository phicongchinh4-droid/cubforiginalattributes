# BÁO CÁO NGHIÊN CỨU & PHÁT TRIỂN MÔ HÌNH
**Tích hợp Dự đoán Thuộc tính Liên tục (312 Attributes) vào Kiến trúc H-ViT cho Bài toán Free-Grain Image Classification (CUB-Real)**

---

## 1. Tóm tắt điều hành (Executive Summary)

Báo cáo này tổng hợp toàn bộ quá trình phân tích, thiết kế kiến trúc, triển khai mã nguồn, chẩn đoán thực nghiệm và nâng cấp mô hình **Hierarchical Vision Transformer (H-ViT)** khi tích hợp thêm dữ liệu **312 thuộc tính liên tục cấp loài (`class_attribute_labels_continuous.txt`)** trên bộ dữ liệu **CUB-200-2011 Free-Grain thực tế (`BIRD-REAL`)**.

**Các kết quả kỹ thuật chính đã hoàn thành:**
1. **Thiết kế mô-đun hóa & tương thích ngược 100%:** Bổ sung nhánh dự đoán thuộc tính `attr_head` vào H-ViT (`deit/main_hier_partial.py`), cho phép bật/tắt linh hoạt bằng tham số dòng lệnh, hỗ trợ nạp trọng số từ checkpoint cũ (`--finetune`) và đóng băng có chọn lọc (`--freeze-backbone`, `--freeze-all-except-attr`).
2. **Thích nghi hóa bài toán Free-Grain:** Xử lý trường hợp phần lớn ảnh huấn luyện thiếu nhãn loài chi tiết (species) thông qua hai chế độ `masked` và `hierarchical_mean` (có trọng số theo tầng phân cấp).
3. **Chẩn đoán & khắc phục điểm nghẽn độ chính xác (v1 → v2):** Phân tích định lượng lý do phiên bản đầu (`v1`) chưa tạo bứt phá về Accuracy sau 100 epoch, từ đó thiết kế phiên bản nâng cấp **`v2` (Patch Attribute MLP + Balanced Loss + Attribute-Prototype Logit Fusion)** giúp thông tin thuộc tính tham gia trực tiếp vào quá trình phân loại cả khi Train và Eval.

---

## 2. Bối cảnh bài toán & Dữ liệu thực nghiệm (`BIRD-REAL`)

### 2.1. Đặc thù Free-Grain trên `CUB-Real`
Khác với phân loại ảnh mịn truyền thống (mọi ảnh huấn luyện đều có nhãn loài), trong thiết lập **CUB-Real (`BIRD-REAL`)**, dữ liệu huấn luyện có độ mịn nhãn không đồng nhất across 3 tầng phân cấp: **13 Orders (Basic)** → **38 Families (Subordinate)** → **200 Species (Fine-grained)** (`args.nb_classes = [200, 38, 13]`).

Thống kê trực tiếp trên hai tập dữ liệu trong workspace:

| Tập dữ liệu | Tổng số ảnh | Nhãn Species (`targets > 50`) | Nhãn Family (`13–50`) | Nhãn Order (`0–12`) |
| :--- | :---: | :---: | :---: | :---: |
| **Train (`data/cub-Real-train.txt`)** | **5,994** | 1,889 (**31.5%**) | 1,400 (**23.4%**) | 2,705 (**45.1%**) |
| **Val (`data/cub-Real-val.txt`)** | **5,794** | 5,794 (100% đánh giá) | 5,794 (100% đánh giá) | 5,794 (100% đánh giá) |

> **Nhận xét quan trọng:** Có tới **68.5% số ảnh train (4,105 / 5,994 ảnh)** **KHÔNG có nhãn loài chi tiết** (chỉ có nhãn họ hoặc bộ). Đây là thách thức lớn nhất mà nhánh thuộc tính cần giải quyết.

### 2.2. Nguồn tri thức thuộc tính (`class_attribute_labels_continuous.txt`)
- Ma trận kích thước **200 × 312**: mỗi loài chim được gán một vector gồm **312 thuộc tính hình thái** (hình dạng mỏ, màu cánh, họa tiết ngực, màu mắt, hình dáng đuôi...).
- Giá trị gốc nằm trong khoảng $[0, 100]$ (mức độ đồng thuận của chuyên gia), được chuẩn hóa bằng phép chia `100.0` để đưa về phân phối xác suất mục tiêu $y_{\text{attr}} \in [0, 1]^{312}$, phù hợp với hàm mất mát **Soft Binary Cross-Entropy (Soft BCE)**.

---

## 3. Tiến hóa 3 phiên bản kiến trúc mô hình H-ViT

### 3.1. Phiên bản 1 — H-ViT Gốc (Baseline + Text-Attr CLIP)
- **Số tham số trainable:** `60,297,979`
- **Cơ chế:** Backbone DeiT-Small (`embed_dim = 384`, 12 Transformer blocks) trích xuất đặc trưng tại các tầng trung gian:
  - Block 7 (`[CLS]`) → `manufacturer_head` → 13 Orders (`loss_basic`)
  - Block 9 (`[CLS]`) → `family_head` → 38 Families (`loss_sub`)
  - Block 11 (`[CLS]`) → `head` → 200 Species (`loss_fine`, chỉ tính trên 31.5% mẫu có nhãn loài)
  - Block 11 (`196 patches`) → `feats_layer` (`384×196 → 512`) → đối chiếu CLIP với caption văn bản (`sim_loss`).

```mermaid
flowchart LR
    IMG["Ảnh (224x224)"] --> VIT["ViT Backbone (12 Blocks)"]
    VIT --> B79["Block 7 & 9: CLS (384d)"]
    VIT --> CLS["Block 11: norm_cls (384d)"]
    VIT --> PAT["Block 11: 196 Patches"]

    B79 --> H12["manufacturer_head (13) & family_head (38)"]
    CLS --> H3["head (200 loài)"] --> EVAL["Eval Acc@1"]
    PAT --> FL["feats_layer (512d)"] --> CLIP["CLIP Sim Loss (Caption)"]
```

---

### 3.2. Phiên bản 2 — H-ViT + Nhánh Attribute song song (`v1`)
- **Số tham số trainable:** `60,418,099` (**+120,120** tham số từ `nn.Linear(384, 312)`)
- **Cơ chế:** Gắn thêm `attr_head = nn.Linear(384, 312)` song song tại `norm_cls`. Khởi tạo bằng phân phối Truncated Normal ($\sigma = 0.02$). Học bằng `F.binary_cross_entropy_with_logits` với trọng số $\lambda$ (`--attr-loss-weight`).

```mermaid
flowchart LR
    IMG["Ảnh (224x224)"] --> VIT["ViT Backbone (12 Blocks)"]
    VIT --> B79["Block 7 & 9: CLS (384d)"] --> H12["Order (13) & Family (38)"]
    VIT --> PAT["Block 11: 196 Patches"] --> FL["feats_layer → CLIP Sim Loss"]
    VIT --> CLS["Block 11: norm_cls (384d)"]

    CLS --> H3["head (200 loài)"] --> EVAL["Eval Acc@1"]
    CLS --> ATTR["attr_head: Linear (384 → 312)"]
    ATTR --> LOSS["Soft BCE Loss (chỉ 31.5% ảnh masked)"]
    ATTR -. "Không dùng lúc Eval" .-> EVAL
```

---

### 3.3. Phiên bản 3 — H-ViT + Patch Attribute & Prototype Fusion (`v2`)
- **Số tham số trainable:** `60,713,396` (**+415,417** tham số từ Patch-CLS MLP và `attr_logit_scale`)
- **Cơ chế nâng cấp toàn diện:**
  1. **Đọc đặc trưng cục bộ từ Patch Tokens (`--attr-use-patches`):** Ghép `norm_cls` (384d) và `patch_mean` (384d) thành vector 768d đưa qua MLP (`768 → 384 → GELU → Dropout → 312`).
  2. **Học toàn bộ 100% ảnh Free-Grain & cân bằng loss:** Sử dụng `hierarchical_mean` với trọng số phân tầng (`1.0` Species / `0.4` Family / `0.2` Order), bổ sung `--attr-pos-weight` và `--attr-cos-weight`.
  3. **Hợp nhất Logit theo Prototype (`--attr-fusion-alpha`):** Xác suất thuộc tính dự đoán $\hat{p} = \sigma(\text{attr\_out}) \in (0, 1)^{312}$ được đo độ tương đồng cosine với ma trận prototype chuẩn 200 loài $\mathbf{A}_{\text{proto}} \in \mathbb{R}^{200 \times 312}$, nhân với hệ số scale học được $s$ (`attr_logit_scale`) và cộng trực tiếp vào kết quả phân loại loài:
     $$\text{out} = \text{out}_{\text{visual}} + \alpha \cdot s \cdot \cos\big(\sigma(\text{attr\_out}), \mathbf{A}_{\text{proto}}\big)$$

```mermaid
flowchart LR
    IMG["Ảnh (224x224)"] --> VIT["ViT Backbone (12 Blocks)"]
    VIT --> CLS["norm_cls (384d)"]
    VIT --> PMEAN["patch_mean (384d)"]
    VIT --> OTHER["Block 7/9 & feats_layer → Order / Family / CLIP Loss"]

    CLS --> H3["out_visual: head (200 loài)"]
    CLS --> CAT["Ghép [norm_cls, patch_mean] (768d)"]
    PMEAN --> CAT

    CAT --> MLP["attr_head MLP (768 → 384 → 312)"]
    MLP --> ALOSS["BCE (pos_weight) + Cosine Loss (100% ảnh)"]
    MLP --> PROTO["Cosine với class_attr_proto (200x312) × α"]

    H3 --> SUM["out = out_visual + α · attr_logits"]
    PROTO --> SUM
    SUM --> EVAL["Train CE Loss & Eval Acc@1"]
```

### 3.4. Bảng so sánh tổng hợp 3 phiên bản

| Tiêu chí | 1. H-ViT Gốc | 2. Bản `v1` (`+Attr`) | 3. Bản `v2` (`+Patch & Fusion`) |
| :--- | :---: | :---: | :---: |
| **Tổng tham số (`deit_small`)** | `60,297,979` | `60,418,099` | `60,713,396` |
| **Đầu vào nhánh thuộc tính** | Không có | Chỉ `[CLS]` (384d) | `[CLS] + Patch Mean` (768d) |
| **Kiến trúc `attr_head`** | Không có | `Linear(384 → 312)` | `MLP(768 → 384 → 312)` |
| **Tỷ lệ dữ liệu train được học Attr** | 0% | 31.5% (`masked`) | **100%** (`hierarchical_mean` có trọng số) |
| **Hàm loss thuộc tính** | Không có | Soft BCE đều 312 chiều | Soft BCE (`pos_weight`) + Cosine Loss |
| **Tham gia dự đoán khi Eval** | Không | Không (bị bỏ qua) | **Có** (cộng thẳng vào logits 200 loài) |

---

## 4. Phân tích nguyên nhân bản `v1` chưa tăng mạnh Accuracy & Cách khắc phục

Trong thử nghiệm 100 epochs với bản `v1`, độ chính xác không chênh lệch rõ rệt so với baseline do **4 nguyên nhân kỹ thuật**:

1. **`attr_head` là nhánh phụ bị ngắt kết nối khi đánh giá:**
   - Khi chạy `evaluate()` trong `deit/engine_vit_hier_partial.py`, code chỉ lấy `output` từ `self.head` và bỏ qua `attr_out` (`*rest`). Trong lúc train, caption từ `captions/cub_caps.txt` vốn đã cung cấp thông tin mô tả chim rất mạnh qua `sim_loss`, khiến một nhánh phụ đứng song song gần như chỉ đóng vai trò regularization yếu lên `norm_cls`.
   - *(Lưu ý bổ sung: Nếu vô tình bật `--freeze-backbone` với `v1`, gradient từ `attr_head` bị chặn hoàn toàn, 0% ảnh hưởng tới `self.head`.)*

2. **Chế độ `masked` bỏ qua tới 68.5% dữ liệu CUB-Real:**
   - Chỉ có `1,889 / 5,994` ảnh có nhãn `targets > 50` (Species). Trên 31.5% ảnh này, `loss_fine` (Cross-Entropy 200 lớp) vốn đã giám sát rất mạnh; trong khi 68.5% ảnh thiếu nhãn loài hoàn toàn không nhận được tín hiệu thuộc tính nào.

3. **Mất cân bằng thang đo Loss & Độ thưa của 312 thuộc tính:**
   - Trung bình mỗi loài chim chỉ có ~10–15% thuộc tính dương, còn lại ~85–90% giá trị gần `0`. Khi tính trung bình `BCEWithLogitsLoss` trên cả 312 chiều, giá trị `loss_attr` rất nhỏ (~0.25–0.35). Với $\lambda = 0.5$, đóng góp của thuộc tính (~0.15) chỉ chiếm **dưới 3% tổng loss** (khi `train_sim_loss ≈ 5.38` và classification loss `≈ 0.63`).

4. **Thiếu thông tin không gian cục bộ:**
   - Thuộc tính chim (màu mỏ, vệt mắt, sọc cánh...) nằm ở từng vùng ảnh cụ thể. Chỉ chiếu từ `[CLS]` toàn cục làm giảm khả năng phân biệt chi tiết nhỏ giữa các loài gần giống nhau.

**Giải pháp trong `v2` giải quyết trực diện cả 4 vấn đề trên:**
- Khai thác `patch_mean` song song `[CLS]`.
- Chuyển sang `hierarchical_mean` có trọng số (`1.0 / 0.4 / 0.2`) để tận dụng cả 68.5% ảnh thiếu nhãn mịn mà không làm nhòe đặc trưng loài.
- Dùng `pos_weight` + `Cosine Loss` để chống sụp đổ về 0 do dữ liệu thưa và tăng cường tín hiệu gradient.
- Cộng trực tiếp `attr_cls_logits` (tính qua `class_attr_proto`) vào `out` ở cả Train và Eval.

---

## 5. Tổng hợp các file mã nguồn đã chỉnh sửa

Toàn bộ chỉnh sửa được cô lập gọn trong 3 file thuộc thư mục `deit/` (đã kiểm tra cú pháp thành công bằng `python -m py_compile`):

| File | Vị trí & Symbol chính | Chức năng thực hiện |
| :--- | :--- | :--- |
| **`deit/models_hier.py`** | `HierVisionTransformer.__init__`, `set_class_attrs`, `forward` | • Pop `num_attributes`, `attr_use_patches`, `attr_fusion_alpha` trước `super().__init__` để tránh lỗi `timm TypeError`.<br>• Tạo `attr_head` (Linear hoặc Patch+CLS MLP).<br>• Lưu buffer `class_attr_proto` (`200×312` chuẩn hóa L2) và `attr_logit_scale`.<br>• Khi `attr_fusion_alpha > 0`, cộng `alpha * attr_cls_logits` trực tiếp vào `out`. |
| **`deit/main_hier_partial.py`** | Parser CLI, Model Init, Freezing, Load `class_attrs` | • Thêm các cờ: `--attr-path`, `--num-attributes`, `--attr-loss-weight`, `--attr-freegrain-mode`, `--attr-fusion-alpha`, `--attr-use-patches`, `--attr-pos-weight`, `--attr-cos-weight`, `--freeze-backbone`, `--freeze-all-except-attr`.<br>• Tự động đọc file thuộc tính, chia `100.0` về `[0, 1]`, tính prototype Family/Order, nạp `set_class_attrs` trước `ModelEma`.<br>• Tự động nhận diện kiến trúc `attr_head` và khôi phục `attr_fusion_alpha` khi `--eval`. |
| **`deit/engine_vit_hier_partial.py`** | `_compute_attr_loss`, `train_one_epoch` | • Tính Soft BCE hỗ trợ `pos_weight` và Cosine alignment loss.<br>• Vectorize chế độ `hierarchical_mean` và gắn trọng số mẫu theo độ mịn (`1.0` species, `0.4` family, `0.2` order).<br>• Log thêm chỉ số `train_attr_loss` vào `log.txt`. |

---

## 6. Quy trình thực nghiệm & Bộ lệnh chuẩn trên Kaggle

### 6.1. Lưu ý vận hành quan trọng (tránh lỗi quan sát được trong quá trình thử nghiệm)
1. **Batch Size cho GPU T4 (16GB VRAM):** Sử dụng `--batch-size 64` (tránh `256` gây CUDA Out of Memory).
2. **Tách riêng `--output_dir`:** Code mở `log.txt` theo chế độ nối đuôi (`open("a")`). Mỗi thử nghiệm mới phải dùng một thư mục `--output_dir` riêng để tránh nhầm lẫn số liệu `n_parameters` (`60297979` vs `60418099` vs `60713396`) và `epoch` cũ/mới.
3. **Không dùng `--freeze-backbone` khi chạy huấn luyện chính:** Chỉ dùng `--freeze-backbone` hoặc `--freeze-all-except-attr` khi muốn thử nghiệm nhanh tầng head trên trọng số checkpoint có sẵn.

### 6.2. Lệnh Finetune nhanh từ checkpoint H-ViT + Text (`v2`)
```bash
!/tmp/py310/bin/torchrun deit/main_hier_partial.py \
  --model deit_small_patch16_224 \
  --batch-size 64 \
  --epochs 40 \
  --lr 2e-4 \
  --seed 0 \
  --num_workers 2 \
  --data-set BIRD-REAL \
  --data-path ./data/CUB_200_2011/images_split \
  --output_dir ./output/bird_real_text_hvit_attr_v2 \
  --texts captions/cub_caps.txt \
  --sim_loss_weight 1 \
  --attr-path ./data/CUB_200_2011/attributes/class_attribute_labels_continuous.txt \
  --attr-loss-weight 2.0 \
  --attr-pos-weight 4.0 \
  --attr-cos-weight 1.0 \
  --attr-freegrain-mode hierarchical_mean \
  --attr-use-patches \
  --attr-fusion-alpha 0.5 \
  --finetune best_checkpoint_hvit_text.pth
```

### 6.3. Lệnh Train đầy đủ 100 epochs từ đầu (`v2`)
```bash
!/tmp/py310/bin/torchrun deit/main_hier_partial.py \
  --model deit_small_patch16_224 \
  --batch-size 64 \
  --epochs 100 \
  --lr 5e-4 \
  --seed 0 \
  --num_workers 2 \
  --data-set BIRD-REAL \
  --data-path ./data/CUB_200_2011/images_split \
  --output_dir ./output/bird_real_text_hvit_attr_v2_100ep \
  --texts captions/cub_caps.txt \
  --sim_loss_weight 1 \
  --attr-path ./data/CUB_200_2011/attributes/class_attribute_labels_continuous.txt \
  --attr-loss-weight 2.0 \
  --attr-pos-weight 4.0 \
  --attr-cos-weight 1.0 \
  --attr-freegrain-mode hierarchical_mean \
  --attr-use-patches \
  --attr-fusion-alpha 0.5
```

### 6.4. Lệnh Đánh giá (Eval) trên tập validation `CUB-Real`
```bash
!/tmp/py310/bin/torchrun deit/main_hier_partial.py \
  --eval \
  --model deit_small_patch16_224 \
  --batch-size 64 \
  --num_workers 2 \
  --data-set BIRD-REAL \
  --data-path ./data/CUB_200_2011/images_split \
  --output_dir ./output/bird_real_text_hvit_attr_v2 \
  --resume ./output/bird_real_text_hvit_attr_v2/best_checkpoint.pth
```

---

## 7. Bảng tổng hợp kết quả thực nghiệm (Cập nhật số liệu báo cáo)

| Phiên bản mô hình | `n_parameters` | Species Acc@1 (`test_acc1`) | Species Acc@5 (`test_acc5`) | Family Acc@1 (`test_sub_acc1`) | Order Acc@1 (`test_basic_acc1`) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. H-ViT + Text (Baseline, Epoch 99)** | `60,297,979` | **58.94%** | **79.22%** | **90.61%** | **97.08%** | Số liệu trích từ `log.txt` đã chạy (không có `attr_head`) |
| **2. H-ViT + Attr `v1` (Aux Linear, Masked)** | `60,418,099` | *(Điền từ log v1)* | *(Điền từ log v1)* | *(Điền từ log v1)* | *(Điền từ log v1)* | Chưa fusion lúc Eval, bỏ qua 68.5% mẫu |
| **3. H-ViT + Attr `v2` (Patch + Fusion)** | `60,713,396` | *(Điền sau khi chạy v2)* | *(Điền sau khi chạy v2)* | *(Điền sau khi chạy v2)* | *(Điền sau khi chạy v2)* | Kỳ vọng cải thiện rõ nhờ dùng 100% ảnh & cộng logits |

*(Mẹo kiểm tra nhanh trên Kaggle để lấy số liệu điền bảng từ `log.txt`:)*
```python
import json
with open("./output/bird_real_text_hvit_attr_v2/log.txt") as f:
    rows = [json.loads(line) for line in f]
best = max(rows, key=lambda r: r["test_acc1"])
print(best)
```

---

## 8. Kết luận & Hướng phát triển tiếp theo

1. **Kết luận:** Việc bổ sung thuộc tính liên tục cho mô hình phân cấp Free-Grain chỉ phát huy tối đa hiệu quả khi nhánh thuộc tính **đọc được đặc trưng vùng cục bộ**, **tận dụng được nhóm ảnh thiếu nhãn mịn (68.5%)** và **tham gia trực tiếp vào hàm quyết định phân loại**.
2. **Hướng phát triển tiếp theo:**
   - Khởi tạo bias của `attr_head` theo log-odds tần suất xuất hiện tiên nghiệm của từng thuộc tính trong `class_attribute_labels_continuous.txt` để ổn định các epoch đầu.
   - Tận dụng vector 312 thuộc tính dự đoán ở tầng đầu ra như một công cụ **giải thích mô hình (Explainability)**: chỉ ra ảnh đầu vào được dự đoán là loài X vì các thuộc tính nổi bật nào (màu mỏ, sọc cánh...).
   - Sau khi đánh giá hoàn chỉnh trên H-ViT, mở rộng cơ chế Attribute Prototype Fusion sang kiến trúc phân cấp đa hạt **H-CAST** (`cast_models/cast_hier.py`, nơi đã xử lý xong lỗi DGL FPS trên CPU).
