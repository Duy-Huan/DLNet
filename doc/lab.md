# Phòng huấn luyện (Training Lab)

Từ v2.3, DLNet không dừng ở "thiết kế và xếp hạng thử trên CPU": mạng đã thiết kế được **huấn luyện thật**, trên GPU của máy này và/hoặc Google Colab, mọi tham số và số đo đều được ghi lại, và báo cáo đọc được trên web, bằng CLI và bằng MCP.

## Trial: một lần huấn luyện

Mỗi lần huấn luyện là một thư mục `<workspace>/trials/tr-YYMMDD-HHMMSS-xxxx/`:

| Tệp | Nội dung |
|---|---|
| `trial.json` | package nguồn, dữ liệu, hyperparameter đã dùng (và hyperparameter thiết kế đã tìm), backend, thiết bị, trạng thái, id job |
| `metrics.jsonl` | mỗi epoch một dòng `{epoch, train_loss, val, lr, seconds, gpu_mem_mb}`; dòng cuối `{final: true, val, test}` |
| `last.pt` | checkpoint để `resume` (chỉ backend local) |
| `package/` | bản sao của package; `model.pt` sau khi huấn luyện xong |
| `report.md`, `curves.svg` | báo cáo phân tích theo luật (quá khớp, hội tụ, nhiễu, so với ước lượng của thiết kế) và đường cong |
| `colab.json` | (Colab) tên phiên, GPU, giai đoạn, thời gian |

```bash
dlnet trials train --package runs/x/top1_resmlp --data data/d.csv --target label --epochs 100 --lr 0.003
dlnet trials list --json          dlnet trials show TRIAL --json
dlnet trials curve TRIAL          dlnet trials report TRIAL --json
dlnet trials compare TRIAL TRIAL  dlnet trials resume|clone|promote|cancel|delete TRIAL
```

Trên dashboard: trang **Lab** (danh sách, đường cong trực tiếp, so sánh nhiều trial, nút Dừng / Tiếp tục / Nhân bản / Dùng trọng số). Qua MCP: `dlnet_train` (tạo trial), `dlnet_trials`, `dlnet_trial`, `dlnet_trial_curve`, `dlnet_trial_report`, `dlnet_trial_compare`, `dlnet_trial_control`. Cùng một dữ liệu cho cả ba cách, nên AI đọc được báo cáo mà không cần giao diện.

Package xuất từ bản trước v2.3 có `train.py` không nhận `--lr/--wd/--batch`: chạy lại thiết kế để có package mới (DLNet từ chối với thông báo rõ thay vì lỗi khó hiểu). `core.py` của package cũ được thay tự động để có theo dõi.

## GPU và PyTorch tự cài

`dlnet env scan|plan|setup|status [--dry-run] [--auto]` (tool MCP `dlnet_env`, thẻ GPU trên trang Hệ thống). DLNet quét `nvidia-smi` (GPU, bộ nhớ, driver, CUDA cao nhất), ROCm và Apple MPS, chọn wheel `cu128` / `cu126` / `rocm6.4` / `cpu`, kiểm tra index có đúng phiên bản torch rồi cài vào `DLNET_ENV_DIR` (container: `/workspace/.env`, trong volume, nên còn sau khi khởi động lại; ngoài container: `~/.dlnet/env`) và chạy thử một phép nhân ma trận. Mọi tiến trình và mọi trial dùng thư mục đó trước.

Container: image nhỏ (torch CPU); khi thấy GPU, lần khởi động đầu tự chạy `env setup --auto` (`DLNET_AUTO_ENV=0` để tắt). Cấp GPU cho container bằng `devices: nvidia.com/gpu=all` (Podman CDI, sau `nvidia-ctk cdi generate`) hoặc `gpus: all` (Docker); xem `compose.yaml` và Quadlet. Nhiều GPU: trial mới chọn GPU ít việc nhất.

## Google Colab

Cần `pip install google-colab-cli` (image container đã có; Linux và macOS, không có Windows).

- **Đăng nhập** ngay trên trang Lab (hoặc `dlnet colab login`): mở URL của Google, duyệt, dán mã. DLNet không thấy mật khẩu. Trong container token nằm ở volume riêng `/colab` (quyền 0600), tách khỏi workspace.
- **Chạy trial**: `dlnet trials train --backend colab --gpu T4|L4|G4|H100|A100|cpu`, hoặc chọn "Google Colab" ở hộp thoại Huấn luyện mới. Một job trên máy này tạo phiên, tải gói và dữ liệu lên, chạy `train.py`, tải `metrics.jsonl` mỗi 20 giây (đường cong cập nhật gần thời gian thực), tải kết quả và **luôn dừng phiên** (kể cả khi lỗi hoặc bị Dừng). Colab có thể bị Google cắt; trial khi đó `failed` và giữ phần đã tải. Colab không resume: dùng Nhân bản.
- **Riêng tư**: gói và dữ liệu rời máy lên Google; giao diện cảnh báo.
- **Giám sát compute unit** (`dlnet colab usage [--json]`, tool `dlnet_colab_usage`, thẻ Colab trên trang Lab): số dư, tốc độ/giờ, số giờ còn lại, lịch sử số dư (`lab/colab_usage.jsonl`), đơn vị đã tiêu của từng trial, danh sách phiên có nút Dừng. Ngưỡng do bạn đặt (`dlnet colab settings`): cảnh báo khi còn < 10 unit hoặc < 1 giờ, chặn phiên mới dưới 2 unit, tối đa 1 phiên cùng lúc. Nếu định dạng đầu ra của `colab` lạ, DLNet hiện nguyên văn kèm cảnh báo thay vì đoán.

## Sweep siêu tham số

```bash
dlnet sweep plan --package runs/x/top1_a --package runs/x/top2_b --space "lr=0.001,0.003 wd=0.01,0.05" --seeds 3
dlnet sweep run  --package runs/x/top1_a --data data/d.csv --target label --space "lr=0.001,0.003" --seeds 3 \
                 --backends local,colab --local-slots 2 --hours-each 0.25 --promote-best
dlnet sweep list | show SWEEP | rank SWEEP | cancel SWEEP | promote SWEEP | delete SWEEP
```

Tên sweep được: `lr`, `wd`, `batch`, `epochs`, `seed`, `amp`. Bỏ trống `--space`: lr đã tìm x0.5, x1, x2. `--mode random --n 8` chọn ngẫu nhiên thay vì lưới. Trial chạy song song trên máy này và Colab (Colab trong giới hạn số phiên); trước khi chạy, ước lượng compute unit được so với số dư và sweep bị từ chối nếu không đủ.

Xếp hạng: trung bình các seed; mỗi cấu hình so với cấu hình tốt nhất bằng kiểm định t ghép cặp (seed với seed), hiệu chỉnh Holm. Một seed nghĩa là "chưa kiểm định", không phải "bằng nhau". `promote` ghi cấu hình tốt nhất vào `best_hparams.json` của package (các lần huấn luyện sau lấy làm mặc định) và chép trọng số trial tốt nhất. Tool MCP `dlnet_sweep`; trang Lab có thẻ "Hyperparameter sweeps".

## Những gì chưa được kiểm chứng ở bản này

CI và môi trường phát triển không có GPU hay tài khoản Colab, nên các phần sau chỉ được kiểm bằng giả lập (`nvidia-smi` giả, chương trình `colab` giả chạy `train.py` thật):

- cài torch CUDA/ROCm thật và chạy trên GPU thật;
- đăng nhập, phiên và compute unit của Colab thật (định dạng đầu ra của `colab` đã đối chiếu với tài liệu, chưa thử trên tài khoản thật);
- lưu token bằng `keyrings.alt` trong container thật; build image và hiển thị gói GHCR.

Danh sách thử trên máy của bạn:

1. `dlnet env scan` thấy đúng GPU; `dlnet env setup` xong thì `dlnet env status` báo `cuda available`.
2. Một trial ngắn với `--device cuda`: `metrics.jsonl` có `gpu_mem_mb`, `report.md` ghi tên GPU.
3. `dlnet colab login` (hoặc nút trên trang Lab), `dlnet colab usage` khớp con số trên colab.research.google.com.
4. Một trial `--backend colab --gpu T4 --epochs 3`: phiên được tạo, đường cong lên, phiên bị dừng khi xong (`dlnet colab sessions` trống), đơn vị tiêu hao hiện ở trial.
5. Dừng một trial Colab giữa chừng: phiên vẫn bị dừng.
