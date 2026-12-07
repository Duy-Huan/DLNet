# Changelog

Định dạng theo [Keep a Changelog](https://keepachangelog.com/vi/1.1.0/), phiên bản theo [SemVer](https://semver.org/lang/vi/) (trước 1.0: tăng minor khi thêm tính năng hoặc đổi hành vi, tăng patch khi sửa lỗi).

Quy tắc: mọi thay đổi người dùng nhìn thấy được phải thêm một dòng vào `[Unreleased]` trong cùng commit. Khi phát hành, đổi `[Unreleased]` thành `[x.y.z] - YYYY-MM-DD`, tăng version trong `pyproject.toml` và `dlnet/__init__.py`. Xem `agent.md` §11 và `skills/release/SKILL.md`.

## [Unreleased]

## [2.3.0] - 2026-12-07

- **Training Lab (v2.3): huấn luyện thật, GPU, Google Colab, sweep, báo cáo.** Tổng hợp các giai đoạn dưới đây; hướng dẫn và danh sách thử trên GPU / Colab thật: [doc/lab.md](doc/lab.md). Chưa kiểm chứng trên GPU và tài khoản Colab thật (CI không có).

- **Training Lab, giai đoạn 5: quét siêu tham số (sweep)** (`dlnet/sweep.py`, `dlnet sweep plan|run|list|show|rank|cancel|promote|delete`, tool MCP `dlnet_sweep`, thẻ "Hyperparameter sweeps" trên trang Lab): từ một hoặc nhiều package (Top-K) và dữ liệu, sinh các trial theo lưới hoặc chọn ngẫu nhiên trên `lr`, `wd`, `batch`, `epochs`, `seed`, `amp` (mỗi cấu hình lặp `--seeds` seed; bỏ trống thì thử lr đã tìm x0.5/x1/x2), chạy song song trên máy này (`--local-slots`) và Colab (`--backends local,colab`, tôn trọng số phiên tối đa; ước lượng compute unit so với số dư trước khi chạy, từ chối nếu không đủ). Xếp hạng theo trung bình các seed, kiểm định t ghép cặp (seed với seed) với cấu hình tốt nhất, hiệu chỉnh Holm; một seed = "chưa kiểm định". `promote` ghi cấu hình tốt nhất vào `best_hparams.json` của package (các lần huấn luyện sau dùng làm mặc định) và chép trọng số trial tốt nhất. Package xuất từ bản trước v2.3 (train.py không có `--lr/--wd/--batch`) bị từ chối với thông báo rõ.
- **Training Lab, giai đoạn 4: huấn luyện trên Google Colab** (`dlnet/colab.py`, `colab_runner.py`, `colab_cli.py`; `dlnet colab status|usage|login|logout|sessions|stop|settings`, `dlnet trials train --backend colab --gpu T4|L4|G4|H100|A100|cpu`, tool MCP `dlnet_colab_usage`, `dlnet_train` có `backend`/`gpu`): bọc chương trình `colab` (google-colab-cli). Một trial Colab là job chạy trên máy này: tạo phiên, tải gói + dữ liệu lên, chạy `train.py` có theo dõi, tải `metrics.jsonl` mỗi 20 giây (đường cong cập nhật gần thời gian thực), tải kết quả, rồi luôn dừng phiên (kể cả khi lỗi hay bị Dừng). Đăng nhập OAuth ngay trên trang Lab (hiện URL, dán mã); token nằm ở volume riêng `/colab`. Giám sát compute unit: số dư, tốc độ/giờ, số giờ còn lại, lịch sử số dư (`lab/colab_usage.jsonl`) vẽ thành đường, đơn vị đã tiêu của từng trial, danh sách phiên có nút Dừng, ngưỡng cảnh báo / chặn và số phiên tối đa do bạn đặt, ước lượng chi phí trước khi chạy. Dữ liệu và gói rời máy lên Google (giao diện cảnh báo). Colab không resume được (nhân bản trial thay vào đó). Kiểm bằng `colab` giả chạy `train.py` thật; chưa thử với tài khoản Colab thật. Image cài `google-colab-cli` + `keyrings.alt`.
- **Training Lab, giai đoạn 3: quét GPU và tự cài PyTorch phù hợp** (`dlnet/envsetup.py`, `dlnet env scan|plan|setup|status`, tool MCP `dlnet_env`): quét `nvidia-smi` (GPU, bộ nhớ, driver, CUDA cao nhất), ROCm, Apple MPS; chọn bản `cu128` / `cu126` / `rocm6.4` / `cpu`, kiểm tra index có đúng phiên bản torch, cài vào `DLNET_ENV_DIR` (container: `/workspace/.env`, trong volume) và chạy thử phép nhân ma trận; `--dry-run`, `--auto`. Mọi tiến trình và mọi lần huấn luyện dùng thư mục đó trước. Container có GPU tự chạy `env setup --auto` ở lần khởi động đầu (`DLNET_AUTO_ENV=0` để tắt); `compose.yaml` và Quadlet có dòng GPU; trang Hệ thống có thẻ GPU với nút cài. Nhiều GPU: trial mới lấy GPU ít việc nhất. Chưa kiểm chứng trên GPU thật (CI không có GPU; phần quét và chọn bản được kiểm bằng `nvidia-smi` giả).
- **Training Lab, giai đoạn 2: trang Phòng huấn luyện** trên dashboard (`#/lab`): danh sách các lần huấn luyện (lọc theo trạng thái, cập nhật trực tiếp), chi tiết với đường cong loss / validation vẽ SVG, bảng hyperparameter (đã dùng so với bản thiết kế đã tìm), báo cáo phân tích, nút Dừng / Tiếp tục / Nhân bản / Dùng trọng số / Xóa, hộp thoại Huấn luyện mới (mạng, dữ liệu, cột target, epoch, seed, lr, wd, batch, thiết bị, độ chính xác số) và so sánh nhiều lần chạy chồng đường cong. `dlnet_train` có thêm `promote` (false: trọng số chỉ nằm trong trial).
- **Training Lab, giai đoạn 1: huấn luyện thật có ghi lại** (`dlnet/trials.py`, `dlnet/report.py`, `dlnet/trials_cli.py`): mỗi lần huấn luyện là một *trial* `trials/<id>/` (hyperparameter, `metrics.jsonl` từng epoch, checkpoint `last.pt` để resume, `report.md` phân tích theo luật, `curves.svg`); `dlnet trials list|show|curve|report|compare|logs|train|resume|clone|promote|cancel|delete` (mọi lệnh có `--json`); tool MCP `dlnet_trials`, `dlnet_trial`, `dlnet_trial_curve`, `dlnet_trial_report`, `dlnet_trial_compare`, `dlnet_trial_control`; `dlnet_train` nay tạo trial (vẫn lưu trọng số vào package) và nhận `lr`, `wd`, `batch`, `amp`; `train.py` của mọi plugin có `--lr/--wd/--batch`. Package xuất từ bản cũ tự được thay `core.py` mới khi chạy trial.
- **Sửa lỗi dashboard** (tìm bằng Playwright, duyệt mọi trang ở desktop và 390 px, sáng/tối, EN/VI, rồi bấm thử các nút): lỗi từ thư viện dạng `SystemExit` (vd. CSV thiếu `--target`) làm server ngắt kết nối không trả lời, nay trả lỗi 400 có thông báo; trang Chạy mới có ô chọn **cột target** cho CSV (trước đó không ước lượng hay chạy được dữ liệu bảng); nút Huấn luyện của trang Mô hình có hộp thoại (cột target, ground truth cho HSI, epoch, seed, thiết bị) thay vì chạy thiếu tham số; các ô Params / FLOPs / Val / Test của trang Mô hình hết hiện "—".
- **Image container**: tách job đẩy image thành `image.yml` (gọi từ release, chạy tay được cho một bản đã có tag) và sửa gói qemu theo tên mới của Ubuntu; `promote.yml` cấp thêm `packages: write` (thiếu thì workflow không khởi động được).

## [2.2.0] - 2026-12-07

- **Dashboard `dlnet ui` làm lại** (xem `doc/ui.md`): thanh điều hướng với Tổng quan, Lần chạy, Mô hình, Job, Tệp, Lệnh, AI, Hệ thống.
  - Theo dõi mọi mạng đã thiết kế (sơ đồ, họ mạng, tham số, FLOPs, val/test; huấn luyện, dự đoán, PyTorch thuần, tải zip ngay trên trang); job và log cuộn trực tiếp, dừng job; chọn và đổi thư mục workspace, nhập tệp từ máy, mở thư mục, bỏ lần chạy vào `runs/_trash/`.
  - Mọi lệnh CLI là một form lấy trực tiếp từ parser của CLI (`dlnet/cli_schema.py`, `cli.build_parser()`), nên giao diện luôn khớp CLI; mục Nâng cao của Chạy mới có đủ tùy chọn của `design`.
  - Trang AI quản lý MCP server (bật / tắt / khởi động lại / thử kết nối, cài đặt, token giữ giữa các lần bật, tự bật), nhật ký, phiên và lời gọi tool gần đây; thẻ Claude Code, Codex CLI, Antigravity với nút Kết nối / Ngắt (`dlnet/mcp_clients.py`) và trạng thái chưa kết nối / cần cập nhật / server tắt / sẵn sàng / đang kết nối.
- **MCP server**: `GET /status` (cần token) với client, phiên và lời gọi gần đây; job có chủ sở hữu và pid nên nhiều server dùng chung một workspace vẫn thấy job của nhau.
- **Container**: lệnh mặc định của image chạy dashboard + MCP server; `compose.yaml`, Quadlet (`packaging/container/`), image đa kiến trúc đẩy lên `ghcr.io/duy-huan/dlnet` mỗi lần phát hành; token lưu trong volume; `DLNET_CONTAINER`, `DLNET_UI_PUBLIC_PORT`, `DLNET_MCP_PUBLIC_PORT`.

## [2.1.0] - 2026-11-24

- **Kiến trúc chuỗi 2024–2026 trong zoo** (`dlnet/zoo/ops_v21.py`, 6 module mới, kho 221 module):
  - `rwkv7_block` (RWKV-7), `kda_block` (Kimi Delta Attention, Kimi Linear), `fox_block` (Forgetting Transformer), `mla_block` (Multi-head Latent Attention, DeepSeek-V2/V3), `mamba3_block` (Mamba-3), và `scan2d_block` chạy một trong năm bộ trộn trên pixel theo hai chiều cho ảnh / HSI.
  - Họ mới: `rwkv7`, `kimi_linear` (KDA + một MLA), `fox`, `mamba3` cho chuỗi thời gian; `mamba3_vision` cho ảnh. Ngữ pháp `--zoo` tự dùng các khối mới.
  - PyTorch thuần, đối chiếu số học với flash-linear-attention 0.6.0 và state-spaces/mamba `e9594ce`: job CI mới `verify-v21`, 5/5 lớp khớp (sai số ≤ 3,6e-7).
  - Regression test `tests/test_v21.py`: tính nhân quả của cả năm bộ trộn, quy tắc delta ghi / đọc lại đúng giá trị, cổng quên đóng attention về quá khứ, một bước Mamba-3 tính tay, khối RWKV-7 khởi đầu là phép đồng nhất. Coverage giữ 100 %.
  - Hai dòng cũ chỉ được chạm tới nhờ lần bốc ngẫu nhiên của ngữ pháp (`space._sample_dense` gắn scSE, `MobileViTv2Block` khi kích thước không chia hết cho patch) giờ có test tất định riêng.

## [2.0.0] - 2026-11-22

- **Plugin mới `hsi_sr`: siêu phân giải ảnh siêu phổ** (lý do tăng major: thêm một loại tác vụ mới, `super_resolution`, có đầu ra là ảnh lớn hơn đầu vào).
  - Dữ liệu: cube độ phân giải cao (`.npz` có `hr` tự nhận; `.mat` / `.npy` với `--plugin hsi_sr`), một hoặc nhiều cube. Ảnh thấp mô phỏng theo giao thức Wald: `--scale`, `--degrade bicubic|gauss`, `--sr-patch`. Từ 5 cube chia theo cube (test trên cảnh chưa thấy), ít hơn thì chia tile và cảnh báo.
  - Metric: MPSNR (chính), MSSIM, SAM, ERGAS, RMSE. Baseline cổ điển: nội suy nearest, bilinear, bicubic.
  - Mô hình: họ `srcnn`, `vdsr`, `edsr`, `rcan`, `sspsr`, `fcnn3d` và kiến trúc zoo giữ kích thước; head mới `srN` (pixel shuffle + residual bicubic); khối mới `edsr_block`, `rcab`, `ssb`, `sr3d` (`zoo/ops_sr.py`, viết theo cấu trúc paper, chưa đối chiếu số học với mã gốc). Loss L1, augmentation lật / chuyển vị chung cho ảnh vào và ảnh đích.
  - Gói xuất: `train.py`, `predict.py` phóng to một cube độ phân giải thấp bất kỳ kích thước (tile chồng lấn, ghép trung bình), `--export` `.pt2` / `.onnx`, notebook có phần so sánh ảnh thấp / bicubic / mạng / ảnh thật, sơ đồ khối vẽ head upsample.
  - MCP: `dlnet_design` / `dlnet_profile` nhận `plugin: hsi_sr`, `scale`, `sr_patch`, `degrade`.
  - Head `srN` khởi tạo bằng 0: mạng chưa huấn luyện chính là bicubic (khởi tạo ngẫu nhiên kém bicubic 8 dB sau 10 epoch trên Salinas ×2).
  - Kiểm định trên Salinas và Indian Pines (`qa/reports/v2.0.0/`): trong 10 phút CPU mạng chỉ bằng hoặc hơn bicubic vài phần mười dB; huấn luyện đầy đủ top-1 Salinas ×4 hơn bicubic 0,55 dB.
- Sửa: ước lượng hyperparameter (`hparams`: LR range test, gradient noise scale) dùng cross-entropy cho tác vụ `reconstruction` (autoencoder), coi ảnh chuẩn hóa là nhãn mềm, nên đo trên một hàm loss khác hàm loss huấn luyện. Giờ dùng đúng loss của tác vụ (`core.loss_for`: MSE; L1 cho siêu phân giải).
- Sửa: thông báo chọn hạt giống in "1000000000 per class" với dữ liệu không có lớp.
- `predict.py` in kích thước mảng kết quả thay vì số dòng.
- Regression test `tests/test_regression_v20.py` khóa hai lỗi trên (đỏ trên v1.9.0); `tests/test_hsi_sr.py` phủ plugin mới, kể cả một lần `design` → `train.py` → `predict.py` thật. Coverage giữ 100 %.

## [1.9.0] - 2026-11-14

- **Coverage 100 %** (trước là 97 %, sàn 95 %): job CI `coverage` giờ fail nếu dưới 100 % (`fail_under = 100`). Toàn bộ test chạy dưới coverage, kể cả CLI trong tiến trình con và e2e: 2.170+ test. Chỉ 4 dòng có `# pragma: no cover`, mỗi dòng ghi lý do: 2 dòng chỉ chạy khi có GPU CUDA (`channels_last`, `cuda.synchronize`), 2 dòng chỉ chạy trên Windows (dừng tiến trình con).
  - Test mới cho các nhánh từ chối, nhánh dự phòng và giới hạn kích thước mà các lần chạy end-to-end không đi qua (`tests/test_cov_*.py`).
  - Bỏ mã không bao giờ chạy: `Swish`, `ChannelLast`, `cbr`, `meta_shape`, nối dây cũ của concat/add/mul trong `zoo/core.py`, các nhánh chết trong `paper_import.py`.
- **Regression test**: `tests/test_regression_v19.py` khóa 4 lỗi dưới đây; mỗi test đỏ trên v1.8.2, xanh sau khi sửa. Cùng `test_regression.py` và `test_regression_v18.py` chạy trong job `regression` (`pytest -m regression`).
- **Sửa (tìm ra khi đưa coverage lên 100%)**:
  - `paper import`: `.float()` / `.to(dtype)` / `.type_as()` bị coi là phép đồng nhất, nên `(x > a).float() + (x > b).float()` trong thẻ thành phép cộng hai tensor bool (torch tính là OR: kết quả 1 thay vì 2). Giờ là lớp cơ bản mới `cast`.
  - `paper import`: `x[:, True]` bị đọc thành `x[:, 1]`; giờ báo không hỗ trợ.
  - `paper import`: `len(x.shape)`, `for d in x.shape`, `*x.shape` hỏng khi dò theo giá trị thật (proxy thuộc tính của torch.fx không biết giá trị). Giờ mọi proxy đều biết giá trị.
  - `dlnet serve` với host IPv6 đổi `address_family` của cả lớp `Server`, nên mọi server IPv4 tạo sau đó trong cùng tiến trình hỏng.

- Tài liệu: hướng dẫn Podman trong `doc/install.md` viết lại đầy đủ: cài Podman và `podman machine` (Windows / macOS, RAM ≥ 8 GB), lệnh gắn thư mục cho Linux / macOS / PowerShell / cmd, lệnh tắt `dlnet-c`, chạy nền, cập nhật bản mới, bảng lỗi thường gặp.

## [1.8.2] - 2026-11-14

- Sửa: test e2e dự đoán từ CSV (tabular) huấn luyện 30 epoch thay vì 5. Với 5 epoch, độ chính xác trên một máy CI đúng bằng ngưỡng 0,6.

- **Container (Podman / Docker)**: `Containerfile` ở gốc repo (Python 3.12, PyTorch 2.15 CPU, DLNet); thư mục của máy gắn vào `/workspace`. Với Podman rootless, file ghi ra thuộc về user của bạn. Hướng dẫn: `doc/install.md`.
  - `dlnet ui --bind ADDR` (hoặc biến `DLNET_UI_BIND`): địa chỉ nghe, mặc định vẫn 127.0.0.1; image đặt 0.0.0.0 để cổng publish tới được. UI vẫn chỉ trả lời request ghi `127.0.0.1` / `localhost` và có token của trang.
  - `scripts/test_container.py`: build image rồi dùng thử như người dùng: `--version`, `selfcheck`, `design` → `train.py` → `predict.py` trên thư mục gắn vào, `serve` (từ chối 0.0.0.0 khi không có token) và `ui` qua cổng publish, request ghi host khác bị từ chối. Job CI `container` chạy script này bằng Podman.

## [1.8.1] - 2026-11-14

- **`dlnet paper import` dựng lại được nhiều mạng hơn**:
  - dò theo giá trị thật khi `torch.fx` thường thất bại: `if` / `len` / `int` trên kích thước, đối số `mask=None` giữ mặc định, tensor mô hình tự lưu trong forward (ConViT, CrossViT, NFNet, EfficientViT, MobileViT, TinyViT, Hiera, VGG của timm, ...);
  - mọi thứ chỉ tính từ kích thước, hằng và buffer được ghi thành hằng (lưới tọa độ, mặt nạ);
  - phép tính trên trọng số thêm: tile / repeat, repeat_interleave, pad, interpolate, chunk / split / unbind, chuẩn hóa trọng số (NF-Net), lớp conv;
  - lớp cơ bản mới `unfold_axis`, `im2col`, `col2im` (`Tensor.unfold`, `F.unfold` / `F.fold`, `nn.Unfold` / `nn.Fold`; HaloNet, TNT, VOLO). Kho có 210 module;
  - `x.mul_(g)` rồi đọc lại `x`; `stack(xs, 0).sum(0)`; query học được mở rộng theo batch rồi qua Linear; `pos.repeat(B, ...)` trên trọng số (XCiT); `F.rms_norm`; tham số vô hướng.
- **Đo lại** (`scripts/bench_import.py`, trọng số ngẫu nhiên): timm 1.0.31, mẫu cố định 200 mạng, **161/163 dựng lại trùng từng bit (99 %)**, trước là 115/163; torchvision vẫn 75/75. Hai mạng còn lại trộn các mẫu trong batch (CSATv2) hoặc dùng trọng số theo từng mẫu (CondConv). Job CI `verify-v18` giữ mẫu timm 60 mạng ≥ 90 %.
- Import tốn ít bộ nhớ hơn: Swin v2 ở 384 px từ 9,9 GB xuống 3,3 GB. Mạng dựng từ thẻ (`graph`) giải phóng đầu ra của mỗi nút sau lần đọc cuối: forward của Swin v2 384 px từ hơn 13 GB xuống 4,4 GB.
- `rebuild_check` so đầu ra trên một kích thước batch khác lần import, nên hằng lỡ phụ thuộc batch bị phát hiện.
- Sửa: head của đặc trưng `nd` chỉ có một trục lấy trung bình cả trục batch.

## [1.8.0] - 2026-11-14

- **Thư viện lớp cơ bản** (`dlnet/zoo/ops_prim.py`): gần đủ `torch.nn` và các phép tensor của torch thành nút của thẻ paper, mỗi nút bọc đúng lớp / hàm torch cùng tên với cùng tham số.
  - Lớp: conv và conv transpose với kernel / stride / padding / dilation riêng từng trục, `padding_mode`; BatchNorm / LayerNorm / GroupNorm / InstanceNorm / RMSNorm / LRN với eps, momentum, affine của tác giả; khoảng 25 activation (`activation fn: ...`) và PReLU; pooling max / avg / LP / adaptive với mọi tùy chọn; upsample; pixel (un)shuffle; channel shuffle; pad; embedding; LSTM / GRU / RNN.
  - Phép tensor: reshape (kể cả khi trục batch gộp với trục khác), permute, transpose, flatten, unflatten, squeeze / unsqueeze, slice, select, chọn theo danh sách chỉ số, chunk / split, reduce, phép toán với hằng, các hàm một biến, clamp, normalize, roll, flip, cumsum, fft, fill, repeat_interleave.
  - Kiểu tensor mới `nd` cho bố cục không thuộc kiểu nào có sẵn.
  - Nút gộp nhiều đầu vào: add / sub / mul / div / maximum / minimum (có broadcast), concat / stack theo trục, matmul, scaled dot-product attention, `mha` (MultiheadAttention), einsum, `linear_fn` / `conv_fn` (trọng số tính từ tham số).
  - `param`: tham số học được như class token, position embedding, layer scale.
  - `static`: phép tính chỉ trên trọng số, như bảng relative position bias tra theo chỉ số hay MLP bias của Swin v2.
  - `share`: dùng lại một lớp, cùng một bộ trọng số.
  - Tag `primitive`: tìm kiếm không bao giờ chọn các lớp này.
- **Swin v1 / v2**: `window_attention`, `patch_merge_pad` (`ops_lib.py`) port từ torchvision.
- **`dlnet paper import` viết lại**:
  - `torch.fx` cộng một lần chạy thật, nên mọi kích thước tính từ shape thành giá trị cụ thể.
  - Mỗi nút ghi tên lớp gốc (`ref`); `paper verify` chép trọng số **theo tên lớp**.
  - Xử lý được: lớp con của torch.nn có forward riêng (dò vào trong); permute qkv; tensor time-major của LSTM; trục batch gộp / tách khi chia cửa sổ; hằng số trong mô hình (lưu ra `<thẻ>.constants.npz` nếu lớn).
  - Thẻ ghi ra YAML đọc lại đúng giá trị: `null`, `1.0e-05`, chuỗi được trích dẫn.
- **Đo khả năng dựng lại mạng đã công bố** (`scripts/bench_import.py`, trọng số ngẫu nhiên, không tải gì):
  - **torchvision: 75/75 mạng phân loại dựng lại trùng từng bit** (trước v1.8: 22/65). 5 mạng trên 160M tham số không đo.
  - timm 1.0.31: mẫu cố định 200 mạng, **115/163 dựng lại trùng từng bit (71 %)**; 37 mạng quá lớn không đo. Chi tiết và danh sách lỗi còn lại: `agent.md` §16.8.
  - Job CI `verify-v18` giữ mức torchvision ≥ 95 %.
- **5 khối mới cho tìm kiếm** (`ops_v18.py`), port từ timm và đối chiếu trùng từng bit (`scripts/verify_v18.py`, 14/14 cấu hình):
  - `pconv_block` (FasterNet);
  - `gated_cnn_block` (MambaOut);
  - `mobilevit_block`, `mobilevitv2_block` (MobileViT v1 / v2);
  - `sdta_block` (EdgeNeXt).

  Kho có 207 module.
- Sửa:
  - một op dựng với tham số sai giờ luôn báo `ValueError` thay vì `TypeError` / `RuntimeError` của torch;
  - nút `concat` của thẻ cũ giữ đúng kiểu tensor.
- Hạn chế đã biết:
  - `torch.fx` không dò được mô hình rẽ nhánh theo dữ liệu (CrossViT, ConViT, NFNet, EfficientViT của timm, ...): dùng thẻ mức A;
  - chưa có `~mask` (đảo bool) và đầu ra nhiều tensor.

## [1.7.0] - 2026-11-13

- **So với 10–20 paper trong một lệnh** (`design --papers <thư mục>`):
  - các thẻ chạy lần lượt, có tiến độ `[papers] i/N`;
  - thẻ lỗi được ghi lại kèm lỗi (`leaderboard.json` `papers_failed`, cuối bảng Paper baselines), các thẻ khác chạy tiếp;
  - mỗi mạng paper được so với top-1 theo từng lần chạy (cùng seed, cùng cách chia): cột Δ test và p của kiểm định t ghép cặp, hiệu chỉnh Holm trên mọi paper (`dlnet/stats.py`), kèm kết luận better / worse / no significant difference.
- `leaderboard.json` ghi điểm từng lần chạy (`runs.val`, `runs.test`) cho mỗi baseline Top-K và mỗi paper.
- **Bảng LaTeX**:
  - `design` ghi `results.tex` (booktabs): Top-K, baseline cổ điển tốt nhất, các paper, mean ± std, điểm test tốt nhất in đậm, paper khác biệt có ý nghĩa đánh dấu † / ‡;
  - `dlnet latex <run>` viết lại cho lần chạy cũ (`dlnet/latex.py`).
- **`dlnet plan`**: ước lượng một lần `design` trước khi chạy (cùng tùy chọn; `--json`, `--save`). Đo một bước huấn luyện của 8 ứng viên và của từng mạng paper, rồi báo:
  - số ứng viên mỗi vòng successive halving;
  - thời gian tìm kiếm và thời gian so sánh paper;
  - thẻ sẽ bị bỏ, kèm lý do;
  - điểm cổ điển cần vượt.

  Không dự đoán điểm. Có thêm tool MCP `dlnet_plan`, nên server có 20 tool.
- **Giao diện web tùy chọn `dlnet ui`** (`dlnet/ui_server.py`, `dlnet/ui/`; tài liệu `doc/ui.md`). CLI vẫn là chính.
  - Sáu màn hình: workspace, lần chạy, tệp, chạy mới (có Ước lượng trước), chi tiết lần chạy (Top-K + paper + Δ/p + sơ đồ + LaTeX + lệnh), AI/MCP (bật/tắt `dlnet serve`, LAN, token, cấu hình Claude Code / Codex / Antigravity, thử kết nối, danh sách tool, nhật ký).
  - Mọi thao tác hiện lệnh CLI tương ứng.
  - **Tiếng Anh / tiếng Việt đồng bộ 100%**, có test: cùng khóa, cùng chỗ thay thế, mọi khóa được dùng, không chữ viết cứng.
  - **Sáng / tối** theo hệ điều hành hoặc chọn tay. Test kiểm mọi màu chữ đạt độ tương phản ≥ 4,5:1 ở cả hai chế độ.
  - Bảo mật: chỉ 127.0.0.1, token mỗi phiên, kiểm `Host` và `Origin`, đường dẫn giữ trong workspace.
  - Gói cài chạy thử cả `dlnet ui`.
- Hạn chế đã biết:
  - `dlnet plan` chưa ước lượng FLOPs/VRAM của paper và chưa có dự báo sớm điểm số;
  - so sánh paper chưa tiếp tục được sau khi bị ngắt và chưa chia nhiều GPU;
  - kiểm định với 3 lần chạy có lực yếu.

## [1.6.0] - 2026-11-13

- **Gói cài cho Linux ARM64** (`DLNet-<v>-linux-arm64.deb` / `.tar.gz`): Raspberry Pi 4/5 với hệ điều hành 64-bit, AWS Graviton, CPU của Jetson. Build, chạy thử, cài thật và gỡ trên runner `ubuntu-22.04-arm` như các nền tảng khác. Từ v1.6 mỗi tag bắt buộc có 4 nền tảng (`scripts/release.py` `PLATFORMS`).
- `doc/user-guide.md` mục Cài đặt chỉ tới gói cài; `doc/install.md` thuộc các tài liệu viết tay mà quy tắc tài liệu kiểm (`scripts/release.py docs`).
- Hạn chế đã biết: không có gói cho macOS Intel (PyTorch không còn bản macOS x86_64 từ 2.3).

## [1.5.0] - 2026-11-13

- `dlnet design --rung-score val|tse|val+tse` và `--rungs 1,4,12,30`: xếp hạng mỗi vòng của successive halving bằng điểm validation, bằng TSE (ước lượng tốc độ huấn luyện: tổng loss huấn luyện các epoch, Ru et al., NeurIPS 2021, theo mã gốc rubinxin/TSE), hoặc cả hai; lịch vòng tùy chỉnh (vòng sàng lọc 1 epoch). `core.Trainer.epoch_losses` ghi loss trung bình từng epoch. **Đo rồi, mặc định giữ `val`, `4,12,30`**: sau 1 epoch TSE tương quan với điểm cuối tốt hơn val (Spearman 0,60 so với 0,44) nhưng val giữ các mạng đầu bảng tốt hơn; đầu-cuối ở 150 epoch trên 3 bộ ảnh, `val` và `val+tse` cho cùng top-1. Số liệu và script: `qa/reports/v1.5.0/`.
- `dlnet run-script <script.py> ...`: chạy `train.py` / `predict.py` của gói đầu ra bằng chính chương trình DLNet (dùng cho bản cài đặt không có Python riêng).
- **Gói cài cho Windows, macOS, Linux trong mỗi bản phát hành**: `DLNet-<v>-windows-x64-setup.exe` (Inno Setup, thêm `dlnet` vào PATH, mục Start menu cho MCP server), `-macos-arm64.pkg`, `-linux-x64.deb`, bản chạy ngay `.zip`/`.tar.gz`, `SHA256SUMS`. Chứa sẵn Python và PyTorch CPU (`packaging/`, PyInstaller). Trên runner của từng hệ điều hành, `scripts/build_installer.py` chạy thử chương trình đã đóng gói (`selfcheck`, `design`, `run-script` train/predict, `serve`), rồi `scripts/test_install.py` cài thật gói vừa tạo, gọi `dlnet` từ PATH, gỡ và kiểm đã sạch. `release.yml` chỉ tạo tag khi đủ mọi gói (`scripts/release.py assets`). Hướng dẫn: `doc/install.md`. Chưa có: chữ ký số, macOS Intel, Linux ARM.
- Sửa: `doc/cli.md` sinh ra giống nhau trên Python 3.11 và 3.12+ (argparse 3.11 coi tham số vị trí `nargs=REMAINDER` là bắt buộc), CI không còn báo tài liệu lệch.
- Sửa (bộ cài Windows): gỡ cài đặt không xóa được mục PATH khi DLNet đứng đầu danh sách.

- **DLNet là một dịch vụ MCP qua HTTP: `dlnet serve`** (`dlnet/mcp_http.py`, `mcp_server.py`, `mcp_tools.py`, `service.py`; tài liệu `doc/mcp-server.md`). Claude Code, Codex CLI, Google Antigravity hoặc MCP client bất kỳ kết nối tới `http://<host>:8765/mcp` và dùng DLNet để phân tích dữ liệu, viết và kiểm kiến trúc, chạy `design`, huấn luyện, dự đoán, đọc kết quả. 19 tool, 3 prompt mẫu; việc dài chạy thành job nền có hàng đợi (tool chờ `wait` giây rồi trả `job_id` để hỏi lại, không vượt giới hạn thời gian của client), tiến độ gửi qua SSE; workspace cô lập (`data/`, `runs/`, `jobs/`), tải tệp lớn bằng `PUT` / `GET /files/...`.
- Giao thức: transport Streamable HTTP, hai thế hệ song song: 2025-03-26 … 2025-11-25 (có phiên `MCP-Session-Id`) và 2026-07-28 (không phiên, `server/discover`, kiểm header `Mcp-Method` / `Mcp-Name`, `resultType`). Bảo mật: mặc định chỉ loopback, bind ra ngoài bắt buộc có bearer token, kiểm `Origin` và `Host` (DNS rebinding), đường dẫn bị giữ trong workspace.
- Kiểm chứng: `scripts/verify_mcp.py` chạy toàn bộ luồng (design → train → predict → tải về) bằng **MCP Python SDK chính thức 2.3.0** làm client ở cả hai thế hệ (job CI `mcp-sdk` trên Linux, Windows, macOS); 18 test của `tests/test_mcp_http.py`.
- **Gỡ** MCP server stdio cũ (`dlnet mcp` của v0.16–v1.4). `dlnet mcp` nay là tên gọi khác của `dlnet serve`; client cũ cấu hình lại theo `doc/mcp-server.md`. Tham số `out` của `dlnet_design` / `dlnet_leaderboard` thay bằng `name` / `run` (thư mục trong workspace).

## [1.4.0] - 2026-11-13

- **Làm đầy kho module (137 → 158)**, `dlnet/zoo/ops_more.py`, viết theo mã chính thức và đối chiếu số học trên CI (`scripts/verify_more.py`, job `verify-more`): chuỗi thời gian `dlinear`, `tsmixer_block`, `tide_block`; đồ thị `gatv2`, `gcnii`, `appnp`, `sgc`; trường nhúng (CTR) `cin`, `autoint_attn`, `senet_fields`, `bilinear_fields`; tập hợp và gộp token `isab`, `pma`, `attn_pool`; ảnh `inception_next_block`, `focal_block`, `non_local`, `pvt_block`, `blur_pool`, `simam`, `gem`. Kết quả: 53/53 phép so khớp, trùng từng bit trừ các lớp đồ thị (ma trận kề dày so với danh sách cạnh của PyG, lệch ≤ 3,6e-7). Bảng nguồn và phần chưa port (TimesNet: lý do) ở `THIRD_PARTY.md`.
- **13 họ kiến trúc mới (80 → 93)** cho `design`: `tide_mlp` (bảng); `dlinear`, `tsmixer` (chuỗi thời gian); `inceptionnext`, `focalnet`, `pvt` (ảnh); `gatv2_net`, `gcnii_net`, `appnp_net`, `sgc_net` (đồ thị); `xdeepfm`, `autoint`, `fibinet` (recommender).
- `model.py` độc lập: hai cách viết cùng một import (`import torch.nn.functional as F` và `from torch.nn import functional as F`) không còn bị coi là xung đột tên (trước đây gói rơi về dạng `model.py` + `zoo/`).
- Đo trên dữ liệu nhỏ (doc/algorithms.md): không họ mới nào thắng họ cũ; `dlinear` ở mức ngẫu nhiên trên bài phân loại chuỗi (mô hình tuyến tính cho dự báo), giữ làm mốc so sánh.
- `paper import` chạy trên mã gốc thật (job `verify-papers`): StarNet-S1 sinh được thẻ 163 nút đạt mức B (đầu ra trùng từng bit); SSFTT không import được vì dùng einops, công cụ báo rõ và thẻ viết tay vẫn ở mức B.
- Sửa: `doc/cli.md` sinh ra giống nhau trên Python 3.11–3.13 (`paper <cards>` có mặc định); `paper import` báo "không import được" thay vì sập khi `torch.fx` không lần được mô hình (einops, rẽ nhánh theo dữ liệu).

## [1.3.0] - 2026-11-12

- `dlnet paper import`: sinh nháp thẻ từ mã gốc của tác giả bằng `torch.fx` (mỗi lớp một dòng; `add`, `mul`, `concat`, pooling toàn cục, lớp Linear cuối thành head); gặp phép toán không viết được thì dừng và nêu tên. Lớp nguyên thủy mới cho thẻ: `maxpool`, `avgpool` (137 module).
- `dlnet design --papers <thẻ hoặc thư mục>`: sau tìm kiếm, huấn luyện các mạng từ paper trên cùng dữ liệu theo giao thức của top-1 (cùng lần chia, số lần chạy, epoch, lr / wd / batch); `--paper-recipe` thêm một lần theo công thức của tác giả (`--paper-epochs` chặn số epoch). `leaderboard.md` có bảng "Paper baselines" ba cột (paper báo / giao thức chung / công thức tác giả), `leaderboard.json` có `papers`, gói `paper_<tên>/` vào notebook.
- `core.Trainer` / `train_full` nhận `optimizer` (`adamw` mặc định, `adam`, `sgd` momentum 0,9) để chạy công thức của paper.

## [1.2.0] - 2026-11-12

- Kiểm chứng thẻ với mã gốc (GitHub Actions `verify-papers`): StarNet-S1 và SSFTT đạt mức B, đầu ra trùng từng bit, số tham số bằng nhau; kết quả ở `papers/*.fidelity.json`. Gói mẫu của 4 thẻ ở `examples/papers/`. Thẻ có `official.skip_verify` (FAHM: mã gốc cần kernel CUDA) được bỏ qua và giữ mức C.

- **Thẻ mạng từ paper** (`dlnet/paper.py`, thư mục `papers/`): một mạng đã công bố viết thành YAML dễ đọc (`paper`: nguồn và số paper báo; `official`: repo, commit, lớp của tác giả; `architecture`: mỗi khối một dòng `{id, from, module, repeats, args}`; `blocks`: khối riêng của paper, có tham số `$dim`; `training`). Lệnh `dlnet paper check | build | verify`. `build` xuất gói như mọi baseline (`model.py` PyTorch thuần, `architecture.svg`); `--into <thư mục đầu ra>` cho gói dùng chung dữ liệu, `train.py` và notebook của lượt chạy đó.
- **Mức trung thành được đo**: A = dùng chính lớp của tác giả; B = chép trọng số mô hình gốc sang mạng của thẻ rồi so đầu ra (`paper verify`, job CI `verify-papers`, kết quả ghi `<thẻ>.fidelity.json`); C = viết từ paper, chỉ kiểm kích thước và số tham số so với paper.
- Kho: tổ hợp `graph` (đồ thị có hướng: `from`, `concat`, `add`, `mul`) và hai lớp nguyên thủy cho thẻ `conv`, `linear` (135 module); sơ đồ khối vẽ được đồ thị có đường tắt.

## [1.1.0] - 2026-11-12

- **Notebook huấn luyện `baselines.ipynb`** trong mỗi thư mục đầu ra (`dlnet/notebook.py`), chạy trên Jupyter hoặc Google Colab: setup (clone repo hoặc tải zip trên Colab, cài phần thiếu, chọn GPU), dữ liệu (cùng cách chia và tiền xử lý), mỗi baseline một mục (sơ đồ khối, đồ thị từng lớp bằng torchview, huấn luyện đầy đủ, đường cong, chỉ số test, lưu `model.pt`), so sánh, rồi nạp lại từng baseline và vẽ kết quả. Lệnh `dlnet notebook <out> --data ...` cho thư mục cũ (cập nhật cả mô-đun phụ trợ `core.py`, `inference.py`, ... của gói).
- **Sơ đồ khối kiểu paper `architecture.svg`** cho mỗi gói (`dlnet/diagram.py`, SVG thuần, không phụ thuộc): khối tô màu theo loại, tham số chính, kích thước đầu ra thật; residual, nhánh song song, khối lặp, encoder–decoder có skip.
- `core.train_full` ghi `tr.history` (loss huấn luyện, điểm validation, learning rate mỗi epoch).

## [1.0.2] - 2026-11-12

- Sửa (QA `examples/`, phân đoạn ảnh): `design` dựng sẵn mọi ứng viên trước khi tìm kiếm, nên (a) một mô hình không cấp phát được (khối attention trên ảnh 256×256 đòi 60 GB) làm hỏng cả lượt chạy, và (b) 100 mô hình nằm cùng lúc trong bộ nhớ làm máy hết RAM. Nay ứng viên được dựng lần lượt khi tới lượt (`search._open`); ứng viên không dựng được bị loại và ghi vào cảnh báo; ứng viên bị bỏ vì không vừa ngân sách được giải phóng ngay.
- Sửa (QA `examples/`, Oxford-IIIT Pet 37 giống): file ảnh/chuỗi/đồ thị có nhãn nguyên 0..K−1 (hoặc 1..K) với hơn 20 lớp bị hiểu là bài hồi quy mà không báo gì. Nay `detect_task(y, labels=True)` nhận đó là phân loại (kiểu số nguyên, mã liên tiếp, mỗi lớp ≥ 2 mẫu); bảng CSV giữ quy tắc cũ. Mọi trường hợp còn mơ hồ (số nguyên, hơn 20 giá trị) có cảnh báo kèm cách ép `--task`.

## [1.0.1] - 2026-11-12

- Sửa: `predict.py --export model.pt2` ghi kèm cả tập dữ liệu vào file (ví dụ CIFAR-10: mô hình 73 nghìn tham số ra file 74 MB), vì đầu vào mẫu là một lát cắt chung vùng nhớ với toàn bộ dữ liệu. Nay đầu vào mẫu được sao riêng (`inference.export`): file còn 0,4 MB, đồ thị và dự đoán không đổi. Có regression test.

## [1.0.0] - 2026-11-12

- Số đo v1.0 (agent.md §9.9, doc/algorithms.md §7): bảng, ảnh, chuỗi thời gian 3 seed; HSI Indian Pines 2 seed (resnet2d 0,9841; fahm 0,9733; mambahsi_plus 0,9732; cnn2d 0,9720; ssftt 0,9620; mambahsi 0,9419). Chưa họ mới nào thắng họ cũ ở ngân sách nhỏ trên CPU.

- **`model.py` của gói xuất ra là chính mạng được sinh, viết bằng PyTorch thuần** (`dlnet/standalone.py`): nguồn của đúng các lớp mạng dùng + `build_model()` với các lời gọi constructor tường minh; không import DLNet, không còn thư mục `zoo/` trong gói. File được chạy thử và so với mạng đã tìm kiếm trước khi ghi (cùng tham số, cùng seed cho cùng trọng số, cùng đầu ra); đo trên toàn kho: 238/238 cặp (op, kiểu) và 79 họ đều "identical". Không viết được thì giữ dạng cũ và ghi lý do trong `report.md`. Lệnh mới `dlnet standalone <gói>` chuyển gói cũ (giữ `model.pt`). Gated DeltaNet: tham số `D` không huấn luyện được đặt ngay trong lớp khối.

- `scripts/ci_local.py`: chạy các cổng của CI trên máy trước khi push (`--quick`, mặc định, `--full`); `--install` cài hook pre-push (`scripts/hooks/pre-push`) để mọi `git push` tự kiểm trước. Quy tắc ghi ở agent.md §10 và skill `git-dev-main`.

- CI: push chỉ đổi dữ liệu/kết quả ví dụ (`examples/*/*/input|output|qc`) không kích hoạt CI và Promote; push mới lên cùng nhánh thay thế lượt CI cũ đang chạy (trước đây các lượt dồn hàng).

- CI: `examples/<lĩnh vực>/<bộ>/input/` (file dữ liệu gốc của nhà phát hành) được phép tới 95 MB, dưới giới hạn cứng 100 MB của GitHub; mọi chỗ khác vẫn giới hạn 50 MB (`tests/test_env_setup.py`). Code do lượt chạy ví dụ sinh ra (`examples/*/*/output`) không nằm trong phạm vi ruff.

- Sửa ngân sách thời gian (phát hiện khi chạy QA `examples/`): `--budget 90s` chạy hơn 12 phút. Ứng viên đầu tiên luôn được train, và ứng viên chưa train được định giá theo FLOPs, mà FLOPs không tính chi phí vòng lặp Python (MambaVision, KAT, xLSTM chậm 10–100 lần so với FLOPs). Nay `Trainer.probe_epoch_seconds` đo thật một bước forward+backward (giữ nguyên trọng số, buffer, RNG) để định giá; rung 1 chỉ chạy ứng viên vừa ngân sách, hết chỗ thì train ứng viên rẻ nhất. Cùng lệnh nay xong trong 85 s. Có regression test.

- Sửa hiệu năng: vòng quét của Mamba (`selective_scan`) và Gated DeltaNet dùng `unbind` thay cho chỉ số từng bước; backward trước đây cấp phát một tensor 0 bằng cả khối cho mỗi bước (O(L²)). Bước huấn luyện FAHM 13,8 s → 2,1 s, MambaHSI 5,3 s → 1,3 s, MambaHSI+ 23,1 s → 5,8 s (batch 64, 1 luồng CPU); kết quả số học không đổi. Có regression test.

- Quy tắc tài liệu: mọi thay đổi hay nâng cấp phải cập nhật `README.md` và `doc/` (agent.md §17 quy tắc 0); `python scripts/release.py docs` kiểm trong job `lint` (lỗi trên commit phát hành, cảnh báo trên commit thường); `tests/test_docs.py` kiểm số module trong README và link README.

Mốc M27: **v1.0**, làm đầy kho khối theo khảo sát `qa/reports/v0.24.0/module-survey.md`; `agent.md` §9.9.

### Thêm
- **33 op mới** (100 → 133), viết lại bằng torch thuần theo mã chính thức (commit ghim), so số học với mã gốc trên GitHub Actions:
  - attention / chuẩn hóa: `gated_attn_block` (Gated Attention, NeurIPS 2025), `diff_attn_block` (Differential Transformer, ICLR 2025), `dyt` (DyT, CVPR 2025), `rope_vit_block` (RoPE 2-D);
  - tích chập: `wtconv`, `wtconvnext_block` (WTConv), `uib`, `mobile_mqa` (MobileNetV4), `lsnet_block` (LSNet, CVPR 2025), `star_block` (StarNet), `efficientvit_block` (EfficientViT), `msca`, `msca_block` (SegNeXt);
  - chuỗi: `gated_deltanet_block` (Gated DeltaNet, ICLR 2025), `mlstm_block` (xLSTM), `mambavision_block` (MambaVision, CVPR 2025), `gr_kan`, `kat_block` (KAT, ICLR 2025);
  - HSI: `mambahsi_block`, `mambahsi_plus_block`, `ssftt`, `fahm`;
  - bảng / chuỗi thời gian: `realmlp` (RealMLP, NeurIPS 2024), `timemixer` (ICLR 2024), `timexer` (NeurIPS 2024);
  - đồ thị: `gps_layer`, `rwse`, `graph_lin` (GraphGPS), `polynormer` (ICLR 2024), `sgformer` (NeurIPS 2023);
  - recommender: `finalmlp`, `dcnv3`, `wukong`.
- **17 họ mới**:
  - HSI: `mambahsi`, `mambahsi_plus`, `ssftt`, `fahm`;
  - bảng: `realmlp`;
  - chuỗi thời gian: `timemixer`, `timexer`, `xlstm`, `gated_deltanet`;
  - ảnh: `mambavision`, `kat`;
  - đồ thị: `gps_net`, `polynormer_net`, `sgformer_net`;
  - recommender: `finalmlp`, `dcnv3`, `wukong`.
- Đối chiếu số học (CI `verify-next`, `verify-hsi`, `verify-domain`, `verify-seq2`): xem THIRD_PARTY.md mục v1.0. `tests/test_v1.py`: đáp án đóng, tính nhân quả, autocast, `torch.export`.
- `scripts/bench_v1.py`: đo cùng split các họ mới với họ cũ (bảng, ảnh, chuỗi); số trong `agent.md` §9.9.

### Chưa làm
- OverLoCK (NATTEN, kiến trúc ba nhánh), xLSTM-Mixer (sLSTM), TabR/ModernNCA (truy hồi kNN khi huấn luyện), mô hình pretrained (proxy chặn).

## [0.24.0] - 2026-11-11

Mốc M26: module miền tần số (FFT/iFFT), `agent.md` §9.8.

### Thêm
- `dlnet/zoo/ops_freq.py`: các op miền tần số viết theo mã chính thức: `global_filter`, `gfnet_block` (GFNet), `afno`, `afno_block` (AFNO), `spectral_conv`, `fno_block` (FNO), `ffc_block` (FFC), `fca` (FcaNet, DCT), `fnet_block` (FNet); cho ảnh siêu phổ: `spectral_gf` (lọc Fourier dọc trục phổ) và `spectral_rfft` (hệ số Fourier của phổ từng pixel). Ngữ pháp tìm kiếm tự dùng các op này.
- Họ HSI mới: `gfnet2d`, `fno2d`, `afno2d`, `ffc2d`, `fcanet2d`, `spec_fft2d`, `fourier_ss`; khối không gian `gfnet`, `fno`, `afno`, `ffc`, `fca` cho mô hình ghép (`composed`).
- Đo trên Indian Pines (`scripts/bench_freq_hsi.py`, 3 seed): không họ tần số nào thắng ResNet quá nhiễu về OA; `spec_fft2d` với đủ 200 băng đạt OA 0,987 (ResNet 0,986) và AA 0,984 (ResNet 0,969; hơn ở 2/3 seed). FNO/AFNO kém CNN trên patch 9×9. Số đầy đủ: `agent.md` §9.8.
- `scripts/verify_freq.py` + job CI `verify-freq`: so số học GFNet, AFNO, FFC, FcaNet với mã gốc (ghim commit); `tests/test_freq.py`: đáp án đóng cho tích chập vòng, góc tần số FNO, FNet, cơ sở DCT, autocast và torch.export.
- Đối chiếu số học các họ của v0.23.0 với mã gốc: **7/7 khớp** (TabM, PLR, PatchTST trùng từng bit; iTransformer ≤ 4,8e-7). `verify_modern.py` chép trọng số theo tên.
- CI `verify-modern.yml`: chạy `scripts/verify_modern.py` trên GitHub Actions với mã gốc ghim phiên bản (tabm 0.0.3, rtdl_num_embeddings 0.0.12, commit PatchTST/iTransformer).

## [0.23.0] - 2026-11-11

Mốc M25 (Mốc 4 của lộ trình sau kiểm định, `agent.md` §9.7).

### Chưa làm
- Mô hình pretrained (proxy chặn nguồn trọng số); tìm kiếm dựa mô hình (DEHB, PriorBand); graph transformer, DCNv2, Mamba cho HSI.

### Thêm
- Họ bảng **`tabm`**, **`tabm_plr`**: TabM (Gorishniy et al. ICLR 2025) với head `ensemble` (mỗi thành viên một lớp đầu ra và một loss; dự đoán trung bình xác suất), tùy chọn embedding số PLR(lite).
- Họ chuỗi thời gian **`patchtst`** (Nie et al. ICLR 2023) và **`itransformer`** (Liu et al. ICLR 2024).
- `scripts/verify_modern.py`: đối chiếu số học các khối mới với mã chính thức (`tabm`, `rtdl_num_embeddings`, repo PatchTST, iTransformer). **Chưa chạy** trong bản này: các khối mới mới được đối chiếu bằng đọc mã.
- Đo cùng split, 3 seed: TabM+PLR 1,000 so với MLP 0,957 trên wine, các bộ bảng khác trong nhiễu; PatchTST/iTransformer 1,00 so với Transformer cũ 0,37 trên một bộ chuỗi tổng hợp.

## [0.22.0] - 2026-11-11

Mốc M24 (Mốc 3 của lộ trình sau kiểm định, `agent.md` §9.6).

### Thêm
- **`--recipe modern|plain`** (mặc định `modern`): augmentation cho ảnh (dịch, lật ngang cho ảnh màu và phân đoạn) và label smoothing 0,1; huấn luyện đầy đủ có warm-up rồi cosine. Đo: CIFAR-10 3k +10 điểm test (2/2 seed); ảnh xám nhỏ không đổi có ý nghĩa.
- Gói xuất ra dùng được ngay: `train.py` lưu `model.pt` và `preprocess.json`; **`predict.py`** dự đoán file mới (CSV / `.npz` / cube) theo nhãn gốc cho mọi loại dữ liệu; `--export model.pt2` (torch.export) hoặc `model.onnx`; `inference.py` để dùng trong mã Python.
- Leaderboard: `search_coverage` (số ứng viên được huấn luyện) và cảnh báo khi Top-K thiếu.

### Sửa
- `train.py` chạy được từ bất kỳ thư mục nào.
- `.npz` có tên mảng khác `X`/`y` không còn bị đưa nhầm sang plugin HSI; thông báo liệt kê các mảng và cách đặt tên.
- Thông báo rõ cho: file không tồn tại, `--max-params abc`, giới hạn loại hết ứng viên, `--target` sai (gợi ý cột gần đúng).
- Tài liệu cài đặt: torch CPU trước `requirements.txt`, Python 3.10–3.13; yêu cầu của từng loại gói.

## [0.21.0] - 2026-11-11

Mốc M23 (Mốc 2 của lộ trình sau kiểm định, `agent.md` §9.5).

### Đổi
- Successive halving chia ngân sách đều cho các rung (4/12/30 epoch): ít ứng viên hơn nhưng Top-K được huấn luyện sâu hơn (đo 150 epoch: 12 → 30 epoch; test của top-1 không đổi có ý nghĩa, +0,005 ± 0,02).
- Tiến hóa tự bỏ qua khi ngân sách không đủ huấn luyện con tới 12 epoch.
- Ngân sách còn lại chạy lại các finalist tốt nhất (đo nhiễu thật) trước khi ước lượng hyperparameter.
- **`--hparams auto|on|off`** (mặc định `auto`: chỉ ước lượng cho finalist có ≥ 2 lần chạy); chi phí ước lượng tính vào ngân sách epoch; LR đề xuất = LR tại cực tiểu loss / 10.
- Prior viết tay không còn bỏ phiếu chọn hạt giống khi đã có surrogate (và không có `--context`).
- Hyperband và successive halving bù Top-K bằng ứng viên của rung trước khi rung cuối thiếu người.

## [0.20.0] - 2026-11-11

Mốc M22 (Mốc 1 của lộ trình sau kiểm định, `agent.md` §9.4, `qa/reports/v0.19.0/SUMMARY.md`).

### Sửa
- `--scheduler hyperband` không còn sập (`KeyError: 'val0'`) khi ngân sách epoch hết đúng hạn.
- Một ứng viên ném lỗi hoặc phân kỳ (loss NaN/inf, điểm không hữu hạn) bị loại và ghi vào `failed_candidates`, không còn làm dừng lần chạy hay làm sai thứ tự xếp hạng.
- Xếp hạng cuối chỉ so mô hình cùng số epoch: mô hình ít epoch được huấn luyện tiếp nếu còn ngân sách, nếu không thì xếp sau. Leaderboard có cột `epochs` và `runs`.
- "± 0" khi chỉ có một lần chạy được thay bằng sai số lấy mẫu của tập validation; nhóm "không phân biệt được" dùng nhiễu này.
- Vai trò `best-small` không còn gán cho mô hình lớn hơn top-1; `most-stable` chỉ gán khi có ≥ 2 lần chạy.
- Kết luận "thắng baseline" cần hơn trên test quá sai số lấy mẫu, và tính nhiễu cho bài hồi quy.
- CSV: cột số có vài giá trị lạ được đọc thành số thay vì one-hot hàng trăm cột; `--target` sai báo lỗi rõ.
- Ước lượng VRAM của mô hình rất nhỏ không còn bị làm tròn thành 0.

### Thêm
- Mục **Warnings** đầu `leaderboard.md` (và `warnings` trong JSON): top-1 ít epoch, một lần chạy, Top-K lẫn epoch, ứng viên lỗi, HSI chia pixel (rò rỉ không gian), cột CSV bất thường.
- Đội agent kiểm định chất lượng: `qa/CHECKLIST.md` (34 tiêu chí: độ tin cậy, mức hiện đại, tính khả thi, thuật toán), 4 agent trong `.claude/agents/`, skill `quality-audit`. Kết quả kiểm định v0.19.0 và lộ trình: `qa/reports/v0.19.0/SUMMARY.md`, `agent.md` §18.1.

## [0.19.0] - 2026-11-11

Mốc M21 (xem `agent.md` §9.3): huấn luyện trên GPU.

### Thêm
- **`--device auto|cpu|cuda|cuda:N|mps`**: huấn luyện trên GPU CUDA (hoặc Apple MPS) khi có; `auto` chọn GPU nếu torch thấy nó. Dữ liệu được chép lên GPU một lần; HSI cắt patch ngay trên GPU.
- **`--amp auto|off|bf16|fp16`**: mixed precision (bfloat16, hoặc float16 kèm loss scaling trên GPU cũ); `channels_last` cho ảnh trên CUDA. Trên CPU giữ float32.
- Gói xuất ra: `train.py --device ... --amp ...` (mặc định tự dùng GPU nếu có).
- MCP: tool `dlnet_design` nhận `device`, `threads`.
- Khối `budget` của leaderboard ghi thiết bị và độ chính xác.

### Kiểm tra
- Chưa chạy trên GPU thật (môi trường phát triển và CI không có GPU). Đã kiểm: mọi ứng viên của 8 plugin chạy `forward` (train và eval) trên thiết bị `meta`, nơi lỗi lệch thiết bị lộ ra như trên CUDA; vòng huấn luyện chạy trọn trên `meta`; autocast bf16/fp16 và `GradScaler` chạy trên CPU với cùng độ chính xác như float32; đường CPU float32 cho kết quả giống từng bit với v0.18.0.

## [0.18.0] - 2026-11-11

Mốc M20 (xem `agent.md` §9.2): ổn định khi chạy song song và ngân sách được tôn trọng.

### Thêm
- **`--threads N`** (`dlnet/threads.py`): giới hạn luồng của torch, BLAS và OpenMP (scikit-learn, torch) cho cả lần chạy. Mặc định `0` = số CPU còn rảnh. Phụ thuộc mới: `threadpoolctl` (vốn đi kèm scikit-learn).
- Báo cáo ngân sách theo giai đoạn: khối `budget` trong `leaderboard.json`, mục "Budget" trong `leaderboard.md`, dòng `[budget]` trên màn hình; cảnh báo khi vượt quá 10%.

### Sửa
- Nhiều lệnh `design` chạy cùng lúc có thể treo hàng chục phút trong baseline HistGradientBoosting do OpenMP tranh luồng (4 lệnh 30 s: > 10 phút; nay 30–31 s).
- Ngân sách không còn bị vượt bởi một lần huấn luyện bắt đầu sát hạn: DLNet chỉ bắt đầu một lần chạy khi dự báo nó xong trước hạn (tìm kiếm, Hyperband, giai đoạn nhiều seed, ước lượng hyperparameter). Với ngân sách epoch, số epoch đã train không vượt ngân sách.
- File JSON luôn hợp lệ: `NaN`/`inf` (ví dụ intrinsic dimension của dữ liệu trùng mẫu trong `profile.json`) được ghi thành `null`.

## [0.17.0] - 2026-11-11

Mốc M19 (xem `agent.md` §9.1, §18): regression test toàn bộ, ngân sách tái lập được.

### Thêm
- **`--budget 400ep`**: ngân sách theo số epoch huấn luyện (`dlnet/clock.py`). Cùng lệnh cho cùng leaderboard trên máy nhanh hay chậm; các bước không huấn luyện không tính.
- Đo bao phủ (`coverage`, đếm cả lệnh CLI trong tiến trình con): 90% → 97%; job CI `coverage` với sàn 95% (`pyproject.toml`).
- Test mới: `tests/test_cli_flows.py` (mọi nhánh tùy chọn của `design`), `tests/test_coverage_gaps.py` (kiểm tra đầu vào, plugin, gói GAN, MCP, advisor, lỗi spec, RepVGG `fuse`, `train_full`).
- `--plugin autoencoder` / `reconstruction` là tên khác của `image_reconstruction` (trợ giúp CLI đã nói vậy nhưng trước đây báo lỗi).
- `agent.md` §18: lộ trình nâng cấp đề xuất (ổn định, hiệu quả, thông minh).

### Sửa
- `design` crash khi advisor lỗi ở lần gọi đầu nhưng trả lời ở vòng tiến hóa; khối `ai_advisor` nay luôn có khi dùng advisor.
- Dữ liệu hằng hoặc trùng điểm: không còn cảnh báo 0/0 trong ước lượng intrinsic dimension; `pca_dims_for_95pct_energy` không vượt số đặc trưng.
- Các test e2e khẳng định chất lượng dùng ngân sách epoch, không còn đỏ khi máy chậm.

## [0.16.0] - 2026-11-10

Mốc M17 và M18 (xem `agent.md` §16.6, `doc/algorithms.md` §3, `doc/ai-advisor.md`).

### Thêm
- **Surrogate zero-shot ZAP** (`dlnet/surrogate.py`, Öztürk et al. 2022): học ánh xạ (data card, đặc tính kiến trúc) → thứ hạng bằng loss xếp hạng cặp; tham gia xếp hạng hạt giống (`--surrogate-weight`).
- **Meta-dataset có sẵn** `dlnet/data/meta_image.jsonl`: 14 bộ ảnh (CIFAR-10/100, hoa, MNIST, Fashion-MNIST, ...) × 24 kiến trúc; tắt bằng `--no-builtin-meta`. `--meta-store` nay ghi data card và kết quả từng ứng viên.
- `scripts/build_meta.py`, `scripts/bench_surrogate.py` (leave-one-dataset-out): Borda(ZAP) Spearman +0,67 so với +0,19 của quy tắc tay và +0,33 của đếm tham số.
- **AI advisor tùy chọn** (`--advisor claude|codex|gemini`, `--advisor-cmd`): AI CLI xếp hạng hạt giống và đề xuất kiến trúc trước khi tìm kiếm và ở mỗi thế hệ tiến hóa; câu trả lời được kiểm tra như dữ liệu. `leaderboard.json` có khối `ai_advisor`.
- **MCP server** `dlnet mcp` (stdio, JSON-RPC): tool `dlnet_profile`, `dlnet_candidates`, `dlnet_zoo`, `dlnet_check_spec`, `dlnet_design`, `dlnet_leaderboard`; cấu hình cho Claude Code, Codex CLI, Antigravity, Gemini CLI trong `doc/ai-advisor.md`.
- `--extra-specs file.json`: thêm kiến trúc viết tay (hoặc do AI viết) vào pool.
- Skill `ai-advisor`.

## [0.15.0] - 2026-11-10

Mốc M16 (xem `doc/user-guide.md` §5, `doc/algorithms.md` §2, `agent.md` §17): hướng tối ưu và bộ tài liệu.

### Thêm
- **`--objective accuracy | params | flops | balanced | pareto`** (`dlnet/objectives.py`): nhỏ nhất trong `--tolerance` của mô hình tốt nhất (ε-ràng buộc); phần thưởng MnasNet `acc × (cost/T)^w` (`--target-cost`, `--cost-weight`, `--cost params|flops`); xếp hạng Pareto (sắp xếp không bị trội + crowding distance của NSGA-II). Áp dụng ở mọi bước: giữa các rung, tournament của tiến hóa, Top-K. `leaderboard.md` luôn có bảng Pareto front.
- `--max-params`; `--goal balanced`; seed selection theo `--objective`.
- **Thư mục `doc/`**: `README.md` (mục lục, phiên bản tài liệu), `user-guide.md`, `architecture.md`, `algorithms.md`, và `cli.md`, `zoo.md` sinh tự động bằng `scripts/gen_docs.py`.
- `python scripts/release.py bump X.Y.Z`: sửa phiên bản ở mọi nơi, mục CHANGELOG, phiên bản tài liệu, sinh lại tài liệu; `release.py check` báo lỗi khi `doc/README.md` lệch phiên bản; `tests/test_docs.py` báo lỗi khi tài liệu sinh tự động lệch mã hoặc có link hỏng.

## [0.14.0] - 2026-11-10

Mốc M15 (xem `agent.md` §16.5): phân tích dữ liệu, chọn hạt giống, thuật toán tìm kiếm chuẩn.

### Thêm
- **Data card ảnh** (`dlnet/datacard.py`): kích thước, mất cân bằng lớp, độ dốc phổ công suất, năng lượng tần số cao, độ dài tương quan, mật độ cạnh, độ phụ thuộc vị trí, tương quan kênh màu, 1-NN, và hai linear probe (pixel so với đặc trưng tích chập ngẫu nhiên). In ở `[datacard]`, ghi vào `leaderboard.json`.
- **Chọn hạt giống** (`dlnet/seeds.py`, `--seeds N`, `--context "..."`, `--goal small`): đặc tính kiến trúc đọc từ module trong spec, quy tắc theo data card và ngữ cảnh (in lý do), tổng hợp xếp hạng Borda với meta-learning (kNN + portfolio tham lam của Auto-sklearn 2.0) và, khi bật `--seed-proxies`, vote đa số của zero-cost proxy (Abdelfattah 2021). Luôn giữ một ResNet làm mốc.
- **Hyperband** (`--scheduler hyperband`, Li et al. 2018, Algorithm 1) và **aging evolution** (Real et al. 2019, tournament `--tournament`, quần thể `--evolve-population`) thay cho chọn 6 cha mẹ tốt nhất.
- Proxy **SNIP** và **ZiCo** (theo mã chính thức); báo cáo Spearman có thêm `vote` và `seed_prior`.
- `scripts/bench_seeds.py`: so tất cả / ngẫu nhiên N / theo dữ liệu N / theo dữ liệu N + Hyperband cùng ngân sách.

### Đo (xem `agent.md` §16.5)
- Prior theo data card **chưa** dự đoán được thứ hạng huấn luyện (Spearman −0,18…+0,35 trên MNIST, Fashion-MNIST, hai bộ tổng hợp); vì vậy `--seeds` mặc định 0 (không loại ứng viên) và proxy vẫn không được dùng để loại.

### Sửa
- Ảnh nhiều kênh được lưu liền mạch trong bộ nhớ: trước đây stride channels-last làm torch 2.15 crash ("double free or corruption") khi backward đa luồng.
- Bước zero-cost proxy được 10% ngân sách tính từ lúc nó bắt đầu (trước đây data card và baseline đã tiêu hết, báo cáo proxy biến mất).
- Autoencoder được so với PCA có số thành phần không vượt kích thước mã của nó (trước đây luôn so với PCA-32).

## [0.13.0] - 2026-11-10

Mốc M14 (xem `agent.md` §13.8, `THIRD_PARTY.md`): khối ảnh từ thư viện chính thống.

### Thêm
- **Decoder phân đoạn của segmentation_models_pytorch 0.6.0**: `unet`, `unetpp` (UNet++), `fpn`, `deeplabv3`, `deeplabv3plus`, `pspnet`, `linknet`, `upernet`, `segformer`, tùy chọn `attention: scse`; họ phân đoạn tương ứng; preset; phép đột biến `decoder`.
- **13 khối từ timm và MONAI** (`dlnet/zoo/ops_img.py`): `scse`, `coord_attn`, `gc_block`, `grn`, `sk_conv`, `split_attn`, `ghost_bottleneck`, `res2net_block`, `convmixer_block`, `repvgg_block` (có `fuse()`), `poolformer_block`, `segres_block`, `unet_res_block`; preset phân loại `ghostnet`, `repvgg`, `poolformer`, `convmixer`, `segresnet`, `nnunet_res`, `res2net`, `sknet`, `resnest`, `resnet_cbam/eca/coord/gc`.
- `scripts/verify_vision_libs.py`: đối chiếu số học với timm, torchvision, smp, MONAI (39/39 khớp).

### Đổi
- `cbam`, `eca`, `inception`, `window_attn`, `mixer_block` viết lại theo mã gốc (timm, torchvision); decoder `unet`, `fpn`, `aspp` thay bằng bản smp. Số tham số và kết quả của các mô hình dùng chúng khác v0.12; `dec: "aspp"` vẫn đọc được (là `deeplabv3`).
- `window_attn` không còn đòi kích thước chia hết cho cửa sổ (đệm như torchvision).

## [0.12.0] - 2026-11-10

Mốc M13 (xem `agent.md` §13.7, `THIRD_PARTY.md`): port đồ thị, id/recommender, autoencoder/VAE, GAN.

### Thêm
- **Kiểu `graph`** và plugin `graph` (`.npz` với `X`, `A`, `y`): lớp GCN, GAT, GraphSAGE, GIN và readout; họ `gcn_net`, `gat_net`, `sage_net`, `gin_net`, `graph_mlp`; baseline cổ điển trên thống kê đồ thị. Hai bộ lọc lưới của rasbt (`grid_graph_avg`, `grid_spectral_conv`).
- **Kiểu `ids`** và plugin `recsys` (`.npz` với `ids`, `y`): `embed_fields`, `gmf`, `pair_dots`; họ `mf`, `ncf`, `fm`, `dlrm`; baseline one-hot.
- **Tác vụ `reconstruction`** và plugin `image_reconstruction` (`.npz` chỉ có `X`): họ `conv_ae`, `vae` (`vae_bottleneck` với KL), baseline PCA; metric MSE, PSNR.
- **Lệnh `dlnet gan`**: DCGAN từ zoo, xếp hạng theo MMD², baseline Gaussian và ảnh train; gói xuất ra có `sample.py`.
- Zoo có preset và bộ lấy mẫu cho `graph` và `ids`; `head: "none"` cho mô hình không cần head.

### Sửa
- Cost model nay cũng áp cho ứng viên con của vòng tiến hóa (trước đó cột MFLOPs của chúng bị trống).
- `moe` bị từ chối trên đầu vào `ids` (cổng cần giá trị thực); phép chiếu residual báo `ValueError` cho kiểu không hỗ trợ.

### Hạn chế đã biết
- Đồ thị: chỉ đồ thị dày nhỏ; trên dữ liệu tổng hợp GNN **kém** baseline thống kê đồ thị. Recommender: chỉ điểm (pointwise), chưa có loss cặp BPR; kết quả MF tốt vì dữ liệu tổng hợp sinh đúng theo phân rã. Autoencoder: PCA 32 thành phần thắng conv-AE trên digits; baseline PCA không tự khớp kích thước mã.
- GAN: chỉ DCGAN, chỉ MMD² trong không gian pixel (không có FID); chưa có CVAE và GAN có điều kiện.

## [0.11.0] - 2026-11-10

Mốc M12 (xem `agent.md` §13.6, `THIRD_PARTY.md`): một thư viện duy nhất, cost model FLOPs/VRAM, đối chiếu số học với mã gốc.

### Thêm
- **Cost model** (`dlnet/zoo/cost.py`) cho mọi ứng viên: FLOPs mỗi mẫu (ma trận và tích chập), bộ nhớ kích hoạt và VRAM huấn luyện ước lượng, đo trên thiết bị `meta` (không tốn bộ nhớ). `--max-flops 50M` và `--max-vram 4000` loại ứng viên trước khi huấn luyện; leaderboard có cột MFLOPs và MB, `report.md` có dòng cost model.
- **Đối chiếu số học với mã gốc** (`scripts/verify_numeric.py`): chép trọng số từ khối gốc sang khối của zoo rồi so đầu ra. 24/24 khối khớp, gồm Mamba và Mamba-2 (`selective_scan_ref` và `Mamba` của `mamba_ssm`, sai khác 0), khối transformer và conv1d residual của cortex, ViT encoder block, Swin PatchMerging, MobileNetV3, RegNet, ConvNeXt, EfficientNet, ShuffleNet, SqueezeNet, ResNet/ResNeXt.
- Module HSI trong zoo: `center_spectrum`, `to_vol`, `vol_to_map`, `tucker_conv`, `pool_flatten`; `conv_bn_act` và `pool` nhận nhân theo từng trục (`k=[7,3,3]`) và `pad: "valid"`; `par` có `merge: "gated"`.
- `dlnet/zoo/families.py`: 33 họ mô hình (bảng, ảnh, phân đoạn, chuỗi thời gian, HSI) viết thành công thức sinh spec zoo.

- **Mamba-2** (`mamba2_block`, SSD theo khối, PyTorch thuần): khớp `Mamba2Simple` của `mamba_ssm` đến 2,4e-7 và `ssd_minimal` đến 0; không giới hạn độ dài như Mamba bản quét tuần tự.

### Đổi
- **Gỡ `library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py` và lệnh `blocks`**: mọi họ là công thức trên zoo nên chỉ còn một registry, một bộ kiểm tra tĩnh, một cost model và mọi đột biến/lai ghép áp được cho cả họ cũ. `model.py` trong gói xuất ra là shim một dòng dùng thư mục `zoo/`. 22/33 họ có số tham số trùng tuyệt đối với bản cũ, phần còn lại lệch ≤ 10%.
- `transformer_block` theo cortex: mặc định không bias (`bias=0`), thêm `cortex_skip` để tái hiện nhánh skip của cortex.
- `conv1d_resid` dùng đúng LayerNorm theo kênh của cortex. `pool` làm tròn lên khi kích thước lẻ.

### Sửa
- Phép đối chiếu số học phát hiện và sửa: SE của MobileNetV3 đặt trên kênh đã mở rộng; khác biệt giữa transformer của cortex và transformer chuẩn (nay có tùy chọn).

### Hạn chế đã biết
- VRAM là ước lượng, chưa đối chiếu với đo trên GPU (không có GPU ở môi trường phát triển). FLOPs không tính phép elementwise, chuẩn hóa, kích hoạt và vòng lặp quét của Mamba.
- Chưa đối chiếu với mã gốc: `window_attn` (không có relative position bias), ASPP/FPN/FCN rút gọn, CBAM, ECA, Inception, MLP-Mixer, GLU, DCN, FT-Transformer, U-Net.
- Các họ lệch ≤ 10% so với bản cũ (xem `THIRD_PARTY.md`), nên kết quả huấn luyện của chúng có thể khác bản trước.

## [0.10.0] - 2026-11-10

Mốc M11 (xem `agent.md` §13.6, `THIRD_PARTY.md`): refactor lõi thành kho module có kiểu và tìm kiếm kiến trúc.

### Thêm
- **`dlnet/zoo/`**: kho module có kiểu dùng chung cho mọi plugin (bảng, HSI, ảnh, phân đoạn, chuỗi thời gian). 54 module có khai báo kiểu vào/ra, không gian tham số, thẻ chức năng và nguồn gốc; gom từ rasbt/deeplearning-models, prescient-design/cortex, ylongqi/openrec, yamsgithub/modular_deep_learning, pytorch/vision và state-spaces/mamba (giấy phép không xét vì dùng nội bộ). Liệt kê: `python -m dlnet zoo`; phần chưa port và lý do: `THIRD_PARTY.md`.
- **Kiến trúc là cây spec JSON** ghép từ module và các toán tử `seq`, `res`, `par`, `rep`, `moe`, `encdec`. `zoo.check` kiểm tra tĩnh kiểu, shape và số tham số (dựng trên thiết bị `meta`) trước khi huấn luyện.
- **Tìm kiếm kiến trúc**: `design` nay thêm ứng viên từ zoo (`--zoo N`, mặc định 12: tối đa một nửa là preset kiến trúc nổi tiếng viết dưới dạng spec, còn lại là mẫu ngẫu nhiên từ ngữ pháp) và chạy tiến hóa (`--evolve G` thế hệ, `--evolve-pop` con mỗi thế hệ) bằng 8 phép đột biến và lai ghép theo tầng. Nhãn nguồn gốc `origin` có trong `leaderboard.json` và `report.md`; khối `module_zoo` trong `leaderboard.json` ghi các thế hệ.
- Gói xuất ra có thêm thư mục `zoo/` khi kiến trúc đến từ zoo; vẫn chạy độc lập.
- `scripts/verify_zoo.py`: so 14 khối đã port với khối gốc của torchvision (số tham số và shape): 14/14 khớp. Các con số được ghim vào test.
- `scripts/bench_zoo.py`: so top-1 của họ cũ với zoo + tiến hóa cùng ngân sách.
- Skill mới `module-zoo`.

### Đổi
- Lớp TT/TR/low-rank của `library.py` nay lấy từ `dlnet/zoo/ops_vec.py` (một bản duy nhất).
- Các họ cũ (`library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py`) vẫn chạy song song với zoo.

### Sửa
- Khối MobileNetV3 phát hiện sai khi đối chiếu với torchvision (SE phải đặt trên kênh đã mở rộng): đã sửa trước khi phát hành.

### Hạn chế đã biết
- **Chưa có bằng chứng zoo tìm được kiến trúc tổng quát hóa tốt hơn họ cũ.** Đo 12 cặp (6 bộ dữ liệu nhỏ hoặc tổng hợp, 2 seed, 100 s): validation top-1 của zoo cao hơn 8/12, nhưng test chỉ cao hơn 4/12 và kém 7/12; phần lớn lợi thế validation là thiên lệch lựa chọn. Người thắng của zoo thường đến từ đột biến hoặc ngẫu nhiên (10/12), tức tìm kiếm có tạo cấu trúc mới được chọn. Chi tiết ở `agent.md` §13.6.
- Mọi ứng viên zoo đi qua cùng ngân sách thời gian, nên thêm nhiều ứng viên làm các rung đầu ngắn hơn cho từng ứng viên.
- Mamba là bản quét tuần tự (độ dài tối đa 256), chưa so với `mamba_ssm`. Các khối từ paper chưa đối chiếu mã tác giả. Chưa có kiểu `graph`/`ids`, trọng số pretrained, autoencoder/GAN (cần vòng huấn luyện khác).
- Cost model vẫn chỉ đếm tham số (chưa có FLOPs/VRAM).

## [0.9.0] - 2026-11-10

Mốc M10 (xem `agent.md` §8, §13.5, §14.4): thư viện khối từ bốn repo GitHub, plugin phân loại và phân đoạn ảnh.

### Thêm
- `dlnet/blocks.py`: thư viện khối dùng chung (torch only): backbone (`lenet`, `allconv`, `vgg`, `resnet`, `densenet`, `mobilenetv2`), attention (`se`, `self_attention_2d`), decoder (`fcn`, `unet`, `deconv`), `MixtureOfExperts` (soft, top-k, product), `LatentFactor`, `SecondOrderInteraction`, `pairwise_log_loss`, `NeuralTree`/`SumTrunk`/`MeanPooling`. Mỗi khối ghi nguồn; liệt kê bằng `python -m dlnet blocks`. Được copy vào gói xuất ra (`blocks.py`).
- `THIRD_PARTY.md`: repo, commit, giấy phép và phần đã dùng/chưa dùng của rasbt/deeplearning-models (MIT), prescient-design/cortex (Apache-2.0), ylongqi/openrec (Apache-2.0), yamsgithub/modular_deep_learning (không có giấy phép, nên chỉ cài lại phương pháp, không sao chép mã).
- Plugin `image_segmentation` (`.npz` với `X` và mask `y`): họ `fcn`, `unet`, `deconvnet` với encoder `vgg`/`resnet`/`densenet`/`mobilenetv2` và tùy chọn attention; chia theo ảnh; metric mIoU; baseline pixel 5×5.
- Plugin `image_classification` (đổi tên từ `image`, tên cũ vẫn dùng được) có thêm các họ `lenet`, `allconv`, `vgg`, `densenet`, `mobilenetv2`.
- Dữ liệu bảng có thêm họ `moe_mlp` (mixture of experts) và `fm_mlp` (tương tác bậc hai kiểu factorisation machine). `design` sinh ứng viên từ 8 họ.

### Đổi
- Router không còn trả điểm 0,3 cho plugin ảnh/chuỗi khi hình dạng không khớp; nhập nhằng thì dùng `--plugin`.

### Hạn chế đã biết
- Không khối nào là bản tái hiện đã kiểm chứng của mô hình gốc; không có trọng số pretrained.
- Đo: digits (dữ liệu thật nhỏ) top-1 thắng baseline; phân đoạn chỉ đo trên dữ liệu tổng hợp rất dễ và **không** thắng baseline pixel 5×5 có ý nghĩa. Chưa có augmentation, Dice/focal loss, ảnh lớn.
- `NeuralTree`, `SumTrunk`, `MeanPooling`, `LatentFactor`, `pairwise_log_loss` có test nhưng chưa có plugin nào dùng (chưa có bài toán nhiều đầu vào hoặc gợi ý).

## [0.8.0] - 2026-11-10

Mốc M9 (xem `agent.md` §8, §14.3): plugin ảnh, chuỗi thời gian và recommender meta-learning.

### Thêm
- Plugin `image`: `dlnet design --data images.npz` với `X` dạng (N, H, W) hoặc (N, H, W, C) và `y`. Họ mô hình: `cnn`, `resnet`, `vit`.
- Plugin `timeseries`: `dlnet design --data series.npz` với `X` dạng (N, T) hoặc (N, T, C) và `y`. Họ mô hình: `tcn`, `gru`, `ts_transformer`.
- Cả hai hỗ trợ phân loại và hồi quy (`--task`), tên mảng khác (`--x-key`, `--y-key`), xuất gói `top<i>_*/` chạy độc lập như các plugin khác. Router tự nhận loại dữ liệu theo số chiều của `X`.
- `--meta-store file.jsonl`: recommender meta-learning. Mỗi lần chạy được ghi vào kho; các lần chạy trước trên dataset tương tự bỏ phiếu thứ tự họ mô hình (ghi trong `leaderboard.json`, khóa `meta_recommendation`). Chỉ sắp thứ tự, không loại họ nào.
- `scripts/bench_meta.py`: đo recommender bằng leave-one-dataset-out trên 12 dataset bảng.
- Skill mới: `deep-unfolding`, `meta-recommender`.

### Hạn chế đã biết
- Recommender **chưa đạt** tiêu chí của M9: họ tốt nhất nằm trong top-3 gợi ý ở 7/12 dataset (58%; ngẫu nhiên 51%; mục tiêu ≥80%). Kho 12 dataset quá nhỏ và nhãn lấy từ 4 epoch đầu nên nhiễu.
- Plugin ảnh và chuỗi thời gian mới chạy trên dữ liệu tổng hợp nhỏ; chưa có số liệu trên dữ liệu thật. Các họ mô hình viết từ trí nhớ, chưa đối chiếu mã tác giả. Chưa có Mamba/SSM và ConvNeXt cho ảnh. Không có augmentation.
- Mảng `(N, S, S)` được hiểu là ảnh xám vuông; chuỗi thời gian có T = C cần `--plugin timeseries`.

## [0.7.0] - 2026-11-10

Mốc M8 (xem `agent.md` §5, §8): deep unfolding cho bài toán nghịch có mô hình thuận.

### Thêm
- Lệnh mới `dlnet unfold --data problem.npz [--layers 4,8,16] [--epochs 100] [--seeds 3] [--shared]`: với bài toán `y = A x + nhiễu` (file `.npz` chứa `A`, `Y`, `X`), huấn luyện mạng unfolding LISTA cho từng độ sâu K, so với ISTA và FISTA chạy đúng K vòng (λ tune trên validation), ghi `leaderboard.md` / `leaderboard.json` và gói `top<i>_lista_K<k>/` (`model.py`, `weights.pt`, `train.py`, `config.yaml`, test).
- `dlnet/unfold.py`: `ista`, `fista`, `LISTA` (dạng weight-coupled của Chen et al. 2018), `nmse_db`, `tune_lambda`. Mạng chưa huấn luyện bằng đúng K vòng ISTA.
- `scripts/bench_unfold.py`: sinh bài toán khôi phục thưa tổng hợp và chạy phép so sánh.

### Hạn chế đã biết
- Đo trên một bài toán tổng hợp (m=64, n=128, SNR 30 dB): LISTA hơn solver cổ điển tốt nhất 3,3–6,3 dB ở cùng K = 4, 8, 16; lợi thế giảm khi K tăng. Chưa đo trên dữ liệu thật và chưa so với solver chạy đến hội tụ.
- Chỉ hỗ trợ `A` là ma trận tường minh và nghiệm thưa. Chưa có ADMM/AMP, support selection, lịch huấn luyện theo tầng của paper.

## [0.6.0] - 2026-11-10

Mốc M7 (xem `agent.md` §4, §8): module tensor và phép đo nén.

### Thêm
- Họ mô hình `tr_resmlp` cho dữ liệu bảng: ResMLP có lớp ẩn dạng Tensor-Ring (`TRLinear`). `design` nay sinh ứng viên từ 6 họ.
- `dlnet/tensor_lora.py`: `TensorLoRALinear` (lớp tuyến tính đóng băng cộng delta huấn luyện được, format `lora`, `tt`, `tr`, `kronecker`), `apply_tensor_lora` / `merge_tensor_lora` cho cả mô hình, `tt_svd` để phân rã trọng số có sẵn. Delta bằng 0 lúc khởi tạo.
- `dlnet/tensor.py`: HOSVD cắt cụt (`hosvd`, `tucker_to_tensor`), `multilinear_rank`, cận sai số và `compress_report` cho tensor dữ liệu.
- `scripts/bench_tensor.py`: đo nén tham số, Tensor-LoRA và HOSVD trên dữ liệu digits của scikit-learn.

### Hạn chế đã biết
- Đo trên digits (3 seed): lớp TT/TR giảm 81–89% tham số, accuracy thay đổi trong mức nhiễu seed (≤0,4 điểm). Low-rank thường cho kết quả tương đương, chưa có bằng chứng TT/TR hơn.
- Tensor-LoRA là module thư viện, chưa được `dlnet design` dùng (chưa có backbone pretrained). Trong phép đo nhỏ, adapter kém fine-tune toàn bộ 9–30 điểm và pretrain không hơn huấn luyện từ đầu.
- HOSVD chưa dùng làm tiền xử lý HSI (nhân tử không gian cần cả pixel test).

## [0.5.0] - 2026-11-10

Mốc M6 (xem `agent.md` §8, §16.4): ước lượng intrinsic dimension có đo độ ổn định.

### Thêm
- `profile.json` có khối `intrinsic_dim_estimators`: hai bộ ước lượng (TwoNN và MLE của Levina–Bickel) chạy trên 5 mẫu con, kèm mean ± std, mức lệch giữa hai bộ và cờ `stable`. Có cho cả plugin tabular và HSI.
- `profile.json` có `capacity_hint` (độ rộng tối thiểu gợi ý, số mũ scaling ≈ 4/d). Chỉ là thông tin, không loại ứng viên.
- Plugin HSI ghi `multilinear_rank_levels`: rank Tucker ở mức năng lượng 0,90 / 0,95 / 0,99.
- `scripts/bench_estimators.py`: đo các bộ ước lượng trên 5 bộ dữ liệu biết trước số chiều và 5 bộ dữ liệu thật của scikit-learn.

### Hạn chế đã biết
- Ước lượng ổn định qua mẫu con nhưng thiên thấp khi số chiều lớn (d=20 ra 13–16 với 1000 điểm). Trên dữ liệu thật hai bộ lệch nhau 21–34%.
- Hai bộ ước lượng viết từ trí nhớ, chưa đối chiếu paper gốc. `capacity_hint` chưa được kiểm chứng là dự đoán đúng độ rộng tốt nhất.

## [0.4.0] - 2026-11-10

Mốc M5 (xem `agent.md` §8, §16.3): zero-cost proxy có đo tương quan, cache để chạy tiếp, phép đo tiết kiệm thời gian.

### Thêm
- `dlnet/proxies.py`: zero-cost proxy NASWOT (theo mã chính thức), SynFlow, grad_norm và baseline đếm tham số, có test với đáp án giải tích. Mỗi lần chạy `design` đo tương quan hạng Spearman của từng proxy với điểm validation thật sau rung 1 và ghi vào `leaderboard.json` (`zero_cost_proxies`) và `leaderboard.md`. Proxy **không** được dùng để loại ứng viên. Tắt bằng `--no-proxies`.
- Cache để chạy tiếp: các lần huấn luyện đã xong ở giai đoạn nhiều seed và bước kiểm chứng hyperparameter được lưu trong `<out>/.dlnet_cache.json`; chạy lại đúng lệnh cũ thì dùng lại kết quả thay vì huấn luyện lại. Tắt bằng `--no-cache`.
- `scripts/bench_search.py`: đo thời gian successive halving so với huấn luyện đầy đủ mọi ứng viên và tương quan của proxy với kết quả huấn luyện đầy đủ.

### Đổi
- `--out` trỏ vào thư mục lạ nay bị từ chối ngay khi bắt đầu, không phải sau khi đã dùng hết ngân sách.

### Hạn chế đã biết
- Đo trên dữ liệu tổng hợp (2 seed mỗi loại, 16 epoch): successive halving giảm 50–70% thời gian; chọn đúng top-1 của huấn luyện đầy đủ ở dữ liệu bảng (2/2) nhưng không ở HSI (0/2, điểm validation của top-1 thấp hơn 0,6–2,5 điểm, cùng cỡ với nhiễu của tập validation 160 mẫu). Chưa đo trên dữ liệu thật.
- Không proxy nào hơn đếm tham số một cách ổn định (|Spearman| ≤ 0,6, SynFlow còn tương quan âm trên dữ liệu bảng), nên chưa dùng proxy để loại ứng viên. NASWOT không tính được cho mạng không có ReLU (mọi họ tabular).
- Cache chưa bao gồm successive halving: chạy lại vẫn lặp lại giai đoạn này. Chưa có cost model FLOPs/VRAM.

## [0.3.0] - 2026-11-10

Mốc M4 (xem `agent.md` §8, §13): thư viện mở rộng và tự ghép mô hình theo grammar có kiểu.

### Thêm
- HSI: registry khối có kiểu (`hsi_lib.BLOCKS`, `@register`): mã hóa phổ (`cnn1d`, `transformer`), không gian (`conv`, `res`, `dwsep`, `convnext`, `tucker`), chung (`conv3d`, `ssrn`), hợp nhất (`concat`, `gated`). Mỗi khối tự suy ra số đặc trưng đầu ra mà không cần tạo mô hình.
- Grammar `Model := (Spectral ∥ Spatial | Spectral | Spatial | Joint) → Fusion → Head`: `plan_composed` loại cấu hình ghép sai trước khi tạo mô hình; họ `composed` lấy mẫu từ grammar.
- Năm họ preset mới là cấu hình của registry: `resnet2d`, `dwsep2d`, `convnext2d`, `spec_transformer`, `ssrn`. Tổng cộng HSI có 11 họ.

### Đổi
- Tìm kiếm duyệt ứng viên xen kẽ theo họ (round-robin). Trước đây hết ngân sách giữa rung đầu thì các họ đứng sau không bao giờ được huấn luyện.

### Hạn chế đã biết
- Các khối `res`, `convnext`, `ssrn`, `transformer` viết lại từ trí nhớ, chưa đối chiếu mã của tác giả và chưa tái hiện số liệu trong paper; không phải bản tái hiện chính thức.
- Chưa có khối Mamba/SSM, ViT/Swin, cross-attention. Registry mới chỉ có ở plugin HSI.

## [0.2.0] - 2026-11-10

Mốc M2 và M3 (xem `agent.md` §8): xếp hạng ổn định trên nhiều lần chia dữ liệu, mỗi con số có ± std.

### Thêm
- Xếp hạng trên nhiều lần chia dữ liệu: `--cv-splits K` huấn luyện các finalist trên K lần chia khác nhau (seed chia = `--seed` + i, tiền xử lý fit lại trên train của từng lần chia). HSI chia theo khối mặc định K = 3; còn lại mặc định 1. Độ lệch chuẩn và nhóm "chưa phân biệt được" nay gồm cả nhiễu do cách chia. Baseline tham chiếu được lấy trung bình trên cùng các lần chia.
- Leaderboard và `report.md` ghi số lần chạy, số lần chia và ± std của điểm test.
- Hyperparameter đi kèm mỗi baseline: `dlnet/hparams.py` ước lượng lr (LR range test, Smith), batch size (gradient noise scale, McCandlish) và weight decay (normalized, AdamW), kiểm chứng bằng huấn luyện lại và chỉ chấp nhận khi tốt hơn rõ rệt. Khối `hyperparameters` có trong `config.yaml`, `leaderboard.json`, `report.md`; `leaderboard.md` thêm cột lr, wd, batch. 20% cuối `--budget` dành cho bước này.
- `ref/optimazeDL/`: 22 paper về ước lượng chất lượng mạng và hyperparameter (SNIP, GraSP, ZiCo, Zen-NAS, TE-NAS, GradSign, WeightWatcher, Hyperband, BOHB, ASHA, Optuna, PBT, ...) cùng mã chính thức đã ghim commit; quy tắc `agent.md` §16 và skill `implement-standard-algorithm`: phải tham khảo và implement theo thuật toán chuẩn.
- Môi trường Python tái lập: `scripts/setup_env.sh` (Linux/macOS) và `scripts/setup_env.ps1` (Windows) tạo `.venv`, cài torch CPU (tự lùi về PyPI nếu chỉ mục bị chặn) cùng DLNet và công cụ dev, rồi tự kiểm tra; `.python-version` (3.12) và `requirements.txt`/`requirements-dev.txt` ghim phiên bản đã kiểm tra, để pull về chỉ cần `python -m venv .venv`, activate, `pip install -r requirements.txt`. Không commit venv vì vượt giới hạn 100 MB/file của GitHub và không mang đi máy khác được.
- Lệnh `dlnet selfcheck` (chứng minh cài đặt chạy đúng, ~20 giây) và `dlnet --version`.
- CI: job `env-setup` chạy quy trình cài đặt như người dùng (script, kích hoạt `.venv`, `dlnet selfcheck`) trên Ubuntu, macOS và Windows.
- Test chặn commit nhầm venv hoặc file lớn hơn 50 MB.

### Sửa
- Seed nay quyết định cả khởi tạo trọng số (trước đây mô hình được tạo trước `torch.manual_seed` nên cùng seed vẫn cho trọng số khác nhau giữa các lần chạy).

### Hạn chế đã biết
- Chia theo khối vẫn bỏ nhiều pixel ở mép khối và có thể thiếu lớp trong train hoặc test; nhiều lần chia chỉ làm lộ nhiễu này trong ± std, không làm nó mất đi.
- Gói xuất ra huấn luyện trên lần chia đầu tiên (`split_seed`); các lần chia khác chỉ dùng để xếp hạng.
- Ước lượng hyperparameter chưa cho thấy lợi ích trên dữ liệu thật: trong lần chạy thử, mọi đề xuất đều thua giá trị đã tìm và bị loại.

## [0.1.0] - 2026-11-10

Bản đầu tiên: prototype chạy được từ dữ liệu đến Top-K baseline PyTorch cho dữ liệu bảng và ảnh siêu phổ (HSI).

### Thêm
- Lệnh `python -m dlnet design --data <file> --budget 5m --topk 3 --out dlnet_out`: profile dữ liệu, sinh ứng viên, tìm kiếm (successive halving, nhiều seed), xếp hạng đa dạng và xuất Top-K gói baseline (`model.py`, `train.py`, `config.yaml`, `tests/`, `report.md`) cùng `leaderboard.md/json`.
- Kiến trúc plugin theo loại dữ liệu (`DomainPlugin`) với router tự nhận dạng: plugin `tabular` (MLP, ResMLP, Tensor-Train ResMLP, low-rank MLP, FT-Transformer) và plugin `hsi` (CNN 1D/2D/3D, Tucker-2 CNN, HybridSN-style).
- HSI: đọc `.mat/.npz/.npy`, chia `pixel` và `block` (chống rò rỉ patch), PCA stem fit trên train, ước lượng multilinear rank (HOSVD), baseline SVM/RF với đặc trưng phổ và phổ cộng không gian.
- Ước lượng từ dữ liệu: intrinsic dimension (TwoNN), số mũ scaling α≈4/d, năng lượng PCA.
- Quy tắc chấp nhận bảo thủ: top1 chỉ "thắng" khi vượt baseline trên validation (hơn nhiễu) và vượt mọi baseline trên test.
- `agent.md` (kiến trúc, lộ trình, giao thức đánh giá, quy trình Git và CI/CD), `skills/` (9 quy trình đã đúc kết) và quy tắc chọn skill trước khi làm, `ref/` (39 paper).
- CI/CD: `ci.yml` (lint, test py3.10–3.12, regression, e2e), `promote.yml` (CI xanh thì tự đưa `dev` lên `main`), `release.yml` (tag và GitHub Release theo version).
- Bộ test: unit, regression (khóa các lỗi tìm được khi audit) và e2e (CLI thật rồi chạy gói đã xuất).

### Sửa
- Hết ngân sách thời gian trước rung đầu không còn làm sập tìm kiếm; ứng viên bị bỏ lại khi hết giờ không còn bị xếp hạng cùng ứng viên train nhiều epoch hơn.
- `--out` không còn xóa cả thư mục: chỉ thay thế output cũ của DLNet, từ chối thư mục lạ.
- Điền giá trị thiếu dùng median của tập train (trước đây dùng toàn bộ dữ liệu, rò rỉ test); dòng thiếu nhãn bị loại.
- Dữ liệu quá nhỏ, split rỗng hoặc không có ứng viên nào cho thông báo lỗi rõ ràng thay vì lỗi khó hiểu; lớp có từ 3 mẫu luôn có mặt trong mọi split.

### Hạn chế đã biết
- Xếp hạng khi chia theo khối còn nhiễu (validation chỉ vài khối); chưa có cross-validation theo khối.
- Ngân sách thời gian chỉ được kiểm tra giữa các ứng viên nên có thể bị vượt.
- Chưa có zero-cost proxy, cost model FLOPs/VRAM, Tensor-LoRA, deep unfolding; chưa có plugin image và timeseries.
- Kết quả trên Indian Pines và Pavia University là một lần chạy ngắn trên CPU: với chia theo khối, mạng sâu chưa vượt rõ baseline cổ điển.

[Unreleased]: https://github.com/Duy-Huan/DLNet/compare/v2.2.0...HEAD
[2.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.2.0
[2.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.1.0
[2.0.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.0.0
[1.9.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.9.0
[1.8.2]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.2
[1.8.1]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.1
[1.8.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.0
[1.7.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.7.0
[1.6.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.6.0
[1.5.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.5.0
[1.4.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.4.0
[1.3.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.3.0
[1.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.2.0
[1.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.1.0
[1.0.2]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.2
[1.0.1]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.1
[1.0.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.0
[0.24.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.24.0
[0.23.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.23.0
[0.22.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.22.0
[0.21.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.21.0
[0.20.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.20.0
[0.19.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.19.0
[0.18.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.18.0
[0.17.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.17.0
[0.16.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.16.0
[0.15.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.15.0
[0.14.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.14.0
[0.13.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.13.0
[0.12.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.12.0
[0.11.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.11.0
[0.10.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.10.0
[0.9.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.9.0
[0.8.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.8.0
[0.7.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.7.0
[0.6.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.6.0
[0.5.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.5.0
[0.4.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.4.0
[0.3.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.3.0
[0.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.2.0
[0.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.1.0
