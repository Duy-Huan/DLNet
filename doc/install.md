# Cài DLNet như một phần mềm (Windows, macOS, Linux)

Từ v1.5, mỗi bản phát hành trên GitHub (trang **Releases**, tag `vX.Y.Z`) có sẵn gói cài cho ba hệ điều hành. Gói cài chứa sẵn Python, PyTorch (CPU) và mọi thư viện DLNet cần: **không cần cài Python**. Sau khi cài, lệnh `dlnet` dùng được trong terminal, giống `python -m dlnet`.

| Hệ điều hành | Gói cài | Bản chạy ngay (không cài) |
|---|---|---|
| Windows 10/11 x64 | `DLNet-<ver>-windows-x64-setup.exe` | `DLNet-<ver>-windows-x64.zip` |
| macOS 14+ Apple silicon (M1–M4) | `DLNet-<ver>-macos-arm64.pkg` | `DLNet-<ver>-macos-arm64.tar.gz` |
| Linux x64 (glibc ≥ 2.35: Ubuntu 22.04+, Debian 12+, ...) | `DLNet-<ver>-linux-x64.deb` | `DLNet-<ver>-linux-x64.tar.gz` |
| Linux ARM64 (từ v1.6; Raspberry Pi 4/5 với hệ điều hành 64-bit, AWS Graviton, CPU của Jetson; glibc ≥ 2.35) | `DLNet-<ver>-linux-arm64.deb` | `DLNet-<ver>-linux-arm64.tar.gz` |

Mỗi hệ điều hành có `SHA256SUMS-<os>-<arch>.txt` để kiểm tra tệp tải về.

## Cài đặt

**Windows**: chạy `DLNet-<ver>-windows-x64-setup.exe`. Không có quyền quản trị thì chọn "Install for me only". Bộ cài thêm `dlnet` vào PATH (mở terminal mới sau khi cài) và tạo hai mục trong Start menu: *DLNet MCP server* (chạy `dlnet serve`, workspace ở `Documents\dlnet-workspace`) và *DLNet command prompt*. Gỡ trong *Settings → Apps*. Windows SmartScreen có thể cảnh báo vì bộ cài chưa được ký số: chọn *More info → Run anyway*.

**macOS**: mở `DLNet-<ver>-macos-arm64.pkg`. Gói chưa được Apple công chứng (notarize), nên lần đầu macOS chặn: chuột phải vào tệp → *Open*, hoặc *System Settings → Privacy & Security → Open Anyway*. DLNet được cài vào `/Library/DLNet`, lệnh `dlnet` ở `/usr/local/bin`. Gỡ: `sudo rm -rf /Library/DLNet /usr/local/bin/dlnet && sudo pkgutil --forget io.github.dlnet`. Trên Apple silicon, PyTorch dùng được GPU qua MPS (`--device mps`).

**Linux**:

```bash
sudo apt install ./DLNet-<ver>-linux-x64.deb      # cài vào /opt/dlnet, lệnh /usr/bin/dlnet (ARM64: ...-linux-arm64.deb)
sudo apt remove dlnet                              # gỡ
```

Bản `.tar.gz` (mọi hệ điều hành): giải nén ở đâu cũng được rồi chạy `dlnet` (Windows: `dlnet.exe`) trong thư mục đó.

## Kiểm tra sau khi cài

```bash
dlnet --version
dlnet selfcheck            # chạy thử một lần design đầy đủ (khoảng 20-60 giây)
```

## Dùng

Mọi lệnh như trong [user-guide.md](user-guide.md), thay `python -m dlnet` bằng `dlnet`:

```bash
dlnet design --data data.csv --target y --budget 10m --out results
dlnet serve --workspace ~/dlnet-workspace          # MCP server cho Claude / Codex / Antigravity (mcp-server.md)
```

Script trong gói đầu ra (`train.py`, `predict.py`) cần Python và PyTorch. Máy chỉ có DLNet đã cài (không có Python) thì chạy chúng bằng chính chương trình DLNet:

```bash
dlnet run-script results/top1_cnn/train.py --data data.csv --target y
dlnet run-script results/top1_cnn/predict.py --data new.csv --out pred.csv
```

`model.py` của gói là PyTorch thuần, dùng được ở bất kỳ môi trường nào có `torch`.

## Chạy bằng container (Podman / Docker)

Từ v1.8.2, repo có `Containerfile`: một image Linux gồm Python 3.12, PyTorch 2.15 (CPU) và DLNet, khoảng 1,4 GB. Image chạy trên mọi máy có **Podman**: Linux chạy trực tiếp, Windows và macOS qua máy ảo `podman machine`. Docker cũng dùng được. Dữ liệu và kết quả nằm trong một thư mục trên máy bạn, gắn vào container ở `/workspace`; container chạy xong là xoá (`--rm`), không mất gì.

### 1. Cài Podman

| Hệ điều hành | Cài | Chuẩn bị (một lần) |
|---|---|---|
| Windows 10/11 | Podman Desktop hoặc gói `podman` từ podman.io; cần WSL2 (`wsl --install`) | `podman machine init --cpus 4 --memory 8192` rồi `podman machine start` |
| macOS | Podman Desktop, hoặc `brew install podman` | `podman machine init --cpus 4 --memory 8192` rồi `podman machine start` |
| Linux | `sudo apt install podman` / `sudo dnf install podman` | không cần |

Trên Windows và macOS, container chạy trong máy ảo của Podman. Máy ảo mặc định chỉ có 2 GB RAM, không đủ để huấn luyện, nên hãy cho nó **ít nhất 8 GB**. Máy ảo đã có sẵn thì chỉnh lại:

```bash
podman machine stop
```

```bash
podman machine set --cpus 4 --memory 8192
```

```bash
podman machine start
```

Kiểm tra: `podman info` chạy không lỗi là xong.

### 2. Lấy mã và build image

```bash
git clone -b dev https://github.com/Duy-Huan/DLNet.git
```

```bash
cd DLNet
```

```bash
podman build -t dlnet -f Containerfile .
```

Lần đầu mất vài phút (tải PyTorch CPU). Thử ngay:

```bash
podman run --rm dlnet selfcheck
```

In ra `selfcheck OK` là image dùng được.

### 3. Chạy lệnh trên dữ liệu của bạn

Tạo một thư mục làm việc, ví dụ `work`, chép dữ liệu vào đó (`work/data.csv`), rồi gắn nó vào `/workspace`. **Mọi đường dẫn trong lệnh `dlnet` tính từ thư mục này**: `--data data.csv`, `--out runs/a` sẽ ghi ra `work/runs/a` trên máy bạn.

Linux (thêm `:Z` khi máy có SELinux: Fedora, RHEL):

```bash
podman run --rm -v ./work:/workspace:Z dlnet design --data data.csv --target y --budget 10m --out runs/a
```

macOS:

```bash
podman run --rm -v "$PWD/work":/workspace dlnet design --data data.csv --target y --budget 10m --out runs/a
```

Windows PowerShell:

```powershell
podman run --rm -v "${PWD}\work:/workspace" dlnet design --data data.csv --target y --budget 10m --out runs/a
```

Windows cmd: thay `${PWD}\work` bằng `%cd%\work`.

Mọi lệnh khác viết giống hệt, chỉ đổi phần sau `dlnet`, ví dụ `selfcheck`, `paper import`, `run-script runs/a/top1_.../train.py --data data.csv --target y`, `predict`.

Cho gọn, có thể đặt một lệnh tắt. Trên Linux / macOS, thêm dòng sau vào `~/.bashrc` hoặc `~/.zshrc`:

```bash
alias dlnet-c='podman run --rm -v "$PWD":/workspace:Z dlnet'
```

Sau đó, đứng trong thư mục dữ liệu, gõ `dlnet-c design --data data.csv --target y --out runs/a`. Trên PowerShell, thêm vào `$PROFILE`:

```powershell
function dlnet-c { podman run --rm -v "${PWD}:/workspace" dlnet @args }
```

### 4. Dashboard và MCP server trong container

Lệnh mặc định của image là `dlnet ui --workspace /workspace --no-browser`: **dashboard và MCP server cùng chạy trong container**, MCP server tự bật khi dashboard mở (tắt được ở trang AI). Chỉ cần publish hai cổng:

```bash
podman run -d --name dlnet -p 127.0.0.1:8766:8766 -p 127.0.0.1:8765:8765 -v ./work:/workspace:Z dlnet
```

Mở `http://127.0.0.1:8766/`; trang **AI** hiện địa chỉ MCP server (`http://127.0.0.1:8765/mcp`), token, nhật ký, và lệnh để đăng ký với Claude Code / Codex / Antigravity chạy trên máy bạn. Xem log bằng `podman logs dlnet`, dừng bằng `podman stop dlnet`.

Bằng compose (`compose.yaml` ở gốc mã, dùng được với `podman compose` và `docker compose`):

```bash
podman compose up -d
```

Bằng systemd (Quadlet, chạy lại sau khi khởi động máy):

```bash
mkdir -p ~/.config/containers/systemd
cp packaging/container/dlnet.container packaging/container/dlnet-work.volume ~/.config/containers/systemd/
systemctl --user daemon-reload && systemctl --user start dlnet
```

Image chính thức được push cho mỗi bản phát hành lên `ghcr.io/duy-huan/dlnet:<phiên bản>` và `:latest` (linux/amd64 và linux/arm64), nên không cần build: `podman pull ghcr.io/duy-huan/dlnet:latest` rồi chạy như trên với tên image đó. Lần đầu GitHub tạo package ở chế độ riêng tư, chủ repo phải đặt **Public** một lần.

Dữ liệu và trạng thái nằm trong thư mục gắn vào `/workspace` (dữ liệu, các lần chạy, job, và `jobs/dashboard.json` giữ token của MCP server, quyền 0600), nên **token giữ nguyên khi container khởi động lại**. Muốn tự đặt token: `-e DLNET_TOKEN=<token>`.

Đặc điểm trong container:
- cổng bên ngoài mặc định giống bên trong. Đổi cổng ngoài thì báo cho container: `-p 127.0.0.1:9000:8766 -e DLNET_UI_PUBLIC_PORT=9000` và `-p 127.0.0.1:9001:8765 -e DLNET_MCP_PUBLIC_PORT=9001`; dashboard dùng chúng để hiển thị địa chỉ đúng và nhận Host đúng. Dashboard chỉ trả lời Host `127.0.0.1` / `localhost`; muốn dùng từ máy khác thì mở SSH tunnel tới cổng đó, đừng publish ra mạng;
- trong image, dashboard và MCP server nghe trên 0.0.0.0 để cổng chuyển tiếp tới được; luôn viết `127.0.0.1:` trước cổng publish. MCP server luôn có token;
- dashboard không sửa được tệp cấu hình của Claude / Codex / Antigravity vì chúng nằm trên máy host. Thẻ client hiện lệnh để chép và chạy trên máy host (ví dụ `claude mcp add --transport http dlnet http://127.0.0.1:8765/mcp --header "Authorization: Bearer <token>"`); trạng thái (đang kết nối / sẵn sàng) vẫn lấy từ hoạt động thật của server;
- chỉ chạy MCP server riêng, không dashboard: `podman run --rm -p 127.0.0.1:8765:8765 -v ./work:/workspace:Z -e DLNET_TOKEN=<token> dlnet serve --host 0.0.0.0 --workspace /workspace`.

### 5. Cập nhật lên bản mới

```bash
git pull
```

```bash
podman build -t dlnet -f Containerfile .
```

```bash
podman image prune -f
```

Lệnh cuối xoá các image cũ không còn tên. Dữ liệu trong `work/` không bị ảnh hưởng.

### 6. Lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách sửa |
|---|---|
| Lệnh dừng giữa chừng, báo `Killed` hoặc mã thoát 137 | Hết RAM. Trên Windows / macOS, tăng RAM của `podman machine` (mục 1); hoặc giảm `--budget`. |
| `Permission denied` khi ghi `/workspace` trên Linux | SELinux: thêm `:Z` sau đường dẫn gắn (`-v ./work:/workspace:Z`). |
| File trong `work/` thuộc về root (khi dùng Docker) | Thêm `--user "$(id -u):$(id -g)"` vào `docker run`. Podman rootless không bị việc này. |
| Trang UI báo `this interface only answers on 127.0.0.1 / localhost` | Mở bằng `127.0.0.1` / `localhost`, không dùng IP máy; cổng ngoài và trong phải giống nhau. |
| `address already in use` | Cổng đang bận: chọn cổng khác, cùng một số cho cả `-p` và `--port`. |
| `data.csv` không tìm thấy | Đường dẫn tính từ `/workspace`: file phải nằm trong thư mục đã gắn, ghi `--data data.csv` chứ không ghi đường dẫn của máy bạn. |
| Build lỗi khi tải gói (mạng công ty) | Podman tự chuyển biến `HTTP_PROXY` / `HTTPS_PROXY` của máy vào lúc build; kiểm tra các biến này đã đặt. |
| Muốn dùng GPU | Chạy container kèm GPU (`podman run --device nvidia.com/gpu=all ...` hoặc `docker run --gpus all ...`): lần khởi động đầu, dashboard quét GPU và cài đúng bản PyTorch vào `/workspace/.env` (xem mục **GPU trong container** dưới đây). Hoặc dùng gói cài / `pip install` như mục **GPU NVIDIA**. |

### 7. Kiểm thử image (cho người phát triển)

`python scripts/test_container.py` (cần Python 3 trên máy) build image rồi chạy thử như người dùng:
- `--version` và `selfcheck`;
- `design` → `train.py` → `predict.py` trên một thư mục gắn vào, kiểm tra file ghi ra thuộc về user;
- lệnh mặc định: dashboard mở được, MCP server tự chạy trong container, token từ máy host gọi được `initialize` và `tools/call`, hoạt động hiện trên dashboard, token giữ nguyên sau khi container khởi động lại cùng volume;
- `serve` và `ui` riêng qua cổng publish.

Thêm `--engine docker` để dùng Docker. Job CI `container` chạy script này bằng Podman trên mỗi commit.

## GPU trong container (v2.3)

Image vẫn nhỏ (PyTorch CPU). Khi chạy kèm GPU, DLNet tự lo phần còn lại:

1. Quét máy chủ: `nvidia-smi` (tên GPU, bộ nhớ, driver, bản CUDA cao nhất driver chạy được), ROCm, Apple MPS: `dlnet env scan`.
2. Chọn bản torch: CUDA ≥ 12.8 → `cu128`, ≥ 12.6 → `cu126`, ROCm → `rocm6.4`, còn lại CPU (driver quá cũ thì nói rõ cần cập nhật driver): `dlnet env plan`.
3. Kiểm tra index có đúng phiên bản torch của DLNet, cài vào thư mục riêng `DLNET_ENV_DIR` (trong container: `/workspace/.env`, nằm trong volume nên chỉ cài một lần), rồi chạy thử một phép nhân ma trận trên GPU: `dlnet env setup`. `--dry-run` chỉ in kế hoạch.

Lần khởi động đầu có GPU, dashboard tự chạy `dlnet env setup --auto` như một job (xem ở trang Job; đặt `DLNET_AUTO_ENV=0` để tắt, rồi bấm nút ở trang Hệ thống khi muốn). Mọi tiến trình DLNet và mọi lần huấn luyện đặt thư mục đó lên đầu `sys.path` / `PYTHONPATH`, nên image không bị sửa; xóa `/workspace/.env` là về CPU. Có nhiều GPU thì mỗi trial mới lấy GPU đang có ít lần huấn luyện nhất (`cuda:N`).

Chạy kèm GPU: Podman (cần `nvidia-ctk cdi generate` một lần) `podman run --device nvidia.com/gpu=all ...`; Docker `docker run --gpus all ...`; `compose.yaml` và Quadlet có sẵn dòng để bỏ chú thích. **Chưa kiểm chứng trên GPU thật** trong CI của dự án (CI không có GPU): phần quét và chọn bản được kiểm bằng `nvidia-smi` giả, phần cài CUDA thật cần bạn thử trên máy có GPU.

## GPU NVIDIA

Gói cài dùng PyTorch **CPU** (bản CUDA nặng vài GB, vượt giới hạn tệp của GitHub Releases). Máy có GPU NVIDIA nên cài DLNet bằng pip trong một môi trường Python, với PyTorch CUDA:

```bash
./scripts/setup_env.sh --gpu                          # Linux / macOS (từ mã nguồn)
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Gpu   # Windows
# hoặc: pip install torch (bản CUDA theo pytorch.org) rồi pip install "dlnet[design] @ <wheel trong Release>"
```

## Quy trình phát hành (cho người phát triển)

Mỗi tag phát hành **bắt buộc** có đủ gói cài cho mọi nền tảng trong `scripts/release.py` (`PLATFORMS`: Windows x64, macOS arm64, Linux x64, Linux arm64) (agent.md §11). `release.yml` gọi `installers.yml`: trên runner Windows, macOS (arm64) và Linux, `scripts/build_installer.py` build chương trình bằng PyInstaller (`packaging/dlnet.spec`), **chạy thử chính chương trình đã đóng gói** (`--version`, `selfcheck`, một lần `design` rồi `run-script train.py` và `predict.py` của gói đầu ra, `serve` trả lời `/healthz` và MCP `initialize`), rồi mới tạo gói cài (Inno Setup trên Windows, `pkgbuild` trên macOS, `dpkg-deb` trên Linux). Sau đó `scripts/test_install.py` **cài thật gói vừa tạo** như người dùng (Windows `setup.exe /VERYSILENT /CURRENTUSER`, macOS `sudo installer -pkg`, Linux `sudo apt-get install ./*.deb`), kiểm `SHA256SUMS`, gọi `dlnet` từ PATH mới (`--version` khớp tên tệp, `selfcheck`, `serve` trả lời `/healthz`), rồi gỡ và kiểm chương trình cùng mục PATH đã bị xóa. Chỉ khi `python scripts/release.py assets` thấy đủ mọi tệp, tag và GitHub Release mới được tạo (kèm wheel và sdist). Một hệ điều hành build hoặc chạy thử thất bại thì phiên bản đó chưa được phát hành; sửa rồi đẩy lại, `release.yml` tự chạy lại.

Build thử trên máy của bạn (tạo gói của hệ điều hành đang dùng vào `dist/installers/`):

```bash
pip install ".[design]" "pyinstaller==6.22.0"     # torch CPU trước, nếu không muốn gói vài GB
python scripts/build_installer.py
```

Chưa có: chữ ký số (Windows Authenticode, Apple notarization), gói Homebrew / winget, Windows ARM. **macOS Intel không được hỗ trợ**: PyTorch ngừng phát hành bản cho macOS x86_64 từ 2.3, còn DLNet dùng PyTorch 2.15 và chưa được kiểm với PyTorch 2.2.
