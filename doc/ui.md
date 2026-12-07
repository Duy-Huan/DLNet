# Dashboard (`dlnet ui`)

Dashboard là cách dùng DLNet **chỉ bằng giao diện**: chọn thư mục, nhập dữ liệu, chạy mọi lệnh của CLI bằng form, theo dõi log trực tiếp, xem mọi mạng đã thiết kế, quản lý MCP server và các client AI (Claude Code, Codex, Antigravity). Nó đọc và ghi cùng thư mục làm việc với CLI, nên việc chạy trong terminal hay do AI khởi động đều hiện ở đây. Mọi thao tác đều hiện lệnh CLI tương ứng.

```bash
dlnet ui                                    # mở http://127.0.0.1:8766 trong trình duyệt
dlnet ui --workspace ~/research/hsi-paper   # mở một workspace cụ thể
dlnet ui --port 9000 --no-browser
```

Lần đầu không có `--workspace` thì DLNet tạo `./dlnet-workspace`. Từ lần sau nó mở workspace dùng gần nhất (danh sách lưu ở `~/.dlnet/ui.json`, chỉ bạn đọc được vì có token của MCP server). Trong container: xem [install.md](install.md#chạy-bằng-container-podman--docker); dashboard và MCP server cùng chạy trong container.

## Workspace

Một thư mục gồm:

| Thư mục | Chứa |
|---|---|
| `data/` | dữ liệu: `.csv`, `.npz`, `.npy`, `.mat` |
| `papers/` | thẻ paper `.yaml` để so sánh |
| `runs/` | mỗi lần chạy `design` một thư mục (`runs/_trash/` giữ các lần chạy đã bỏ) |
| `jobs/` | trạng thái và log của mọi job (do dashboard, MCP server và AI ghi) |

Một lần chạy khởi động trong terminal (`dlnet design ... --out runs/ten`) ngay trong workspace cũng hiện trên dashboard.

## Các màn hình

Thanh bên trái: **Tổng quan, Lần chạy, Mô hình, Phòng huấn luyện, Job, Tệp, Lệnh, AI, Hệ thống**, nút **Chạy mới** và thư mục workspace (bấm để đổi). Chấm xanh cạnh AI nghĩa là MCP server đang chạy; số trên Job là số job đang chạy.

1. **Tổng quan**: số lần chạy, mạng đã thiết kế, job đang chạy / lỗi, trạng thái MCP server và client AI đang hoạt động; job gần nhất, kết quả mới nhất, ba client AI và các lời gọi tool gần nhất của chúng. Tự cập nhật mỗi vài giây.
2. **Lần chạy**: mọi thư mục trong `runs/` với top-1, val (± độ lệch), test, thời điểm và trạng thái; có ô tìm. Bấm vào để xem chi tiết:
   - bảng Top-K, baseline cổ điển tốt nhất và mỗi paper (cột cuối: Δ test so với top-1 cùng p-value đã hiệu chỉnh Holm);
   - sơ đồ khối của top-1, các tệp chính, tải cả lần chạy dạng `.zip`;
   - lệnh đã chạy, bảng LaTeX, log;
   - **Mở thư mục** (trong trình quản lý tệp của máy), **Dừng** khi còn chạy, **Chuyển vào thùng rác** (chuyển sang `runs/_trash/`, không xóa gì).
3. **Mô hình**: mọi mạng do các lần chạy đề xuất (một dòng cho mỗi gói Top-K) với sơ đồ thu nhỏ, họ mạng, số tham số, FLOPs, val, test; tìm kiếm, lọc theo lần chạy, sắp xếp. Bấm vào một mạng:
   - sơ đồ khối, kiến trúc dạng zoo spec, các tệp của gói, và `report.md`, `model.py` (PyTorch thuần), `config.yaml`, `train.py`, `predict.py` xem ngay trên trang;
   - **Huấn luyện đầy đủ…** và **Dự đoán…**: chọn dữ liệu trong workspace (hoặc nhập từ máy) rồi chạy `dlnet_train` / `dlnet_predict` như một job;
   - **PyTorch thuần** (`dlnet standalone`), tải `.zip`, mở thư mục.
3b. **Phòng huấn luyện** (`#/lab`): mọi lần huấn luyện thật của các mạng đã thiết kế (mỗi lần là một thư mục `trials/<id>/`, đọc được cả bằng `dlnet trials` và tool MCP `dlnet_trials`...). Danh sách lọc theo trạng thái và cập nhật trực tiếp; chi tiết một lần có đường cong loss / validation theo epoch, bảng hyperparameter đã dùng so với bản thiết kế đã tìm, báo cáo phân tích, và các nút **Dừng, Tiếp tục** (từ checkpoint), **Nhân bản, Dùng trọng số** (chép vào gói để dự đoán), **Xóa**. **Huấn luyện mới…** chọn mạng, dữ liệu, cột target và epoch / seed / lr / wd / batch / thiết bị / độ chính xác số; tích hai lần chạy trở lên rồi **So sánh** để chồng đường cong và đặt hyperparameter cạnh nhau.
4. **Job và log**: mọi job của workspace, kể cả job do AI qua MCP server khởi động hoặc do tiến trình DLNet khác, có nhãn nguồn (dashboard, client AI, tiến trình khác). Lọc theo đang chạy / lỗi / nguồn. Log của job đang chạy cuộn theo trực tiếp (cuộn lên để dừng theo), tải log, xem lệnh, **Dừng** job. Job của AI được dừng qua chính MCP server đã chạy nó; job của tiến trình khác phải dừng ở tiến trình đó.
5. **Tệp**: cây tệp của workspace, kéo thả để tải lên (dữ liệu vào `data/`, `.yaml` vào `papers/`), hoặc **Nhập từ máy…**: duyệt bất kỳ thư mục nào của máy và chép tệp vào workspace (dữ liệu lớn không cần tải qua trình duyệt). Bấm một tệp để xem DLNet nhận ra loại gì (ảnh, ảnh siêu phổ, bảng…), kích thước, số lớp; tệp văn bản hiện nội dung.
6. **Chạy mới**: chọn đầu vào (hoặc nhập từ máy) và ground truth (ảnh siêu phổ cần tệp `.mat` nhãn; DLNet tự đoán tệp có `gt` trong tên), tên đầu ra (tự đặt nếu để trống), ngân sách, số baseline, các paper cần so sánh. Mục **Tùy chọn nâng cao** có đủ mọi tùy chọn còn lại của `dlnet design`, đọc từ CLI; đặt tùy chọn nào thì dashboard chạy thẳng lệnh CLI với đúng tùy chọn đó. **Ước lượng trước** chạy `dlnet plan` (bên dưới).
7. **Lệnh**: mọi lệnh của CLI (`design`, `plan`, `paper`, `notebook`, `standalone`, `latex`, `unfold`, `gan`, `selfcheck`, `zoo`) dưới dạng form với từng tùy chọn, **lấy trực tiếp từ bộ phân tích tham số của CLI** (`dlnet/cli_schema.py`): thêm một tùy chọn vào CLI thì form có ngay, không sửa giao diện (`tests/test_dashboard.py` kiểm cho mọi lệnh). Lệnh hợp lệ theo chính parser của CLI mới được chạy, chạy thành một job trong workspace và mở trang log. Ba lệnh không có form: `ui` (chính dashboard), `serve` (trang AI quản lý), `run-script` (chạy tệp Python bất kỳ; huấn luyện và dự đoán có ở trang Mô hình).
8. **AI** (bên dưới).
9. **Hệ thống**: phiên bản DLNet và PyTorch, thiết bị (CPU / CUDA / MPS), số luồng, danh mục 221 module của zoo có tìm kiếm và lọc theo loại đầu vào, nút chạy **Tự kiểm tra** (`dlnet selfcheck`).

## Trang AI: quản lý MCP server và client

**MCP server** (`dlnet serve`) chạy như một tiến trình con của dashboard:
- Bật, tắt, khởi động lại, **Thử kết nối** (dashboard tự đóng vai một client MCP: `initialize`, `tools/list`); hiện địa chỉ, tiến trình, thời gian chạy.
- Cài đặt: cổng, số job cùng lúc, ngân sách tối đa, cho cả mạng LAN, cho tải dataset công khai, **tự bật khi mở dashboard**. Lệnh `dlnet serve` tương đương hiện bên cạnh.
- **Token được giữ giữa các lần bật** (trong `~/.dlnet/ui.json`, quyền `0600`) nên client đã đăng ký vẫn dùng được sau khi khởi động lại. **Token mới** tạo token khác (cần cập nhật lại các client).
- **Lời gọi tool gần đây** (tool, client, thời gian, thành công hay lỗi), **phiên đang mở** và nhật ký của server. Server báo qua `GET /status` (cần token); chỉ giữ trong bộ nhớ, không lưu tham số của lời gọi.

**Client AI trên máy này** (Claude Code, Codex CLI, Google Antigravity): mỗi client một thẻ cho biết đã cài chương trình chưa, DLNet đã nằm trong cấu hình của nó chưa, **trạng thái** và lần cuối nó dùng DLNet:

| Trạng thái | Nghĩa |
|---|---|
| chưa kết nối | cấu hình của client chưa có mục `dlnet` |
| cần cập nhật | mục `dlnet` trỏ tới địa chỉ hoặc token khác (cổng hay token đã đổi) |
| server đang tắt | đã đăng ký, MCP server chưa chạy |
| sẵn sàng | đã đăng ký với đúng server và token |
| đang kết nối | server nhận lời gọi từ client đó trong 15 phút qua |

Nút **Kết nối** ghi mục `dlnet` vào cấu hình riêng của client (lần đầu giữ bản sao `<tệp>.dlnet-backup`, phần còn lại của tệp giữ nguyên), **Ngắt** xóa mục đó; xong thì khởi động lại client. Tệp cấu hình:

| Client | Tệp | Mục |
|---|---|---|
| Claude Code | `~/.claude.json` (phạm vi user) | `mcpServers.dlnet = {type: "http", url, headers}` |
| Codex CLI | `$CODEX_HOME/config.toml` (mặc định `~/.codex`) | `[mcp_servers.dlnet]` với `url` và `http_headers` |
| Antigravity | `~/.gemini/config/mcp_config.json` (bản cũ: `~/.gemini/antigravity/mcp_config.json`) | `mcpServers.dlnet = {serverUrl, headers}` |

Client nhận ra qua `clientInfo` mà nó gửi lúc kết nối, hoặc User-Agent. **Trung thực về kiểm chứng**: khóa của Codex lấy từ mã nguồn Codex (`codex-rs/config/src/mcp_types.rs`), đường dẫn Antigravity từ tài liệu Antigravity; việc ghi và gỡ cấu hình được test bằng tệp giả, nhưng chưa chạy với chính ba chương trình này.

Trong container, cấu hình của client nằm trên máy host nên dashboard không ghi được: thẻ hiện lệnh để chép và chạy trên máy host, trạng thái lấy từ hoạt động của server.

## Ngôn ngữ và giao diện sáng/tối

- Nút `EN` / `VI` ở góc trên đổi ngôn ngữ. Mặc định theo ngôn ngữ của trình duyệt, lựa chọn được nhớ.
- Hai tệp `dlnet/ui/i18n/en.json` và `vi.json` phải **đồng bộ 100%**. `tests/test_ui.py` kiểm, CI chặn nếu lệch:
  - cùng một bộ khóa;
  - không chuỗi rỗng;
  - cùng các chỗ thay thế `{n}`;
  - mọi khóa mã dùng đều có, mọi khóa có đều được dùng;
  - không có tiếng Việt viết cứng trong `app.js`.
- Thêm chữ mới vào giao diện thì thêm khóa vào cả hai tệp.
- Nút thứ hai đổi giữa *Tự động* (theo hệ điều hành), *Sáng* và *Tối*. Màu chỉ khai báo bằng biến CSS, và test kiểm cả hai chế độ có đủ mọi biến.

## Ước lượng trước khi chạy: `dlnet plan`

Giao diện dùng lệnh này, nhưng nó chạy độc lập được:

```bash
dlnet plan --data data/cifar10.npz --budget 10m --papers papers/
dlnet plan ... --json          # JSON (giao diện và tool MCP dlnet_plan đọc dạng này)
```

**Cách làm** (mất 1–3 phút, không huấn luyện mạng nào tới hội tụ):
- Nạp dữ liệu như `design` và chạy baseline cổ điển (điểm cần vượt).
- Sinh ứng viên với cùng tùy chọn và giới hạn kích thước.
- Đo **một bước huấn luyện** của 8 ứng viên trải từ nhỏ tới lớn và của từng mạng paper. `design` cũng dùng chính phép đo này để giữ ngân sách thời gian.

**Kết quả báo ra:**
- Số ứng viên tới mỗi vòng successive halving.
- Thời gian tìm kiếm. Với ngân sách theo epoch, thời gian = số epoch × giây mỗi epoch đo được.
- Thời gian so sánh paper, tính thêm ngoài `--budget`.
- Thẻ paper nào sẽ bị bỏ, và lý do (khác kích thước đầu vào, lỗi).
- Điểm cổ điển cần vượt.

**Không dự đoán điểm của mạng.** Con số duy nhất về điểm là baseline cổ điển, đo thật, và con số paper tự báo trên cách chia dữ liệu của họ.

## Bảo mật

- Giao diện chỉ nghe trên `127.0.0.1`.
- Mỗi lần khởi động tạo một token ngẫu nhiên nhúng trong trang. Mọi lời gọi API phải gửi token, nên trang của site khác không gọi được.
- Header `Host` phải là máy này (chống DNS rebinding). Gọi từ origin khác bị từ chối.
- Tệp tải về hiện dạng văn bản, không bao giờ được chạy.
- Đường dẫn luôn bị giữ trong workspace. Riêng màn hình Workspace được duyệt thư mục trên máy để chọn workspace.

- Nhập tệp từ máy chỉ chép **vào** workspace (dữ liệu hoặc thẻ paper); trang Lệnh chạy bằng đúng parser của CLI, không chạy chuỗi lệnh tự do.
- File cấu hình client chỉ bị sửa khi bạn bấm Kết nối / Ngắt, và luôn có bản sao lưu lần đầu.

Vì vậy dashboard là công cụ một người dùng trên máy của mình. Đừng mở nó ra mạng; cho AI ở máy khác dùng DLNet thì dùng `dlnet serve` có token ([mcp-server.md](mcp-server.md)).
