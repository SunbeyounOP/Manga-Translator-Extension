# Chạy backend trên Mac và dịch offline (chế độ Local)

Hướng dẫn này dành cho bản backend chạy trên Mac Apple Silicon. Bản này có ba chế độ dịch:

| Chế độ | Dịch bằng | Cần API key | RAM (đo trên M4) |
|---|---|---|---|
| **API** | LLM trên cloud (Google, OpenAI, …) | Có | ~2,2 GB |
| **Local** | Ngay trên máy: OCR + Hy-MT3 1.8B (Tencent) qua Ollama | Không, chạy offline | ~7,5 GB (~10,5 GB với bản 7B) |
| **Both** | Cả hai, chọn trong extension | Chỉ khi dùng provider API | như Local |

## 1. Cài đặt một lần

Bạn cần Mac Apple Silicon. Máy 16 GB RAM chạy được chế độ Local, máy 24 GB trở lên thì thoải mái hơn.

```bash
brew install ollama
ollama serve &      # chỉ để tải model; tải xong có thể tắt
ollama pull hf.co/tencent/Hy-MT3-1.8B-GGUF:Q8_0   # khoảng 1,9 GB
```

Nếu chưa có model, script khởi động cũng sẽ hỏi bạn có muốn tải không.

> Lệnh `ollama run` với model này cho ra chữ rác, vì mẫu chat Ollama tự chuyển đổi bị hỏng. Backend không bị ảnh hưởng, vì nó tự dựng prompt theo đúng mẫu của Tencent.

## 2. Bật và tắt backend

Chạy các lệnh sau từ thư mục gốc của repo:

```bash
./start-backend.sh                 # hiện menu chọn 1) API  2) Local  3) Both (Enter = lần trước)
./start-backend.sh --mode local    # chọn luôn chế độ, không hỏi
./start-backend.sh -d --mode both  # chạy nền, có thể đóng terminal
./start-backend.sh status          # xem backend, chế độ, Ollama, model đang chạy
./start-backend.sh stop            # tắt backend, và tắt Ollama nếu script đã bật nó
```

Khi chọn Local hoặc Both:

- Script tự bật Ollama nếu Ollama chưa chạy, và nạp sẵn model dịch vào RAM để trang đầu tiên không phải chờ.
- Nếu Ollama đã chạy sẵn (do bạn tự bật), script dùng lại Ollama đó và **không** tắt nó khi `stop`.
- Khi chạy ở cửa sổ terminal, bấm Ctrl+C hoặc đóng cửa sổ sẽ tắt cả backend lẫn Ollama do script bật.
- Log nằm ở `backend.log` và `ollama.log` trong thư mục gốc.

## 3. Dùng trong extension

1. Mở tab **Cấu hình LLM** và chọn provider **Local (Ollama)**. Các ô không cần cho Local sẽ ẩn đi, gồm API key, model, reasoning, v.v.
2. Chọn **Nguồn**: Nhật, Trung, Hàn, Anh hoặc Tự động. Chọn **Đích**, ví dụ Tiếng Việt.
3. Dịch như bình thường bằng **Quét & dịch trang** hoặc **Tự động dịch**.

Một số chỗ trên popup giúp bạn theo dõi:

- **Nhãn góc trên** cho biết backend có đang chạy không và đang ở chế độ nào, ví dụ `Backend OK · API + Local`.
- **Cảnh báo vàng** hiện khi provider bạn chọn không khớp chế độ backend, ví dụ chọn Local trong khi backend chạy chế độ API.
- **Tab Cấu hình → Trạng thái dịch vụ** cho biết:
  - chế độ, thiết bị, thời gian đã chạy;
  - Ollama có đang chạy không, model dịch đã nạp hay chưa cài;
  - các model đã nạp, số yêu cầu đang xử lý, đã xong và bị lỗi;
  - thời gian dịch trang gần nhất và lỗi gần nhất.

> Bản dịch được lưu trong cache theo URL ảnh. Nếu đã dịch một trang bằng API rồi muốn dịch lại bằng Local, hãy bấm **Xóa cache bản dịch** trước.

## 4. Cách chế độ Local hoạt động

Các bước phát hiện bong bóng, xoá chữ và vẽ chữ giống hệt chế độ API. Chỉ phần đọc chữ và dịch là khác:

| Nguồn | Đọc chữ (OCR) | Dịch |
|---|---|---|
| Tiếng Nhật | manga-ocr (~0,1 s/bong bóng) | Hy-MT3 1.8B, mỗi bong bóng một lượt, chạy 4 bong bóng song song |
| Trung, Hàn, Anh | PaddleOCR-VL (~0,7 s/bong bóng) | như trên |
| Tự động | PaddleOCR-VL, nhận ngôn ngữ theo loại chữ; bong bóng tiếng Nhật được đọc lại bằng manga-ocr | như trên |

Ngoài ra:

- Chữ ngoài bong bóng (bật **Chữ ngoài bubble**) được xử lý như một bong bóng thường.
- Bong bóng chỉ có dấu câu (`．．．`, `！？`) được giữ nguyên, chỉ đổi sang dấu thường (`...`, `!?`).

**Tốc độ đo được** trên M4 24 GB:
- Một trang khoảng 10 bong bóng mất khoảng 4,5 giây.
- Ba trang gửi cùng lúc xong trong khoảng 10 giây.

### Chọn model dịch

Mặc định là **Hy-MT3 1.8B** (Tencent, 11/2026). Nếu cần dịch hay hơn và chấp nhận chờ lâu hơn, có thể dùng **Hy-MT3 7B**. Đo trên cùng 28 câu thoại (10 Nhật, 15 Trung, 3 Hàn):

| | **Hy-MT3 1.8B** (mặc định) | Hy-MT3 7B (Q4) |
|---|---|---|
| 28 câu, 4 song song | ~5 s | ~40 s |
| Một trang ~10 bong bóng | ~4 s | ~15 s |
| RAM của model | ~2,1 GB | ~5,4 GB |
| Xưng hô | Chung chung ("tôi/bạn", đôi khi "cậu") | **Tốt nhất**: "mày/tao", "anh/em", "cậu/tớ", "con" |
| Từ cổ trang, tu tiên | Đúng "Trúc Cơ"; sai "thiếu gia/lão gia" | **"Thiếu gia, lão gia… về phủ"**, "Sư phụ"; nhưng ra "Xây Cơ" |
| Lỗi hay gặp | "Việt hoá" quá đà ("bát phở", "Sếp"); thiếu dấu chấm cuối | Thỉnh thoảng lặp chữ hoặc dùng từ lạ ("mặt mày mày", "báo đũa") |

Đổi model: tải model (nếu chưa có) rồi khởi động lại với `MT_LOCAL_MODEL`:

```bash
ollama pull hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M    # khoảng 4,8 GB
./start-backend.sh stop
MT_LOCAL_MODEL=hf.co/tencent/Hy-MT3-7B-GGUF:Q4_K_M ./start-backend.sh -d --mode both
```

Chạy `./start-backend.sh` không kèm `MT_LOCAL_MODEL` thì quay về bản 1.8B mặc định.

## 5. Giới hạn cần biết

- **Hiệu ứng âm thanh (SFX)** như ピンポーン hay ドキドキ thường bị OCR đọc sai hoặc dịch vô nghĩa. Nếu thấy rối, hãy tắt **Chữ ngoài bubble**.
- **Thuật ngữ Hán Việt và tu tiên** thường bị dịch nghĩa đen: 筑基期 ra "giai đoạn xây dựng nền tảng" thay vì "Trúc Cơ kỳ", 本座 không ra "bổn tọa", 老爷 không ra "lão gia".
- **Đại từ nhân xưng chung chung.** Mỗi bong bóng được dịch riêng, model không biết ai đang nói với ai, nên hay ra "tôi", "bạn" thay vì "con", "mẹ", "cậu", "tớ". Thỉnh thoảng câu thiếu chủ ngữ cũng bị hiểu sai (ví dụ なくなっちゃった ra "nó đã biến mất" thay vì "bà đã mất"). Chế độ API với model lớn và ngữ cảnh cả trang dịch tốt hơn ở điểm này.
- **Ngôn ngữ:** chỉ hỗ trợ nguồn Nhật, Trung, Hàn, Anh, Việt và đích Nhật, Hàn, Anh, Việt.
- Ô **Special Instructions**, **Full Page Context**, **Reasoning** và **model dự phòng** không có tác dụng với Local.

## 6. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Provider 'Local' is not available: the backend runs in API mode` | Khởi động lại: `./start-backend.sh stop && ./start-backend.sh -d --mode both` |
| `Ollama is not reachable at http://127.0.0.1:11434` | Ollama bị tắt. Chạy lại `./start-backend.sh` ở chế độ local/both, hoặc `ollama serve` |
| `model '…' is not installed in Ollama` | Chạy lệnh `ollama pull …` có trong thông báo lỗi |
| Trang đầu tiên rất chậm | Model đang được nạp vào RAM (lâu hơn nếu máy vừa khởi động lại). Các trang sau sẽ nhanh |
| Máy chậm hoặc thiếu RAM | Dùng chế độ API khi không cần offline; `./start-backend.sh stop` sẽ giải phóng toàn bộ RAM |

Cấu hình nâng cao bằng biến môi trường, đặt trước lệnh khởi động:

- `MT_LOCAL_MODEL`: dùng model Ollama khác. Backend nhận ra các model Hy-MT theo tên (có `hy-mt`, kể cả bản 7B vốn dùng mẫu chat riêng). Model không phải Hy-MT sẽ được gửi prompt theo mẫu của TranslateGemma.
- Ollama luôn chạy ở `127.0.0.1:11434`, backend chạy ở `127.0.0.1:7677`. Cả hai chỉ nhận kết nối từ chính máy này.
