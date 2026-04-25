# VerifyAI — Deepfake Detection & Media Verification Platform

**B.Tech Mini Project | NIET Greater Noida | CSE**
Surabhi (2401331930041) & Kajal Ojha (2401331930021)
Supervisor: Mr. Ibrar Ahmed

---

## Project Structure

```
deepfake_app/
├── app.py              ← Flask backend (REST API + analysis engine)
├── requirements.txt    ← Python dependencies
├── static/
│   └── index.html      ← Full frontend (HTML/CSS/JS)
├── uploads/            ← Temporary file storage (auto-cleared)
└── db/
    └── verifyai.db     ← SQLite database (auto-created)
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the backend
```bash
python app.py
```
Server runs at: **http://localhost:5050**

### 3. Open the app
Visit **http://localhost:5050** in your browser.

**Demo login:** username `demo` / password `password`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/auth/login` | Authenticate user |
| POST | `/api/auth/register` | Register new user |
| POST | `/api/analyze` | Upload & analyze media file |
| GET | `/api/history` | Fetch analysis history |
| GET | `/api/stats` | Dashboard statistics |
| DELETE | `/api/history/<id>` | Delete a record |

---

## How Detection Works

The analysis engine (`DeepfakeAnalyzer`) runs **5 real CV-based forensic checks**:

1. **Error Level Analysis (ELA)** — Re-compresses the image at lower quality and computes the pixel difference. Composited/manipulated regions show inconsistent error levels.

2. **Noise Inconsistency** — Divides the image into a 4×4 grid of patches and measures noise standard deviation in each. Real images have consistent noise; deepfakes often don't.

3. **DCT Frequency Analysis** — Applies a Discrete Cosine Transform and checks the ratio of high-frequency to low-frequency components. GANs often leave periodic high-frequency artifacts.

4. **Colour Channel Statistics** — Analyses the mean and standard deviation of each RGB channel. GAN-generated images can show unusual inter-channel relationships.

5. **Edge Coherence** — Measures Laplacian variance across image quadrants. Deepfakes often have unnatural sharpness boundaries.

For videos, 3 frames are sampled (20%, 50%, 80% of the video) and scores are averaged.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Backend | Python 3.x, Flask 3.x |
| Analysis | OpenCV, NumPy, Pillow |
| Database | SQLite3 |
| Future ML | TensorFlow / PyTorch (planned) |

---

## Future Enhancements
- Replace heuristic engine with FaceForensics++ CNN model (TensorFlow/PyTorch)
- Real-time video stream analysis
- Audio manipulation detection
- Blockchain-based verification ledger
- Social media platform integration
