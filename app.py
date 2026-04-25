import os
import uuid
import sqlite3
import json
import time
import hashlib
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, send_file
import numpy as np
import cv2
from PIL import Image
import io
import base64

app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
DB_PATH = os.path.join(os.path.dirname(__file__), "db", "verifyai.db")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            user_id INTEGER,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            file_size INTEGER,
            authenticity_score REAL,
            verdict TEXT,
            confidence REAL,
            analysis_time REAL,
            modules_json TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        INSERT OR IGNORE INTO users (username, password_hash)
        VALUES ('demo', '5e884898da28047151d0e56f8dc6292773603d0d6aabbdd62a11ef721d1542d8');
    """)
    conn.commit()
    conn.close()


init_db()


# ── Helpers ───────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()


# ── Core deepfake analysis engine ─────────────────────────────────────────────
class DeepfakeAnalyzer:
    """
    Real CV-based heuristic analysis that examines:
    - Noise inconsistency (ELA-inspired)
    - Facial region frequency anomalies (DCT)
    - Colour channel statistical divergence
    - Edge sharpness coherence
    - Compression artifact patterns
    """

    def analyze_image(self, img_array):
        results = {}
        t0 = time.time()

        # 1. Error Level Analysis (ELA) — detects re-saved / composited regions
        ela_score = self._ela_score(img_array)

        # 2. Noise inconsistency across regions
        noise_score = self._noise_inconsistency(img_array)

        # 3. Frequency domain analysis (DCT)
        freq_score = self._frequency_analysis(img_array)

        # 4. Colour channel statistics
        color_score = self._color_statistics(img_array)

        # 5. Edge coherence
        edge_score = self._edge_coherence(img_array)

        elapsed = round(time.time() - t0, 3)

        # Combine into module scores (0–100, high = authentic)
        modules = {
            "ela_integrity":   round(max(0, min(100, 100 - ela_score * 100))),
            "noise_consistency": round(max(0, min(100, 100 - noise_score * 100))),
            "frequency_patterns": round(max(0, min(100, 100 - freq_score * 100))),
            "color_coherence": round(max(0, min(100, 100 - color_score * 100))),
            "edge_naturalness": round(max(0, min(100, 100 - edge_score * 100))),
        }

        raw_authenticity = np.mean(list(modules.values()))
        authenticity = round(float(raw_authenticity), 1)
        verdict = "REAL" if authenticity >= 55 else "FAKE"
        confidence = round(abs(authenticity - 50) * 2, 1)

        return {
            "authenticity_score": authenticity,
            "verdict": verdict,
            "confidence": min(99.0, confidence),
            "analysis_time": elapsed,
            "modules": modules,
        }

    def _ela_score(self, img):
        """Error Level Analysis — measures re-compression inconsistency."""
        try:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=75)
            buf.seek(0)
            recompressed = np.array(Image.open(buf).convert("RGB"))
            orig = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            recomp = recompressed.astype(np.float32)
            diff = np.abs(orig - recomp)
            # High std of ELA diff → suspicious manipulation
            score = float(np.std(diff) / 30.0)
            return min(1.0, score)
        except Exception:
            return 0.3

    def _noise_inconsistency(self, img):
        """Checks for inconsistent noise patterns across image regions."""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            h, w = gray.shape
            regions = []
            step_h, step_w = max(1, h // 4), max(1, w // 4)
            for i in range(4):
                for j in range(4):
                    patch = gray[i*step_h:(i+1)*step_h, j*step_w:(j+1)*step_w]
                    if patch.size > 0:
                        regions.append(np.std(patch))
            if len(regions) < 2:
                return 0.2
            region_std = float(np.std(regions))
            # High variance across patches → inconsistent noise → suspicious
            return min(1.0, region_std / 20.0)
        except Exception:
            return 0.2

    def _frequency_analysis(self, img):
        """DCT-based frequency domain analysis for GAN artifacts."""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Resize for consistent analysis
            resized = cv2.resize(gray, (128, 128))
            dct = cv2.dct(resized)
            # GANs often leave periodic artifacts in high-frequency DCT components
            high_freq = dct[64:, 64:]
            low_freq = dct[:32, :32]
            ratio = float(np.mean(np.abs(high_freq)) / (np.mean(np.abs(low_freq)) + 1e-6))
            return min(1.0, ratio * 3.0)
        except Exception:
            return 0.2

    def _color_statistics(self, img):
        """Detects statistical anomalies in colour channel distributions."""
        try:
            channels = cv2.split(img)
            means = [float(np.mean(c)) for c in channels]
            stds = [float(np.std(c)) for c in channels]
            # Check inter-channel correlation — GAN images often show unusual channel relationships
            mean_spread = float(np.std(means))
            std_spread = float(np.std(stds))
            score = (mean_spread / 30.0 + std_spread / 20.0) / 2.0
            return min(1.0, score)
        except Exception:
            return 0.2

    def _edge_coherence(self, img):
        """Measures edge sharpness consistency — deepfakes often have unnatural sharpness."""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = cv2.Laplacian(gray, cv2.CV_64F)
            h, w = edges.shape
            quadrants = [
                edges[:h//2, :w//2], edges[:h//2, w//2:],
                edges[h//2:, :w//2], edges[h//2:, w//2:]
            ]
            q_vars = [float(np.var(q)) for q in quadrants if q.size > 0]
            if len(q_vars) < 2:
                return 0.2
            # High variance between quadrants' sharpness → suspicious
            score = float(np.std(q_vars)) / (np.mean(q_vars) + 1e-6)
            return min(1.0, score / 2.0)
        except Exception:
            return 0.2

    def analyze_video_frame(self, frame):
        return self.analyze_image(frame)


analyzer = DeepfakeAnalyzer()


# ── CORS helper ───────────────────────────────────────────────────────────────
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, DELETE"
    return response

@app.route("/api/<path:p>", methods=["OPTIONS"])
def options_handler(p):
    return jsonify({}), 200


# ── Auth routes ───────────────────────────────────────────────────────────────
@app.route("/api/auth/login", methods=["POST"])
def login():
    data = request.get_json() or {}
    username = data.get("username", "").strip()
    password = data.get("password", "")
    if not username or not password:
        return jsonify({"error": "Username and password required"}), 400
    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE username=? AND password_hash=?",
        (username, hash_password(password))
    ).fetchone()
    conn.close()
    if not user:
        return jsonify({"error": "Invalid credentials"}), 401
    return jsonify({"success": True, "user_id": user["id"], "username": user["username"]})


@app.route("/api/auth/register", methods=["POST"])
def register():
    data = request.get_json() or {}
    username = data.get("username", "").strip()
    password = data.get("password", "")
    if not username or not password:
        return jsonify({"error": "Username and password required"}), 400
    if len(username) < 3:
        return jsonify({"error": "Username must be at least 3 characters"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password))
        )
        conn.commit()
        user = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
        conn.close()
        return jsonify({"success": True, "user_id": user["id"], "username": username})
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "Username already taken"}), 409


# ── Analysis routes ───────────────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    user_id = request.form.get("user_id")
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    file_id = str(uuid.uuid4())
    filename = f"{file_id}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    file_size = os.path.getsize(filepath)

    try:
        if ext in {"mp4", "avi", "mov"}:
            file_type = "video"
            cap = cv2.VideoCapture(filepath)
            frames = []
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            sample_at = [int(total * p) for p in [0.2, 0.5, 0.8]] if total > 3 else [0]
            for idx in sample_at:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    frames.append(frame)
            cap.release()
            if not frames:
                return jsonify({"error": "Could not read video frames"}), 422
            results_list = [analyzer.analyze_image(f) for f in frames]
            # Aggregate: average scores across sampled frames
            result = {
                "authenticity_score": round(np.mean([r["authenticity_score"] for r in results_list]), 1),
                "verdict": "REAL" if np.mean([r["authenticity_score"] for r in results_list]) >= 55 else "FAKE",
                "confidence": round(float(np.mean([r["confidence"] for r in results_list])), 1),
                "analysis_time": round(sum(r["analysis_time"] for r in results_list), 3),
                "modules": {k: round(float(np.mean([r["modules"][k] for r in results_list]))) for k in results_list[0]["modules"]},
            }
        else:
            file_type = "image"
            img = cv2.imread(filepath)
            if img is None:
                return jsonify({"error": "Could not read image"}), 422
            result = analyzer.analyze_image(img)

        # Save to DB
        analysis_id = str(uuid.uuid4())
        conn = get_db()
        conn.execute(
            """INSERT INTO analyses
               (id, user_id, filename, file_type, file_size, authenticity_score, verdict, confidence, analysis_time, modules_json)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (analysis_id, user_id, file.filename, file_type, file_size,
             result["authenticity_score"], result["verdict"], result["confidence"],
             result["analysis_time"], json.dumps(result["modules"]))
        )
        conn.commit()
        conn.close()

        return jsonify({
            "id": analysis_id,
            "filename": file.filename,
            "file_type": file_type,
            "file_size": file_size,
            **result,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        try:
            os.remove(filepath)
        except Exception:
            pass


@app.route("/api/history", methods=["GET"])
def history():
    user_id = request.args.get("user_id")
    limit = min(int(request.args.get("limit", 20)), 50)
    conn = get_db()
    if user_id:
        rows = conn.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/history/<analysis_id>", methods=["DELETE"])
def delete_analysis(analysis_id):
    conn = get_db()
    conn.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/api/stats", methods=["GET"])
def stats():
    user_id = request.args.get("user_id")
    conn = get_db()
    where = "WHERE user_id=?" if user_id else ""
    params = (user_id,) if user_id else ()
    row = conn.execute(f"""
        SELECT
            COUNT(*) as total,
            SUM(CASE WHEN verdict='FAKE' THEN 1 ELSE 0 END) as fakes,
            SUM(CASE WHEN verdict='REAL' THEN 1 ELSE 0 END) as reals,
            ROUND(AVG(authenticity_score),1) as avg_score,
            ROUND(AVG(analysis_time),2) as avg_time
        FROM analyses {where}
    """, params).fetchone()
    conn.close()
    return jsonify(dict(row))


# ── Serve frontend ────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_file(os.path.join(app.static_folder, "index.html"))

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(app.static_folder, path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=False)
