import os, io, base64, sqlite3, argparse, datetime
from flask import Flask, request, render_template, jsonify, send_file, redirect, url_for, session, flash
from PIL import Image
import numpy as np
import tensorflow as tf
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from werkzeug.security import generate_password_hash, check_password_hash

from preprocess import preprocess_xray_image
from gradcam import make_gradcam
from model import build_model
from report_generator import generate_report

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("FLASK_SECRET", "PLEASE_CHANGE_THIS_SECRET_KEY")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "..", "records.db")
MODEL_KERAS = os.path.join(BASE_DIR, "..", "models", "xray_model.keras")
MODEL_H5 = os.path.join(BASE_DIR, "..", "models", "xray_model.h5")

# -------------------- DATABASE --------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # records table
    c.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            prediction TEXT,
            prob REAL,
            report TEXT,
            created_at TEXT
        )
    """)
    # users table for signup/login
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT,
            created_at TEXT
        )
    """)
    conn.commit()

    # create default admin if no users exist
    c.execute("SELECT COUNT(*) FROM users")
    count = c.fetchone()[0]
    if count == 0:
        # default password - change after first login
        pw = generate_password_hash("password")
        c.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)",
                  ("admin", pw, datetime.datetime.utcnow().isoformat()))
        conn.commit()
    conn.close()

init_db()

def create_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    pw_hash = generate_password_hash(password)
    try:
        c.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?,?,?)",
                  (username, pw_hash, datetime.datetime.utcnow().isoformat()))
        conn.commit()
        uid = c.lastrowid
    except sqlite3.IntegrityError:
        uid = None
    conn.close()
    return uid

def authenticate_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE username=?", (username,))
    row = c.fetchone(); conn.close()
    if not row:
        return False
    pw_hash = row[0]
    return check_password_hash(pw_hash, password)

# -------------------- RECORDS --------------------
def save_record(filename, pred, prob, report):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO records (filename, prediction, prob, report, created_at) VALUES (?,?,?,?,?)",
        (filename, pred, prob, report, datetime.datetime.utcnow().isoformat())
    )
    conn.commit()
    rid = c.lastrowid
    conn.close()
    return rid

# -------------------- MODEL LOAD --------------------
def load_model_file():
    if os.path.exists(MODEL_KERAS):
        return tf.keras.models.load_model(MODEL_KERAS)
    elif os.path.exists(MODEL_H5):
        m = build_model(img_size=128, num_classes=2)
        m.load_weights(MODEL_H5)
        m.save(MODEL_KERAS)
        return m
    else:
        raise FileNotFoundError("No model file found in models/")

# Attempt load
try:
    model = load_model_file()
except Exception as e:
    print("Model load error:", e)
    model = None

# -------------------- ROUTES --------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        password2 = request.form.get("password2", "")

        if not username or not password:
            error = "Username and password required."
        elif password != password2:
            error = "Passwords do not match."
        else:
            uid = create_user(username, password)
            if uid:
                # auto-login after signup
                session["user"] = username
                return redirect(url_for("dashboard"))
            else:
                error = "Username already exists."

    return render_template("signup.html", error=error)

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "")
        if authenticate_user(u, p):
            session["user"] = u
            return redirect(url_for("dashboard"))
        error = "Invalid credentials"
    return render_template("login.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

@app.route("/dashboard")
def dashboard():
    if not session.get("user"):
        return redirect(url_for("login"))

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, filename, prediction, prob, report, created_at FROM records ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    records = [{"id": r[0], "filename": r[1], "prediction": r[2], "prob": r[3], "report": r[4], "created_at": r[5]} for r in rows]
    return render_template("dashboard.html", records=records)

@app.route("/download/<int:rec_id>")
def download_report(rec_id):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("SELECT filename, prediction, prob, report, created_at FROM records WHERE id=?", (rec_id,))
    row = c.fetchone(); conn.close()
    if not row:
        return "Not found", 404
    filename, prediction, prob, report, created_at = row
    pdf_buf = io.BytesIO()
    pdf = canvas.Canvas(pdf_buf, pagesize=letter)
    pdf.setFont("Helvetica-Bold", 14)
    pdf.drawString(40, 750, "AI Medical X-Ray Report")
    pdf.setFont("Helvetica", 11)
    pdf.drawString(40, 730, f"File: {filename}")
    pdf.drawString(40, 715, f"Prediction: {prediction} ({prob:.2f})")
    pdf.drawString(40, 700, f"Date: {created_at}")
    text = pdf.beginText(40, 670); text.setFont("Helvetica", 11)
    for line in report.splitlines(): text.textLine(line)
    pdf.drawText(text); pdf.showPage(); pdf.save(); pdf_buf.seek(0)
    return send_file(pdf_buf, as_attachment=True, download_name=f"report_{rec_id}.pdf", mimetype="application/pdf")

@app.route("/predict", methods=["POST"])
def predict():
    # Require login
    if not session.get("user"):
        return jsonify({"error":"authentication required"}), 401

    f = request.files.get("file")
    if not f:
        return jsonify({"error":"no file uploaded"}), 400

    img_bytes = f.read()
    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("L")
    except Exception as e:
        return jsonify({"error":"invalid image", "detail": str(e)}), 400

    arr = np.array(img)
    try:
        x = preprocess_xray_image(arr, img_size=128)
    except Exception as e:
        return jsonify({"error":"preprocessing failed", "detail": str(e)}), 500

    if model is None:
        return jsonify({"error":"model not available"}), 500

    probs = model.predict(x[np.newaxis,...])[0]
    cls = int(np.argmax(probs)); classes = ['disease','normal']; pred = classes[cls]
    report = generate_report(pred, float(probs[cls]))

    cam_b64 = None
    try:
        cam_arr = make_gradcam(model, x, cls)
        import matplotlib.pyplot as plt
        buf = io.BytesIO()
        fig, ax = plt.subplots(1,1,figsize=(4,4))
        ax.imshow(x[:,:,0], cmap='gray'); ax.imshow(cam_arr, cmap='jet', alpha=0.5); ax.axis('off')
        fig.savefig(buf, format='png', bbox_inches='tight'); plt.close(fig); buf.seek(0)
        cam_b64 = base64.b64encode(buf.read()).decode('utf-8')
    except Exception:
        cam_b64 = None

    fname = f"upload_{int(datetime.datetime.utcnow().timestamp())}.png"
    save_path = os.path.join(BASE_DIR, "..", "models", fname)
    with open(save_path, "wb") as wf: wf.write(img_bytes)

    rec_id = save_record(fname, pred, float(probs[cls]), report)
    return jsonify({"prediction": pred, "probabilities": probs.tolist(), "report": report, "gradcam": cam_b64, "record_id": rec_id})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    print(f"[INFO] Starting server on port {args.port} (IMG_SIZE=128).")
    app.run(host="0.0.0.0", port=args.port, debug=False)
