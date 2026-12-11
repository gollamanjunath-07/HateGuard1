import os
import sqlite3
import time
from datetime import datetime, timedelta
from functools import wraps

import joblib
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from database import create_database, get_connection
from text_utils import clean_text


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "HATEGUARD_SECRET_KEY",
    "HateGuard_Development_Key_2026",
)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "hate_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
ASSET_VERSION = str(int(time.time()))

# Class index -> Human-readable label (matches train_model.py)
CLASS_LABEL_MAP = {
    "0": "Hate Speech",
    "1": "Offensive",
    "2": "Safe",
    "hate": "Hate Speech",
    "hate speech": "Hate Speech",
    "hatespeech": "Hate Speech",
    "hate_speech": "Hate Speech",
    "offensive": "Offensive",
    "offensive speech": "Offensive",
    "offensive_language": "Offensive",
    "safe": "Safe",
    "neither": "Safe",
    "normal": "Safe",
    "not hate": "Safe",
    "not_hate": "Safe",
    "not hate speech": "Safe",
    "non-hate": "Safe",
    "non_hate": "Safe",
}


# ============================================================
# DATABASE & MODEL INITIALIZATION
# ============================================================

def get_db():
    return get_connection()


def init_db():
    create_database()
    print("DATABASE INITIALIZED SUCCESSFULLY")


model = None
vectorizer = None


def load_model():
    global model, vectorizer

    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model file not found:", MODEL_PATH)
        return

    if not os.path.exists(VECTORIZER_PATH):
        print("ERROR: Vectorizer file not found:", VECTORIZER_PATH)
        return

    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        print("MODEL LOADED SUCCESSFULLY")
    except Exception as error:
        print("MODEL LOADING ERROR:", error)
        model = None
        vectorizer = None


# Initialize on import so gunicorn / flask run also work out of the box
init_db()
load_model()


@app.context_processor
def inject_globals():
    """Expose common template helpers like cache-busted asset version and role checks."""
    role = session.get("role", "user")
    return {
        "asset_version": ASSET_VERSION,
        "is_moderator": role in ("admin", "moderator"),
        "current_user": session.get("username", ""),
        "current_role": role,
    }


# ============================================================
# AUTH DECORATORS
# ============================================================

def login_required(function):
    @wraps(function)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login to continue.", "warning")
            return redirect(url_for("login"))
        return function(*args, **kwargs)

    return decorated_function


def moderator_required(function):
    @wraps(function)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))

        if session.get("role") not in ("admin", "moderator"):
            flash("Access denied. Moderator privileges required.", "danger")
            return redirect(url_for("dashboard"))

        return function(*args, **kwargs)

    return decorated_function


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def map_prediction_label(raw_prediction) -> str:
    key = str(raw_prediction).lower().strip()
    if key in CLASS_LABEL_MAP:
        return CLASS_LABEL_MAP[key]
    if "hate" in key:
        return "Hate Speech"
    if "offensive" in key:
        return "Offensive"
    return "Safe"


def classify_text(text: str):
    """Run TF-IDF + classifier inference and return (label, confidence, prob_breakdown)."""
    cleaned = clean_text(text)

    if not cleaned:
        return "Safe", 100.0, {"hate": 0.0, "offensive": 0.0, "safe": 100.0}

    transformed = vectorizer.transform([cleaned])
    raw_pred = model.predict(transformed)[0]
    label = map_prediction_label(raw_pred)

    breakdown = {"hate": 0.0, "offensive": 0.0, "safe": 0.0}
    confidence = 0.0

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(transformed)[0]
        classes = [map_prediction_label(c) for c in getattr(model, "classes_", [])]

        for cls_name, prob in zip(classes, probs):
            pct = round(float(prob) * 100, 2)
            if cls_name == "Hate Speech":
                breakdown["hate"] = pct
            elif cls_name == "Offensive":
                breakdown["offensive"] = pct
            else:
                breakdown["safe"] = pct

        confidence = float(max(probs) * 100)
    else:
        confidence = 100.0

    return label, confidence, breakdown


# ============================================================
# ROUTES: HOME / AUTH
# ============================================================

@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("register"))

        if len(password) < 4:
            flash("Password must contain at least 4 characters.", "warning")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(
            password, method="pbkdf2:sha256"
        )
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = get_db()
        try:
            existing = conn.execute(
                """
                SELECT id FROM users
                WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
                """,
                (username, email),
            ).fetchone()

            if existing is not None:
                flash("Username or email already exists.", "danger")
                return redirect(url_for("register"))

            conn.execute(
                """
                INSERT INTO users (username, email, password, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, email, hashed_password, "user", created_at),
            )
            conn.commit()
            flash("Registration successful. Please sign in.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Username or email already exists.", "danger")
            return redirect(url_for("register"))
        finally:
            conn.close()

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        identifier = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not identifier or not password:
            flash("Please enter username/email and password.", "danger")
            return redirect(url_for("login"))

        conn = get_db()
        user = conn.execute(
            """
            SELECT *
            FROM users
            WHERE username = ?
               OR LOWER(username) = LOWER(?)
               OR LOWER(email) = LOWER(?)
            LIMIT 1
            """,
            (identifier, identifier, identifier),
        ).fetchone()
        conn.close()

        if user:
            try:
                valid_password = check_password_hash(user["password"], password)
            except (ValueError, TypeError):
                valid_password = False

            if valid_password:
                session.clear()
                session.permanent = True
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"] or "user"
                session["email"] = user["email"] or ""

                flash(f"Welcome back, {user['username']}!", "success")
                return redirect(url_for("dashboard"))

        flash("Invalid username/email or password.", "danger")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


# ============================================================
# ROUTES: USER DASHBOARD & PREDICTION
# ============================================================

@app.route("/dashboard")
@login_required
def dashboard():
    username = session.get("username", "")
    conn = get_db()

    total = conn.execute(
        "SELECT COUNT(*) AS count FROM predictions WHERE username = ?",
        (username,),
    ).fetchone()["count"]

    hate_count = conn.execute(
        """
        SELECT COUNT(*) AS count FROM predictions
        WHERE username = ? AND prediction = 'Hate Speech'
        """,
        (username,),
    ).fetchone()["count"]

    safe_count = conn.execute(
        """
        SELECT COUNT(*) AS count FROM predictions
        WHERE username = ? AND prediction = 'Safe'
        """,
        (username,),
    ).fetchone()["count"]

    offensive_count = conn.execute(
        """
        SELECT COUNT(*) AS count FROM predictions
        WHERE username = ? AND prediction = 'Offensive'
        """,
        (username,),
    ).fetchone()["count"]

    recent_predictions = conn.execute(
        """
        SELECT id, username, text, prediction, confidence, status, created_at
        FROM predictions
        WHERE username = ?
        ORDER BY id DESC
        LIMIT 10
        """,
        (username,),
    ).fetchall()

    conn.close()

    return render_template(
        "dashboard.html",
        username=username,
        total=total,
        hate_count=hate_count,
        safe_count=safe_count,
        offensive_count=offensive_count,
        recent_predictions=recent_predictions,
        model_loaded=(model is not None and vectorizer is not None),
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    text = request.form.get("text", "").strip()

    if not text:
        flash("Please enter text to analyze.", "warning")
        return redirect(url_for("dashboard"))

    if model is None or vectorizer is None:
        flash("Machine learning model is not loaded.", "danger")
        return redirect(url_for("dashboard"))

    try:
        prediction, confidence, breakdown = classify_text(text)
    except Exception as error:
        app.logger.exception("Prediction failed: %s", error)
        flash("Prediction failed. Please check the ML model.", "danger")
        return redirect(url_for("dashboard"))

    status = (
        "Flagged" if prediction in {"Hate Speech", "Offensive"} else "Safe"
    )

    conn = get_db()
    conn.execute(
        """
        INSERT INTO predictions
        (username, text, prediction, confidence, created_at, status)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            session.get("username"),
            text,
            prediction,
            confidence,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            status,
        ),
    )
    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        text=text,
        prediction=prediction,
        result=prediction,
        confidence=round(confidence, 2),
        breakdown=breakdown,
        status=status,
    )


# ============================================================
# ROUTES: ANALYTICS (PERSONAL FOR USERS, GLOBAL FOR MODERATORS)
# ============================================================

@app.route("/analytics")
@login_required
def analytics():
    is_mod = session.get("role") in ("admin", "moderator")
    username = session.get("username", "")

    conn = get_db()
    try:
        where_clause = "" if is_mod else "WHERE username = ?"
        params = () if is_mod else (username,)

        def count_query(extra_condition=""):
            if where_clause and extra_condition:
                sql = f"SELECT COUNT(*) FROM predictions {where_clause} AND {extra_condition}"
            elif where_clause:
                sql = f"SELECT COUNT(*) FROM predictions {where_clause}"
            elif extra_condition:
                sql = f"SELECT COUNT(*) FROM predictions WHERE {extra_condition}"
            else:
                sql = "SELECT COUNT(*) FROM predictions"
            return conn.execute(sql, params).fetchone()[0]

        total = count_query()
        hate = count_query("prediction = 'Hate Speech'")
        offensive = count_query("prediction = 'Offensive'")
        safe = count_query("prediction = 'Safe'")

        flagged = count_query("status = 'Flagged'")
        reviewed = count_query("status = 'Reviewed'")
        approved = count_query("status = 'Approved'")
        removed = count_query("status = 'Removed'")
        safe_status = count_query("status = 'Safe'")

        hate_percentage = round((hate / total) * 100, 2) if total > 0 else 0

        return render_template(
            "analytics.html",
            scope_label="Global Platform" if is_mod else f"User: {username}",
            total=total,
            hate=hate,
            offensive=offensive,
            safe=safe,
            hate_percentage=hate_percentage,
            flagged=flagged,
            reviewed=reviewed,
            approved=approved,
            removed=removed,
            safe_status=safe_status,
        )
    except sqlite3.Error as error:
        app.logger.exception("Analytics database error")
        return f"Analytics database error: {error}", 500
    finally:
        conn.close()


# ============================================================
# ROUTES: MODERATOR QUEUE
# ============================================================

@app.route("/moderator")
@moderator_required
def moderator():
    conn = get_db()
    predictions = conn.execute(
        """
        SELECT id, username, text, prediction, confidence, created_at, status
        FROM predictions
        ORDER BY id DESC
        """
    ).fetchall()
    conn.close()

    return render_template("moderator.html", predictions=predictions)


@app.route("/moderator/update/<int:prediction_id>", methods=["POST"])
@moderator_required
def update_prediction_status(prediction_id):
    new_status = request.form.get("status", "").strip()
    allowed_statuses = {
        "Pending",
        "Flagged",
        "Reviewed",
        "Approved",
        "Removed",
        "Safe",
    }

    if new_status not in allowed_statuses:
        flash("Invalid moderation status.", "danger")
        return redirect(url_for("moderator"))

    conn = get_db()
    cursor = conn.execute(
        "UPDATE predictions SET status = ? WHERE id = ?",
        (new_status, prediction_id),
    )
    conn.commit()
    updated = cursor.rowcount
    conn.close()

    if updated:
        flash(f"Record #{prediction_id} updated to {new_status}.", "success")
    else:
        flash("Prediction record not found.", "warning")

    return redirect(url_for("moderator"))


# ============================================================
# ROUTES: USER HISTORY
# ============================================================

@app.route("/history")
@login_required
def history():
    username = session.get("username", "")
    conn = get_db()
    predictions = conn.execute(
        """
        SELECT id, username, text, prediction, confidence, status, created_at
        FROM predictions
        WHERE username = ?
        ORDER BY id DESC
        """,
        (username,),
    ).fetchall()
    conn.close()

    return render_template(
        "history.html", username=username, predictions=predictions
    )


@app.route("/delete/<int:prediction_id>", methods=["POST"])
@login_required
def delete_prediction(prediction_id):
    username = session.get("username", "")
    conn = get_db()
    conn.execute(
        "DELETE FROM predictions WHERE id = ? AND username = ?",
        (prediction_id, username),
    )
    conn.commit()
    conn.close()

    flash("Prediction deleted successfully.", "success")
    return redirect(url_for("history"))


# ============================================================
# ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def page_not_found(error):
    return render_template(
        "error.html",
        code=404,
        title="Page Not Found",
        message="The requested HateGuard page does not exist.",
    ), 404


@app.errorhandler(500)
def internal_server_error(error):
    app.logger.exception("Internal server error: %s", error)
    return render_template(
        "error.html",
        code=500,
        title="Internal Server Error",
        message="Something went wrong in HateGuard.",
    ), 500


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))

    print("==============================================")
    print("              HATEGUARD AI")
    print("     HATE SPEECH DETECTION SYSTEM")
    print("==============================================")
    print(f"App URL:   http://127.0.0.1:{port}/")
    print(f"Login:     http://127.0.0.1:{port}/login")
    print(f"Register:  http://127.0.0.1:{port}/register")
    print(f"Dashboard: http://127.0.0.1:{port}/dashboard")
    print(f"Analytics: http://127.0.0.1:{port}/analytics")
    print(f"Moderator: http://127.0.0.1:{port}/moderator")
    print("==============================================")

    app.run(host="127.0.0.1", port=port, debug=True)
