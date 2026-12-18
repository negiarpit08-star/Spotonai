"""
"""
import json
import os
import re
import secrets
import sqlite3
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from flask import (
    Flask, abort, flash, g, jsonify, redirect, render_template,
    request, session, url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from ml import Engine, MODEL_FILE, DATA_DIR, default_training_path, train as train_model

BASE = Path(__file__).resolve().parent
INSTANCE = BASE / "instance"
INSTANCE.mkdir(exist_ok=True)
DB_PATH = INSTANCE / "medvoice.db"

app = Flask(__name__)


def _secret_key() -> str:
    env = os.environ.get("SECRET_KEY")
    if env:
        return env
    f = INSTANCE / "secret.key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


app.config.update(
    SECRET_KEY=_secret_key(),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    MAX_CONTENT_LENGTH=64 * 1024,
)

if not MODEL_FILE.exists() and default_training_path().exists():
    print(f"First run: training the model from {default_training_path()} ...")
    print(train_model())

try:
    engine = Engine()
except FileNotFoundError as e:
    engine = None
    ENGINE_ERROR = str(e)

DISCLAIMER = (
    "MedVoice is an educational project, not a medical device. It cannot diagnose "
    "any condition. Please consult a qualified doctor."
)

# ----------------------------------------------------------------------------
# Database
# ----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    conv_id TEXT NOT NULL,
    symptoms TEXT NOT NULL,
    predictions TEXT NOT NULL,
    transcript TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(user_id, conv_id)
);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


with sqlite3.connect(DB_PATH) as _c:
    _c.executescript(SCHEMA)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------
# Auth helpers: login_required, CSRF, simple login rate limit
# ----------------------------------------------------------------------------
def current_user():
    uid = session.get("uid")
    if not uid:
        return None
    return get_db().execute("SELECT id, name, email FROM users WHERE id = ?", (uid,)).fetchone()


@app.before_request
def load_user_and_check_csrf():
    g.user = current_user()
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    if request.method == "POST":
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
        if not secrets.compare_digest(sent, session["csrf"]):
            abort(400, "Invalid or missing CSRF token. Reload the page and try again.")


@app.context_processor
def inject_globals():
    return {"csrf_token": session.get("csrf", ""), "user": g.get("user"), "disclaimer": DISCLAIMER}


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            if request.path.startswith("/api/"):
                return jsonify(error="Please log in first."), 401
            return redirect(url_for("login", next=request.path))
        return view(*a, **kw)
    return wrapped


_attempts: dict = {}


def too_many_attempts(key: str, limit=6, window=300) -> bool:
    t = time.time()
    hits = [x for x in _attempts.get(key, []) if t - x < window]
    _attempts[key] = hits
    return len(hits) >= limit


def record_attempt(key: str):
    _attempts.setdefault(key, []).append(time.time())


NOT_BETTER = re.compile(
    r"\b(not (any |much )?(better|well|fine|good|improv\w*)|no better|worse|worst|same|still|bad|"
    r"continu\w*|not recovered|haven'?t recovered|nahi|नहीं)\b", re.I)
BETTER = re.compile(
    r"\b(better|fine|good|great|well|recovered|cured|healthy|improved|okay|ok|no problem|"
    r"theek|thik|accha|achha|ठीक)\b", re.I)


def days_ago(iso: str) -> str:
    try:
        d = (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).days
    except ValueError:
        return "earlier"
    if d <= 0:
        return "earlier today"
    if d == 1:
        return "yesterday"
    return f"{d} days ago"


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def safe_next(target: str) -> str:
    return target if target and target.startswith("/") and not target.startswith("//") else url_for("dashboard")


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", metrics=engine.metrics if engine else {})


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if g.user:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        name = request.form.get("name", "").strip()[:60]
        email = request.form.get("email", "").strip().lower()[:120]
        pw = request.form.get("password", "")
        pw2 = request.form.get("confirm", "")
        error = None
        if len(name) < 2:
            error = "Please enter your name."
        elif not EMAIL_RE.match(email):
            error = "Please enter a valid email address."
        elif len(pw) < 8:
            error = "Password must be at least 8 characters."
        elif pw != pw2:
            error = "Passwords do not match."
        if not error:
            db = get_db()
            try:
                cur = db.execute(
                    "INSERT INTO users (name, email, password_hash, created_at) VALUES (?,?,?,?)",
                    (name, email, generate_password_hash(pw), now()),
                )
                db.commit()
            except sqlite3.IntegrityError:
                error = "An account with this email already exists."
            else:
                session.clear()
                session["uid"] = cur.lastrowid
                session["csrf"] = secrets.token_hex(16)
                session["greet"] = True  # speak the welcome once on the dashboard
                flash(f"Welcome, {name.split()[0]}! Your account is ready.", "ok")
                return redirect(url_for("dashboard"))
        flash(error, "error")
    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        pw = request.form.get("password", "")
        key = f"{request.remote_addr}|{email}"
        if too_many_attempts(key):
            flash("Too many attempts. Please wait a few minutes and try again.", "error")
            return render_template("login.html"), 429
        row = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if row and check_password_hash(row["password_hash"], pw):
            session.clear()
            session["uid"] = row["id"]
            session["csrf"] = secrets.token_hex(16)
            session["greet"] = True  # speak the welcome once on the dashboard
            session["checkin"] = True  # ask about the previous problem once, on the first assistant visit
            flash(f"Welcome back, {row['name'].split()[0]}! Good to see you again.", "ok")
            return redirect(safe_next(request.args.get("next", "")))
        record_attempt(key)
        flash("Incorrect email or password.", "error")
    return render_template("login.html")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/dashboard")
@login_required
def dashboard():
    """Page 1: welcome, profile details and the user's health problems."""
    db = get_db()
    u = db.execute("SELECT name, email, created_at FROM users WHERE id = ?", (g.user["id"],)).fetchone()
    rows = db.execute(
        "SELECT * FROM analyses WHERE user_id = ? ORDER BY updated_at DESC", (g.user["id"],)
    ).fetchall()

    problems, recent = {}, []
    for r in rows:
        preds = json.loads(r["predictions"])
        syms = json.loads(r["symptoms"])
        top = preds[0] if preds else None
        item = {
            "id": r["id"],
            "when": r["updated_at"][:10],
            "ago": days_ago(r["updated_at"]),
            "symptoms": syms,
            "disease": top["disease"] if top else None,
            "prob": round(top["probability"] * 100) if top else 0,
        }
        if len(recent) < 5:
            recent.append(item)
        if top:
            p = problems.setdefault(
                top["disease"],
                {"disease": top["disease"], "count": 0, "when": item["when"], "ago": item["ago"],
                 "probs": [], "symptoms": Counter()},
            )
            p["count"] += 1
            p["probs"].append(item["prob"])
            p["symptoms"].update(syms)

    plist = sorted(problems.values(), key=lambda p: -p["count"])  # stable: newest first on ties
    most = plist[0]["count"] if plist else 1
    for p in plist:
        p["avg"] = round(sum(p["probs"]) / len(p["probs"]))
        p["top_symptoms"] = [x for x, _ in p["symptoms"].most_common(5)]
        p["pct"] = round(p["count"] / most * 100)

    first = u["name"].split()[0]
    if rows:
        speech = (f"Welcome back, {first}. You have {len(rows)} saved consultation{'s' if len(rows) != 1 else ''} "
                  f"and {len(plist)} different problem{'s' if len(plist) != 1 else ''}.")
        if recent:
            speech += (f" Last time, {recent[0]['ago']}, you told me about "
                       f"{', '.join(recent[0]['symptoms'][:4])}. How is your health now? "
                       "Open the assistant and tell me.")
    else:
        speech = f"Welcome, {first}. Press the button to talk to the assistant about your symptoms."

    return render_template(
        "dashboard.html",
        speech_text=speech,
        speak_greeting=session.pop("greet", False),
        first_name=u["name"].split()[0],
        full_name=u["name"],
        email=u["email"],
        member_since=u["created_at"][:10],
        total=len(rows),
        problems=plist,
        recent=recent,
        last=recent[0] if recent else None,
    )


@app.route("/assistant")
@login_required
def assistant():
    if engine is None:
        return render_template("error.html", message=ENGINE_ERROR), 500
    db = get_db()
    rows = db.execute(
        "SELECT predictions, symptoms, updated_at FROM analyses WHERE user_id = ? ORDER BY updated_at DESC",
        (g.user["id"],),
    ).fetchall()
    last = None
    if rows:
        preds = json.loads(rows[0]["predictions"])
        last = {
            "when": rows[0]["updated_at"][:10],
            "ago": days_ago(rows[0]["updated_at"]),
            "disease": preds[0]["disease"] if preds else None,
            "symptoms": json.loads(rows[0]["symptoms"])[:5],
        }
    return render_template(
        "assistant.html",
        checkin=bool(session.pop("checkin", False) and last),
        first_name=g.user["name"].split()[0],
        returning=len(rows) > 0,
        total=len(rows),
        last=last,
    )


@app.route("/diagnosis/<int:aid>")
@login_required
def diagnosis(aid):
    """The diagnosis report: every possible condition with its percentage."""
    row = get_db().execute(
        "SELECT * FROM analyses WHERE id = ? AND user_id = ?", (aid, g.user["id"])
    ).fetchone()
    if row is None:
        abort(404)
    preds = json.loads(row["predictions"])
    symptoms = json.loads(row["symptoms"])

    def level(p):
        return ("strong", "Strong match") if p >= 60 else ("mod", "Moderate match") if p >= 30 else ("low", "Low match")

    items = []
    for i, p in enumerate(preds, 1):
        v = round(p["probability"] * 100)
        key, label = level(v)
        items.append({
            "rank": i, "disease": p["disease"], "pct": v,
            "pct_text": ("<1" if v == 0 and p["probability"] > 0 else str(v)),
            "level": key, "label": label,
            "description": p.get("description", ""), "precautions": p.get("precautions", []),
        })
    top = items[0] if items else None
    shown = sum(i["pct"] for i in items)
    speech = ""
    if top:
        speech = (f"{g.user['name'].split()[0]}, here is your report. Your closest match is {top['disease']} "
                  f"at {top['pct_text']} percent, which is a {top['label'].lower()}.")
        if len(items) > 1:
            speech += " Next are " + ", ".join(f"{i['disease']} at {i['pct_text']} percent" for i in items[1:3]) + "."
        speech += " This is not a medical diagnosis. Please show this report to a doctor."
    return render_template(
        "diagnosis.html",
        first_name=g.user["name"].split()[0],
        items=items, top=top, symptoms=symptoms, speech=speech,
        rest=max(0, 100 - shown),
        weak=bool(top and top["pct"] < 40),
        when=row["updated_at"][:16].replace("T", " ") + " UTC",
        aid=aid,
    )


@app.route("/history")
@login_required
def history():
    rows = get_db().execute(
        "SELECT * FROM analyses WHERE user_id = ? ORDER BY updated_at DESC", (g.user["id"],)
    ).fetchall()
    items = []
    for r in rows:
        preds = json.loads(r["predictions"])
        items.append(
            {
                "id": r["id"],
                "when": r["updated_at"][:16].replace("T", " ") + " UTC",
                "symptoms": json.loads(r["symptoms"]),
                "top": preds[0] if preds else None,
                "others": preds[1:],
                "transcript": json.loads(r["transcript"]),
            }
        )
    return render_template("history.html", items=items)


@app.route("/history/<int:aid>/delete", methods=["POST"])
@login_required
def delete_analysis(aid):
    db = get_db()
    db.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?", (aid, g.user["id"]))
    db.commit()
    flash("Consultation removed.", "ok")
    back = "dashboard" if request.form.get("next") == "dashboard" else "history"
    return redirect(url_for(back))


@app.route("/problem/delete", methods=["POST"])
@login_required
def delete_problem():
    """Remove one health problem = every saved consultation whose closest match is that condition."""
    disease = request.form.get("disease", "")
    db = get_db()
    rows = db.execute(
        "SELECT id, predictions FROM analyses WHERE user_id = ?", (g.user["id"],)
    ).fetchall()
    ids = []
    for r in rows:
        preds = json.loads(r["predictions"])
        if preds and preds[0]["disease"] == disease:
            ids.append(r["id"])
    for i in ids:
        db.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?", (i, g.user["id"]))
    db.commit()
    flash(f"Removed “{disease}” ({len(ids)} consultation{'s' if len(ids) != 1 else ''}).", "ok")
    return redirect(url_for("dashboard"))


@app.route("/account/delete", methods=["POST"])
@login_required
def delete_account():
    db = get_db()
    db.execute("DELETE FROM users WHERE id = ?", (g.user["id"],))
    db.commit()
    session.clear()
    return redirect(url_for("index"))


# ----------------------------------------------------------------------------
# Conversation API
# ----------------------------------------------------------------------------
def pct(p):
    return f"{round(p * 100)}%"


@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    if engine is None:
        return jsonify(error=ENGINE_ERROR), 500
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", ""))[:600].strip()
    symptoms = [s for s in data.get("symptoms", []) if s in engine.index]
    denied = [s for s in data.get("denied", []) if s in engine.index]
    pending = data.get("pending") if data.get("pending") in engine.index else None
    asked = int(data.get("asked", 0) or 0)
    conv_id = str(data.get("conv_id") or uuid.uuid4())[:64]

    notes, new = [], []

    flags, self_harm = engine.red_flags(message)

    # --- returning user: "How is your health now?" check-in about the previous problem ---
    carried, checkin_reply = False, None
    if data.get("checkin") and message and not flags and not self_harm and not symptoms:
        prev = get_db().execute(
            "SELECT symptoms FROM analyses WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
            (g.user["id"],),
        ).fetchone()
        prev_syms = [x for x in json.loads(prev["symptoms"]) if x in engine.index] if prev else []
        if prev_syms:
            who = g.user["name"].split()[0]
            present0, _unused = engine.extract(message)
            if NOT_BETTER.search(message):
                symptoms = list(prev_syms)
                carried = True
                checkin_reply = (
                    f"I'm sorry you're still not feeling well, {who}. "
                    f"I've brought back your earlier symptoms: {', '.join(prev_syms)}."
                )
            elif BETTER.search(message) and not present0:
                return jsonify(
                    reply=(f"I'm really glad you're feeling better, {who}! Keep resting, drink enough water "
                           "and eat well. If any symptom comes back, just tell me."),
                    symptoms=[], denied=[], predictions=[], pending=None, asked=0,
                    final=False, emergency=False, conv_id=conv_id, checkin=False,
                )

    answer = engine.yes_no(message) if pending else None
    if pending and answer is not None:
        if answer and pending not in symptoms:
            symptoms.append(pending)
            new.append(pending)
        elif not answer and pending not in denied:
            denied.append(pending)
    elif message:
        present, absent = engine.extract(message)
        for s in present:
            if s not in symptoms:
                symptoms.append(s)
                new.append(s)
            if s in denied:
                denied.remove(s)
        for s in absent:
            if s in symptoms:
                symptoms.remove(s)
            if s not in denied:
                denied.append(s)

    reply_parts = []
    if carried and checkin_reply:
        reply_parts.append(checkin_reply)

    if self_harm:
        reply_parts.append(
            "I'm really sorry you're feeling this way. You deserve support right now. "
            "If you might act on these thoughts, please call your local emergency number (112 in India) "
            "or contact Tele-MANAS at 14416. Talking to someone you trust can help too."
        )
    if flags:
        reply_parts.append(
            f"You mentioned {', '.join(flags)}. These can be emergencies. "
            "Please call 112 or your local emergency number, or go to the nearest hospital now."
        )

    preds, proba, question, final = [], None, None, False
    if symptoms:
        preds, proba = engine.predict(symptoms, top_k=8)

    wants_result = engine.wants_result(message)

    if new:
        reply_parts.append("I noted: " + ", ".join(new) + ".")
    elif message and not symptoms and not self_harm and not flags and answer is None:
        reply_parts.append(
            "I couldn't pick out a symptom from that. Try something like "
            "\"I have a headache and a high fever\" or \"stomach pain and vomiting\"."
        )
    elif not message and symptoms is not None and data.get("recheck"):
        reply_parts.append("Updated your symptom list.")

    if symptoms and (flags or self_harm):
        pass  # emergency: give only the safety message, no disease guess or follow-ups
    elif symptoms and message and not new and answer is None and not wants_result and not carried:
        reply_parts.append(
            "I couldn't find a new symptom in that. You can mention more symptoms, "
            "or say \"that's all\" and I'll open your diagnosis report."
        )
    elif symptoms:
        top = preds[0]
        confident = top["probability"] >= 0.6 and len(symptoms) >= 3
        final = wants_result or confident or asked >= 6
        if not final:
            question = engine.next_question(symptoms, denied, proba)
            if question is None:
                final = True
        if final:
            first = g.user["name"].split()[0]
            reply_parts.append(
                f"Thank you, {first}. I have enough information from your "
                f"{len(symptoms)} symptom{'s' if len(symptoms) != 1 else ''}. "
                "Opening your diagnosis report now."
            )
        elif question:
            reply_parts.append(f"Do you also have {question}?")
    elif not message and not reply_parts:
        reply_parts.append("Tell me your symptoms.")

    reply = " ".join(reply_parts) or "Please tell me what symptoms you have."

    # persist the consultation
    report_url = None
    if symptoms:
        db = get_db()
        transcript = data.get("transcript", [])
        if message:
            transcript = (transcript + [{"role": "user", "text": message}])[-60:]
        transcript = (transcript + [{"role": "assistant", "text": reply}])[-60:]
        transcript = [{"role": str(t.get("role", ""))[:10], "text": str(t.get("text", ""))[:1500]}
                      for t in transcript if isinstance(t, dict)]
        ts = now()
        db.execute(
            """INSERT INTO analyses (user_id, conv_id, symptoms, predictions, transcript, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(user_id, conv_id) DO UPDATE SET
                 symptoms=excluded.symptoms, predictions=excluded.predictions,
                 transcript=excluded.transcript, updated_at=excluded.updated_at""",
            (g.user["id"], conv_id, json.dumps(symptoms), json.dumps(preds), json.dumps(transcript), ts, ts),
        )
        db.commit()
        if final:
            row = db.execute(
                "SELECT id FROM analyses WHERE user_id = ? AND conv_id = ?", (g.user["id"], conv_id)
            ).fetchone()
            if row:
                report_url = url_for("diagnosis", aid=row["id"])

    return jsonify(
        reply=reply,
        symptoms=symptoms,
        denied=denied,
        predictions=preds,
        pending=question,
        asked=asked + (1 if question else 0),
        final=final,
        emergency=bool(flags or self_harm),
        conv_id=conv_id,
        checkin=False,
        report_url=report_url,
    )


@app.route("/api/symptoms")
@login_required
def api_symptoms():
    return jsonify(symptoms=engine.features if engine else [])


@app.errorhandler(400)
def bad_request(e):
    if request.path.startswith("/api/"):
        return jsonify(error=str(e.description)), 400
    return render_template("error.html", message=str(e.description)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
