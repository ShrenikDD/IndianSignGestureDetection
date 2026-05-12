import csv
import io
import os
import tempfile
import zipfile
from functools import wraps

from flask import flash, redirect, render_template, send_file, session, url_for

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
USERS_CSV = os.path.join(DATA_DIR, "users.csv")
PATIENTS_CSV = os.path.join(DATA_DIR, "patients.csv")
SESSIONS_CSV = os.path.join(DATA_DIR, "sessions.csv")

USERS_FIELDS = ["user_id", "username", "email", "password_hash", "role",
                "full_name", "hospital", "department", "created_at"]
PATIENTS_FIELDS = ["patient_id", "full_name", "age", "gender", "blood_group",
                   "contact", "address", "diagnosis", "attending_doctor",
                   "registered_by", "registered_at"]
SESSIONS_FIELDS = ["session_id", "patient_id", "user_id", "timestamp",
                   "gesture_label", "english_word", "hindi_word",
                   "sentence_en", "sentence_hi", "confidence"]


def _ensure_csv(path, fields):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def _read_csv(path, fields):
    _ensure_csv(path, fields)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _users_by_id():
    return {user.get("user_id"): user for user in _read_csv(USERS_CSV, USERS_FIELDS)}


def _patients_by_id():
    return {patient.get("patient_id"): patient for patient in _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)}


def _enrich_patients(patients, users_by_id):
    enriched = []
    for patient in patients:
        item = dict(patient)
        staff = users_by_id.get(patient.get("registered_by"), {})
        item["hospital"] = staff.get("hospital", "")
        item["registered_by_name"] = staff.get("full_name", "")
        enriched.append(item)
    return enriched


def _enrich_sessions(sessions, users_by_id, patients_by_id):
    enriched = []
    for record in sessions:
        item = dict(record)
        staff = users_by_id.get(record.get("user_id"), {})
        patient = patients_by_id.get(record.get("patient_id"), {})
        item["staff_name"] = staff.get("full_name", "")
        item["hospital"] = staff.get("hospital", "")
        item["patient_name"] = patient.get("full_name", "")
        enriched.append(item)
    return enriched


def _csv_bytes(rows, fieldnames):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def build_admin_context():
    users = _read_csv(USERS_CSV, USERS_FIELDS)
    patients = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
    sessions = _read_csv(SESSIONS_CSV, SESSIONS_FIELDS)
    users_by_id = _users_by_id()
    patients_by_id = _patients_by_id()

    enriched_patients = _enrich_patients(patients, users_by_id)
    enriched_sessions = _enrich_sessions(sessions, users_by_id, patients_by_id)

    session_groups = {}
    for record in enriched_sessions:
        session_groups.setdefault(record.get("session_id", ""), []).append(record)

    grouped_sessions = []
    for session_id, items in session_groups.items():
        items.sort(key=lambda row: row.get("timestamp", ""))
        grouped_sessions.append({
            "session_id": session_id,
            "patient_id": items[0].get("patient_id", ""),
            "patient_name": items[0].get("patient_name", ""),
            "hospital": items[0].get("hospital", ""),
            "staff_name": items[0].get("staff_name", ""),
            "timestamp": items[0].get("timestamp", ""),
            "gestures": items,
        })

    grouped_sessions.sort(key=lambda row: row.get("timestamp", ""), reverse=True)

    stats = {
        "users": len(users),
        "patients": len(enriched_patients),
        "sessions": len(enriched_sessions),
        "hospitals": len({user.get("hospital", "") for user in users if user.get("hospital")}),
    }

    return {
        "users": users,
        "patients": enriched_patients,
        "sessions": enriched_sessions,
        "grouped_sessions": grouped_sessions,
        "stats": stats,
    }


def register_admin_routes(app, login_required):
    def admin_required(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if session.get("role") != "admin":
                flash("Admin access required.", "error")
                return redirect(url_for("dashboard"))
            return view_func(*args, **kwargs)

        return wrapped

    @app.route("/admin")
    @login_required
    @admin_required
    def admin_panel():
        return render_template("admin.html", user=session, **build_admin_context())

    @app.route("/admin/download/<dataset>")
    @login_required
    @admin_required
    def admin_download(dataset):
        dataset = (dataset or "").lower()
        users = _read_csv(USERS_CSV, USERS_FIELDS)
        patients = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
        sessions = _read_csv(SESSIONS_CSV, SESSIONS_FIELDS)
        users_by_id = _users_by_id()
        patients_by_id = _patients_by_id()

        if dataset == "users":
            rows = users
            fieldnames = USERS_FIELDS
            filename = "admin_users_export.csv"
            mimetype = "text/csv"
            data = _csv_bytes(rows, fieldnames)
            return send_file(io.BytesIO(data), as_attachment=True,
                             download_name=filename, mimetype=mimetype)

        if dataset == "patients":
            rows = _enrich_patients(patients, users_by_id)
            fieldnames = PATIENTS_FIELDS + ["hospital", "registered_by_name"]
            filename = "admin_patients_export.csv"
            data = _csv_bytes(rows, fieldnames)
            return send_file(io.BytesIO(data), as_attachment=True,
                             download_name=filename, mimetype="text/csv")

        if dataset == "sessions":
            rows = _enrich_sessions(sessions, users_by_id, patients_by_id)
            fieldnames = SESSIONS_FIELDS + ["hospital", "staff_name", "patient_name"]
            filename = "admin_sessions_export.csv"
            data = _csv_bytes(rows, fieldnames)
            return send_file(io.BytesIO(data), as_attachment=True,
                             download_name=filename, mimetype="text/csv")

        if dataset == "all":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
                zipf.writestr("users.csv", _csv_bytes(users, USERS_FIELDS))
                zipf.writestr(
                    "patients.csv",
                    _csv_bytes(_enrich_patients(patients, users_by_id),
                               PATIENTS_FIELDS + ["hospital", "registered_by_name"]),
                )
                zipf.writestr(
                    "sessions.csv",
                    _csv_bytes(_enrich_sessions(sessions, users_by_id, patients_by_id),
                               SESSIONS_FIELDS + ["hospital", "staff_name", "patient_name"]),
                )
            buffer.seek(0)
            return send_file(buffer, as_attachment=True,
                             download_name="admin_all_exports.zip",
                             mimetype="application/zip")

        flash("Unknown export type.", "error")
        return redirect(url_for("admin_panel"))