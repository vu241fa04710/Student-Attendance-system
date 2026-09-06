"""
dashboard/app.py
------------------
The full web application for the Student Attendance System:

  - Public landing menu (/)
  - Public face-recognition kiosk (/scan) with live camera streaming,
    automatic subject-tagged attendance marking, and an "Add New Student"
    flow that requires faculty credentials
  - Faculty portal (login required): Dashboard, Sections, Subjects
    (with locked-duration deletion rules), and subject-wise Attendance
    percentage reports

Run with:  python app.py
Then open: http://127.0.0.1:5000

IMPORTANT: because this streams video from cv2.VideoCapture(0), it must
be run on the same machine that has the webcam attached (i.e. run it
locally on your own laptop, not on a remote server).
"""

import os
import sys
import base64
from functools import wraps
from datetime import datetime, timedelta

import cv2
import numpy as np
from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, Response, jsonify
)
from werkzeug.security import check_password_hash, generate_password_hash

# Allow importing db.py / face_engine.py from the project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db import get_database
import face_engine

app = Flask(__name__)
app.secret_key = "change-this-secret-key-in-production"

TEACHER_USERNAME = "teacher"
TEACHER_PASSWORD = "admin123"

CAPTURE_TARGET_SAMPLES = 60          # face images captured per new student
ATTENDANCE_LOCK_DEFAULT_DAYS = 30    # default subject lock duration

# In-memory progress tracker for the live capture-face flow (fine for a
# single-teacher demo; move to Redis/DB for multi-user production use).
capture_progress = {}
attendance_notifications = {}


# ---------------------------------------------------------------- helpers

def is_logged_in():
    return session.get("logged_in", False)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not is_logged_in():
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def today_str():
    return datetime.now().strftime("%Y-%m-%d")


def pct_badge(pct):
    if pct >= 75:
        return "pct-good"
    if pct >= 50:
        return "pct-mid"
    return "pct-low"


def compute_attendance_report(section, date_from, date_to):
    db = get_database()
    subjects = list(db["subjects"].find({"section": section}))
    subject_codes = [s["code"] for s in subjects]
    students = list(db["students"].find({"section": section}).sort("_id", 1))

    periods_completed = {}
    for code in subject_codes:
        dates = db["attendance"].distinct(
            "date",
            {"section": section, "subject_code": code, "date": {"$gte": date_from, "$lte": date_to}}
        )
        periods_completed[code] = len(dates)

    report_rows = []
    for stu in students:
        sid = stu["_id"]
        subj_data = {}
        total_present, total_completed = 0, 0

        for code in subject_codes:
            present = db["attendance"].count_documents({
                "student_id": sid, "subject_code": code,
                "date": {"$gte": date_from, "$lte": date_to}
            })
            completed = periods_completed[code]
            pct = round((present / completed) * 100) if completed > 0 else 0
            subj_data[code] = {"present": present, "completed": completed, "pct": pct, "badge_class": pct_badge(pct)}
            total_present += present
            total_completed += completed

        overall_pct = round((total_present / total_completed) * 100) if total_completed > 0 else 0
        report_rows.append({
            "register_number": sid,
            "name": stu["name"],
            "subjects": subj_data,
            "overall_pct": overall_pct,
            "overall_badge_class": pct_badge(overall_pct),
        })

    return subject_codes, report_rows


# ---------------------------------------------------------------- public routes

@app.route("/")
def menu():
    return render_template("menu.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    next_url = request.args.get("next") or request.form.get("next") or url_for("dashboard")

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        faculty = get_database()["faculty"].find_one({"username": username})
        valid_account = faculty and check_password_hash(faculty["password_hash"], password)
        demo_account = username == TEACHER_USERNAME and password == TEACHER_PASSWORD
        if valid_account or demo_account:
            session["logged_in"] = True
            session["username"] = username
            return redirect(next_url)
        error = "Invalid username or password."

    return render_template("login.html", error=error, next_url=next_url)


@app.route("/create-account", methods=["GET", "POST"])
def create_account():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(username) < 3:
            error = "Username must contain at least 3 characters."
        elif len(password) < 6:
            error = "Password must contain at least 6 characters."
        elif password != confirm_password:
            error = "Passwords do not match."
        elif username == TEACHER_USERNAME or get_database()["faculty"].find_one({"username": username}):
            error = "That username is already registered."
        else:
            get_database()["faculty"].insert_one({
                "username": username,
                "password_hash": generate_password_hash(password),
                "created_at": datetime.utcnow(),
            })
            flash("Faculty account created. You can now sign in.", "success")
            return redirect(url_for("login"))

    return render_template("create_account.html", error=error)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("menu"))


@app.route("/scan")
def scan():
    db = get_database()
    sections = list(db["sections"].find().sort("order", 1))

    subjects_by_section = {}
    for s in sections:
        subs = list(db["subjects"].find({"section": s["_id"]}))
        # JavaScript object keys must be JSON-compatible primitives.
        section_key = str(s["_id"])
        subjects_by_section[section_key] = [{"code": sub["code"], "name": sub["name"]} for sub in subs]

    return render_template("scan.html", sections=sections, subjects_by_section=subjects_by_section)


@app.route("/video_feed")
def video_feed():
    section = request.args.get("section", "")
    subject = request.args.get("subject", "")
    return Response(
        gen_recognition_frames(section, subject),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/attendance-status")
def attendance_status():
    section = request.args.get("section", "")
    subject = request.args.get("subject", "")
    notification = attendance_notifications.get((section, subject), {"id": 0, "name": ""})
    return jsonify(notification)


@app.route("/scan_frame", methods=["POST"])
def scan_frame():
    section = request.form.get("section", "")
    subject = request.form.get("subject", "")
    image_data = request.form.get("image", "")

    if not section or not subject or not image_data:
        return jsonify({"status": "error", "message": "Missing section, subject or image."}), 400

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        frame_bytes = base64.b64decode(image_data)
        array = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({"status": "error", "message": "Invalid image data."}), 400

    if frame is None or frame.size == 0:
        return jsonify({"status": "error", "message": "No valid frame decoded."}), 400

    db = get_database()
    names_map = {int(d["_id"]): d["name"] for d in db["students"].find({"section": section})}
    detector = face_engine.get_face_detector()
    recognizer = face_engine.load_recognizer()
    subject_doc = db["subjects"].find_one({"code": subject, "section": section})
    subject_name = subject_doc["name"] if subject_doc else subject
    today = today_str()
    notification_key = (section, subject)
    notification_id = attendance_notifications.get(notification_key, {}).get("id", 0)
    marked_today = {
        doc["student_id"] for doc in db["attendance"].find(
            {"section": section, "subject_code": subject, "date": today},
            {"student_id": 1}
        )
    }

    frame, results = face_engine.detect_and_recognize(frame, detector, recognizer, names_map)
    for r in results:
        sid = r["student_id"]
        recognized_name = r["name"]
        if sid is None or recognized_name == "Unknown" or sid not in names_map:
            continue
        if sid in marked_today:
            continue
        doc = {
            "student_id": sid, "name": recognized_name, "section": section,
            "subject_code": subject, "subject_name": subject_name,
            "date": today, "time": datetime.now().strftime("%H:%M:%S"),
        }
        try:
            db["attendance"].insert_one(doc)
            marked_today.add(sid)
            notification_id += 1
            attendance_notifications[notification_key] = {
                "id": notification_id,
                "name": recognized_name,
                "status": "marked",
            }
        except Exception:
            marked_today.add(sid)

    return jsonify({
        "status": "ok",
        "results": results,
        "notification": attendance_notifications.get(notification_key, {"id": 0, "name": ""}),
    })


def gen_recognition_frames(section, subject):
    db = get_database()
    names_map = {int(d["_id"]): d["name"] for d in db["students"].find({"section": section})}

    subject_doc = db["subjects"].find_one({"code": subject, "section": section})
    subject_name = subject_doc["name"] if subject_doc else subject

    detector = face_engine.get_face_detector()
    recognizer = face_engine.load_recognizer()

    today = today_str()
    notification_key = (section, subject)
    notification_id = attendance_notifications.get(notification_key, {}).get("id", 0)
    announced_already_marked = set()
    marked_today = {
        doc["student_id"] for doc in db["attendance"].find(
            {"section": section, "subject_code": subject, "date": today},
            {"student_id": 1}
        )
    }

    cam = face_engine.open_camera()
    try:
        if cam is None or not cam.isOpened():
            return
        while True:
            ret, frame = cam.read()
            if not ret:
                break

            frame, results = face_engine.detect_and_recognize(frame, detector, recognizer, names_map)

            for r in results:
                sid = r["student_id"]
                recognized_name = r["name"]
                if (
                    sid is not None
                    and recognized_name != "Unknown"
                    and sid in names_map
                ):
                    if sid in marked_today:
                        if sid not in announced_already_marked:
                            announced_already_marked.add(sid)
                            notification_id += 1
                            attendance_notifications[notification_key] = {
                                "id": notification_id, "name": recognized_name,
                                "status": "already_marked",
                            }
                        continue

                    now = datetime.now()
                    doc = {
                        "student_id": sid, "name": recognized_name, "section": section,
                        "subject_code": subject, "subject_name": subject_name,
                        "date": today, "time": now.strftime("%H:%M:%S"),
                    }
                    try:
                        db["attendance"].insert_one(doc)
                        marked_today.add(sid)
                        notification_id += 1
                        attendance_notifications[notification_key] = {
                            "id": notification_id, "name": recognized_name,
                            "status": "marked",
                        }
                    except Exception:
                        marked_today.add(sid)  # already marked (race/duplicate) — safe to ignore

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cam.release()


# ---------------------------------------------------------------- add-student flow (faculty-gated)

@app.route("/scan/add-student", methods=["GET", "POST"])
@login_required
def add_student():
    db = get_database()

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        register_number = request.form.get("register_number", "").strip()
        section = request.form.get("section", "").strip()

        if not register_number.isdigit():
            flash("Register Number must be numeric.", "error")
            return redirect(url_for("add_student"))

        section_exists = db["sections"].find_one({"_id": section})
        if not section_exists:
            flash(f'No valid section number: "{section}" does not exist. Please check with the faculty portal.', "error")
            return redirect(url_for("add_student"))

        db["students"].update_one(
            {"_id": int(register_number)},
            {"$set": {"name": full_name, "section": section, "created_at": datetime.utcnow()}},
            upsert=True
        )
        return redirect(url_for("capture_face_page", register_number=register_number))

    sections = list(db["sections"].find().sort("order", 1))
    return render_template("add_student.html", sections=sections)


@app.route("/scan/capture-face/<register_number>")
@login_required
def capture_face_page(register_number):
    db = get_database()
    student = db["students"].find_one({"_id": int(register_number)})
    if not student:
        flash("Student not found.", "error")
        return redirect(url_for("add_student"))

    student_view = {"register_number": student["_id"], "name": student["name"], "section": student["section"]}
    capture_progress[register_number] = 0
    return render_template("capture_face.html", student=student_view, target_samples=CAPTURE_TARGET_SAMPLES)


@app.route("/scan/capture-feed/<register_number>")
@login_required
def capture_feed(register_number):
    return Response(
        gen_capture_frames(register_number),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/scan/capture-frame/<register_number>", methods=["POST"])
@login_required
def capture_frame(register_number):
    image_data = request.form.get("image", "")
    if not image_data:
        return jsonify({"status": "error", "message": "Missing image."}), 400

    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        frame_bytes = base64.b64decode(image_data)
        frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({"status": "error", "message": "Invalid image data."}), 400

    if frame is None or frame.size == 0:
        return jsonify({"status": "error", "message": "No valid frame decoded."}), 400

    db = get_database()
    student = db["students"].find_one({"_id": int(register_number)})
    if not student:
        return jsonify({"status": "error", "message": "Student not found."}), 404

    count = capture_progress.get(register_number, 0)
    if count >= CAPTURE_TARGET_SAMPLES:
        return jsonify({"status": "complete", "count": count})

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = face_engine.get_face_detector()
    faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        count += 1
        face_engine.save_face_sample(
            frame, gray, (x, y, w, h), register_number, student["name"], count
        )
        capture_progress[register_number] = count

    return jsonify({"status": "ok", "count": capture_progress.get(register_number, count)})


def gen_capture_frames(register_number):
    db = get_database()
    student = db["students"].find_one({"_id": int(register_number)})
    name = student["name"] if student else "Unknown"

    detector = face_engine.get_face_detector()
    capture_progress[register_number] = capture_progress.get(register_number, 0)

    cam = face_engine.open_camera()
    try:
        if cam is None or not cam.isOpened():
            return
        while capture_progress.get(register_number, 0) < CAPTURE_TARGET_SAMPLES:
            ret, frame = cam.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

            for (x, y, w, h) in faces:
                capture_progress[register_number] += 1
                face_engine.save_face_sample(frame, gray, (x, y, w, h), register_number, name,
                                              capture_progress[register_number])
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 90), 2)
                cv2.putText(frame, f"{capture_progress[register_number]}/{CAPTURE_TARGET_SAMPLES}",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 90), 2)
                break  # one sample per frame keeps the count accurate

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cam.release()


@app.route("/scan/capture-status/<register_number>")
@login_required
def capture_status(register_number):
    return jsonify({"count": capture_progress.get(register_number, 0)})


@app.route("/scan/train", methods=["POST"])
@login_required
def train_now():
    success, message = face_engine.train_model_from_dataset()
    return jsonify({"success": success, "message": message})


# ---------------------------------------------------------------- faculty portal

@app.route("/dashboard")
@login_required
def dashboard():
    db = get_database()
    today = today_str()

    sections = list(db["sections"].find().sort("order", 1))
    section_summaries = []
    total_present_today = 0

    for s in sections:
        total = db["students"].count_documents({"section": s["_id"]})
        present_ids = db["attendance"].distinct("student_id", {"section": s["_id"], "date": today})
        present = len(present_ids)
        total_present_today += present
        section_summaries.append({"name": s["_id"], "total": total, "present": present})

    total_students = db["students"].count_documents({})

    selected_section = request.args.get("section", "")
    roster, all_sections = [], [s["_id"] for s in sections]

    if selected_section:
        students = list(db["students"].find({"section": selected_section}).sort("_id", 1))
        for stu in students:
            last = db["attendance"].find_one(
                {"student_id": stu["_id"], "date": today},
                sort=[("time", -1)]
            )
            roster.append({
                "register_number": stu["_id"], "name": stu["name"], "section": stu["section"],
                "last_checkin": last["time"] if last else None,
            })

    return render_template(
        "dashboard.html", active_page="dashboard",
        section_summaries=section_summaries, total_students=total_students,
        total_present_today=total_present_today, today=today,
        selected_section=selected_section, roster=roster, all_sections=all_sections,
    )


@app.route("/change-section", methods=["POST"])
@login_required
def change_section():
    db = get_database()
    register_number = request.form.get("register_number", "")
    new_section = request.form.get("new_section", "")
    return_section = request.form.get("return_section", "")

    if not db["sections"].find_one({"_id": new_section}):
        flash("No valid section number selected.", "error")
    else:
        db["students"].update_one({"_id": int(register_number)}, {"$set": {"section": new_section}})
        flash(f"Student {register_number} moved to section {new_section}.", "success")

    return redirect(url_for("dashboard", section=return_section))


@app.route("/remove-student", methods=["POST"])
@login_required
def remove_student():
    db = get_database()
    register_number = request.form.get("register_number", "").strip()
    return_section = request.form.get("return_section", "")

    if not register_number.isdigit():
        flash("Invalid student register number.", "error")
        return redirect(url_for("dashboard", section=return_section))

    student_id = int(register_number)
    student = db["students"].find_one({"_id": student_id})
    if not student:
        flash("Student not found.", "error")
        return redirect(url_for("dashboard", section=return_section))

    db["students"].delete_one({"_id": student_id})
    if os.path.isdir(face_engine.DATASET_DIR):
        for filename in os.listdir(face_engine.DATASET_DIR):
            parts = filename.split(".")
            if len(parts) > 2 and parts[1] == register_number:
                os.remove(os.path.join(face_engine.DATASET_DIR, filename))

    flash(f'Student "{student["name"]}" removed. Attendance history was preserved.', "success")
    return redirect(url_for("dashboard", section=return_section))


@app.route("/sections", methods=["GET", "POST"])
@login_required
def sections():
    db = get_database()

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        order_raw = request.form.get("order", "").strip()

        if not name:
            flash("Section name is required.", "error")
        elif db["sections"].find_one({"_id": name}):
            flash(f'Section "{name}" already exists.', "error")
        else:
            next_order = db["sections"].count_documents({}) + 1
            order = int(order_raw) if order_raw.isdigit() else next_order
            db["sections"].insert_one({"_id": name, "order": order, "created_at": datetime.utcnow()})
            flash(f'Section "{name}" created.', "success")

        return redirect(url_for("sections"))

    raw_sections = list(db["sections"].find().sort("order", 1))
    all_sections = []
    for position, s in enumerate(raw_sections, start=1):
        all_sections.append({
            "_id": s["_id"], "order": s.get("order", position),
            "student_count": db["students"].count_documents({"section": s["_id"]}),
            "subject_count": db["subjects"].count_documents({"section": s["_id"]}),
        })

    return render_template(
        "sections.html", active_page="sections",
        all_sections=all_sections, next_order=db["sections"].count_documents({}) + 1,
    )


@app.route("/subjects", methods=["GET", "POST"])
@login_required
def subjects():
    db = get_database()

    if request.method == "POST":
        section = request.form.get("section", "")
        if not db["sections"].find_one({"_id": section}):
            flash("No valid section number selected.", "error")
            return redirect(url_for("subjects"))

        i = 0
        created = 0
        while f"subject_code_{i}" in request.form:
            code = request.form.get(f"subject_code_{i}", "").strip().upper()
            name = request.form.get(f"subject_name_{i}", "").strip()
            lock_days_raw = request.form.get(f"lock_days_{i}", str(ATTENDANCE_LOCK_DEFAULT_DAYS))
            lock_days = int(lock_days_raw) if lock_days_raw.isdigit() else ATTENDANCE_LOCK_DEFAULT_DAYS

            if code and name:
                now = datetime.utcnow()
                db["subjects"].update_one(
                    {"code": code, "section": section},
                    {"$set": {
                        "code": code, "name": name, "section": section,
                        "lock_days": lock_days, "created_at": now,
                        "locked_until": now + timedelta(days=lock_days),
                    }},
                    upsert=True
                )
                created += 1
            i += 1

        flash(f"Added {created} subject(s) to {section}.", "success")
        return redirect(url_for("subjects", view_section=section))

    raw_sections = [s["_id"] for s in db["sections"].find().sort("order", 1)]
    view_section = request.args.get("view_section", "")

    query = {"section": view_section} if view_section else {}
    raw_subjects = list(db["subjects"].find(query).sort("code", 1))

    now = datetime.utcnow()
    subject_list = []
    for sub in raw_subjects:
        locked_until = sub.get("locked_until")
        locked = locked_until is not None and locked_until > now
        subject_list.append({
            "_id": str(sub["_id"]), "code": sub["code"], "name": sub["name"], "section": sub["section"],
            "is_locked": locked,
            "locked_until_display": locked_until.strftime("%d %b %Y") if locked_until else "",
        })

    return render_template(
        "subjects.html", active_page="subjects",
        all_sections=raw_sections, subject_list=subject_list, view_section=view_section,
    )


@app.route("/subjects/delete", methods=["POST"])
@login_required
def delete_subject():
    from bson import ObjectId
    db = get_database()

    subject_id = request.form.get("subject_id", "")
    view_section = request.form.get("view_section", "")
    sub = db["subjects"].find_one({"_id": ObjectId(subject_id)})

    if not sub:
        flash("Subject not found.", "error")
    elif sub.get("locked_until") and sub["locked_until"] > datetime.utcnow():
        flash(f'"{sub["name"]}" is locked until {sub["locked_until"].strftime("%d %b %Y")} and cannot be removed yet.', "warn")
    else:
        db["subjects"].delete_one({"_id": ObjectId(subject_id)})
        flash(f'Subject "{sub["name"]}" removed.', "success")

    return redirect(url_for("subjects", view_section=view_section))


@app.route("/attendance")
@login_required
def attendance_report():
    db = get_database()
    all_sections = [s["_id"] for s in db["sections"].find().sort("order", 1)]

    selected_section = request.args.get("section", "")
    date_to = request.args.get("date_to") or today_str()
    date_from = request.args.get("date_from") or (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    subject_codes, report_rows = ([], [])
    if selected_section:
        subject_codes, report_rows = compute_attendance_report(selected_section, date_from, date_to)

    return render_template(
        "attendance.html", active_page="attendance",
        all_sections=all_sections, selected_section=selected_section,
        date_from=date_from, date_to=date_to,
        subject_codes=subject_codes, report_rows=report_rows,
    )


if __name__ == "__main__":
    app.run(debug=False, port=5000)
