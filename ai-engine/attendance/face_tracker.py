from deep_sort_realtime.deepsort_tracker import DeepSort

# ==============================
# Initialize DeepSORT
# ==============================

tracker = DeepSort(
    max_age=30,
    n_init=2,
    max_cosine_distance=0.3
)

# ==============================
# Tracking Function
# ==============================

def track_faces(face_results, frame):

    detections = []

    for person in face_results:

        box = person.get("box")

        # SAFE BOX CHECK
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue

        left, top, right, bottom = box

        w = right - left
        h = bottom - top

        detections.append((
            [left, top, w, h],
            0.99,
            person
        ))

    tracks = tracker.update_tracks(detections, frame=frame)

    tracked_people = []

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        l, t, r, b = track.to_ltrb()

        # convert to integers
        l = int(l)
        t = int(t)
        r = int(r)
        b = int(b)

        person_data = track.det_conf

        # SAFE CHECK
        if not isinstance(person_data, dict):
            continue

        tracked_people.append({
            "track_id": track_id,
            "name": person_data.get("name"),
            "student_code": person_data.get("student_code"),
            "box": (l, t, r, b)
        })

    return tracked_people