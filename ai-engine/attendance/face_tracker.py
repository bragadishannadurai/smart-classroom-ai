import numpy as np
from scipy.spatial import distance as dist


class FaceTracker:

    def __init__(self, max_disappeared=20):

        self.next_id = 0
        self.objects = {}
        self.disappeared = {}

        self.max_disappeared = max_disappeared


    def register(self, centroid, data):

        self.objects[self.next_id] = {
            "centroid": centroid,
            "data": data
        }

        self.disappeared[self.next_id] = 0
        self.next_id += 1


    def deregister(self, object_id):

        del self.objects[object_id]
        del self.disappeared[object_id]


    def update(self, detections):

        if len(detections) == 0:

            for object_id in list(self.disappeared.keys()):

                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            return self.objects


        input_centroids = np.zeros((len(detections), 2), dtype="int")

        for (i, det) in enumerate(detections):

            (left, top, right, bottom) = det["box"]

            cX = int((left + right) / 2.0)
            cY = int((top + bottom) / 2.0)

            input_centroids[i] = (cX, cY)


        if len(self.objects) == 0:

            for i in range(len(detections)):
                self.register(input_centroids[i], detections[i])

        else:

            object_ids = list(self.objects.keys())
            object_centroids = [self.objects[obj]["centroid"] for obj in object_ids]

            D = dist.cdist(np.array(object_centroids), input_centroids)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):

                if row in used_rows or col in used_cols:
                    continue

                object_id = object_ids[row]

                self.objects[object_id]["centroid"] = input_centroids[col]
                self.objects[object_id]["data"] = detections[col]

                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)


            unused_rows = set(range(0, D.shape[0])).difference(used_rows)

            for row in unused_rows:

                object_id = object_ids[row]
                self.disappeared[object_id] += 1

                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)


            unused_cols = set(range(0, len(detections))).difference(used_cols)

            for col in unused_cols:
                self.register(input_centroids[col], detections[col])

        return self.objects