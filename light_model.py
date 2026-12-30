"""Runs the same trained bag models without PyTorch, so the app fits on a small cloud server."""
import ast, os
import cv2
import numpy as np
import onnxruntime as ort


class LightModel:
    def __init__(self, path):
        o = ort.SessionOptions()
        o.intra_op_num_threads = int(os.environ.get("MODEL_THREADS", "1"))
        o.inter_op_num_threads = 1
        o.enable_cpu_mem_arena = False          # lower memory use
        self.net = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.names = ast.literal_eval(self.net.get_modelmeta().custom_metadata_map["names"])

    def find(self, img, conf=0.1, size=480, overlap=0.5):
        """Returns (x1, y1, x2, y2, class number, confidence) for each object found."""
        h, w = img.shape[:2]
        k = size / max(h, w)
        nw, nh = round(w * k), round(h * k)
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if k != 1 else img
        px, py = (-nw % 32) / 2, (-nh % 32) / 2     # pad to a multiple of 32
        left, top = round(px - .1), round(py - .1)
        small = cv2.copyMakeBorder(small, top, round(py + .1), left, round(px + .1),
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = small[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.net.run(None, {self.net.get_inputs()[0].name: np.ascontiguousarray(x)})[0][0].T
        scores, cls = out[:, 4:].max(1), out[:, 4:].argmax(1)
        keep = scores > conf
        b, scores, cls = out[keep, :4], scores[keep], cls[keep]
        if not len(b):
            return []
        xy = b[:, :2] - b[:, 2:] / 2
        found = []
        for i in np.array(cv2.dnn.NMSBoxes(np.hstack([xy, b[:, 2:]]).tolist(), scores.tolist(),
                                           conf, overlap)).flatten():
            x1, y1 = (xy[i] - (left, top)) / k
            x2, y2 = (xy[i] + b[i, 2:] - (left, top)) / k
            found.append((max(0., float(x1)), max(0., float(y1)), min(float(w), float(x2)),
                          min(float(h), float(y2)), int(cls[i]), float(scores[i])))
        return found
