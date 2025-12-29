import cv2
from imgui_bundle import immvision, imgui, hello_imgui, implot
from enum import Enum
import time
from numpy.typing import NDArray
import yolov5
import torch
import dlib
import random
from pathlib import Path
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils

# monkey patch torch because yolov5 uses old version
_original_torch_load = torch.load

def patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = patched_torch_load


class AppState(Enum):
    ROCK_PAPER_SCISSOR = 0
    COLORS = 1
    BLINK_DETECTION = 2

def capture_devices()-> dict[int, str]:
    def ask_device(device_id: int)-> tuple[int | None, str | None]:
        cap = cv2.VideoCapture(device_id)
        if cap is not None and cap.read()[0]:
            try:
                backend = cap.getBackendName()
            except cv2.error:
                cap.release()
                return None, None
            cap.release()
            return device_id, backend
        cap.release()
        return None, None

    devices = {}
    for i in range(2, 5):
        i, d = ask_device(i)
        if i is not None:
            devices[i] = d
    return devices


class ColorCircle:
    def __init__(self):
        self.r = 0
        self.g = 0
        self.b = 0
        self.h = 0
        self.s = 0
        self.v = 0
        self.hsv = False
        self.rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)

    def step(self):
        _, self.hsv = imgui.checkbox("HSV", self.hsv)
        u1, u2, u3, u4, u5, u6 = False, False, False, False, False, False
        if self.hsv:
            u1, self.h = imgui.slider_int("Hue", self.h, 0, 179)
            u2, self.s = imgui.slider_int("Saturation", self.s, 0, 255)
            u3, self.v = imgui.slider_int("Value", self.v, 0, 255)
            result = cv2.cvtColor(np.array([self.h, self.s, self.v]).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_HSV2RGB)
            self.r = int(result[0, 0, 0])
            self.g = int(result[0, 0, 1])
            self.b = int(result[0, 0, 2])
        else:
            u4, self.r = imgui.slider_int("Rot", self.r, 0, 255)
            u5, self.g = imgui.slider_int("Grün", self.g, 0, 255)
            u6, self.b = imgui.slider_int("Blau", self.b, 0, 255)
        if any([u1, u2, u3, u4, u5, u6]):
            self.rgb[:, :, :] = 0
            self.rgb = cv2.rectangle(self.rgb , (200, 400), (800, 500), (self.r, self.g, self.b), -1)
        imgui.text(f"{self.r} | {self.g} | {self.b}")
        if imgui.button("Reset"):
            self.rgb[:, :, :] = 0
            immvision.image_display("Color", self.rgb, refresh_image=True)
        immvision.image_display("Color", self.rgb, refresh_image=True, show_options_button=True)
        imgui.text(f"{self.rgb[500, 500]}")

class RockPaperScissor:
    def __init__(self):
        self.rock_paper_scissor_model = yolov5.load('uisikdag/taskagitmakas')
        # set model parameters
        self.rock_paper_scissor_model.conf = 0.25  # NMS confidence threshold # type: ignore
        self.rock_paper_scissor_model.iou = 0.45  # NMS IoU threshold #type: ignore
        self.rock_paper_scissor_model.agnostic = False  # NMS class-agnostic # type: ignore
        self.rock_paper_scissor_model.multi_label = False  # NMS multiple labels per box # type: ignore
        self.rock_paper_scissor_model.max_det = 1  # maximum number of detections per image # type: ignore
        self.game_running = False
        self.game_start_counter = 0
        self.last_time = 0
        self.last_detected = False
        self.play_timer = 0
        self.game_started = False
        self.choice = 0
        self.last_prediction = -1
    
    def step(self, camera_frame: NDArray):
        labels = ["paper", "rock", "scissor"]
        results = self.rock_paper_scissor_model(camera_frame, size=640//2)
        predictions = results.pred[0]
        boxes = predictions[:, :4]
        categories = predictions[:, 5]
        if len(boxes) > 0:
            if self.play_timer < 4:
                self.last_prediction = int(categories[0])
                # swap because train label order is paper, rock, scissors and not rock, paper, scisoors
                if self.last_prediction == 1:
                    self.last_prediction = 0
                elif self.last_prediction == 0:
                    self.last_prediction = 1

            x1, y1, x2, y2 = [int(x) for x in boxes[0]]
            camera_frame = cv2.rectangle(camera_frame, (x1, y1), (x2, y2), (255, 0, 0))
            if int(categories[0]) == 1 and not self.game_running:
                if not self.last_detected:
                    self.last_time = time.perf_counter()
                    self.last_detected = True
                self.game_start_counter += (time.perf_counter() - self.last_time)
                self.last_time = time.perf_counter()
                # imgui.push_font(None, 128.0)
                # imgui.text(f"{int(4 - self.game_start_counter):d}")
                camera_frame = cv2.putText(camera_frame, f"{int(4 - self.game_start_counter):d}", ((x1 + x2)//2, (y1 + y2)//2), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 5)
                # imgui.pop_font()
                if self.game_start_counter > 3:
                    self.game_running = True
        else:
            self.last_detected = False
        immvision.image_display_resizable("Camera", camera_frame, refresh_image=True)
        rock = """
     _______
    (____   '---
    (_____)
    (_____)
    (____)
    (___)__.---
    """
        scissors = """
            _______
     ______(____   '---
    (_______   
    (________
        (____)
        (___)__.---

            """
        paper = """
        ___________
     __(_____      '---
    (______
    (_______
    (_______
        (_________.---
    """
        text = [rock, paper, scissors]
        choices = ["STEIN", "PAPIER", "SCHERE"]
        if self.game_running:
            if not self.game_started:
                self.game_started = True
                self.play_timer = 0
                self.last_time = time.perf_counter()
                self.choice = random.choice([0, 1, 2])
            self.play_timer += (time.perf_counter() - self.last_time)
            self.last_time = time.perf_counter()
            if self.play_timer < 3:
                text_intro = ["Schnick!", "Schnack!", "Schnuck!"]
                imgui.push_font(None, 32.0)
                #imgui.text(text_intro[max(2, min(0, int(self.play_timer - 4)))])
                imgui.text(f"{text_intro[min(2, max(0, int(self.play_timer)))]}")
                imgui.pop_font()
            elif self.play_timer > 3:
                imgui.same_line()
                imgui.push_font(None, 32.0)
                imgui.text(text[self.choice])
                imgui.text(f"Ich habe {choices[self.choice]}, du hast {choices[self.last_prediction]}")
                win_condition = (self.choice - self.last_prediction) % 3
                if win_condition == 0:
                    imgui.text("Unentschieden!")
                if win_condition == 1:
                    imgui.text("Ich habe gewonnen!")
                if win_condition == 2:
                    imgui.text("Du hast gewonnen!")
                imgui.pop_font()

            if self.play_timer > 9:
                self.game_running = False
                self.game_started = False
                self.game_start_counter = 0
                self.play_timer = 0
        else:
            imgui.push_font(None, 32.0)
            imgui.text("Zeige mir 3 Sekunden Stein um starten!")
            imgui.pop_font()


def euclidean_dist(a, b): 
    return np.linalg.norm(a - b)

def smile_features(shape, face_width):
    p = shape  # numpy array (68,2)
    mar = euclidean_dist(p[51], p[57]) / euclidean_dist(p[48], p[54])
    corner_elev = ((p[51][1] + p[57][1]) / 2) - ((p[48][1] + p[54][1]) / 2)
    curvature = euclidean_dist(p[48], p[54]) / face_width
    return mar, corner_elev, curvature

def is_smile(mar, elev, curv):
    return not ((curv > 0.12) and (elev < -0.001) and (0.15 <= mar <= 0.55))

class BlinkApp:
    def calculate_EAR(self, eye):
        # calculate the vertical distances
        # euclidean distance is basically 
        # the same when you calculate the
        # hypotenuse in a right triangle
        y1 = dist.euclidean(eye[1], eye[5])
        y2 = dist.euclidean(eye[2], eye[4])

        # calculate the horizontal distance
        x1 = dist.euclidean(eye[0], eye[3])

        # calculate the EAR
        EAR = (y1+y2) / x1

        return EAR

    def __init__(self):
        # Eye landmarks
        self.L_start, self.L_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        self.R_start, self.R_end = face_utils.FACIAL_LANDMARKS_IDXS['right_eye']
        self.ghost = cv2.imread((Path(__file__).parent/"assets/ghost.png").as_posix(), cv2.IMREAD_COLOR)
        self.ghost = cv2.cvtColor(self.ghost, cv2.COLOR_BGR2RGB)
        self.resized_ghost = self.ghost.copy()

        self.face_model = dlib.get_frontal_face_detector()
        #self.eye_model = cv2.CascadeClassifier(Path(__file__).parent/"models/haarcascade_eye.xml")
        self.landmarks =  dlib.shape_predictor((Path(__file__).parent/"models/shape_predictor_68_face_landmarks.dat").as_posix())
        self.l_eye_x = 0
        self.l_eye_y = 0
        self.r_eye_x = 0
        self.r_eye_y = 0

        self.last_left_frame = None
        self.last_right_frame = None
        self.lear_buffer = []
        self.rear_buffer = []
        self.blink_count = 0
        self.blocked = False
        self.timer = 0.5

        self.ghost_w = 1
        self.ghost_h = 1
        self.track_blinks = False

    def step(self, camera_frame):
        _, self.track_blinks = imgui.checkbox("Blinzeln tracken", self.track_blinks)
        if not self.blocked:
            self.last_time = time.perf_counter()
            self.timer = 0.5
        else:
            self.timer -= (time.perf_counter() - self.last_time)
            self.last_time = time.perf_counter()
            if self.timer < 0:
                self.blocked = False

        faces = self.face_model(camera_frame)
        if len(faces) > 0:
            rect = faces[0]
            x = rect.left()
            y = rect.top()
            w = rect.width()
            h = rect.height()

            landmarks = self.landmarks(camera_frame, rect)
            landmarks = face_utils.shape_to_np(landmarks)

            left_eye = landmarks[self.L_start:self.L_end]
            right_eye = landmarks[self.R_start:self.R_end]
            lear = self.calculate_EAR(left_eye)
            rear = self.calculate_EAR(right_eye)
            self.lear_buffer.append(lear)
            self.rear_buffer.append(rear)
            if len(self.lear_buffer) > 40:
                self.lear_buffer.pop(0)
            if len(self.rear_buffer) > 40:
                self.rear_buffer.pop(0)

            if imgui.collapsing_header("info"):
                implot.begin_plot("ear")
                implot.plot_line("lear", np.array(self.lear_buffer))
                implot.plot_line("rear", np.array(self.rear_buffer))
                implot.end_plot()

            camera_frame = cv2.rectangle(camera_frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            current_lear = np.mean(self.lear_buffer[-3:])
            current_rear = np.mean(self.rear_buffer[-3:])

            prev_lear = np.mean(self.lear_buffer[-6:-3])
            prev_rear = np.mean(self.rear_buffer[-6:-3])
            if self.track_blinks:
                if abs(current_lear - prev_lear) > 0.1 and abs(current_rear - prev_rear) > 0.1 and not self.blocked:
                    self.blink_count += 1
                    self.blocked = True
                    self.ghost_w += 50
                    self.ghost_h += 50
                    if self.ghost_w > 400:
                        self.ghost_w = 1
                    if self.ghost_h > 400:
                        self.ghost_h = 1
                
                self.resized_ghost = cv2.resize(self.ghost, (self.ghost_w, self.ghost_h))
                camera_frame[-self.ghost_h:, -self.ghost_w:, :][self.resized_ghost != 0] = self.resized_ghost[self.resized_ghost != 0]
            camera_gray = cv2.cvtColor(camera_frame, cv2.COLOR_RGB2GRAY)

            mar, corner_elev, curvature = smile_features(landmarks, w)
            if is_smile(mar, corner_elev, curvature):
                immvision.image_display_resizable("Camera", camera_frame, refresh_image=True)
            else:
                immvision.image_display_resizable("Camera", camera_gray, refresh_image=True)

            if self.track_blinks: 
                imgui.push_font(None, 64)
                imgui.text(f"Blinzel Zähler: {self.blink_count}")
                imgui.pop_font()



class CiaoApp:
    def __init__(self):
        self.state = AppState.COLORS
        self.timer = time.perf_counter()
        self.rock_paper_scissor = RockPaperScissor()
        self.colors = ColorCircle()
        self.blink = BlinkApp()
        self.selected = 0

    def __enter__(self):
        # cams = capture_devices()
        # print(cams)
        # time.sleep(1)
        self.capture = cv2.VideoCapture(2)


        return self

    def __exit__(self, a, b, c):
        assert self.capture is not None
        self.capture.release()

    def load_fonts(self):
        pass

    def setup(self):
        immvision.use_rgb_color_order()
        implot.create_context()

    def switch_state(self, new_state: AppState):
        if self.state == new_state:
            return
        self.state = new_state

    def step(self):
        self.timer = time.perf_counter()
        success, frame = self.capture.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.flip(frame, 1)

        _, self.selected = imgui.combo("Game Selection", self.selected, ["SSP", "COLOR", "BLINK"])
        self.switch_state(AppState(self.selected))
        if self.state == AppState.ROCK_PAPER_SCISSOR:
            self.rock_paper_scissor.step(frame)
        elif self.state == AppState.COLORS:
            self.colors.step()
        elif self.state == AppState.BLINK_DETECTION:
            self.blink.step(frame)

    def run(self):
        callbacks = hello_imgui.RunnerCallbacks(self.step, post_init=self.setup, load_additional_fonts=self.load_fonts)
        idling = hello_imgui.FpsIdling(enable_idling=False)
        viewer_params = hello_imgui.AppWindowParams(window_title="CIAO", window_geometry=hello_imgui.WindowGeometry((1920, 1080)))
        window_params = hello_imgui.ImGuiWindowParams(show_status_bar=True)
        self.runner_params = hello_imgui.RunnerParams(callbacks, app_window_params = viewer_params, imgui_window_params=window_params, fps_idling=idling )
        hello_imgui.run(self.runner_params)

def main():
    with CiaoApp() as app:
        app.run()


if __name__ == "__main__":
    main()