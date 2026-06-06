import os
import subprocess

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import cv2
import json
import torch
import time
import mediapipe as mp
import numpy as np
from torchvision import transforms
from model import mobilenet_v3_large
import pyautogui
from PIL import Image, ImageDraw, ImageFont
import ctypes

# ====================== 配置 ======================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CONFIDENCE_THRESHOLD = 0.85

# ========== 你要的延时配置（完全按要求） ==========
HAND_PADDING = 30
SLIDE_THRESHOLD = 60
SLIDE_COOLDOWN = 0.5               # PPT滑动冷却 0.5秒
GESTURE_COOLDOWN = 3.0             # 手势功能冷却 3秒
SLIDE_RESET_DELAY = 1.0            # 滑动后强制1秒重置手部位置

# 界面
UI_COLORS = {
    "primary": (46, 204, 113),
    "secondary": (52, 152, 219),
    "warning": (231, 76, 60),
    "bg_panel": (0, 0, 0, 0.6),
    "text": (255, 255, 255)
}

FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
FONT_SMALL = ImageFont.truetype(FONT_PATH, 24)
FONT_MEDIUM = ImageFont.truetype(FONT_PATH, 32)
PANEL_PADDING = 15

# 应用路径
APP_PATHS = {
    "call": "D:\\Weixin\\Weixin.exe",
    "two_up": "D:\\QQ\\QQ.exe",
    "palm": "notepad.exe"
}
OPENED_APPS = set()

# 音量
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# 🔥 修复：正确参数名 static_image_mode
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ====================== 模型 ======================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.224,0.224,0.225])
])

with open("class_indices.json", "r", encoding="utf-8") as f:
    class_dict = json.load(f)

num_classes = len(class_dict)
model = mobilenet_v3_large(num_classes=num_classes)
model.load_state_dict(torch.load("MobileNetV3_large.pth", map_location=DEVICE, weights_only=True))
model.eval().to(DEVICE)

# ====================== 函数 ======================
def predict(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        prob = torch.softmax(output,1)
        idx = prob.argmax(1).item()
        conf = prob[0][idx].item()
    return str(class_dict.get(str(idx),"未知手势")), conf

def set_top(window_name):
    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    hwnd = ctypes.windll.user32.FindWindowW(None, window_name)
    if hwnd:
        ctypes.windll.user32.SetWindowPos(hwnd, -1,0,0,0,0,0x0001|0x0002)

def draw_panel(frame,x,y,w,h,c):
    ov = frame.copy()
    cv2.rectangle(ov,(x,y),(x+w,y+h),c[:3],-1)
    cv2.addWeighted(ov,c[3],frame,1-c[3],0,frame)
    return frame

def draw_cn(frame,text,pos,font,color):
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    ImageDraw.Draw(pil).text(pos,text,font=font,fill=color)
    return cv2.cvtColor(np.array(pil),cv2.COLOR_RGB2BGR)

def launch(app):
    if app in OPENED_APPS: return f"✅ {app}已打开"
    p = APP_PATHS.get(app)
    if not p: return "❌ 无路径"
    try:
        subprocess.Popen(p, creationflags=subprocess.CREATE_NO_WINDOW)
        OPENED_APPS.add(app)
        return f"✅ 打开 {app}"
    except:
        return f"❌ 打开失败"

def vol(up):
    ctypes.windll.user32.keybd_event(VK_VOLUME_UP if up else VK_VOLUME_DOWN,0,0,0)
    time.sleep(0.05)
    ctypes.windll.user32.keybd_event(VK_VOLUME_UP if up else VK_VOLUME_DOWN,0,2,0)
    return "🔊 音量+" if up else "🔉 音量-"

# ====================== 主程序 ======================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

WIN_NAME = "智能手势控制"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME,1280,720)
set_top(WIN_NAME)

# 延时控制
trajectory = []
last_gesture_time = 0
last_slide_time = 0
last_slide_end_time = 0
action = "等待手势..."

while True:
    ret,frame = cap.read()
    if not ret: break
    frame = cv2.flip(frame,1)
    gesture = "未知手势"
    conf = 0.0
    slide_state = "就绪"
    slide_col = UI_COLORS["primary"]
    now = time.time()
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    if res.multi_hand_landmarks:
        for hl in res.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hl, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )
            hh, ww = frame.shape[:2]
            xs = [m.x*ww for m in hl.landmark]
            ys = [m.y*hh for m in hl.landmark]
            x1 = max(0, int(min(xs)) - 20)
            y1 = max(0, int(min(ys)) - 20)
            x2 = min(ww, int(max(xs)) + 20)
            y2 = min(hh, int(max(ys)) + 20)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

            # 滑动后强制1秒清空轨迹
            if now - last_slide_end_time < SLIDE_RESET_DELAY:
                trajectory = []
            else:
                trajectory.append((cx, cy))
                if len(trajectory) > 10:
                    trajectory.pop(0)

            # 手势识别
            gesture, conf = predict(frame[y1:y2, x1:x2])
            if conf < 0.85:
                gesture = "未知手势"

            # 手势功能冷却 3秒
            if now - last_gesture_time >= GESTURE_COOLDOWN:
                if gesture == "call":
                    action = launch("call")
                    last_gesture_time = now
                elif gesture == "two_up":
                    action = launch("two_up")
                    last_gesture_time = now
                elif gesture == "palm":
                    action = launch("palm")
                    last_gesture_time = now
                elif gesture == "like":
                    action = vol(True)
                    last_gesture_time = now
                elif gesture == "fist":
                    action = vol(False)
                    last_gesture_time = now
                elif gesture == "ok":
                    pyautogui.press("enter")
                    action = "✅ 确认"
                    last_gesture_time = now
                elif gesture == "stop":
                    pyautogui.press("esc")
                    action = "❌ 取消"
                    last_gesture_time = now
                elif gesture == "peace":
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            # PPT 滑动 0.5秒冷却
            if len(trajectory) >=5 and now - last_slide_time > SLIDE_COOLDOWN:
                dx = trajectory[-1][0] - trajectory[0][0]
                if dx > SLIDE_THRESHOLD:
                    pyautogui.press("right")
                    last_slide_time = now
                    last_slide_end_time = now
                    trajectory = []
                    slide_state = "下一页"
                elif dx < -SLIDE_THRESHOLD:
                    pyautogui.press("left")
                    last_slide_time = now
                    last_slide_end_time = now
                    trajectory = []
                    slide_state = "上一页"

    # UI
    frame = draw_panel(frame,15,15,430,240,UI_COLORS["bg_panel"])
    frame = draw_cn(frame,f"手势: {gesture}",(30,50),FONT_MEDIUM,UI_COLORS["primary"] if gesture!="未知手势" else UI_COLORS["warning"])
    frame = draw_cn(frame,f"置信度: {conf:.2f}",(30,100),FONT_SMALL,UI_COLORS["text"])
    frame = draw_cn(frame,f"状态: {action}",(30,150),FONT_SMALL,(0,255,255))
    frame = draw_cn(frame,f"PPT: {slide_state}",(30,200),FONT_SMALL,slide_col)

    cv2.imshow(WIN_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()