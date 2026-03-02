from flask import Flask, render_template, Response
import cv2
from cvzone.ClassificationModule import Classifier
import sign_model
from cvzone.HandTrackingModule import HandDetector

# --- START: GLOBAL INITIALIZATION (Model loaded ONCE) ---
# NOTE: Ensure these absolute paths are correct for your system!
MODEL_PATH = "C:/Users/ibuku/Downloads/MYSIGNLANGAPPWORK/SignLangApp-main/model/TESTWITH643_2.h5"
LABELS_PATH = "C:/Users/ibuku/Downloads/MYSIGNLANGAPPWORK/SignLangApp-main/model/labels.txt"

print("Loading Hand Detector and CNN Model...")

# 1. Initialize HandDetector globally
GLOBAL_DETECTOR = HandDetector(maxHands=1, detectionCon=0.7)

# 2. Initialize Classifier globally (loads the .h5 file)
GLOBAL_CLASSIFIER = Classifier(MODEL_PATH, LABELS_PATH)

print("Models loaded successfully.")
# --- END: GLOBAL INITIALIZATION ---

# Global variables for camera state
camera_running = False
camera = None # Initialize camera as None initially
app = Flask(__name__)


@app.route("/")
def home():
  return render_template('home.html')

@app.route("/choose-level")
def choose_level():
  return render_template('levels.html')

@app.route("/text-to-asl")
def text_toASL():
  return render_template('text-to-asl.html')

@app.route("/about")
def about():
  return render_template('about.html')

@app.route("/level-one")
def level_one():
     return render_template('level-one.html')

@app.route("/level-two")
def level_two():
     return render_template('level-two.html')


def set_camera_resolution(cap, width, height):
    """Sets the camera capture resolution and prints the actual resolution."""
    # OPTIMIZATION: Set desired low resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Check what resolution the camera actually set
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Requested resolution: {width}x{height}, Actual resolution: {actual_width}x{actual_height}")
    if actual_width != width or actual_height != height:
        print("Warning: Camera could not set the desired resolution. Using default or closest supported resolution.")


def easy_mode():
    global camera_running, camera
    
    detector = GLOBAL_DETECTOR
    classifier = GLOBAL_CLASSIFIER

    if camera is None or not camera.isOpened():
        print("Camera is not initialized or opened. Cannot start easy_mode feed.")
        return

    # Fetching width/height only needs to be done once per stream start
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    while camera_running:
        success, img = camera.read()
        
        if not success:
            break  
        
        try:
            # PASS THE DETECTOR: Now passing the GLOBAL_DETECTOR into sign_model
            imgOutput, score = sign_model.easy_mode(width, height, img, classifier, detector)
            
        except cv2.error as e:
            # Continue the loop if a frame read/process error occurs
            continue

        try:
            # OPTIMIZATION: Use JPEG encoding for faster streaming
            ret, buffer = cv2.imencode('.jpg', imgOutput, [cv2.IMWRITE_JPEG_QUALITY, 70]) # 70% quality is a good compromise
            if ret:
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        except Exception as e:
            # Handle encoding or yield errors
            print(f"Error during frame encoding/yield: {e}")
            pass

            
@app.route("/video_feed_l1")
def video_feed_l1():
    return Response(easy_mode(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/start_camera_l1")
def start_camera_l1():
    global camera_running, camera
    if not camera_running:
        # Release existing camera if it was somehow left open
        if camera is not None:
             camera.release()
        camera = cv2.VideoCapture(0)
        # OPTIMIZATION: Set a lower resolution (640x480 is standard and efficient)
        set_camera_resolution(camera, 640, 480) 
        camera_running = True
        return "Camera started"
    return "Camera already running"


@app.route("/stop_camera_l1")
def stop_camera_l1():
    global camera_running, camera
    if camera_running:
        camera_running = False
        if camera is not None:
             camera.release()
             camera = None
        return "Camera stopped"
    return "Camera already stopped"

def hard_mode():
    global camera_running, camera
    
    detector = GLOBAL_DETECTOR
    classifier = GLOBAL_CLASSIFIER

    if camera is None or not camera.isOpened():
        print("Camera is not initialized or opened. Cannot start hard_mode feed.")
        return
        
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    while camera_running:
        success, img = camera.read()
        
        if not success:
            break   
        
        try:
            # PASS THE DETECTOR: Now passing the GLOBAL_DETECTOR into sign_model
            imgOutput, score = sign_model.hard_mode(width, height, img, classifier, detector)
            
        except cv2.error as e:
            continue
            
        try:
            # OPTIMIZATION: Use JPEG encoding for faster streaming
            ret, buffer = cv2.imencode('.jpg', imgOutput, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ret:
                    frame = buffer.tobytes()
                    yield (b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        except Exception as e:
            print(f"Error during frame encoding/yield: {e}")
            pass

@app.route('/video_feed_l2')
def video_feed_l2():
    return Response(hard_mode(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/start_camera_l2")
def start_camera_l2():
    global camera_running, camera
    if not camera_running:
        if camera is not None:
             camera.release()
        camera = cv2.VideoCapture(0)
        # OPTIMIZATION: Set a lower resolution (640x480 is standard and efficient)
        set_camera_resolution(camera, 640, 480) 
        camera_running = True
        return "Camera started"
    return "Camera already running"


@app.route("/stop_camera_l2")
def stop_camera_l2():
    global camera_running, camera
    if camera_running:
        camera_running = False
        if camera is not None:
             camera.release()
             camera = None
        return "Camera stopped"
    return "Camera already stopped"


if __name__ == "__main__":
    app.run(host='0.0.0.0', debug=True)