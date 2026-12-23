import cv2
import  numpy as np

# TODO: 배운 기술(이미지 전처리, 특징 추출)을 활용하여 실시간으로 객체를 검출
# TODO: 각 프레임 이미지를 전처리# 
# TODO: Color Segmentation으로 Binary Mask 생성
# TODO: Morphological Operation을 적용하여 객체 영역 추출
# TODO: 객체의 중심과 반지름을 구해 프레임 위에 overlay

# 초록 LAB lower/upper range
green_lower = np.array([30, 60, 90], dtype=np.uint8)
green_upper = np.array([230, 115, 180], dtype=np.uint8)

kernel = cv2.getsStructuringElement(cv2.MORPH_ELLIPSE, (5,5))


pipeline = (
     "nvarguscamerasrc sensor-id=0 ! "
     "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
     "nvvidconv ! "
     "video/x-raw, format=BGRx ! "
     "videoconvert ! "
     "video/x-raw, format=BGR ! "
     "queue leaky=downstream max-size-buffers=1 ! "
     "appsink drop=true max-buffers=1 sync=false"
 )

cap = cv2.VideoCapture(pipeline,cv2.CAP_GSTREAMER)
print("isOpened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    blur = cv2.GaussianBlur(frame, (7,7),0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, interations = 2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, interations = 3)

    contours, _= cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
if len(contours) > 0:
    largest_contour = max (contours, key=cv2.contourArea)
    (x,y), radius = cv2.minEnclosingCircle(largest_contour)
    center = (int(x), int(y))    
    radius = int(radius)

        cv2.circle(frame,center,radius,(255,0,0),3)
        cv2.circle(frame, center,5,(255,0,0),-1)

    cv2.imshow("Object Detection", frame)

cap.release()
cv2.destroyALLWindows()