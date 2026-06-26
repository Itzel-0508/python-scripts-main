import cv2
import numpy as np
import mediapipe as mp

# Inicializamos MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.9) #eran 2 pero cambie a 1
mp_draw = mp.solutions.drawing_utils

# Capturamos video de la webcam
cap = cv2.VideoCapture(0)
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# Variables para almacenar la posición anterior del dedo
prev_x, prev_y = 0, 0

# Color inicial del trazo: rojo
#draw_color = (0, 0, 255) ASI ESTABA ANTES
draw_color = (147, 20, 255)  #Ahora es rosa

#colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)] ASI ESTABA ANTES
colors = [(147, 20, 255), (255, 191, 0), (0, 255, 255)] #rosa, amarillo y celeste

# Función para contar cuántos dedos están levantados
def count_fingers(landmarks):
    tips = [8, 12, 16, 20]
    fingers = []
    for tip in tips:
        fingers.append(landmarks[tip].y < landmarks[tip - 2].y)
    return sum(fingers)

# Función para dibujar un corazón

def draw_heart(canvas, cx, cy, color, size=20):
    # Dos círculos arriba
    cv2.circle(canvas, (cx - size//2, cy - size//2), size//2, color, -1) #circulo izquierdo
    cv2.circle(canvas, (cx + size//2, cy - size//2), size//2, color, -1) #circulo derecho
    # Triángulo abajo
    pts = np.array([
        [cx - size, cy - size//2], # vertices del triangulo
        [cx + size, cy - size//2],
        [cx, cy + size]
    ], np.int32)
    cv2.fillPoly(canvas, [pts], color)

# Bucle principal
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    frame_copy = frame.copy()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            h, w, _ = frame.shape
            cx, cy = int(lm[8].x * w), int(lm[8].y * h)

            finger_count = count_fingers(lm)

            if finger_count == 4:
                canvas = np.zeros_like(canvas)  # Borra el lienzo

            if finger_count == 2:
                draw_color = colors[(colors.index(draw_color) + 1) % len(colors)] # Cambia color

            if finger_count == 1:
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = cx, cy

                draw_heart(canvas, cx, cy, draw_color, size=10) # este fue el agregado para dibujar corazones en vez de lineas

                prev_x, prev_y = cx, cy
            else:
                prev_x, prev_y = 0, 0

            mp_draw.draw_landmarks(frame_copy, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    combined = cv2.addWeighted(frame_copy, 0.5, canvas, 0.5, 0) # antes 0.5 y 0.5 que es  transparencia del dibujo y la camara
    
    cv2.imshow("Air Drawing Paint App", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()