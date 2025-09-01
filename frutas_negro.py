import torch
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import time

# Cargar modelo YOLOv5 preentrenado
yolo_model = torch.hub.load('ultralytics/yolov5', 'yolov5s', force_reload=True)

# Cargar modelo de calidad
quality_model = load_model('fruit_quality_model4.h5')

# Clases del modelo de calidad
CLASSES = [
    'Apple_Good', 'Apple_Bad',
    'Banana_Good', 'Banana_Bad',
    'Orange_Good', 'Orange_Bad',
    'Guava_Good', 'Guava_Bad',
    'Lime_Good', 'Lime_Bad',
    'Pomegranate_Good', 'Pomegranate_Bad'
]

# Mapeo para filtrar clases por fruta detectada
FRUIT_TO_QUALITY_CLASSES = {
    'apple': ['Apple_Good', 'Apple_Bad'],
    'banana': ['Banana_Good', 'Banana_Bad'],
    'orange': ['Orange_Good', 'Orange_Bad'],
    'guava': ['Guava_Good', 'Guava_Bad'],
    'lime': ['Lime_Good', 'Lime_Bad'],
    'pomegranate': ['Pomegranate_Good', 'Pomegranate_Bad']
}

# Configuración de la cámara
cap = cv2.VideoCapture(0)  # 0 para cámara predeterminada
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Variables para control de FPS
prev_time = 0
fps = 0

def preprocess_image(cropped_img):
    """Preprocesa la imagen para el modelo de calidad"""
    # Convertir BGR (OpenCV) a RGB
    rgb_img = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
    # Redimensionar y normalizar
    resized = cv2.resize(rgb_img, (150, 150))
    input_img = img_to_array(resized) / 255.0
    return np.expand_dims(input_img, axis=0)

def predict_quality(cropped_img, fruit_type):
    """Predice la calidad de la fruta detectada"""
    if fruit_type not in FRUIT_TO_QUALITY_CLASSES:
        return None
    
    input_img = preprocess_image(cropped_img)
    valid_classes = FRUIT_TO_QUALITY_CLASSES[fruit_type]
    valid_indices = [CLASSES.index(c) for c in valid_classes]
    
    preds = quality_model.predict(input_img, verbose=0)[0]
    filtered_preds = [preds[i] for i in valid_indices]
    best_idx = np.argmax(filtered_preds)
    
    return valid_classes[best_idx].split('_')[1]

def draw_info(frame, x1, y1, x2, y2, fruit_type, quality, confidence):
    """Dibuja la información de detección en el frame"""
    # Dibujar bounding box
    color = (0, 255, 0) if quality == 'Good' else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Texto informativo
    label = f"{fruit_type.capitalize()}: {quality} ({confidence:.2f})"
    cv2.putText(frame, label, (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    return frame

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convertir frame para YOLO (OpenCV BGR to RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Detección con YOLO
    results = yolo_model(rgb_frame)
    detections = results.pandas().xyxy[0]
    
    # Procesar cada detección
    for i, det in detections.iterrows():
        label = det['name'].lower()
        confidence = det['confidence']
        
        # Filtrar por confianza mínima
        if confidence < 0.5:
            continue
            
        x1, y1, x2, y2 = map(int, [det['xmin'], det['ymin'], det['xmax'], det['ymax']])
        
        # Asegurar que las coordenadas están dentro del frame
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w-1, x2), min(h-1, y2)
        
        # Recortar región de interés
        cropped = frame[y1:y2, x1:x2]
        if cropped.size == 0:
            continue
            
        # Predecir calidad
        quality = predict_quality(cropped, label)
        if quality:
            # Dibujar resultados
            frame = draw_info(frame, x1, y1, x2, y2, label, quality, confidence)
    
    # Calcular y mostrar FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Mostrar frame
    cv2.imshow('Fruit Quality Detection', frame)
    
    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()