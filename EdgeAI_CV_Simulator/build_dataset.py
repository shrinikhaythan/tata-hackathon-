import os
import cv2
import numpy as np
import random

base_dir = "drone_dataset/train/images"
os.makedirs(base_dir, exist_ok=True)

NUM_WAYPOINTS = 1300  
WEATHER_MODES = ["Clear", "Fog", "Rain", "LowLight"]
w, h = 640, 480

print(f"Launching Mountain Dataset Engine: Compiling {NUM_WAYPOINTS * len(WEATHER_MODES)} items...")

random.seed(42)
for wp in range(NUM_WAYPOINTS):
    pos_x = random.uniform(-50, 50)
    pos_y = random.uniform(-50, 50)
    pos_z = random.uniform(-25, -5)
    
    # Randomize dimensions of a target mountain peak feature cluster
    m_width = random.randint(300, 600)
    m_height = random.randint(200, 400)
    m_center_x = int(320 + pos_x * 8 + random.randint(-15, 15))
    
    for weather in WEATHER_MODES:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Render Sky
        for row in range(h):
            cf = row / h
            img[row, :] = [int(235 - (cf*35)), int(185 - (cf*25)), int(145 - (cf*15))]
            
        horizon_y = int(260 + pos_z * 3)
        cv2.rectangle(img, (0, horizon_y), (w, h), (35, 45, 30), -1) # Ground
        
        # Project Mountain Ridge Triangle
        peak_y = int(horizon_y - m_height - (pos_z * 8))
        base_w = int(m_width * (1.0 - (pos_z * 0.02)))
        
        pt1 = (m_center_x, max(0, peak_y))
        pt2 = (m_center_x - base_w//2, horizon_y + 100)
        pt3 = (m_center_x + base_w//2, horizon_y + 100)
        
        # Draw Peak Vector
        cv2.drawContours(img, [np.array([pt1, pt2, pt3])], 0, (110, 100, 90), -1)

        # Apply Atmospheric Noise Matrix
        if weather == "Fog":
            img = cv2.addWeighted(img, 0.25, np.full(img.shape, 210, dtype=np.uint8), 0.75, 0)
        elif weather == "Rain":
            img = cv2.addWeighted(img, 0.7, np.zeros(img.shape, dtype=np.uint8), 0.3, 0)
            for _ in range(120):
                rx, ry = random.randint(0, w), random.randint(0, h)
                cv2.line(img, (rx, ry), (rx - 4, ry + 14), (190, 195, 195), 1)
        elif weather == "LowLight":
            img = cv2.multiply(img, np.array([0.15, 0.15, 0.15, 1.0]))

        filename = f"{base_dir}/frame_{wp:04d}_x{int(pos_x)}_y{int(pos_y)}_z{int(pos_z)}_{weather}.png"
        cv2.imwrite(filename, img)

print("SUCCESS: Deep learning tactical mountain dataset compiled.")
