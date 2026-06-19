import cv2
import numpy as np

w, h = 800, 600
print("==========================================================")
print("  LAUNCHING TACTICAL COCKPIT VIEW: MOUNTAIN VALLEY DECK   ")
print("  Controls: W/S (Forward/Backward - Deep Zoom)            ")
print("            A/D (Lateral Slide Left/Right)                ")
print("            Up/Down Arrows (Climb/Descend Altitude)       ")
print("            Spacebar (Cycle Weather Modes) | Q (Quit)     ")
print("==========================================================")

# Initial 3D Spatial Vectors
# drone_y acts as our forward/backward movement (deep zoom)
drone_x, drone_y, drone_z = 0.0, 0.0, -12.0 
weather_modes = ["Clear", "Fog", "Rain", "LowLight"]
w_idx = 0

# Distinct Mountain Profiles placed at different depths in the world matrix
# Format: [X_world, Y_world_distance, Width, Height, Color_BGR]
world_mountains = [
    [-350, 800, 1000, 450, (95, 85, 75)],   # Mountain A (Deep Background)
    [400, 600, 900, 400, (85, 75, 65)],    # Mountain B (Mid Background)
    [-150, 400, 650, 350, (115, 105, 95)],  # Mountain C (Mid-ground Ridge)
    [200, 200, 500, 300, (135, 120, 105)]   # Mountain D (Close Foreground Peak)
]

while True:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Calculate Horizon line modulated by altitude altitude (Z)
    horizon_y = int(250 - drone_z * 8)
    
    # Draw Sky and Ground Canvas
    cv2.rectangle(img, (0, 0), (w, max(0, horizon_y)), (225, 175, 135), -1)
    cv2.rectangle(img, (0, max(0, horizon_y)), (w, h), (35, 45, 30), -1)
    
    # Project 3D Mountain Space onto 2D FPV Screen Matrix using True Depth Perspective
    for i, mnt in enumerate(world_mountains):
        # Calculate relative distance from drone camera to mountain surface
        relative_distance = mnt[1] - drone_y
        
        # If we fly completely past a mountain, don't render it
        if relative_distance <= 10:
            continue
            
        # 3D Depth Scale Factor: Objects get exponentially bigger as relative_distance shrinks (Zoom Effect)
        scale = 300.0 / relative_distance
        
        # Calculate screen horizontal center with lateral parallax offsets
        rel_x = mnt[0] - drone_x
        screen_x = int(400 + rel_x * scale)
        
        # Project dimensions using 3D perspective depth rules
        peak_y = int(horizon_y - (mnt[3] * scale))
        base_w = int(mnt[2] * scale)
        
        # Construct the Mountain Triangle coordinate set
        pt1 = (screen_x, max(0, peak_y))
        pt2 = (int(screen_x - base_w // 1.5), horizon_y + 200)
        pt3 = (int(screen_x + base_w // 1.5), horizon_y + 200)
        
        # Render mountain layer silhouette
        cv2.drawContours(img, [np.array([pt1, pt2, pt3])], 0, mnt[4], -1)
        
        # Overlay Computer Vision Feature Anchor Hooks on foreground targets
        if relative_distance < 500 and 0 < screen_x < w:
            cv2.circle(img, pt1, 8, (0, 255, 0), 2)
            cv2.putText(img, f"ANCHOR_DIST: {int(relative_distance)}m", (pt1[0] - 60, pt1[1] - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # Inject Active Environmental Noise Arrays
    active_w = weather_modes[w_idx]
    if active_w == "Fog":
        img = cv2.addWeighted(img, 0.22, np.full(img.shape, 212, dtype=np.uint8), 0.78, 0)
    elif active_w == "Rain":
        img = cv2.addWeighted(img, 0.75, np.zeros(img.shape, dtype=np.uint8), 0.25, 0)
        for _ in range(90):
            rx, ry = np.random.randint(0, w), np.random.randint(0, h)
            cv2.line(img, (rx, ry), (rx - 4, ry + 16), (185, 195, 195), 1)
    elif active_w == "LowLight":
        img = cv2.multiply(img, np.array([0.15, 0.15, 0.15, 1.0]))

    # Draw Core Tactical HUD Instrumentation Overlay
    cv2.rectangle(img, (15, 15), (430, 140), (0, 0, 0), -1)
    cv2.rectangle(img, (15, 15), (430, 140), (0, 255, 0), 2)
    cv2.putText(img, f"FPV PAYLOAD TELEMETRY: X:{drone_x:.1f} Y:{drone_y:.1f} Alt Z:{abs(drone_z):.1f}", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(img, f"COMMS VECTOR DATA: UNREACHABLE (JAMMING)", (30, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 2)
    cv2.putText(img, f"ENVIRONMENT STATE CONFIG: {active_w.upper()}", (30, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    cv2.putText(img, "ONBOARD VISION PERCEPTION: ACTIVE Homing", (30, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)

    cv2.imshow("Custom Autonomous Vision Simulator", img)
    
    # Catch Active Cockpit Key Commands
    key = cv2.waitKey(25) & 0xFF
    if key == ord('q'): break
    elif key == ord('w'): drone_y += 8.0   # Fly FORWARD into the valley (Zoom In Effect!)
    elif key == ord('s'): drone_y -= 8.0   # Fly BACKWARD (Zoom Out!)
    elif key == ord('a'): drone_x -= 4.0   # Strafe Left
    elif key == ord('d'): drone_x += 4.0   # Strafe Right
    elif key == 2490368:  drone_z -= 0.3   # Arrow Key Up: Climb Altitude
    elif key == 2621440:  drone_z += 0.3   # Arrow Key Down: Drop Altitude
    elif key == ord(' '): w_idx = (w_idx + 1) % len(weather_modes)

cv2.destroyAllWindows()
