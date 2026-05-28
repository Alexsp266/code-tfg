import asyncio
import airsim
import numpy as np
import cv2
import pygame
import threading
import time
from mavsdk import System
from mavsdk.offboard import VelocityBodyYawspeed
from pynput import keyboard
from ultralytics import YOLO

# --- CONFIGURACIÓN ---
CONNECTION_STRING = "udp://:14540" 
SPEED = 3.0        
CLIMB_SPEED = 2.0 
YAW_RATE = 50.0   
SAFE_DISTANCE = 4.5  
MODEL_PATH = "yolo26n.pt" 
VEHICLE_NAME = "PX4"
CAMERA_NAME = "front_center"
LIDAR_NAME = "LidarFront" 

class DroneController:
    def __init__(self):
        self.drone = System()
        self.cmd_vel = [0.0, 0.0, 0.0, 0.0] # [Pitch, Roll, Climb, Yaw]
        self.running = True
        self.mode = "KEYBOARD"
        self.show_camera = False 
        
        # Teclas presionadas actualmente
        self.pressed_keys = set()
        
        self.blocks = {"FRONT": False, "BACK": False, "LEFT": False, "RIGHT": False}
        
        pygame.init()
        pygame.joystick.init()
        self.joystick = None
        if pygame.joystick.get_count() > 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        
        try:
            self.model = YOLO(MODEL_PATH)
        except:
            self.model = None

    async def connect(self):
        print("Conectando a PX4...")
        await self.drone.connect(system_address=CONNECTION_STRING)
        async for state in self.drone.core.connection_state():
            if state.is_connected:
                print("✅ Conectado")
                break

    def vision_thread_func(self):
        cv_client = airsim.MultirotorClient()
        cv_client.confirmConnection()
        while self.running:
            if not self.show_camera:
                cv2.destroyAllWindows()
                time.sleep(0.2)
                continue
            try:
                responses = cv_client.simGetImages([
                    airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Scene, False, True)
                ], vehicle_name=VEHICLE_NAME)
                
                if responses and len(responses[0].image_data_uint8) > 0:
                    img1d = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8)
                    frame = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
                    if frame is not None:
                        if self.model:
                            results = self.model.predict(frame, conf=0.35, verbose=False, imgsz=320)
                            frame = results[0].plot()
                        
                        for i, (dir, blocked) in enumerate(self.blocks.items()):
                            color = (0, 0, 255) if blocked else (0, 255, 0)
                            cv2.putText(frame, f"{dir}: {'BLOQUEADO' if blocked else 'OK'}", 
                                        (10, 30 + (i*20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                        cv2.imshow("VISTA DRON - IA Y LIDAR", frame)
                        cv2.waitKey(1)
            except: pass

    async def lidar_task(self):
        while self.running:
            try:
                lidar_data = self.client.getLidarData(lidar_name=LIDAR_NAME, vehicle_name=VEHICLE_NAME)
                new_blocks = {"FRONT": False, "BACK": False, "LEFT": False, "RIGHT": False}
                
                if len(lidar_data.point_cloud) >= 3:
                    points = np.array(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
                    mask = (points[:, 2] > -1.2) & (points[:, 2] < 1.2)
                    relevant_points = points[mask]

                    for p in relevant_points:
                        dist = np.linalg.norm(p)
                        if dist < SAFE_DISTANCE:
                            x, y = p[0], p[1]
                            if x > 0.5: new_blocks["FRONT"] = True
                            elif x < -0.5: new_blocks["BACK"] = True
                            if y > 0.5: new_blocks["RIGHT"] = True
                            elif y < -0.5: new_blocks["LEFT"] = True
                
                self.blocks = new_blocks
            except: pass
            await asyncio.sleep(0.05)

    async def keyboard_logic_task(self):
        """Calcula la velocidad basada en teclas y aplica el filtro LiDAR"""
        while self.running:
            if self.mode == "KEYBOARD":
                pitch = 0.0
                roll = 0.0
                climb = 0.0
                yaw = 0.0

                # WASD - Movimiento Horizontal
                if 'w' in self.pressed_keys: pitch += SPEED
                if 's' in self.pressed_keys: pitch -= SPEED
                if 'd' in self.pressed_keys: roll += SPEED
                if 'a' in self.pressed_keys: roll -= SPEED

                # Flechas - Altura y Rotación
                if keyboard.Key.up in self.pressed_keys: climb = -CLIMB_SPEED # Negativo sube en NED
                if keyboard.Key.down in self.pressed_keys: climb = CLIMB_SPEED
                if keyboard.Key.right in self.pressed_keys: yaw = YAW_RATE
                if keyboard.Key.left in self.pressed_keys: yaw = -YAW_RATE

                # --- FILTRO DE SEGURIDAD LIDAR ---
                if pitch > 0 and self.blocks["FRONT"]: pitch = 0.0
                if pitch < 0 and self.blocks["BACK"]: pitch = 0.0
                if roll > 0 and self.blocks["RIGHT"]: roll = 0.0
                if roll < -0 and self.blocks["LEFT"]: roll = 0.0

                self.cmd_vel = [pitch, roll, climb, yaw]
            
            await asyncio.sleep(0.02)

    async def joystick_task(self):
        while self.running:
            if self.mode == "JOYSTICK" and self.joystick:
                pygame.event.pump()
                target_pitch = -self.joystick.get_axis(1) * SPEED 
                target_roll = self.joystick.get_axis(0) * SPEED   
                
                if target_pitch > 0 and self.blocks["FRONT"]: target_pitch = 0.0
                if target_pitch < 0 and self.blocks["BACK"]: target_pitch = 0.0
                if target_roll > 0 and self.blocks["RIGHT"]: target_roll = 0.0
                if target_roll < 0 and self.blocks["LEFT"]: target_roll = 0.0
                
                yaw = self.joystick.get_axis(2) * YAW_RATE
                climb = 0.0
                if self.joystick.get_button(10): climb = -CLIMB_SPEED
                elif self.joystick.get_button(9): climb = CLIMB_SPEED

                self.cmd_vel = [target_pitch, target_roll, climb, yaw]
            await asyncio.sleep(0.01)

    async def control_task(self):
        while self.running:
            try:
                await self.drone.offboard.set_velocity_body(
                    VelocityBodyYawspeed(self.cmd_vel[0], self.cmd_vel[1], self.cmd_vel[2], self.cmd_vel[3])
                )
            except: pass
            await asyncio.sleep(0.02)

    async def run(self):
        await self.connect()
        print("--- Despegando ---")
        try:
            await self.drone.action.arm()
            await self.drone.action.takeoff()
            await asyncio.sleep(5)
            await self.drone.offboard.set_velocity_body(VelocityBodyYawspeed(0, 0, 0, 0))
            await self.drone.offboard.start()
        except: return

        threading.Thread(target=self.vision_thread_func, daemon=True).start()
        
        # Listener de teclado completo
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()

        print("\nCONTROLES TECLADO:")
        print("W/S: Adelante/Atras | A/D: Izquierda/Derecha")
        print("Flechas Arriba/Abajo: Subir/Bajar")
        print("Flechas Izq/Der: Rotar")
        print("N: IA ON/OFF | M: Cambiar Modo | ENTER: Aterrizar\n")

        await asyncio.gather(self.control_task(), self.joystick_task(), self.lidar_task(), self.keyboard_logic_task())

        print("--- Aterrizando ---")
        self.running = False
        await self.drone.action.land()

    def on_press(self, key):
        try:
            if hasattr(key, 'char') and key.char is not None:
                k = key.char.lower()
                self.pressed_keys.add(k)
                if k == 'n':
                    self.show_camera = not self.show_camera
                elif k == 'm':
                    self.mode = "JOYSTICK" if self.mode == "KEYBOARD" else "KEYBOARD"
                    print(f">> Modo: {self.mode}")
            else:
                self.pressed_keys.add(key)
                if key == keyboard.Key.enter: 
                    self.running = False
        except: pass

    def on_release(self, key):
        try:
            if hasattr(key, 'char') and key.char is not None:
                self.pressed_keys.discard(key.char.lower())
            else:
                self.pressed_keys.discard(key)
        except: pass

if __name__ == "__main__":
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(DroneController().run())
    except KeyboardInterrupt: pass