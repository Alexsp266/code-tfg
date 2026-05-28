import asyncio
import airsim
import math
import cv2
import numpy as np
import time 
from mavsdk import System
from mavsdk.offboard import (OffboardError, VelocityBodyYawspeed)
from ultralytics import YOLO 

# --- CONFIGURACIÓN ---
CONNECTION_STRING = "udp://:14540" 
CRUISE_SPEED = 3.0      
AVOID_SPEED = 2.0       
CLIMB_SPEED = 2.0       
CLIMB_EXTRA_TIME = 2.0  

SAFE_DISTANCE_CAM = 8.0 
SAFE_DISTANCE_LIDAR = 2.0 
TOLERANCE = 4.0          

# --- CONFIGURACIÓN IA Y ESTADOS ---
MODEL_PATH = "yolo26n.pt" 
CAMERA_NAME = "front_center"
WAYPOINT_TIMEOUT = 60.0 
APPROACH_ALTITUDE = -2.5 

# --- RUTA (Altura máxima 20m -> Z = -20) ---
WAYPOINTS = [
    [0, 0, -20],       
    [40, 0, -20],      
    [40, 30, -20],     
    [10, 30, -20],     
    [10, -20, -20],    
    [0, 0, -20]        
]

class SmartDrone:
    def __init__(self):
        self.drone = System()
        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()
        
        self.current_wp_index = 0
        self.running = True
        
        self.current_distance = 0.0 
        self.last_print_time = 0.0 
        self.wp_start_time = 0 
        
        self.obstacle_detected = False
        self.best_escape_route = "none" 
        self.climb_active = False      
        self.climb_timer_end = 0.0     
        self.blocked = {'front': False, 'back': False, 'left': False, 'right': False, 'up': False, 'down': False}

        self.drone_state = "WAYPOINT"  
        self.target_person_cx = 0.5    
        self.target_person_dist = 100.0 
        self.person_cooldown_end = 0.0 
        self.hover_end_time = 0.0
        
        self.last_person_seen_time = 0.0 
        self.search_start_time = 0.0
        self.search_timeout = 10.0 
        
        self.reached_search_distance = False 
        self.interacted_this_wp = False
        
        # --- NUEVO: Guardamos la caja de la persona para hacer el zoom ---
        self.best_bbox = None
        
        self.emergency_stop = False

        print(f"--- Cargando IA ({MODEL_PATH})...")
        try:
            self.model = YOLO(MODEL_PATH)
            print("✅ IA cargada correctamente.")
        except Exception as e:
            print(f"❌ Error cargando YOLO: {e}")
            self.model = None

    async def connect(self):
        print(f"--- Conectando a PX4 en {CONNECTION_STRING}... ---")
        await self.drone.connect(system_address=CONNECTION_STRING)
        async for state in self.drone.core.connection_state():
            if state.is_connected:
                print(f"✅ CONECTADO.")
                break

    async def lidar_task(self):
        while self.running:
            try:
                lidar_data = self.client.getLidarData("LidarSensor1", vehicle_name="PX4")
                points = lidar_data.point_cloud
                self.blocked = {k: False for k in self.blocked}
                self.emergency_stop = False 

                if len(points) > 3:
                    for i in range(0, len(points), 3):
                        x, y, z = points[i], points[i+1], points[i+2]
                        dist = math.sqrt(x*x + y*y + z*z)

                        if dist < 1.0 and x > 0.2 and abs(y) < 1.0:
                            self.emergency_stop = True

                        if dist < SAFE_DISTANCE_LIDAR:
                            if x > 1.0:  self.blocked['front'] = True
                            if x < -1.0: self.blocked['back'] = True
                            if y > 1.0:  self.blocked['right'] = True
                            if y < -1.0: self.blocked['left'] = True
                            if z < -1.0: self.blocked['up'] = True
                            if z > 1.0:  self.blocked['down'] = True
            except: pass
            await asyncio.sleep(0.05)

    async def vision_task(self):
        print("👁️ Visión y Análisis de IA Activos")
        while self.running:
            try:
                responses = self.client.simGetImages([
                    airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.DepthPlanar, True),
                    airsim.ImageRequest(CAMERA_NAME, airsim.ImageType.Scene, False, True)
                ], vehicle_name="PX4")

                if responses and len(responses) == 2:
                    resp_depth = responses[0]
                    resp_scene = responses[1]

                    img_depth = airsim.list_to_2d_float_array(resp_depth.image_data_float, resp_depth.width, resp_depth.height)
                    if img_depth.size > 0:
                        img_depth[img_depth < 0.5] = 100.0 

                        h, w = img_depth.shape
                        center_zone = img_depth[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]
                        
                        zones = {
                            'left':  img_depth[int(h*0.3):int(h*0.7), 0:int(w*0.3)],
                            'right': img_depth[int(h*0.3):int(h*0.7), int(w*0.7):w],
                            'up':    img_depth[0:int(h*0.3), int(w*0.3):int(w*0.7)],
                            'down':  img_depth[int(h*0.7):h, int(w*0.3):int(w*0.7)]
                        }

                        dynamic_safe_dist = SAFE_DISTANCE_CAM if self.drone_state == "WAYPOINT" else 4.0

                        if np.min(center_zone) < dynamic_safe_dist:
                            self.obstacle_detected = True
                            if not self.climb_active:
                                averages = {k: np.mean(v) for k, v in zones.items()}
                                self.best_escape_route = max(averages, key=averages.get)
                        else:
                            self.obstacle_detected = False
                            if not self.climb_active:
                                self.best_escape_route = "none"

                    if self.model is not None and len(resp_scene.image_data_uint8) > 0:
                        img1d = np.frombuffer(resp_scene.image_data_uint8, dtype=np.uint8)
                        frame = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
                        
                        if frame is not None:
                            results = self.model(frame, conf=0.45, verbose=False)
                            annotated_frame = results[0].plot()
                            cv2.imshow("VISTA DRON (IA YOLO)", annotated_frame)

                            person_found_now = False
                            best_area = 0
                            
                            for box in results[0].boxes:
                                if int(box.cls[0]) == 0: 
                                    x1, y1, x2, y2 = box.xyxyn[0]
                                    area = (x2 - x1) * (y2 - y1)
                                    
                                    if area > best_area:
                                        best_area = area
                                        cx = float((x1 + x2) / 2)
                                        cy = float((y1 + y2) / 2)
                                        
                                        if img_depth.size > 0:
                                            dh, dw = img_depth.shape
                                            dx = int(np.clip(cx * dw, 0, dw - 1))
                                            dy = int(np.clip(cy * dh, 0, dh - 1))
                                            self.target_person_dist = float(img_depth[dy, dx])
                                        
                                        self.target_person_cx = cx
                                        self.best_bbox = (float(x1), float(y1), float(x2), float(y2)) # Guardamos la caja
                                        person_found_now = True

                            if person_found_now:
                                self.last_person_seen_time = time.time()

                                if self.drone_state == "WAYPOINT" and time.time() > self.person_cooldown_end and not self.interacted_this_wp:
                                    print("\n👀 ¡PERSONA DETECTADA! Iniciando descenso y aproximación...")
                                    self.drone_state = "APPROACH_PERSON"
                                    self.reached_search_distance = False 
                                
                                elif self.drone_state == "SEARCH_PERSON":
                                    if self.target_person_dist <= 10.0:
                                        print(f"\n🎯 ¡Persona encontrada a {self.target_person_dist:.1f}m! Retomando persecución...")
                                        self.drone_state = "APPROACH_PERSON"
                                        self.reached_search_distance = True

                            # --- NUEVO: Lógica de la ventana de ZOOM CAM ---
                            if self.drone_state == "HOVER_PERSON" and self.best_bbox is not None:
                                bx1, by1, bx2, by2 = self.best_bbox
                                fh, fw = frame.shape[:2]
                                
                                # Convertimos a píxeles y añadimos un pequeño margen (20%)
                                bw_p = bx2 - bx1
                                bh_p = by2 - by1
                                margin_w = bw_p * 0.2
                                margin_h = bh_p * 0.2
                                
                                px1 = max(0, int((bx1 - margin_w) * fw))
                                py1 = max(0, int((by1 - margin_h) * fh))
                                px2 = min(fw, int((bx2 + margin_w) * fw))
                                py2 = min(fh, int((by2 + margin_h) * fh))
                                
                                if py2 > py1 and px2 > px1:
                                    # Recortamos a la persona del frame original limpio
                                    zoom_crop = frame[py1:py2, px1:px2]
                                    # Lo redimensionamos a una ventana cuadrada grande (400x400)
                                    zoom_resized = cv2.resize(zoom_crop, (400, 400))
                                    cv2.imshow("ZOOM CAM", zoom_resized)
                            else:
                                # Si ya no estamos en hover, cerramos la ventana de zoom si existe
                                try:
                                    if cv2.getWindowProperty("ZOOM CAM", cv2.WND_PROP_VISIBLE) >= 0:
                                        cv2.destroyWindow("ZOOM CAM")
                                except:
                                    pass

                    cv2.waitKey(1)
            except Exception as e: 
                pass
            await asyncio.sleep(0.05)

    async def navigation_task(self):
        print("🧠 Piloto Iniciado")
        
        async for health in self.drone.telemetry.health():
            if health.is_global_position_ok: break
            
        await self.drone.action.arm()
        await self.drone.action.takeoff()
        await asyncio.sleep(8)
        
        await self.drone.offboard.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
        try: await self.drone.offboard.start()
        except: pass

        while self.running and self.current_wp_index < len(WAYPOINTS):
            
            sim_pose = self.client.simGetVehiclePose("PX4")
            pos = sim_pose.position
            target = WAYPOINTS[self.current_wp_index]
            
            vx, vy, vz, wz = 0.0, 0.0, 0.0, 0.0

            if self.drone_state == "HOVER_PERSON":
                if time.time() > self.hover_end_time:
                    print("\n✅ Visita completada. Cerrando ZOOM y volviendo a la ruta principal...")
                    self.drone_state = "WAYPOINT"
                    self.person_cooldown_end = time.time() + 5.0 
                    self.wp_start_time = time.time() 
                    self.interacted_this_wp = True 
                else:
                    z_error_person = APPROACH_ALTITUDE - pos.z_val
                    vz = np.clip(z_error_person * 0.5, -1.0, 1.0)
                    vx, vy, wz = 0.0, 0.0, 0.0

            elif self.drone_state == "SEARCH_PERSON":
                if time.time() - self.search_start_time > self.search_timeout:
                    print("\n👻 Búsqueda 360 completada. No hay nadie a < 10m. Volviendo a la ruta...")
                    self.drone_state = "WAYPOINT"
                    self.person_cooldown_end = time.time() + 5.0 
                    self.wp_start_time = time.time()
                    continue

                if self.emergency_stop:
                    vx, vy, vz, wz = 0.0, 0.0, 0.0, 0.0
                else:
                    vx, vy = 0.0, 0.0
                    z_error_person = APPROACH_ALTITUDE - pos.z_val
                    vz = np.clip(z_error_person * 0.5, -1.0, 1.0)
                    wz = 36.0 
                
            elif self.drone_state == "APPROACH_PERSON":
                
                if self.target_person_dist <= 10.0:
                    self.reached_search_distance = True

                if self.target_person_dist > 10.0 and self.reached_search_distance:
                    print(f"\n⚠️ El objetivo saltó a {self.target_person_dist:.1f}m. Iniciando búsqueda 360 para reencontrar al cercano...")
                    self.drone_state = "SEARCH_PERSON"
                    self.search_start_time = time.time()
                    continue

                if time.time() - self.last_person_seen_time > 1.5:
                    if self.reached_search_distance:
                        print("\n🔄 Perdí el rastro y estaba a < 10m. Inicio rotación de búsqueda (360)...")
                        self.drone_state = "SEARCH_PERSON"
                        self.search_start_time = time.time()
                    else:
                        print(f"\n👻 Perdí a la persona antes de llegar a los 10m (estaba a {self.target_person_dist:.1f}m). Ignorando...")
                        self.drone_state = "WAYPOINT"
                        self.person_cooldown_end = time.time() + 5.0 
                        self.wp_start_time = time.time()
                    continue

                if self.emergency_stop:
                    vx, vy, vz, wz = 0.0, 0.0, 0.0, 0.0
                else:
                    wz = (self.target_person_cx - 0.5) * 40.0 
                    z_error_person = APPROACH_ALTITUDE - pos.z_val
                    vz = np.clip(z_error_person * 0.5, -1.0, 1.0) 
                    
                    # --- NUEVO: Se para a 7 metros en lugar de a 5 ---
                    if self.target_person_dist > 7.0:
                        if abs(self.target_person_cx - 0.5) > 0.15:
                            vx = AVOID_SPEED * 0.3 
                        else:
                            vx = AVOID_SPEED * 0.8 
                    else:
                        print("\n🛑 A 7 metros de la persona. Iniciando hover y activando ZOOM CAM...")
                        self.drone_state = "HOVER_PERSON"
                        self.hover_end_time = time.time() + 5.0

            elif self.drone_state == "WAYPOINT":
                if self.wp_start_time == 0:
                    self.wp_start_time = time.time()
                
                elapsed_time = time.time() - self.wp_start_time
                if elapsed_time > WAYPOINT_TIMEOUT:
                    print(f"\n😤 TIEMPO AGOTADO. Saltando Punto {self.current_wp_index}...")
                    self.current_wp_index += 1 
                    self.wp_start_time = 0     
                    self.climb_active = False  
                    self.interacted_this_wp = False 
                    continue 

                dx = target[0] - pos.x_val
                dy = target[1] - pos.y_val
                dz = target[2] - pos.z_val
                self.current_distance = math.sqrt(dx*dx + dy*dy + dz*dz)
                
                if self.current_distance < TOLERANCE:
                    print(f"\n✅ LLEGADA EXITOSA al Punto {self.current_wp_index}.")
                    self.current_wp_index += 1
                    self.wp_start_time = 0 
                    self.interacted_this_wp = False 
                    continue

                desired_yaw = math.degrees(math.atan2(dy, dx))
                _, _, current_yaw_rad = airsim.to_eularian_angles(sim_pose.orientation)
                yaw_error = desired_yaw - math.degrees(current_yaw_rad)
                if yaw_error > 180: yaw_error -= 360
                if yaw_error < -180: yaw_error += 360

                if (self.obstacle_detected and self.best_escape_route == 'up') or self.climb_active:
                    self.climb_active = True
                    if self.obstacle_detected: self.climb_timer_end = time.time() + CLIMB_EXTRA_TIME
                    elif time.time() > self.climb_timer_end: self.climb_active = False 
                    
                    if self.climb_active:
                        if pos.z_val <= -20.0: vz = 0.0 
                        else: vz = -CLIMB_SPEED

                elif self.obstacle_detected:
                    route = self.best_escape_route
                    if route == 'right': vy = AVOID_SPEED
                    elif route == 'left': vy = -AVOID_SPEED
                    elif route == 'down': vz = CLIMB_SPEED 

                else:
                    z_error = target[2] - pos.z_val
                    vz = np.clip(z_error * 0.5, -1.0, 1.0)
                    if abs(yaw_error) < 20:
                        vx = CRUISE_SPEED
                        wz = yaw_error * 0.5
                    else:
                        wz = yaw_error * 1.5

            if time.time() - self.last_print_time > 1.0:
                if self.drone_state == "WAYPOINT":
                    status = "Ignorando personas" if self.interacted_this_wp else "Buscando personas"
                    remaining = max(0, WAYPOINT_TIMEOUT - (time.time() - self.wp_start_time))
                    print(f"📍 Moviendo a WP {self.current_wp_index} | Distancia: {self.current_distance:.1f} m | ({status})")
                elif self.drone_state == "APPROACH_PERSON":
                    if self.emergency_stop:
                        print("🚨 EMERGENCIA: Obstáculo a < 1 metro.")
                    else:
                        print(f"🎯 MODO CAZA | Distancia: {self.target_person_dist:.1f} m")
                elif self.drone_state == "SEARCH_PERSON":
                    print(f"🔄 BÚSQUEDA 360 | Buscando a < 10m... ({(self.search_timeout - (time.time() - self.search_start_time)):.1f}s)")
                elif self.drone_state == "HOVER_PERSON":
                    print(f"📸 Grabando objetivo a 7 metros... ({(self.hover_end_time - time.time()):.1f}s)")
                self.last_print_time = time.time()

            if pos.z_val <= -20.0 and vz < 0: vz = 0.0 
            if vx > 0 and self.blocked['front']: vx = 0.0
            if vx < 0 and self.blocked['back']:  vx = 0.0
            if vy > 0 and self.blocked['right']: vy = 0.0
            if vy < 0 and self.blocked['left']:  vy = 0.0
            if vz < 0 and self.blocked['up']:    vz = 0.0
            if vz > 0 and self.blocked['down']:  vz = 0.0 

            await self.drone.offboard.set_velocity_body(VelocityBodyYawspeed(vx, vy, vz, wz))
            await asyncio.sleep(0.1)

        print("\n🏁 Misión Terminada")
        await self.drone.action.land()

    async def run(self):
        await self.connect()
        await asyncio.gather(self.lidar_task(), self.vision_task(), self.navigation_task())

if __name__ == "__main__":
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(SmartDrone().run())
    except KeyboardInterrupt:
        cv2.destroyAllWindows()