"""CPU 3D projection of MuJoCo geometry; does not require an OpenGL-capable GPU.

Physics comes entirely from MuJoCo. Directional lighting and painter sorting
provide a lightweight visualization without changing the simulation geometry.
"""
import math
import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
import mujoco


class SoftwareViewer:
    WIDTH, HEIGHT, SPLIT = 1360, 820, 1040

    def __init__(self, window=False):
        pygame.font.init()
        self.window = window
        if window:
            pygame.display.init()
            self.surface = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
            pygame.display.set_caption("Booster Landing 3D | Autonomous pad recovery")
        else:
            self.surface = pygame.Surface((self.WIDTH, self.HEIGHT))
        self.font = pygame.font.SysFont("Segoe UI", 18)
        self.small = pygame.font.SysFont("Segoe UI", 14)
        self.tiny = pygame.font.SysFont("Segoe UI", 12)
        self.heading = pygame.font.SysFont("Segoe UI Semibold", 23)
        self.background = pygame.Surface((self.SPLIT, self.HEIGHT))
        for y in range(self.HEIGHT):
            t = y / self.HEIGHT
            color = tuple(int(a*(1-t)+b*t) for a,b in zip((13,23,37), (40,57,71)))
            pygame.draw.line(self.background, color, (0,y), (self.SPLIT,y))
        self.azimuth, self.elevation, self.distance = -55.0, 22.0, 43.0
        self.target = np.array([0.0, 0.0, 5.0])
        self.dragging = False
        self.panning = False
        self.follow_booster = False
        self._booster_position = np.zeros(3)
        self.meshes = None
        self.controller_label = "SCRIPTED 3D DEMO"
        self.auto_frame = True
        self._framed_episode = None
        self._trail = []
        self._trail_step = -1

    def events(self):
        commands = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                commands.append("quit")
            elif event.type == pygame.KEYDOWN:
                keys = {pygame.K_ESCAPE: "quit", pygame.K_SPACE: "pause", pygame.K_r: "reset", pygame.K_n: "new"}
                if event.key in keys:
                    commands.append(keys[event.key])
                elif event.key == pygame.K_1:
                    self.azimuth, self.elevation = -55, 22
                elif event.key == pygame.K_2:
                    self.azimuth, self.elevation = -90, 5
                elif event.key == pygame.K_3:
                    self.azimuth, self.elevation = -90, 89
                elif event.key == pygame.K_f:
                    self.auto_frame = True
                    self.follow_booster = False
                    self._framed_episode = None
                elif event.key == pygame.K_b:
                    self.auto_frame = False
                    self.follow_booster = True
                    self.target = self._booster_position.copy()
                    self.distance = 15.0
                elif event.key == pygame.K_t:
                    self.auto_frame = self.follow_booster = False
                    self.target = np.array([0., 0., 5.])
                    self.distance = 35.0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 2, 3):
                if event.pos[0] < self.SPLIT:
                    self.dragging = event.button == 1
                    self.panning = event.button in (2, 3)
                    self.auto_frame = False
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1: self.dragging = False
                if event.button in (2, 3): self.panning = False
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                self.azimuth -= event.rel[0] * 0.4
                self.elevation = float(np.clip(self.elevation + event.rel[1] * 0.3, -89, 89))
            elif event.type == pygame.MOUSEMOTION and self.panning:
                self.pan(*event.rel)
            elif event.type == pygame.MOUSEWHEEL:
                cursor = pygame.mouse.get_pos()
                if cursor[0] < self.SPLIT:
                    self.zoom(event.y, cursor)
        return commands

    def pan(self, dx, dy):
        self.auto_frame = self.follow_booster = False
        _, basis = self._camera()
        self.target += (-dx*basis[0] + dy*basis[1]) * self.distance/950.0

    def zoom(self, steps, cursor):
        """Dolly toward the cursor on the orbit target's depth plane."""
        self.auto_frame = False
        _, basis = self._camera()
        new_distance = float(np.clip(self.distance * math.exp(-.12*steps), .4, 2000))
        if not self.follow_booster:
            offset = ((cursor[0]-self.SPLIT/2)*basis[0] +
                      (self.HEIGHT/2-cursor[1])*basis[1]) * self.distance/950.0
            self.target += offset * (1-new_distance/self.distance)
        self.distance = new_distance

    @staticmethod
    def _clip_near(points, near=.05):
        """Clip a camera-space polygon so close-ups retain intersecting faces."""
        result = []
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            if a[2] >= near: result.append(a)
            if (a[2] >= near) != (b[2] >= near):
                result.append(a + (b-a)*((near-a[2])/(b[2]-a[2])))
        return np.asarray(result)

    @staticmethod
    def _mesh(kind, size):
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                                 [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=float) * size
            return vertices, [[0,3,2,1], [4,5,6,7], [0,1,5,4], [1,2,6,5], [2,3,7,6], [3,0,4,7]]
        radius, half = size[0], size[1]
        n = 32
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            rings = [(0.01 * radius, -half-radius), (0.707*radius, -half-0.707*radius),
                     (radius, -half), (radius, half), (0.707*radius, half+0.707*radius), (0.01*radius, half+radius)]
        else:
            rings = [(radius, -half), (radius, half)]
        vertices = np.array([[r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n), z]
                             for r,z in rings for i in range(n)])
        faces = [[j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i]
                 for j in range(len(rings)-1) for i in range(n)]
        faces += [list(range(n-1, -1, -1)), list(range((len(rings)-1)*n, len(rings)*n))]
        return vertices, faces

    def _camera(self):
        az, el = np.radians([self.azimuth, self.elevation])
        eye = self.target + self.distance * np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        forward = self.target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return eye, np.stack([right, up, forward])

    def draw(self, env, paused=False):
        self._booster_position = env.position.copy()
        if self.follow_booster:
            self.target = self._booster_position.copy()
        if env.steps < self._trail_step:
            self._trail = []
            self._framed_episode = None
        if env.steps != self._trail_step:
            self._trail.append(env.position.copy())
            self._trail = self._trail[-240:]
            self._trail_step = env.steps
        if self.auto_frame and env.stage in env.STAGES:
            low = np.minimum([-10,-10,0], env.position-5)
            high = np.maximum([10,10,10], env.position+5)
            target = (low+high)/2
            distance = max(32.0, float(np.linalg.norm(high-low))*1.3)
            blend = 1.0 if self._framed_episode is None or env.steps == 0 else .05
            self.target += (target-self.target)*blend
            self.distance += (distance-self.distance)*blend
            self._framed_episode = env.steps
        elif self.auto_frame:
            self.target = np.array([0., 0., 5.])
            self.distance = 43.0
        screen = self.surface
        screen.blit(self.background, (0,0))
        eye, basis = self._camera()
        focal = 950.0

        def project(points):
            camera = (np.asarray(points) - eye) @ basis.T
            depths = camera[:, 2]
            xy = camera[:, :2] / np.maximum(depths[:, None], 0.1) * focal
            return np.column_stack([xy[:, 0] + self.SPLIT/2, self.HEIGHT/2 - xy[:, 1]]), depths

        def text(value, x, y, color=(221, 235, 245), font=None):
            screen.blit((font or self.font).render(str(value), True, color), (x, y))

        def clipped_polygon(points):
            camera = (np.asarray(points)-eye) @ basis.T
            if np.max(camera[:,2]) < .05: return None
            if np.min(camera[:,2]) < .05: camera = self._clip_near(camera)
            if len(camera) < 3: return None
            xy = camera[:,:2]/camera[:,2,None]*focal
            return np.c_[xy[:,0]+self.SPLIT/2, self.HEIGHT/2-xy[:,1]], float(camera[:,2].mean())

        screen.set_clip((0, 0, self.SPLIT, self.HEIGHT))
        extent = max(100, min(400, int(self.distance*2)))
        floor = clipped_polygon([[-extent,-extent,0], [extent,-extent,0], [extent,extent,0], [-extent,extent,0]])
        if floor is not None: pygame.draw.polygon(screen, (41, 51, 58), floor[0])
        for v in range(-extent, extent+1, max(5, extent//20)):
            for line in ([[v,-extent,0], [v,extent,0]], [[-extent,v,0], [extent,v,0]]):
                points, depths = project(line)
                if min(depths) > 0.1:
                    pygame.draw.line(screen, (47, 59, 66), points[0], points[1], 1)
        if env.stage in env.STAGES and len(self._trail) > 1:
            trail, depths = project(self._trail)
            if min(depths) > .1:
                pygame.draw.lines(screen, (53,112,124), False, trail, 1)
        if self.meshes is None:
            self.meshes = {}
            for gid in range(env.model.ngeom):
                kind = env.model.geom_type[gid]
                if kind in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                    self.meshes[gid] = self._mesh(kind, env.model.geom_size[gid])
        polygons = []
        light = np.array([0.3, -0.5, 1.0]); light /= np.linalg.norm(light)
        for gid, (local_vertices, faces) in self.meshes.items():
            rotation = env.data.geom_xmat[gid].reshape(3, 3)
            vertices = local_vertices @ rotation.T + env.data.geom_xpos[gid]
            # Directional ground shadow from the rendered geometry.
            shadow = vertices.copy()
            shadow[:,:2] -= shadow[:,2,None]*light[:2]/light[2]
            shadow[:,2] = .025
            # One convex silhouette per geom, rather than every mesh face.
            pixels, depths = project(shadow)
            if min(depths) > .05:
                hull = self._hull(pixels)
                if len(hull) >= 3: pygame.draw.polygon(screen, (28,37,44), hull)
            rgba = env.model.geom_rgba[gid].copy()
            if gid in env.feet and env.contacts[env.feet.index(gid)]:
                rgba[:3] = [0.20, 0.88, 0.70]
            pixels, depths = project(vertices)
            # Batch lighting math and skip back faces before polygon submission.
            first = np.array([face[:3] for face in faces])
            normals = np.cross(vertices[first[:,1]]-vertices[first[:,0]],
                               vertices[first[:,2]]-vertices[first[:,0]])
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
            centers = np.array([vertices[face].mean(axis=0) for face in faces])
            inward = np.sum(normals*(centers-env.data.geom_xpos[gid]),axis=1)<0
            normals[inward] *= -1
            views = eye-centers
            visible = np.sum(normals*views,axis=1)>0
            views /= np.maximum(np.linalg.norm(views,axis=1,keepdims=True),1e-10)
            halves = views+light
            halves /= np.maximum(np.linalg.norm(halves,axis=1,keepdims=True),1e-10)
            diffuse = np.maximum(0,normals @ light)
            specular = np.maximum(0,np.sum(normals*halves,axis=1))**28
            colors = np.clip(rgba[:3]*255*(.35+.65*diffuse[:,None]) +
                             specular[:,None]*(100 if gid in env.rocket_geoms else 28),0,255).astype(int)
            for index, face in enumerate(faces):
                if not visible[index]: continue
                face_depths = depths[face]
                if face_depths.min() >= .1:
                    polygons.append((float(face_depths.mean())+(1e6 if gid == env.pad else 0),pixels[face],colors[index]))
                else:
                    clipped = clipped_polygon(vertices[face])
                    if clipped is not None: polygons.append((clipped[1]+(1e6 if gid == env.pad else 0),clipped[0],colors[index]))
        for throttle, engine in zip(env.throttles, env.ENGINE_POINTS):
            if throttle < 0.015:
                continue
            base = env.position + env.rotation @ (engine + [0, 0, -0.4])
            flicker = 1 + .08*math.sin(env.elapsed*47 + engine[0]*13)
            for width, length, color in ((.23,1.,[235,111,40]), (.15,.72,[255,195,91]), (.075,.4,[240,245,255])):
                tip = base - env.thrust_direction_world * (0.6 + 3.2*throttle)*length*flicker
                for axis in (env.rotation[:, 0], env.rotation[:, 1]):
                    clipped = clipped_polygon([base-axis*width, base+axis*width, tip])
                    if clipped is not None:
                        polygons.append((clipped[1], clipped[0], np.array(color)))
        # Composite the pad and its markings before the above-ground booster.
        for radius, width, color in ((8.5,.09,[210,174,92]), (4.,.07,[210,174,92])):
            for angle in np.linspace(0, 2*math.pi, 100, endpoint=False):
                nxt=angle+2*math.pi/100
                points=[[r*math.cos(t),r*math.sin(t),.205] for r,t in
                        ((radius-width,angle),(radius+width,angle),(radius+width,nxt),(radius-width,nxt))]
                clipped=clipped_polygon(points)
                if clipped is not None: polygons.append((5e5+clipped[1],clipped[0],np.array(color)))
        for xmin,xmax,ymin,ymax in ((-1.1,-.8,-1.3,1.3),(.8,1.1,-1.3,1.3),(-.8,.8,-.15,.15)):
            clipped=clipped_polygon([[xmin,ymin,.205],[xmax,ymin,.205],[xmax,ymax,.205],[xmin,ymax,.205]])
            if clipped is not None: polygons.append((5e5+clipped[1],clipped[0],np.array([210,220,225])))
        for _, points, color in sorted(polygons, key=lambda item: item[0], reverse=True):
            pygame.draw.polygon(screen, tuple(color), points)
            pygame.draw.aalines(screen, tuple(color), True, points)
        self._draw_forces(env, basis)
        screen.set_clip(None)
        self._draw_panel(env, paused)
        if self.window:
            pygame.display.flip()
        return np.transpose(pygame.surfarray.array3d(screen), (1,0,2)).copy()

    def _draw_forces(self, env, basis):
        # One engine, one compact camera-aligned thrust compass.
        screen = self.surface
        pygame.draw.rect(screen, (15,25,38), (18,18,128,132), border_radius=10)
        pygame.draw.rect(screen, (37,51,66), (18,18,128,132), 1, border_radius=10)
        screen.blit(self.tiny.render("THRUST VECTOR", True, (142,163,179)), (31,29))
        center = np.array([80., 91.])
        for axis, name in zip(np.eye(3), ("X","Y","Z")):
            v = basis @ axis
            end = center + np.array([v[0],-v[1]])*29
            pygame.draw.aaline(screen, (66,86,104), center, end)
            screen.blit(self.tiny.render(name, True, (114,139,158)), (int(end[0])+3,int(end[1])-6))
        v = basis @ env.thrust_direction_world
        delta = np.array([v[0],-v[1]])*38
        end = center+delta
        color = (255,180,89) if env.throttles[0] > .015 else (101,118,132)
        pygame.draw.circle(screen, color, center.astype(int), 3)
        if np.linalg.norm(delta) > 2:
            pygame.draw.line(screen, color, center, end, 3)
            unit = delta/np.linalg.norm(delta)
            side = np.array([-unit[1],unit[0]])
            pygame.draw.polygon(screen, color, [end, end-7*unit+3*side, end-7*unit-3*side])
        local = np.array([math.sin(env.gimbal[0]),math.sin(env.gimbal[1]),1.])
        angle = math.degrees(math.acos(float(1/np.linalg.norm(local))))
        value = self.tiny.render(f"Gimbal  {angle:.1f}°", True, (190,206,219))
        screen.blit(value, (82-value.get_width()/2,127))

    def _draw_panel(self, env, paused):
        screen, x, width = self.surface, self.SPLIT+20, 280
        ink, muted, accent = (226,234,240), (133,153,170), (92,213,187)
        pygame.draw.rect(screen, (13,22,33), (self.SPLIT,0,320,self.HEIGHT))
        pygame.draw.line(screen, (37,51,66), (self.SPLIT,0), (self.SPLIT,self.HEIGHT))
        def label(value, px, y, color=ink, font=None, right=False):
            surface = (font or self.small).render(str(value), True, color)
            screen.blit(surface, (px-surface.get_width() if right else px,y))
        def card(rect, fill=(22,34,47)):
            pygame.draw.rect(screen, fill, rect, border_radius=8)
            pygame.draw.rect(screen, (38,53,67), rect, 1, border_radius=8)
        label("Flight monitor", x, 24, font=self.heading)
        label("AI PILOT" if "LEARNED" in self.controller_label else "REFERENCE", x+width,32,muted,self.tiny,True)
        info = env._info()
        status = "Landed" if info["is_success"] else "Flight ended" if env.failure else "Settling" if env.contacts.any() else "Ascending" if env.velocity[2] > .15 else "Descending"
        if paused: status = "Paused"
        color = (245,129,119) if env.failure else accent
        card((x,70,width,46))
        pygame.draw.circle(screen, color, (x+18,93), 4)
        label(status,x+32,82,color,self.font)
        tilt = math.degrees(math.acos(float(np.clip(env.rotation[2,2],-1,1))))
        rows = [("Elapsed", f"{env.elapsed:.1f} s"),
                ("Altitude", f"{max(0,env.position[2]-env.REST_Z):.1f} m"),
                ("Pad offset", f"{np.linalg.norm(env.position[:2]):.1f} m"),
                ("Vertical speed", f"{env.velocity[2]:+.2f} m/s"),
                ("Tilt", f"{tilt:.1f}°")]
        for i,(name,value) in enumerate(rows):
            y=139+i*32
            label(name,x,y,muted)
            label(value,x+width,y,right=True)
            pygame.draw.line(screen,(28,42,55),(x,y+25),(x+width,y+25))
        label("LANDING LEGS",x,316,muted,self.tiny)
        label(f"{int(env.contacts.sum())} / 4",x+width,316,accent,self.tiny,True)
        for i, contact in enumerate(env.contacts):
            px=x+i*72
            card((px,340,64,50), (22,47,46) if contact else (22,34,47))
            label(f"0{i+1}",px+9,347,muted,self.tiny)
            pygame.draw.circle(screen,accent if contact else (78,98,116),(px+48,354),3)
            label("Set" if contact else "Clear",px+9,365,accent if contact else muted,self.tiny)
        label("Stable landing",x,410,muted)
        label(f"{min(env.hold,1.5):.1f} / 1.5 s",x+width,410,right=True)
        pygame.draw.rect(screen,(32,47,60),(x,437,width,4),border_radius=2)
        if env.hold > 0:
            pygame.draw.rect(screen,accent,(x,437,round(width*min(env.hold/1.5,1)),4),border_radius=2)
        label("ENGINE",x,469,muted,self.tiny)
        label("E1",x,499,(255,180,89))
        pygame.draw.rect(screen,(32,47,60),(x+29,505,195,8),border_radius=4)
        throttle=float(np.clip(env.throttles[0],0,1))
        if throttle > 0:
            pygame.draw.rect(screen,(255,180,89),(x+29,505,max(1,round(195*throttle)),8),border_radius=4)
        label(f"{throttle:.0%}",x+width,499,right=True)
        if env.failure:
            label(env.failure.capitalize(),x,540,(245,129,119),self.tiny)
        elif env.touchdown_speed is not None:
            label("Touchdown",x,540,muted,self.tiny)
            label(f"{env.touchdown_speed:.2f} m/s",x+width,540,accent,self.tiny,True)
        label("CONTROLS",x,586,muted,self.tiny)
        bindings = [("Drag","Orbit"),("R-drag","Pan"),("Wheel","Zoom"),("B","Follow"),
                    ("T","Pad"),("F","Fit scene"),("Space","Pause"),("N","New flight"),
                    ("R","Retry"),("Esc","Exit"),("1 / 2 / 3","Views")]
        for i,(key,action) in enumerate(bindings):
            px,py=x+(i%2)*145,610+(i//2)*32
            card((px,py,width if i == len(bindings)-1 else 135,27))
            pygame.draw.rect(screen,(35,51,65),(px+4,py+4,55,19),border_radius=4)
            key_surface=self.tiny.render(key,True,ink)
            screen.blit(key_surface,(px+31-key_surface.get_width()/2,py+5))
            label(action,px+65,py+5,muted,self.tiny)

    @staticmethod
    def _hull(points):
        points = sorted(set(map(tuple, points)))
        if len(points) < 3: return points
        def cross(a,b,c):
            return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        halves = []
        for order in (points, reversed(points)):
            half = []
            for point in order:
                while len(half) > 1 and cross(half[-2],half[-1],point) <= 0: half.pop()
                half.append(point)
            halves.extend(half[:-1])
        return halves

    def close(self):
        if self.window:
            pygame.display.quit()
