import streamlit as st
import streamlit.components.v1 as components

def render_interactive_space_ui():
    moon_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body, html { width: 100%; height: 100%; overflow: hidden; background: #000000; }
            #canvas-container { width: 100%; height: 100%; cursor: grab; }
            #canvas-container:active { cursor: grabbing; }
        </style>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    </head>
    <body>
        <div id="canvas-container"></div>
        <script>
            const container = document.getElementById('canvas-container');

            // 1. Scene, Camera & Renderer Setup
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.set(0, 0, 4.2);

            const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
            renderer.toneMapping = THREE.ACESFilmicToneMapping;
            renderer.toneMappingExposure = 1.15;
            container.appendChild(renderer.domElement);

            // 2. Interactive Controls
            const controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.enableDamping = true;
            controls.dampingFactor = 0.04;
            controls.autoRotate = false;
            controls.enableZoom = false;

            // 3. Load NASA Lunar Texture
            const textureLoader = new THREE.TextureLoader();
            const moonTexture = textureLoader.load('https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/planets/moon_1024.jpg');

            // 4. Create 3D Moon Sphere
            const geometry = new THREE.SphereGeometry(1.25, 128, 128);
            const material = new THREE.MeshStandardMaterial({
                map: moonTexture,
                roughness: 0.95,
                metalness: 0.05
            });

            const moon = new THREE.Mesh(geometry, material);
            scene.add(moon);
            moon.rotation.y = Math.PI * 0.85;
            moon.rotation.x = 0.1;

            // 5. Construct 3D Satellite Model
            const satelliteGroup = new THREE.Group();

            // Main Metallic Bus/Body
            const busGeo = new THREE.BoxGeometry(0.1, 0.1, 0.14);
            const busMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.9, roughness: 0.2 });
            const bus = new THREE.Mesh(busGeo, busMat);
            satelliteGroup.add(bus);

            // Gold Foil / Antenna Dish
            const dishGeo = new THREE.ConeGeometry(0.06, 0.04, 16);
            const dishMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.8, roughness: 0.3 });
            const dish = new THREE.Mesh(dishGeo, dishMat);
            dish.rotation.x = Math.PI / 2;
            dish.position.z = 0.08;
            satelliteGroup.add(dish);

            // Blue Solar Panels (Left & Right)
            const panelGeo = new THREE.BoxGeometry(0.35, 0.01, 0.1);
            const panelMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, metalness: 0.5, roughness: 0.1 });
            
            const leftPanel = new THREE.Mesh(panelGeo, panelMat);
            leftPanel.position.x = 0.22;
            satelliteGroup.add(leftPanel);

            const rightPanel = new THREE.Mesh(panelGeo, panelMat);
            rightPanel.position.x = -0.22;
            satelliteGroup.add(rightPanel);

            // Add Satellite to Scene
            scene.add(satelliteGroup);

            // 6. Lighting Engine
            const sunLight = new THREE.DirectionalLight(0xffffff, 2.8);
            sunLight.position.set(5, 1, 3);
            scene.add(sunLight);

            const shadowBlueLight = new THREE.DirectionalLight(0x0ea5e9, 0.45);
            shadowBlueLight.position.set(-5, -1, -2);
            scene.add(shadowBlueLight);

            const ambientLight = new THREE.AmbientLight(0x020617, 0.08);
            scene.add(ambientLight);

            // 7. Orbit Animation Variables
            let orbitAngle = 0;
            const orbitRadiusX = 1.75;
            const orbitRadiusZ = 1.60;
            const orbitTilt = 0.35; // Inclination angle

            let mouseX = 0, mouseY = 0;
            window.addEventListener('mousemove', (e) => {
                mouseX = (e.clientX / window.innerWidth - 0.5) * 0.25;
                mouseY = (e.clientY / window.innerHeight - 0.5) * 0.25;
            });

            // 8. Render Loop
            function animate() {
                requestAnimationFrame(animate);

                // Update Moon Rotation
                moon.rotation.y += 0.0005;
                moon.rotation.x += (mouseY * 0.1 - moon.rotation.x) * 0.03;
                moon.rotation.y += mouseX * 0.005;

                // Animate Satellite Orbit Track
                orbitAngle += 0.015;
                
                const rawX = Math.cos(orbitAngle) * orbitRadiusX;
                const rawZ = Math.sin(orbitAngle) * orbitRadiusZ;

                // Apply orbital inclination tilt
                satelliteGroup.position.x = rawX;
                satelliteGroup.position.y = Math.sin(orbitAngle) * orbitTilt;
                satelliteGroup.position.z = rawZ;

                // Keep satellite pointing facing forward along its trajectory
                satelliteGroup.rotation.y = -orbitAngle + Math.PI / 2;
                satelliteGroup.rotation.z = Math.cos(orbitAngle) * 0.2;

                controls.update();
                renderer.render(scene, camera);
            }
            animate();

            // Resize Handler
            window.addEventListener('resize', () => {
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            });
        </script>
    </body>
    </html>
    """
    components.html(moon_html, height=400)